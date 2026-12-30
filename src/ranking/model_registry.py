"""Версионность ранкера: артефакты в models/ и реестр versions.

Структура:
    models/ranker_v1/model.cbm
    models/ranker_v1/metadata.json
    models/registry.json

В реестре хранятся все версии, активная версия (active_version),
метрики по временным срезам, baselines, размеры train/test, features,
параметры CatBoost, вес/кап LLM, число экспертных меток и решение
promoted/rejected. Продовый флаг RANKER_ENABLED в config.py при промоуте
не включается автоматически. Откат:
    python -m src.ranking.model_registry rollback baseline
    python -m src.ranking.model_registry rollback ranker_v1
или через config.RANKER_VERSION / config.RANKER_ENABLED.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_FILENAME = "registry.json"
_VERSION_RE = re.compile(r"^ranker_v(\d+)$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def models_dir() -> Path:
    configured = Path(str(config.RANKER_MODELS_DIR or "models"))
    if not configured.is_absolute():
        configured = PROJECT_ROOT / configured
    return configured


def registry_path() -> Path:
    return models_dir() / REGISTRY_FILENAME


def _default_registry() -> dict:
    return {
        "active_version": None,
        "last_trained_expert_count": 0,
        "updated_at": None,
        "versions": [],
    }


def load_registry() -> dict:
    path = registry_path()
    if not path.exists():
        return _default_registry()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _default_registry()
    if not isinstance(data, dict):
        return _default_registry()
    data.setdefault("active_version", None)
    data.setdefault("last_trained_expert_count", 0)
    data.setdefault("updated_at", None)
    data.setdefault("versions", [])
    if not isinstance(data["versions"], list):
        data["versions"] = []
    return data


def save_registry(registry: dict) -> Path:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    registry["updated_at"] = utc_now_iso()
    payload = json.dumps(registry, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent),
        prefix=".registry.", suffix=".tmp", delete=False,
    ) as tmp:
        tmp.write(payload)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)
    return path


def _version_number(version: str) -> int:
    match = _VERSION_RE.match(str(version or ""))
    return int(match.group(1)) if match else 0


def validate_version(version: str) -> str:
    version = str(version or "").strip()
    if not _VERSION_RE.match(version):
        raise ValueError(
            f"Некорректная версия {version!r}: ожидается ranker_v<N>"
        )
    return version


def next_version(registry: dict | None = None) -> str:
    registry = registry if registry is not None else load_registry()
    numbers = [
        _version_number(entry.get("version"))
        for entry in registry.get("versions", [])
        if isinstance(entry, dict)
    ]
    return f"ranker_v{max(numbers, default=0) + 1}"


def version_dir(version: str, create: bool = False) -> Path:
    path = models_dir() / validate_version(version)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def model_path(version: str) -> Path:
    return version_dir(version) / "model.cbm"


def metadata_path(version: str) -> Path:
    return version_dir(version) / "metadata.json"


def load_metadata(version: str) -> dict | None:
    path = metadata_path(version)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def find_version_entry(registry: dict, version: str) -> dict | None:
    for entry in registry.get("versions", []):
        if isinstance(entry, dict) and entry.get("version") == version:
            return entry
    return None


def record_version(metadata: dict) -> dict:
    """Сохраняет metadata.json версии и обновляет registry.json.

    active_version переключается только если gate пройден (metadata
    ["gate"]["passed"] == True); отклонённая версия остаётся в реестре
    с decision="rejected", активная версия не меняется.
    """
    version = validate_version(metadata["version"])
    if str(metadata.get("models_dir", "")) != str(models_dir()):
        metadata["models_dir"] = str(models_dir())
    vdir = version_dir(version, create=True)
    (vdir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    registry = load_registry()
    entry = {
        "version": version,
        "created_at": metadata.get("created_at"),
        "model_file": str(model_path(version)),
        "metadata_file": str(metadata_path(version)),
        "decision": metadata.get("decision"),
        "passed_gate": bool((metadata.get("gate") or {}).get("passed")),
        "gate_reasons": (metadata.get("gate") or {}).get("reasons", []),
        "algorithm": metadata.get("algorithm"),
        "expert_count": metadata.get("expert_count"),
        "include_llm_labels": metadata.get("include_llm_labels"),
        "llm_weight": metadata.get("llm_weight"),
        "llm_cap_ratio": metadata.get("llm_cap_ratio"),
        "features": metadata.get("features"),
        "feature_importance": metadata.get("feature_importance"),
        "catboost_params": metadata.get("catboost_params"),
        "splits": metadata.get("splits"),
        "metrics": metadata.get("metrics"),
        "baselines": metadata.get("baselines"),
        "gate": metadata.get("gate"),
    }
    versions = [
        item for item in registry.get("versions", [])
        if not (isinstance(item, dict) and item.get("version") == version)
    ]
    versions.append(entry)
    versions.sort(key=lambda item: _version_number(item.get("version")))
    registry["versions"] = versions
    registry["last_trained_expert_count"] = int(
        metadata.get("expert_count") or 0
    )
    if entry["passed_gate"]:
        registry["active_version"] = version
    save_registry(registry)
    return registry


def resolve_version(requested: str | None = None) -> str | None:
    """Версия для инференса: config.RANKER_VERSION или active_version."""
    value = requested if requested is not None else config.RANKER_VERSION
    value = str(value or "").strip()
    if value.lower() in ("baseline", "none"):
        return None
    if value:
        try:
            return validate_version(value)
        except ValueError:
            return None
    registry = load_registry()
    active = registry.get("active_version")
    if not active:
        return None
    try:
        return validate_version(active)
    except ValueError:
        return None


def rollback(target: str, persist: bool = True) -> str | None:
    """Откат активной версии в реестре: ranker_vN или baseline.

    Возвращает установленную версию (None для baseline).
    """
    if str(target or "").strip().lower() in ("baseline", "none"):
        version = None
    else:
        version = validate_version(target)
        registry = load_registry()
        if find_version_entry(registry, version) is None:
            raise ValueError(f"Версия {version} не найдена в registry.json")
    if persist:
        registry = load_registry()
        registry["active_version"] = version
        save_registry(registry)
    return version


def _print_registry() -> None:
    registry = load_registry()
    print(f"models_dir: {models_dir()}")
    print(f"active_version: {registry.get('active_version') or 'baseline'}")
    print(
        "last_trained_expert_count: "
        f"{registry.get('last_trained_expert_count', 0)}"
    )
    versions = registry.get("versions", [])
    if not versions:
        print("Версий пока нет.")
        return
    print(
        "version      | decision | expert | llm_w | mean_ndcg | "
        "baseline_sim | baseline_rank | delta_best"
    )
    for entry in versions:
        metrics = entry.get("metrics") or {}
        summary = metrics.get("summary") or {}
        print(
            f"{entry.get('version'):12} | "
            f"{str(entry.get('decision')):8} | "
            f"{str(entry.get('expert_count')):6} | "
            f"{str(entry.get('llm_weight')):5} | "
            f"{summary.get('catboost_ndcg10', {}).get('mean', 0):.4f}    | "
            f"{summary.get('baseline_similarity_ndcg10', {}).get('mean', 0):.4f}       | "
            f"{summary.get('baseline_rank_ndcg10', {}).get('mean', 0):.4f}        | "
            f"{summary.get('delta_vs_best_baseline', {}).get('mean', 0):+.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Реестр и откат версий ранкера"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="показать версии и активную")
    show = sub.add_parser("show", help="показать metadata.json версии")
    show.add_argument("version")
    rb = sub.add_parser(
        "rollback", help="переключить active_version на версию или baseline"
    )
    rb.add_argument("target", help="ranker_vN или baseline")
    args = parser.parse_args()

    if args.command == "list":
        _print_registry()
    elif args.command == "show":
        version = validate_version(args.version)
        metadata = load_metadata(version)
        if metadata is None:
            print(f"metadata.json для {version} не найден")
            raise SystemExit(1)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    elif args.command == "rollback":
        version = rollback(args.target)
        print(
            "active_version = "
            f"{version or 'baseline'} (registry.json обновлён; "
            "если RANKER_VERSION задан явно в config.py — очистите его "
            "или укажите нужную версию)"
        )


if __name__ == "__main__":
    main()
