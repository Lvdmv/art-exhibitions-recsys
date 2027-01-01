"""Еженедельный read-only аудит контент-фильтра ленты.

Скрипт только читает БД (SELECT + get_feed) и пишет отчёт:
  * таблицу и алерты в stdout;
  * JSON в logs/audit_weekly_YYYYMMDD.json.

Запуск из корня репозитория:
    python scripts/audit_weekly.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sqlalchemy import text  # noqa: E402

from config import OWNER_VK_ID  # noqa: E402
from src.database.db import engine  # noqa: E402
from src.filter_events import classify_content_rules  # noqa: E402
from src.ranking import feed  # noqa: E402
from src.ranking.serving import (  # noqa: E402
    FEED_SAFETY_NET_RE,
    OTHER_EVENT_TYPE,
    _SOFT_NON_EXHIBITION_TYPES,
    classify_event_type,
    feed_content_filter_reason,
)

OWNER_ID = int(OWNER_VK_ID or 1602713)
SOFT_EVENT_TYPES = frozenset(_SOFT_NON_EXHIBITION_TYPES)
ACTIVE_POOL_SQL = """
    COALESCE(end_date, start_date + INTERVAL '1 month') >= CURRENT_DATE
    AND (expert_status IS NULL OR expert_status <> 'rejected')
"""
THRESHOLDS = {
    "active_pool_non_event_share": 0.05,
    "top20_noise_max": 1,
    "precision_min": 0.98,
}


def _iso(value):
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _safe_div(numerator, denominator, default=0.0):
    if not denominator:
        return default
    return numerator / denominator


def _norm_text(row) -> str:
    return " ".join(
        f"{row.get('title') or ''}\n{row.get('raw_text') or ''}"
        .lower()
        .replace("ё", "е")
        .split()
    )


def _safety_tokens(row) -> list[str]:
    return sorted({m.group(0) for m in FEED_SAFETY_NET_RE.finditer(_norm_text(row))})


def _row_rule_content_type(row) -> str:
    content_type, _ = classify_content_rules(
        row.get("title"),
        row.get("raw_text"),
        row.get("address"),
        (row.get("start_date"), row.get("end_date")),
    )
    return content_type


def _fetch_rows(conn, sql: str, params: dict | None = None) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(text(sql), params or {}).mappings().all()
    ]


def _collect_db_metrics(conn) -> dict:
    totals = _fetch_rows(
        conn,
        """
        SELECT
            count(*) AS total,
            count(*) FILTER (WHERE content_type IS NULL) AS null_content_type,
            count(*) FILTER (WHERE is_single_event IS NULL) AS null_is_single_event,
            count(*) FILTER (
                WHERE content_type = 'event'
                  AND is_single_event IS DISTINCT FROM TRUE
            ) AS event_not_true,
            count(*) FILTER (
                WHERE content_type = 'event'
                  AND is_single_event IS FALSE
            ) AS event_false,
            count(*) FILTER (
                WHERE content_type = 'event'
                  AND is_single_event IS TRUE
            ) AS event_true
        FROM events
        """,
    )[0]
    dist = _fetch_rows(
        conn,
        """
        SELECT content_type, count(*) AS n
        FROM events
        GROUP BY content_type
        ORDER BY n DESC, content_type
        """,
    )
    return {
        "total": int(totals["total"]),
        "null_content_type": int(totals["null_content_type"]),
        "null_is_single_event": int(totals["null_is_single_event"]),
        "event_not_true": int(totals["event_not_true"]),
        "event_false": int(totals["event_false"]),
        "event_true": int(totals["event_true"]),
        "content_type_distribution": {
            str(r["content_type"]): int(r["n"]) for r in dist
        },
        "active_pool": _collect_active_pool_metrics(conn),
        "safety_net": _collect_safety_net_metrics(conn),
    }


def _collect_active_pool_metrics(conn) -> dict:
    rows = _fetch_rows(
        conn,
        f"""
        SELECT id, title, summary, raw_text, content_type, is_single_event,
               llm_event_type, start_date, end_date, expert_status
        FROM events
        WHERE {ACTIVE_POOL_SQL}
        """,
    )
    by_type = Counter(r.get("content_type") for r in rows)
    total = len(rows)
    event_count = sum(1 for r in rows if r.get("content_type") == "event")
    non_event_count = total - event_count
    after_filter = [
        r for r in rows if feed_content_filter_reason(r) is None
    ]
    after_event = sum(
        1 for r in after_filter if r.get("content_type") == "event"
    )
    after_non_event = len(after_filter) - after_event
    after_event_true = sum(
        1
        for r in after_filter
        if r.get("content_type") == "event"
        and r.get("is_single_event") is True
    )
    derived_types = Counter(
        classify_event_type(r) for r in after_filter
    )
    other_count = derived_types.get(OTHER_EVENT_TYPE, 0)
    soft_count = sum(
        1 for r in after_filter if classify_event_type(r) in SOFT_EVENT_TYPES
    )
    return {
        "total": total,
        "event": event_count,
        "non_event": non_event_count,
        "non_event_share": round(_safe_div(non_event_count, total), 4),
        "content_type_distribution": {
            str(k): int(v) for k, v in by_type.items()
        },
        "after_filter_total": len(after_filter),
        "after_filter_event": after_event,
        "after_filter_non_event": after_non_event,
        "after_filter_non_event_share": round(
            _safe_div(after_non_event, len(after_filter)), 4
        ),
        "after_filter_event_true": after_event_true,
        "after_filter_other": other_count,
        "after_filter_soft": soft_count,
        "after_filter_event_type_distribution": dict(derived_types),
    }


def _collect_safety_net_metrics(conn) -> dict:
    rows = _fetch_rows(
        conn,
        f"""
        SELECT id, title, raw_text, content_type, start_date, end_date,
               expert_status,
               ({ACTIVE_POOL_SQL}) AS is_active
        FROM events
        WHERE content_type = 'event'
        ORDER BY id
        """,
    )
    active_matches = []
    full_matches = 0
    for row in rows:
        tokens = _safety_tokens(row)
        if not tokens:
            continue
        full_matches += 1
        if row["is_active"]:
            active_matches.append(
                {
                    "id": int(row["id"]),
                    "title": (row.get("title") or "")[:160],
                    "matches": tokens,
                }
            )
    return {
        "event_matches_full_db": full_matches,
        "event_matches_active": len(active_matches),
        "active_examples": active_matches[:20],
    }


def _fetch_7day_rows(conn) -> list[dict]:
    return _fetch_rows(
        conn,
        """
        SELECT id, source, title, raw_text, address, summary,
               start_date, end_date, content_type, is_single_event,
               llm_event_type, created_at
        FROM events
        WHERE created_at >= now() - interval '7 days'
        ORDER BY id
        """,
    )


def _enrich_7day_rows(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["rule_content_type"] = _row_rule_content_type(row)
        row["derived_event_type"] = classify_event_type(row)
        row["safety_tokens"] = _safety_tokens(row)
        row["filter_reason"] = feed_content_filter_reason(row)
        reasons = []
        if row.get("content_type") is None:
            reasons.append("content_type_null")
        if row.get("is_single_event") is None:
            reasons.append("is_single_event_null")
        if row["safety_tokens"] and row.get("content_type") in (None, "event"):
            reasons.append("safety_net")
        if (
            row.get("content_type") == "event"
            and row["derived_event_type"] == OTHER_EVENT_TYPE
        ):
            reasons.append("event_type_other")
        if (
            row.get("content_type") is not None
            and row["rule_content_type"] != row.get("content_type")
        ):
            reasons.append("rules_mismatch")
        row["mandatory_reasons"] = reasons
    return rows


def _collect_precision_recall(rows: list[dict]) -> dict:
    labeled = [r for r in rows if r.get("content_type") is not None]
    tp = fp = fn = tn = 0
    mismatches = []
    for row in labeled:
        gt_event = row.get("content_type") == "event"
        pred_event = row.get("rule_content_type") == "event"
        if gt_event and pred_event:
            tp += 1
        elif gt_event and not pred_event:
            fn += 1
        elif not gt_event and pred_event:
            fp += 1
        else:
            tn += 1
        if row.get("rule_content_type") != row.get("content_type"):
            mismatches.append(
                {
                    "id": int(row["id"]),
                    "stored": row.get("content_type"),
                    "rules": row.get("rule_content_type"),
                    "title": (row.get("title") or "")[:120],
                }
            )
    precision = _safe_div(tp, tp + fp, default=None)
    recall = _safe_div(tp, tp + fn, default=None)
    return {
        "source": "rules_vs_stored_db_labels_7d",
        "n_labeled": len(labeled),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4) if precision is not None else None,
        "precision_raw": precision,
        "recall": round(recall, 4) if recall is not None else None,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


def _largest_remainder_quotas(
    group_sizes: dict[str, int], target: int
) -> dict[str, int]:
    sizes = {k: v for k, v in group_sizes.items() if v > 0}
    if not sizes:
        return {}
    target = min(target, sum(sizes.values()))
    keys = sorted(sizes)
    if target <= len(keys):
        ordered = sorted(keys, key=lambda k: (-sizes[k], k))
        return {k: (1 if k in ordered[:target] else 0) for k in keys}

    alloc = {k: 1 for k in keys}
    remaining = target - len(keys)
    capacities = {k: sizes[k] - 1 for k in keys}
    total_capacity = sum(capacities.values())
    if remaining > 0 and total_capacity > 0:
        raw = {
            k: remaining * capacities[k] / total_capacity for k in keys
        }
        for key in keys:
            add = min(int(raw[key]), capacities[key])
            alloc[key] += add
        left = target - sum(alloc.values())
        order = sorted(
            keys,
            key=lambda k: (-(raw[k] - int(raw[k])), k),
        )
        idx = 0
        while left > 0 and order:
            key = order[idx % len(order)]
            if alloc[key] < sizes[key]:
                alloc[key] += 1
                left -= 1
            idx += 1
            if all(alloc[k] >= sizes[k] for k in keys):
                break
    return alloc


def _build_weekly_sample(
    rows: list[dict], target_size: int, seed: int
) -> tuple[list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["content_type"])
            if row.get("content_type") is not None
            else "NULL"
        )
        groups[key].append(row)

    quotas = _largest_remainder_quotas(
        {k: len(v) for k, v in groups.items()}, target_size
    )
    selected_ids: set[int] = set()
    for key, group in sorted(groups.items()):
        quota = quotas.get(key, 0)
        ordered = sorted(
            group,
            key=lambda r: hashlib.md5(
                f"{seed}:{r['id']}".encode("utf-8")
            ).hexdigest(),
        )
        for row in ordered[:quota]:
            selected_ids.add(int(row["id"]))

    mandatory_ids = {
        int(r["id"]) for r in rows if r.get("mandatory_reasons")
    }
    selected_ids |= mandatory_ids
    selected = [r for r in rows if int(r["id"]) in selected_ids]
    selected.sort(
        key=lambda r: (
            str(r.get("content_type")) if r.get("content_type") is not None else "NULL",
            int(r["id"]),
        )
    )
    sample_rows = []
    for row in selected:
        sample_rows.append(
            {
                "id": int(row["id"]),
                "source": row.get("source"),
                "title": (row.get("title") or "")[:160],
                "content_type": row.get("content_type"),
                "is_single_event": row.get("is_single_event"),
                "llm_event_type": row.get("llm_event_type"),
                "derived_event_type": row.get("derived_event_type"),
                "rule_content_type": row.get("rule_content_type"),
                "safety_matches": row.get("safety_tokens"),
                "filter_reason": row.get("filter_reason"),
                "mandatory_reasons": row.get("mandatory_reasons"),
                "created_at": _iso(row.get("created_at")),
            }
        )
    summary = {
        "window_days": 7,
        "rows_in_window": len(rows),
        "target_size": target_size,
        "sample_size": len(sample_rows),
        "mandatory_count": len(mandatory_ids),
        "distribution_in_window": {
            str(k): len(v) for k, v in sorted(groups.items())
        },
        "distribution_in_sample": {
            str(k): int(v)
            for k, v in sorted(
                Counter(
                    str(r["content_type"])
                    if r["content_type"] is not None
                    else "NULL"
                    for r in sample_rows
                ).items()
            )
        },
        "mandatory_counts": {
            reason: sum(
                1 for r in rows if reason in (r.get("mandatory_reasons") or [])
            )
            for reason in (
                "content_type_null",
                "is_single_event_null",
                "safety_net",
                "event_type_other",
                "rules_mismatch",
            )
        },
        "seed": seed,
    }
    return sample_rows, summary


def _collect_feed_metrics() -> dict:
    result = {}
    for label, uid in (("uid_0", 0), ("uid_owner", OWNER_ID)):
        for limit_label, limit in (("limit_none", None), ("limit_20", 20)):
            res = feed.get_feed(uid, limit=limit)
            events = res.get("events") or []
            top20 = events[:20]
            measured = {
                "returned": len(events),
                "total_candidates": res.get("total_candidates"),
                "filter_stats": res.get("filter_stats"),
                "noise_content_type": sum(
                    1
                    for e in events
                    if e.get("content_type") != "event"
                ),
                "is_single_event_false": sum(
                    1 for e in events if e.get("is_single_event") is False
                ),
                "other": sum(
                    1 for e in events if e.get("event_type") == OTHER_EVENT_TYPE
                ),
                "soft": sum(
                    1
                    for e in events
                    if e.get("event_type") in SOFT_EVENT_TYPES
                ),
                "top20_noise": sum(
                    1
                    for e in top20
                    if e.get("content_type") != "event"
                ),
                "top20_other": sum(
                    1
                    for e in top20
                    if e.get("event_type") == OTHER_EVENT_TYPE
                ),
                "top20_soft": sum(
                    1
                    for e in top20
                    if e.get("event_type") in SOFT_EVENT_TYPES
                ),
                "top20_event_types": dict(
                    Counter(e.get("event_type") for e in top20)
                ),
            }
            measured["soft_share"] = round(
                _safe_div(measured["soft"], len(events)), 4
            )
            result[f"{label}_{limit_label}"] = measured
    return result


def _build_alerts(metrics: dict) -> list[dict]:
    db = metrics["db"]
    pool = db["active_pool"]
    feed_metrics = metrics["feed"]
    precision = metrics["precision_recall"]["precision_raw"]
    top20_noise_max = max(
        m["top20_noise"] for m in feed_metrics.values()
    )
    top20_other_max = max(
        m["top20_other"] for m in feed_metrics.values()
    )
    safety_active = db["safety_net"]["event_matches_active"]

    alerts = []

    def add(name, status, value, threshold, message):
        alerts.append(
            {
                "name": name,
                "status": status,
                "value": value,
                "threshold": threshold,
                "message": message,
            }
        )

    status = "FAIL" if db["null_content_type"] > 0 else "PASS"
    add(
        "content_type_null",
        status,
        db["null_content_type"],
        0,
        f"content_type IS NULL = {db['null_content_type']}",
    )
    status = "FAIL" if db["null_is_single_event"] > 0 else "PASS"
    add(
        "is_single_event_null",
        status,
        db["null_is_single_event"],
        0,
        f"is_single_event IS NULL = {db['null_is_single_event']}",
    )
    bad_event = db["event_not_true"]
    status = "FAIL" if bad_event > 0 else "PASS"
    add(
        "event_false_or_not_true",
        status,
        bad_event,
        0,
        "content_type='event' с is_single_event != true: "
        f"{db['event_not_true']}, false: {db['event_false']}",
    )
    # Алерт по пулу, который реально отдаётся в ленту после контент-фильтра.
    share = pool["after_filter_non_event_share"]
    status = (
        "WARN"
        if share > THRESHOLDS["active_pool_non_event_share"]
        else "PASS"
    )
    add(
        "active_pool_non_event_share",
        status,
        share,
        THRESHOLDS["active_pool_non_event_share"],
        "доля не-event в активном пуле после фильтра: "
        f"{share:.4f} (до фильтра справочно: "
        f"{pool['non_event_share']:.4f})",
    )
    status = (
        "WARN"
        if top20_noise_max > THRESHOLDS["top20_noise_max"]
        else "PASS"
    )
    add(
        "top20_noise",
        status,
        top20_noise_max,
        THRESHOLDS["top20_noise_max"],
        f"макс. шум content_type!=event в топ-20: {top20_noise_max}",
    )
    status = "WARN" if top20_other_max > 0 else "PASS"
    add(
        "top20_other",
        status,
        top20_other_max,
        0,
        f"макс. event_type='другое' в топ-20: {top20_other_max}",
    )
    if precision is None:
        p_status = "PASS"
        p_message = "precision не рассчитан (нет размеченных строк за 7 дней)"
    else:
        p_status = "WARN" if precision < THRESHOLDS["precision_min"] else "PASS"
        p_message = (
            f"precision={precision:.4f} recall="
            f"{metrics['precision_recall']['recall']}"
        )
    add(
        "precision_7d",
        p_status,
        precision,
        THRESHOLDS["precision_min"],
        p_message,
    )
    status = "WARN" if safety_active > 0 else "PASS"
    add(
        "safety_net_false_positives_active",
        status,
        safety_active,
        0,
        "safety-net совпадения на content_type='event' в активном пуле: "
        f"{safety_active} (по всей БД: "
        f"{db['safety_net']['event_matches_full_db']})",
    )
    return alerts


def _print_report(report: dict) -> None:
    db = report["db"]
    pool = db["active_pool"]
    pr = report["precision_recall"]
    sample = report["sample"]

    print(f"=== AUDIT WEEKLY {report['run_date']} (read-only) ===")
    print("DB:")
    print(
        f"  total={db['total']} event_true={db['event_true']} "
        f"null_content_type={db['null_content_type']} "
        f"null_is_single_event={db['null_is_single_event']} "
        f"event_not_true={db['event_not_true']} "
        f"event_false={db['event_false']}"
    )
    print(
        "  content_type: "
        + ", ".join(
            f"{k}={v}"
            for k, v in db["content_type_distribution"].items()
        )
    )
    print("ACTIVE POOL:")
    print(
        f"  total={pool['total']} event={pool['event']} "
        f"non_event={pool['non_event']} "
        f"non_event_share={pool['non_event_share']:.4f}"
    )
    print(
        f"  after_filter: total={pool['after_filter_total']} "
        f"event={pool['after_filter_event']} "
        f"non_event={pool['after_filter_non_event']} "
        f"non_event_share={pool['after_filter_non_event_share']:.4f} "
        f"event_true={pool['after_filter_event_true']} "
        f"other={pool['after_filter_other']} "
        f"soft={pool['after_filter_soft']}"
    )
    print(
        "  event_type after_filter: "
        + ", ".join(
            f"{k}={v}"
            for k, v in pool["after_filter_event_type_distribution"].items()
        )
    )
    print(
        f"SAFETY-NET: full_db_event_matches="
        f"{db['safety_net']['event_matches_full_db']} "
        f"active_event_matches={db['safety_net']['event_matches_active']}"
    )
    print(
        f"PRECISION/RECALL (7d, rules vs stored labels): "
        f"n={pr['n_labeled']} precision={pr['precision']} "
        f"recall={pr['recall']} mismatches={pr['mismatch_count']}"
    )
    print(
        f"WEEKLY SAMPLE: window_rows={sample['rows_in_window']} "
        f"sample_size={sample['sample_size']} "
        f"mandatory={sample['mandatory_count']} "
        f"dist={sample['distribution_in_sample']}"
    )
    print("FEED:")
    for key, value in report["feed"].items():
        print(
            f"  {key}: returned={value['returned']} "
            f"noise={value['noise_content_type']} "
            f"other={value['other']} soft={value['soft']} "
            f"top20_noise={value['top20_noise']} "
            f"top20_other={value['top20_other']} "
            f"top20_soft={value['top20_soft']} "
            f"stats={value['filter_stats']}"
        )
    print("ALERTS:")
    for alert in report["alerts"]:
        print(
            f"  {alert['status']:4s} {alert['name']}: "
            f"value={alert['value']} threshold={alert['threshold']} "
            f"- {alert['message']}"
        )
    failed = [a for a in report["alerts"] if a["status"] == "FAIL"]
    warned = [a for a in report["alerts"] if a["status"] == "WARN"]
    print(
        f"RESULT: {'FAIL' if failed else ('WARN' if warned else 'PASS')} "
        f"(FAIL={len(failed)}, WARN={len(warned)})"
    )


def build_report(sample_size: int = 80, seed: int = 42) -> dict:
    with engine.connect() as conn:
        db_metrics = _collect_db_metrics(conn)
        rows_7d = _fetch_7day_rows(conn)

    rows_7d = _enrich_7day_rows(rows_7d)
    sample_rows, sample_summary = _build_weekly_sample(
        rows_7d, target_size=sample_size, seed=seed
    )
    precision_recall = _collect_precision_recall(rows_7d)
    feed_metrics = _collect_feed_metrics()

    now = datetime.now()
    metrics = {
        "db": db_metrics,
        "precision_recall": precision_recall,
        "feed": feed_metrics,
        "sample": sample_summary,
    }
    alerts = _build_alerts(metrics)
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "run_date": now.strftime("%Y-%m-%d"),
        "thresholds": THRESHOLDS,
        **metrics,
        "alerts": alerts,
        "sample_rows": sample_rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Еженедельный read-only аудит контент-фильтра ленты"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=80,
        help="целевой размер стратифицированной выборки за 7 дней (default 80)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed детерминированной выборки (default 42)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="путь JSON-отчёта (default logs/audit_weekly_YYYYMMDD.json)",
    )
    args = parser.parse_args(argv)

    report = build_report(
        sample_size=max(args.sample_size, 1), seed=args.seed
    )
    output_path = args.output
    if output_path is None:
        output_path = (
            REPO_ROOT / "logs"
            / f"audit_weekly_{datetime.now().strftime('%Y%m%d')}.json"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _print_report(report)
    print(f"JSON: {output_path}")
    has_fail = any(a["status"] == "FAIL" for a in report["alerts"])
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
