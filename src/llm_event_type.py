"""LLM-классификация типа события (events.llm_event_type) через Ollama/Qwen.

Отдельный шаг (как src.llm_user_labeler): few-shot промпт с примерами
«выставка/ярмарка/open_call/лекция/концерт/мастер-класс/фестиваль/другое»
→ запись в events.llm_event_type (и llm_event_type_at). Feed/serving читают
эту колонку (явная «выставка» приоритетна; open_call/ярмарка исключаются,
лекция/концерт/мастер-класс/фестиваль понижаются). Пока колонка NULL,
в коде остаётся эвристический fallback serving.classify_event_type.

Примеры:
    python -m src.llm_event_type --dry-run --limit 10
    python -m src.llm_event_type                 # актуальный пул (неразмеченные)
    python -m src.llm_event_type --all --limit 200
    python -m src.llm_event_type --reprocess
"""

import argparse
import json
import math
import time

import ollama
from sqlalchemy import text

import config
from src.database.db import engine
from src.ranking.feed import ACTUAL_POOL_SQL
from src.ranking.serving import LLM_EVENT_TYPE_LABELS, normalize_event_type

_LLM_TIMEOUT_SECONDS = 300
_MAX_SUMMARY_CHARS = 320
_DEFAULT_BATCH_SIZE = 8

_FEW_SHOT = """Примеры:
1. "«Не смотреть»" — "Групповая выставка объединения «Кружок»..." → выставка
2. "«Озимандия»" — "Выставка включает графики, скульптуры и инсталляции..." → выставка
3. "Петербургская ярмарка" — "На фестивале соберутся мастера и бренды, мастер-классы..." → ярмарка
4. "Новогодний базар" — "16 киосков с едой и подарками..." → ярмарка
5. "ОПЕН-КОЛЛ | ГРАНТ НА ОБУЧЕНИЕ" — "Приём заявок до 15 января..." → open_call
6. "Прием заявок на Премию фонда X — 2027" — "Конкурсный отбор для художников..." → open_call
7. "Лекция по истории музыки" — "Лекция о композиторах XX века..." → лекция
8. "Мастер-класс «Сладкие фантазии»" — "Создадим керамическую игрушку..." → мастер-класс
9. "Концерт камерной музыки" — "Выступление струнного квартета..." → концерт
10. "Новогодний фестиваль «Нота»" — "Праздничная программа: ярмарка, лекции, музыка..." → фестиваль
11. "Акция для держателей Пушкинской карты" — "Скидка на билеты..." → другое
"""


def _clip(value, limit: int) -> str:
    value = " ".join(str(value or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def select_events(
    limit: int | None = None,
    all_events: bool = False,
    reprocess: bool = False,
    ids: list[int] | None = None,
):
    params = {}
    if ids:
        id_list = [int(i) for i in ids]
        placeholders = ", ".join(f":id{i}" for i in range(len(id_list)))
        params.update({f"id{i}": v for i, v in enumerate(id_list)})
        where = [
            f"e.id IN ({placeholders})",
            "(e.expert_status IS NULL OR e.expert_status <> 'rejected')",
        ]
    else:
        where = ["e.embedding IS NOT NULL"]
        if not reprocess:
            where.append(
                "(e.llm_event_type IS NULL OR TRIM(e.llm_event_type) = '')"
            )
        if not all_events:
            where.append(f"({ACTUAL_POOL_SQL})")
            where.append(
                "(e.end_date IS NULL OR "
                "e.end_date <= e.start_date + INTERVAL '2 years')"
            )
    sql = f"""
        SELECT e.id, e.title, e.category, e.summary, e.raw_text
        FROM events e
        WHERE {' AND '.join(where)}
        ORDER BY e.id
    """
    if limit is not None and limit > 0:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    with engine.connect() as conn:
        return conn.execute(text(sql), params).mappings().all()


def _event_payload(row) -> dict:
    summary = _clip(
        row["summary"] or row["raw_text"] or "", _MAX_SUMMARY_CHARS
    )
    return {
        "id": int(row["id"]),
        "title": _clip(row["title"], 160),
        "category": row["category"] or "",
        "summary": summary,
    }


def _build_prompt(events_payload) -> str:
    events_json = json.dumps(events_payload, ensure_ascii=False)
    labels = "|".join(LLM_EVENT_TYPE_LABELS)
    return f"""Ты классифицируешь афиши культурных событий по типу.
Для каждого события выбери РОВНО одну метку из списка:
- "выставка" — выставка, экспозиция, вернисаж, показ произведений искусства;
  если явно написано «выставка/экспозиция», это «выставка», даже если в
  программе упомянуты лекции, ярмарка или фестиваль;
- "ярмарка" — ярмарка, базар, маркет, распродажа, Garage Sail;
- "open_call" — open call / опен-колл, приём заявок, набор участников,
  конкурсный отбор, грант на участие/обучение;
- "лекция" — лекция, лекторий, дискуссия, круглый стол, паблик-ток;
- "концерт" — концерт, музыкальное выступление;
- "мастер-класс" — мастер-класс, творческое занятие;
- "фестиваль" — фестиваль (праздничная/событийная программа);
- "другое" — всё остальное (акции, скидки, экскурсии, спектакли и т.п.).

{_FEW_SHOT}
Верни строго JSON вида:
{{"items": [{{"id": <int>, "event_type": "{labels}"}}]}}
Для каждого id из списка укажи ровно одну метку, без лишних полей.

События:
{events_json}
"""


def _call_ollama(model: str, prompt: str, num_predict: int):
    client = ollama.Client(timeout=_LLM_TIMEOUT_SECONDS)
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0, "num_predict": num_predict},
        )
    finally:
        client.close()
    return json.loads(response["message"]["content"])


def _normalize_items(data, batch_ids: set[int]) -> dict[int, str]:
    if isinstance(data, dict):
        for key in ("items", "results", "events", "labels"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            values = list(data.values())
            if values and all(isinstance(v, dict) for v in values):
                data = values
            else:
                data = [data]
    if not isinstance(data, list):
        return {}
    result = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            event_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if event_id not in batch_ids:
            continue
        label = normalize_event_type(
            item.get("event_type")
            or item.get("type")
            or item.get("label")
        )
        if label:
            result[event_id] = label
    return result


def _classify_batch(model: str, rows):
    """Классифицирует пачку; при ошибке/переполнении контекста делит её."""
    payload = [_event_payload(r) for r in rows]
    ids = {int(r["id"]) for r in rows}
    try:
        data = _call_ollama(
            model,
            _build_prompt(payload),
            num_predict=max(120, 30 * len(payload)),
        )
        labels = _normalize_items(data, ids)
    except Exception as e:
        print(f"  WARNING: ошибка LLM на пачке id={sorted(ids)}: {e}")
        if len(rows) > 1:
            mid = len(rows) // 2
            labels = {}
            labels.update(_classify_batch(model, rows[:mid]))
            labels.update(_classify_batch(model, rows[mid:]))
            return labels
        return {}
    missing = ids - set(labels)
    if missing and len(rows) > 1 and missing != ids:
        retry_rows = [r for r in rows if int(r["id"]) in missing]
        labels.update(_classify_batch(model, retry_rows))
    return labels


def label_event_types(
    model: str | None = None,
    limit: int | None = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    all_events: bool = False,
    reprocess: bool = False,
    dry_run: bool = False,
    progress_every: int = 1,
    ids: list[int] | None = None,
):
    model = model or str(config.LLM_MODEL_NAME)
    rows = select_events(
        limit=limit, all_events=all_events, reprocess=reprocess, ids=ids
    )
    print(
        f"LLM-тип события: модель={model}; событий в очереди: {len(rows)} "
        f"({'все с embedding' if all_events else 'актуальный пул'}, "
        f"{'reprocess' if reprocess else 'llm_event_type IS NULL'}).",
        flush=True,
    )
    if not rows:
        print("Нет событий для классификации.")
        return {"selected": 0, "labeled": 0, "counts": {}}

    batch_size = max(1, int(batch_size))
    progress_every = max(1, int(progress_every))
    counts = {label: 0 for label in LLM_EVENT_TYPE_LABELS}
    labeled_total = 0
    errors = 0
    processed = 0
    total_batches = math.ceil(len(rows) / batch_size)
    t0 = time.monotonic()

    for batch_idx, start in enumerate(range(0, len(rows), batch_size), 1):
        chunk = rows[start:start + batch_size]
        labels = _classify_batch(model, chunk)
        processed += len(chunk)
        missing = len(chunk) - len(labels)
        errors += missing
        if labels and not dry_run:
            with engine.begin() as conn:
                for event_id, label in labels.items():
                    result = conn.execute(
                        text("""
                            UPDATE events
                            SET llm_event_type = :event_type,
                                llm_event_type_at = CURRENT_TIMESTAMP
                            WHERE id = :id
                        """),
                        {"id": int(event_id), "event_type": label},
                    )
                    if result.rowcount:
                        labeled_total += 1
        elif labels:
            labeled_total += len(labels)
        for label in labels.values():
            counts[label] = counts.get(label, 0) + 1
        if batch_idx == 1 or batch_idx % progress_every == 0 or processed >= len(rows):
            elapsed = time.monotonic() - t0
            rate = processed / elapsed if elapsed > 0 else 0.0
            print(
                f"  пачка {start + 1}..{start + len(chunk)} "
                f"[{batch_idx}/{total_batches}, {processed}/{len(rows)}]: "
                f"размечено {len(labels)}, пропущено {missing} | "
                f"{' '.join(f'{k}={v}' for k, v in counts.items() if v)} "
                f"errors={errors} | прошло {elapsed:.1f}s, {rate:.2f} соб/с",
                flush=True,
            )
    elapsed = time.monotonic() - t0
    print(
        f"Итого: выбрано {len(rows)}, размечено {labeled_total}, "
        f"ошибок/пропущено {errors}, время {elapsed:.1f}s"
        + (" [dry-run: в БД не записано]" if dry_run else ""),
        flush=True,
    )
    return {
        "selected": len(rows),
        "labeled": labeled_total,
        "counts": counts,
        "errors": errors,
        "elapsed_s": round(elapsed, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-классификация типа события (events.llm_event_type)"
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="модель Ollama (по умолчанию config.LLM_MODEL_NAME)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--all",
        action="store_true",
        help="все события с embedding, а не только актуальный пул",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="переклассифицировать уже заполненные llm_event_type",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="показать результат, не писать в БД",
    )
    parser.add_argument("--progress-every", type=int, default=1)
    args = parser.parse_args()
    label_event_types(
        model=args.model,
        limit=args.limit,
        batch_size=args.batch_size,
        all_events=args.all,
        reprocess=args.reprocess,
        dry_run=args.dry_run,
        progress_every=args.progress_every,
    )
