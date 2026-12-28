"""LLM-классификация жанра события (events.llm_genre) через Ollama/Qwen.

Отдельный шаг (как src.llm_event_type): few-shot промпт с примерами
«современное/классика/графика/мемориальная/другое» → запись в
events.llm_genre (и llm_genre_at). Feed/explain строят теги по llm_genre,
а is_contemporary в ранкере = (llm_genre == 'современное'); пока колонка
NULL, остаётся fallback по category.

Примеры:
    python -m src.llm_genre --dry-run --limit 10
    python -m src.llm_genre                 # актуальный пул (неразмеченные)
    python -m src.llm_genre --all --limit 200
    python -m src.llm_genre --reprocess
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
from src.ranking.serving import (
    EXCLUDED_FEED_EVENT_TYPES,
    LLM_GENRE_LABELS,
    _is_dated_vk_post,
    _is_llm_garbage,
    classify_event_type,
    normalize_genre,
)

_LLM_TIMEOUT_SECONDS = 300
_MAX_SUMMARY_CHARS = 320
_DEFAULT_BATCH_SIZE = 8

_FEW_SHOT = """Примеры:
1. "«Рельеф Фаворского»: К 140-летию со дня рождения Владимира Фаворского" — "Выставка торетной гравюры и книжной графики классика, музей «Царскосельская коллекция»..." → графика
2. "Расставание откладывается!" — "Продление выставки «Серов и Коровин»..." → классика
3. "Лекции по Серову и Коровину" — "Лекция о классиках русской живописи..." → классика
4. "«Чудо»" — "Редкие произведения классиков XX века из музейного собрания..." → классика
5. "«Озимандия»" — "Выставка современной художницы Александры Гарт: графика, скульптуры и инсталляции..." → современное
6. "Триеннале современного искусства «Мифологема»" — "Проект о мифе как живой структуре, работы актуальных авторов..." → современное
7. "Памяти мастера" — "Мемориальная выставка в музее-квартире художника..." → мемориальная
8. "Новогодний базар" — "Ярмарка с киосками, едой и подарками..." → другое
9. "Выставка керамики" — "Декоративно-прикладное искусство, авторская керамика..." → другое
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
        where = [
            "e.embedding IS NOT NULL",
            "(e.expert_status IS NULL OR e.expert_status <> 'rejected')",
        ]
        if not reprocess:
            where.append("(e.llm_genre IS NULL OR TRIM(e.llm_genre) = '')")
        if not all_events:
            where.append(f"({ACTUAL_POOL_SQL})")
            where.append(
                "(e.end_date IS NULL OR "
                "e.end_date <= e.start_date + INTERVAL '2 years')"
            )
    sql = f"""
        SELECT e.id, e.title, e.category, e.summary, e.raw_text,
               e.source, e.source_id, e.start_date, e.end_date,
               e.image_start_date, e.image_end_date, e.published_at,
               e.llm_event_type
        FROM events e
        WHERE {' AND '.join(where)}
        ORDER BY e.id
    """
    with engine.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(text(sql), params).mappings().all()
        ]
    if not all_events and not ids:
        rows = [
            row for row in rows
            if not _is_llm_garbage(row)
            and _is_dated_vk_post(row)
            and classify_event_type(row) not in EXCLUDED_FEED_EVENT_TYPES
        ]
    if limit is not None and limit > 0:
        rows = rows[: int(limit)]
    return rows


def _event_payload(row) -> dict:
    summary = _clip(
        row["summary"] or row["raw_text"] or "", _MAX_SUMMARY_CHARS
    )
    return {
        "id": int(row["id"]),
        "title": _clip(row["title"], 160),
        "category": row["category"] or "",
        "summary": summary,
        "details": _clip(row["raw_text"] or "", 400),
    }


def _build_prompt(events_payload) -> str:
    events_json = json.dumps(events_payload, ensure_ascii=False)
    labels = "|".join(LLM_GENRE_LABELS)
    return f"""Ты классифицируешь афиши культурных событий по жанру искусства.
Для каждого события выбери РОВНО одну метку из списка:
- "современное" — актуальное современное искусство: живущие/актуальные
  художники, contemporary art, современные практики, новые медиа,
  инсталляции; если автор работает сейчас, это «современное», даже если
  в тексте упомянуты графика/скульптура как техники;
- "классика" — классическое искусство XIX–XX вв., русская/советская/
  ленинградская классика, музейные собрания классиков, выставки и лекции
  о классиках (Репин, Серов, Коровин, Айвазовский, Васнецов и т.п.),
  ретроспективы умерших мастеров;
- "графика" — выставка/экспозиция, в центре которой графика, гравюра,
  офорт, литография, рисунок, книжная графика, эстамп (особенно классиков
  и мастеров прошлого); не путай с современной графикой живого автора —
  тогда «современное»;
- "мемориальная" — мемориальная/юбилейная выставка, музей-квартира,
  память о мастере, «к N-летию со дня рождения» умершего художника,
  когда главная тема — память/наследие;
- "другое" — всё остальное: декоративно-прикладное, фотография, лекции и
  события не о классике/современном, ярмарки, акции, детские события.

Поле category в данных — старая метка LLM, она может ошибаться (например,
классика/графика/мемориальная выставка помечена как «Современное
искусство»). НЕ копируй category слепо, определяй жанр по заголовку,
описанию и деталям события. Поле details — фрагмент исходного текста поста;
используй его, если summary слишком краткое.

{_FEW_SHOT}
Верни строго JSON вида:
{{"items": [{{"id": <int>, "genre": "{labels}"}}]}}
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
        label = normalize_genre(
            item.get("genre")
            or item.get("llm_genre")
            or item.get("жанр")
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


def label_genres(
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
        f"LLM-жанр: модель={model}; событий в очереди: {len(rows)} "
        f"({'все с embedding' if all_events else 'актуальный пул'}, "
        f"{'reprocess' if reprocess else 'llm_genre IS NULL'}).",
        flush=True,
    )
    if not rows:
        print("Нет событий для классификации.")
        return {"selected": 0, "labeled": 0, "counts": {}}

    batch_size = max(1, int(batch_size))
    progress_every = max(1, int(progress_every))
    counts = {label: 0 for label in LLM_GENRE_LABELS}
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
                            SET llm_genre = :genre,
                                llm_genre_at = CURRENT_TIMESTAMP
                            WHERE id = :id
                        """),
                        {"id": int(event_id), "genre": label},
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
        description="LLM-классификация жанра события (events.llm_genre)"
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
        help="переклассифицировать уже заполненные llm_genre",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="показать результат, не писать в БД",
    )
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument(
        "--ids",
        default=None,
        help="классифицировать только указанные id через запятую",
    )
    args = parser.parse_args()
    ids = (
        [int(part) for part in args.ids.split(",") if part.strip()]
        if args.ids
        else None
    )
    label_genres(
        model=args.model,
        limit=args.limit,
        batch_size=args.batch_size,
        all_events=args.all,
        reprocess=args.reprocess,
        dry_run=args.dry_run,
        progress_every=args.progress_every,
        ids=ids,
    )
