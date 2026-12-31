"""Псевдо-разметка событий локальной LLM (llm_status/llm_score/llm_model).

Оценивает события БЕЗ expert_status по профилю пользователя (по умолчанию
<OWNER_VK_ID>: его like/click/skip из user_interactions) и тексту описания.
Пишет только в llm_status/llm_score/llm_model/llm_labeled_at; expert_status
не трогает. При появлении экспертной метки LLM-метка игнорируется обучением.
События с уже заполненной llm_status пропускаются (если не --reprocess).

Примеры:
    python -m src.llm_user_labeler --dry-run --limit 10
    python -m src.llm_user_labeler --limit 50
    python -m src.llm_user_labeler --all --user-id <OWNER_VK_ID>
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

DEFAULT_USER_ID = config.OWNER_VK_ID
PROFILE_SOURCE = "vk_bot"
ALLOWED_STATUSES = ("like", "skip", "uncertain")
_LLM_TIMEOUT_SECONDS = 300
_MAX_PROFILE_LIKES = 10
_MAX_PROFILE_CLICKS = 5
_MAX_PROFILE_SKIPS = 5
_SUMMARY_PREVIEW = 180
_PROFILE_SUMMARY_PREVIEW = 90


def _clip(value, limit):
    value = " ".join(str(value or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def build_user_profile(user_id: int) -> tuple[str, dict]:
    """Текст профиля пользователя по его like/click/skip (только реальные)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT ui.action, e.title, e.summary, e.category,
                       e.city, e.raw_text
                FROM user_interactions ui
                JOIN events e ON e.id = ui.event_id
                WHERE ui.user_id = :user_id
                  AND ui.source = :source
                  AND ui.is_synthetic = FALSE
                  AND ui.action IN ('click', 'like', 'skip')
                ORDER BY ui.created_at
            """),
            {"user_id": int(user_id), "source": PROFILE_SOURCE},
        ).mappings().all()

    likes, clicks, skips = [], [], []
    seen = set()
    for row in rows:
        key = (row["action"], row["title"], row["summary"])
        if key in seen:
            continue
        seen.add(key)
        title = _clip(row["title"], 80)
        desc = _clip(
            row["summary"] or row["raw_text"], _PROFILE_SUMMARY_PREVIEW
        )
        meta = f"[{row['category'] or '?'}; {row['city'] or '?'}]"
        if row["action"] == "like":
            likes.append(f"- {title} {meta} — {desc}")
        elif row["action"] == "click":
            clicks.append(f"- {title} {meta}")
        else:
            skips.append(f"- {title} {meta}")

    lines = []
    if likes:
        lines.append("Понравилось (like):")
        lines.extend(likes[:_MAX_PROFILE_LIKES])
    if clicks:
        lines.append("Открывал(а) (click, слабее like):")
        lines.extend(clicks[:_MAX_PROFILE_CLICKS])
    if skips:
        lines.append("Пропускал(а) (skip):")
        lines.extend(skips[:_MAX_PROFILE_SKIPS])
    if not lines:
        lines.append("Профиль пуст: оценивай по общим интересам к искусству.")

    counts = {
        "likes": len(likes),
        "clicks": len(clicks),
        "skips": len(skips),
    }
    return "\n".join(lines), counts


def select_events(
    limit: int | None = None,
    all_events: bool = False,
    reprocess: bool = False,
):
    where = [
        "e.expert_status IS NULL",
        "e.embedding IS NOT NULL",
    ]
    if not reprocess:
        where.append("(e.llm_status IS NULL OR TRIM(e.llm_status) = '')")
    if not all_events:
        where.append(f"({ACTUAL_POOL_SQL})")
        where.append(
            "(e.end_date IS NULL OR "
            "e.end_date <= e.start_date + INTERVAL '2 years')"
        )
    sql = f"""
        SELECT e.id, e.title, e.category, e.city, e.summary, e.raw_text
        FROM events e
        WHERE {' AND '.join(where)}
        ORDER BY e.id
    """
    params = {}
    if limit is not None and limit > 0:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    with engine.connect() as conn:
        return conn.execute(text(sql), params).mappings().all()


def _event_payload(row):
    summary = _clip(
        row["summary"] or row["raw_text"] or "", 200
    )
    return {
        "id": int(row["id"]),
        "title": _clip(row["title"], 100),
        "category": row["category"] or "",
        "city": row["city"] or "",
        "summary": summary,
    }


def _build_prompt(profile_text: str, events_payload) -> str:
    events_json = json.dumps(events_payload, ensure_ascii=False)
    return f"""Ты — рекомендательная система для любителей искусства.
Ниже профиль реального пользователя (лайки/клики/пропуски).

Профиль:
{profile_text}

Оцени КАЖДОЕ событие из списка для этого пользователя:
- "like" — с высокой вероятностью понравится (score 0.7–1.0);
- "skip" — с высокой вероятностью НЕ понравится (score 0.0–0.3);
- "uncertain" — недостаточно данных или смешанно (score 0.3–0.7).
score — вероятность лайка от 0.0 до 1.0.

Верни строго JSON вида:
{{"items": [{{"id": <int>, "status": "like|skip|uncertain", "score": <float>}}]}}
Оцени все id из списка, не добавляй других id и лишних полей.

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
    content = response["message"]["content"]
    return json.loads(content)


def _normalize_items(data, batch_ids: set[int]) -> dict[int, dict]:
    if isinstance(data, dict):
        for key in ("items", "results", "events", "labels"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            # Иногда модель возвращает {id: {...}} или один объект.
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
        status = str(item.get("status") or item.get("label") or "").strip().lower()
        if status in ("liked", "positive"):
            status = "like"
        elif status in ("skipped", "negative", "dislike"):
            status = "skip"
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            score = None
        if status not in ALLOWED_STATUSES:
            if score is None:
                continue
            status = (
                "like" if score >= 0.65
                else "skip" if score <= 0.35
                else "uncertain"
            )
        if score is None:
            score = {"like": 0.8, "skip": 0.2, "uncertain": 0.5}[status]
        score = max(0.0, min(1.0, score))
        result[event_id] = {"status": status, "score": score}
    return result


def _rate_batch(model: str, profile_text: str, rows):
    """Оценивает пачку событий; при переполнении контекста делит её пополам."""
    payload = [_event_payload(r) for r in rows]
    ids = {int(r["id"]) for r in rows}

    try:
        data = _call_ollama(
            model,
            _build_prompt(profile_text, payload),
            num_predict=max(100, 45 * len(payload)),
        )
        labels = _normalize_items(data, ids)
    except Exception as e:
        print(f"  WARNING: ошибка LLM на пачке id={sorted(ids)}: {e}")
        if len(rows) > 1:
            mid = len(rows) // 2
            labels = {}
            labels.update(_rate_batch(model, profile_text, rows[:mid]))
            labels.update(_rate_batch(model, profile_text, rows[mid:]))
            return labels
        labels = {}

    missing = ids - set(labels)
    if missing and len(rows) > 1 and missing != ids:
        # Часть ответа не распарсилась/потерялась — повторяем только по ней.
        retry_rows = [r for r in rows if int(r["id"]) in missing]
        labels.update(_rate_batch(model, profile_text, retry_rows))
    elif missing and len(ids) == 1:
        try:
            data = _call_ollama(
                model,
                _build_prompt(profile_text, payload),
                num_predict=100,
            )
            labels.update(_normalize_items(data, ids))
        except Exception as e:
            print(f"  WARNING: повтор LLM не удался: {e}")

    return labels


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or math.isinf(seconds):
        return "?"
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}ч{minutes:02d}м"
    return f"{minutes}м{secs:02d}с"


def label_events(
    user_id: int = DEFAULT_USER_ID,
    model: str | None = None,
    limit: int | None = None,
    batch_size: int = 4,
    all_events: bool = False,
    reprocess: bool = False,
    dry_run: bool = False,
    progress_every: int = 1,
):
    model = model or str(config.LLM_MODEL_NAME)
    profile_text, profile_counts = build_user_profile(user_id)
    rows = select_events(
        limit=limit, all_events=all_events, reprocess=reprocess
    )
    print(
        f"Пользователь {user_id}: профиль = "
        f"like={profile_counts['likes']}, click={profile_counts['clicks']}, "
        f"skip={profile_counts['skips']}."
    )
    print(
        f"Модель: {model}; событий к оценке: {len(rows)} "
        f"(expert_status IS NULL, embedding IS NOT NULL"
        f"{', весь пул' if all_events else ', актуальный пул'})."
    )
    if not rows:
        print("Нечего размечать (resume: неразмеченных событий нет).")
        return {"selected": 0, "labeled": 0}

    batch_size = max(1, int(batch_size))
    progress_every = max(1, int(progress_every))
    counts = {"like": 0, "skip": 0, "uncertain": 0}
    labeled_total = 0
    errors = 0
    processed = 0
    total_batches = math.ceil(len(rows) / batch_size)
    t0 = time.monotonic()

    for batch_idx, start in enumerate(range(0, len(rows), batch_size), 1):
        chunk = rows[start:start + batch_size]
        labels = _rate_batch(model, profile_text, chunk)
        processed += len(chunk)
        if not labels:
            errors += len(chunk)
            print(
                f"  Пачка {start + 1}..{start + len(chunk)}: "
                "метки не получены, оставляю без изменений."
            )
        else:
            if not dry_run:
                with engine.begin() as conn:
                    for event_id, label in labels.items():
                        result = conn.execute(
                            text("""
                                UPDATE events
                                SET llm_status = :status,
                                    llm_score = :score,
                                    llm_model = :model,
                                    llm_labeled_at = CURRENT_TIMESTAMP
                                WHERE id = :id
                                  AND expert_status IS NULL
                            """),
                            {
                                "id": int(event_id),
                                "status": label["status"],
                                "score": float(label["score"]),
                                "model": model[:200],
                            },
                        )
                        if result.rowcount:
                            labeled_total += 1
            else:
                labeled_total += len(labels)
            for label in labels.values():
                counts[label["status"]] += 1
            missing = len(chunk) - len(labels)
            errors += missing
            if batch_idx == 1 or batch_idx % progress_every == 0 or processed >= len(rows):
                elapsed = time.monotonic() - t0
                rate = processed / elapsed if elapsed > 0 else 0.0
                eta = (len(rows) - processed) / rate if rate > 0 else None
                pct = 100.0 * processed / len(rows)
                print(
                    f"  Пачка {start + 1}..{start + len(chunk)} "
                    f"[{batch_idx}/{total_batches}, {processed}/{len(rows)} "
                    f"{pct:.1f}%]: размечено {len(labels)}, пропущено {missing} | "
                    f"like={counts['like']} skip={counts['skip']} "
                    f"uncertain={counts['uncertain']} errors={errors} | "
                    f"прошло {_format_eta(elapsed)}, "
                    f"{rate:.2f} соб/с, ETA {_format_eta(eta)}",
                    flush=True,
                )

    elapsed = time.monotonic() - t0
    print(
        f"Итого: выбрано {len(rows)}, размечено {labeled_total} "
        f"(like={counts['like']}, skip={counts['skip']}, "
        f"uncertain={counts['uncertain']}), ошибок/пропусков {errors}, "
        f"время {_format_eta(elapsed)}"
        + (" [dry-run: БД не изменялась]" if dry_run else ""),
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
        description="Псевдо-разметка событий LLM (llm_status/llm_score)"
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="модель Ollama (по умолчанию config.LLM_MODEL_NAME)",
    )
    parser.add_argument("--user-id", type=int, default=DEFAULT_USER_ID)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--all",
        action="store_true",
        help="все события без expert_status/embedding, а не только актуальный пул",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="продолжить с неразмеченных событий (llm_status IS NULL; "
             "это поведение по умолчанию)",
    )
    resume_group.add_argument(
        "--reprocess",
        action="store_true",
        help="переоценить уже имеющие llm_status",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="получить метки, но не писать в БД",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="печатать прогресс/ETA каждые N пачек (по умолчанию 1)",
    )
    args = parser.parse_args()
    label_events(
        user_id=args.user_id,
        model=args.model,
        limit=args.limit,
        batch_size=args.batch_size,
        all_events=args.all,
        reprocess=args.reprocess,
        dry_run=args.dry_run,
        progress_every=args.progress_every,
    )
