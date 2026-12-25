"""Искусственные LLM-пользователи для нагрузочных/отладочных проверок.

LLM (Ollama) генерирует N профилей (интересы: темы/теги, художники, стили,
город, что не нравится), скрипт раскладывает профили в synthetic_users и
пишет синтетические like/click/skip в user_interactions для событий из
актуального пула (is_synthetic=TRUE, source='synthetic', отдельный диапазон
user_id из config.SYNTHETIC_USER_ID_MIN..MAX). Не смешивается с реальными
пользователями и не используется в продовой выдаче.

Примеры:
    python -m src.synthetic_users --users 50 --seed 42
    python -m src.synthetic_users --clear
"""

from __future__ import annotations

import argparse
import json
import random
import re
import zlib
from collections import Counter

import ollama
from sqlalchemy import text

import config
from src.database.db import engine
from src.ranking import feed
from src.ranking.serving import _is_dated_vk_post, _is_llm_garbage

_WORD_RE = re.compile(r"[a-zа-яё]{4,}", re.IGNORECASE)

_FALLBACK_PROFILES = [
    {
        "topics": ["живопись", "современное искусство", "петербург"],
        "artists": ["новая волна", "петербургские художники"],
        "styles": ["живопись", "графика"],
        "dislikes": ["фотография"],
        "bio": "Любит современную петербургскую живопись и графику.",
    },
    {
        "topics": ["фотография", "документальная фотография", "стрит-арт"],
        "artists": ["фотографы", "уличные художники"],
        "styles": ["фото", "репортаж"],
        "dislikes": ["классика"],
        "bio": "Интересуется фотографией и уличным искусством.",
    },
    {
        "topics": ["москва", "современное искусство", "инсталляция"],
        "artists": ["концептуальные художники"],
        "styles": ["инсталляция", "перформанс"],
        "dislikes": ["декоративно-прикладное"],
        "bio": "Ходит на московские выставки современного искусства.",
    },
    {
        "topics": ["классика", "декоративно-прикладное", "музей"],
        "artists": ["классические мастера"],
        "styles": ["классическая живопись", "керамика"],
        "dislikes": ["стрит-арт"],
        "bio": "Ценит классику и декоративно-прикладное искусство.",
    },
]


def _ensure_utf8_safe(value) -> str:
    return " ".join(str(value or "").split())


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,;/]", value)
    elif isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = [str(value)]
    result = []
    for part in parts:
        item = _ensure_utf8_safe(part)
        if item and item not in result:
            result.append(item[:120])
    return result


def _normalize_city(value) -> str:
    value = _ensure_utf8_safe(value).lower()
    if "москв" in value or "moscow" in value:
        return "Москва"
    if "петербург" in value or "спб" in value or "petersburg" in value:
        return "Санкт-Петербург"
    return "Санкт-Петербург"


def _normalize_profile(raw, index: int) -> dict | None:
    if not isinstance(raw, dict):
        return None
    name = _ensure_utf8_safe(raw.get("name") or raw.get("nickname") or raw.get("id"))
    if not name:
        name = f"Зритель {index + 1}"
    topics = _as_list(raw.get("topics") or raw.get("tags") or raw.get("interests"))
    artists = _as_list(raw.get("artists"))
    styles = _as_list(raw.get("styles") or raw.get("genres"))
    dislikes = _as_list(raw.get("dislikes") or raw.get("avoid"))
    bio = _ensure_utf8_safe(raw.get("bio") or raw.get("description"))
    if not topics and not artists and not styles and not bio:
        return None
    return {
        "name": name[:150],
        "city": _normalize_city(raw.get("city")),
        "topics": topics[:8],
        "artists": artists[:6],
        "styles": styles[:6],
        "dislikes": dislikes[:5],
        "bio": bio[:300],
        "_fallback": False,
    }


def _parse_profiles(data) -> list:
    if isinstance(data, dict):
        for key in ("profiles", "users", "items", "personas"):
            if isinstance(data.get(key), list):
                return data[key]
        # Иногда первый вложенный список.
        for value in data.values():
            if isinstance(value, list):
                return value
        return [data]
    if isinstance(data, list):
        return data
    return []


def _llm_profiles_batch(model: str, count: int, seed: int) -> list[dict]:
    prompt = f"""Ты придумываешь разнообразных искусственных посетителей выставок для
нагрузочного тестирования рекомендательной системы. Придумай ровно {count}
разных профиля зрителей (не копируй друг друга).

Для каждого профиля укажи:
- name: короткое русское имя или ник;
- city: строго одна из строк "Санкт-Петербург" или "Москва";
- topics: 3-5 тем/тегов (например: живопись, фотография, современное
  искусство, стрит-арт, классика, инсталляция, керамика, перформанс);
- artists: 1-4 имени художников или направлений;
- styles: 1-3 предпочитаемых стиля/жанра;
- dislikes: 1-3 темы/жанра, которые не нравятся;
- bio: 1 короткое предложение о вкусах.

Верни строго JSON:
{{"profiles": [{{"name": "...", "city": "...", "topics": ["..."],
"artists": ["..."], "styles": ["..."], "dislikes": ["..."], "bio": "..."}}]}}
Придумай ровно {count} профилей, только на русском языке."""

    client = ollama.Client(timeout=300)
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.7,
                "seed": int(seed),
                "num_predict": min(3500, max(300, 150 * count)),
            },
        )
    finally:
        client.close()
    content = response["message"]["content"]
    data = json.loads(content)
    return _parse_profiles(data)


def _generate_profiles(model: str, users: int, seed: int, batch_size: int):
    profiles = []
    batch_size = max(1, int(batch_size))
    llm_ok = 0
    fallback_used = 0
    offset = 0
    while len(profiles) < users:
        need = min(batch_size, users - len(profiles))
        batch = []
        for attempt in range(2):
            try:
                raw = _llm_profiles_batch(model, need, seed + offset + attempt)
                parsed = []
                for idx, item in enumerate(raw):
                    prof = _normalize_profile(item, len(profiles) + idx)
                    if prof:
                        parsed.append(prof)
                if parsed:
                    batch = parsed[:need]
                    break
            except Exception as e:
                print(
                    f"  WARNING: LLM не сгенерировал профили "
                    f"(нужно {need}, попытка {attempt + 1}): {e}"
                )
        if len(batch) < need:
            for idx in range(need - len(batch)):
                base = _FALLBACK_PROFILES[(len(profiles) + idx) % len(_FALLBACK_PROFILES)]
                prof = dict(base)
                prof["name"] = f"Зритель {len(profiles) + idx + 1}"
                prof["city"] = "Санкт-Петербург" if (
                    (len(profiles) + idx) % 3 != 0
                ) else "Москва"
                prof["_fallback"] = True
                batch.append(prof)
                fallback_used += 1
        profiles.extend(batch)
        offset += need
        print(
            f"  Профили {len(profiles) - len(batch) + 1}..{len(profiles)} "
            f"готовы (из них fallback в этой пачке: "
            f"{sum(1 for p in batch if p.get('_fallback'))})."
        )
    # Уникальные имена
    seen = Counter()
    for prof in profiles:
        seen[prof["name"]] += 1
        if seen[prof["name"]] > 1:
            prof["name"] = f"{prof['name']} {seen[prof['name']]}"
    llm_ok = sum(1 for p in profiles if not p.get("_fallback"))
    return profiles, llm_ok, fallback_used


def _pool_events():
    sql = text(f"""
        SELECT e.id, e.title, e.summary, e.category, e.address,
               e.raw_text, e.image_url, e.source, e.source_id,
               e.start_date, e.end_date, e.published_at,
               e.image_start_date, e.image_end_date, e.image_dates_text,
               {feed._EFFECTIVE_CITY_SQL} AS city
        FROM events e
        WHERE e.embedding IS NOT NULL
          AND (e.expert_status IS NULL OR e.expert_status <> 'rejected')
          AND {feed.ACTUAL_POOL_SQL}
          AND (
              e.end_date IS NULL
              OR e.end_date <= e.start_date + INTERVAL '2 years'
          )
    """)
    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(sql).mappings().all()]
    return [
        row for row in rows
        if not _is_llm_garbage(row) and _is_dated_vk_post(row)
    ]


def _tokens(value) -> set[str]:
    text_value = str(value or "").lower().replace("ё", "е")
    words = _WORD_RE.findall(text_value)
    return {word[:5] for word in words}


def _profile_tokens(profile: dict) -> tuple[set[str], set[str]]:
    positive_parts = (
        profile.get("topics", [])
        + profile.get("artists", [])
        + profile.get("styles", [])
        + [profile.get("bio") or ""]
    )
    negative_parts = profile.get("dislikes", [])
    return (
        _tokens(" ".join(positive_parts)),
        _tokens(" ".join(negative_parts)),
    )


def _affinity(profile: dict, profile_pos: set[str], profile_neg: set[str], event, jitter: float) -> float:
    text_value = " ".join(
        str(event.get(key) or "")
        for key in ("title", "summary", "category", "address", "raw_text")
    )
    event_tokens = _tokens(text_value)
    score = 2.0 * len(profile_pos & event_tokens)
    score -= 2.0 * len(profile_neg & event_tokens)

    category = str(event.get("category") or "").lower()
    positive_text = " ".join(
        profile.get("topics", [])
        + profile.get("styles", [])
        + [profile.get("bio") or ""]
    ).lower()
    negative_text = " ".join(profile.get("dislikes", [])).lower()
    rules = (
        ("фотограф", "фотография"),
        ("живопис", "современное искусство"),
        ("современ", "современное искусство"),
        ("классик", "классика"),
        ("декоратив", "декоративно-прикладное"),
        ("керамик", "декоративно-прикладное"),
    )
    for needle, category_part in rules:
        if needle in positive_text and category_part in category:
            score += 1.5
        if needle in negative_text and category_part in category:
            score -= 2.0

    if event.get("city") == profile.get("city"):
        score += 3.0
    else:
        score -= 2.0
    return score + jitter


def _plan_interactions(profile: dict, events: list[dict], likes: int, clicks: int, skips: int, rng: random.Random):
    need = likes + clicks + skips
    if not events or need <= 0:
        return []
    candidates = [
        event for event in events
        if event.get("city") == profile.get("city")
    ]
    if len(candidates) < need:
        candidates = events
    pos_tokens, neg_tokens = _profile_tokens(profile)
    scored = []
    for event in candidates:
        score = _affinity(profile, pos_tokens, neg_tokens, event, rng.uniform(-0.35, 0.35))
        scored.append((score, event))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))

    chosen_ids = set()
    result = []
    positive_scored = list(scored)
    negative_scored = list(reversed(scored))
    for action, pool, count in (
        ("like", positive_scored, likes),
        ("click", positive_scored, clicks),
        ("skip", negative_scored, skips),
    ):
        added = 0
        for score, event in pool:
            if added >= count:
                break
            event_id = int(event["id"])
            if event_id in chosen_ids:
                continue
            chosen_ids.add(event_id)
            result.append((action, event_id, round(float(score), 4)))
            added += 1
    # Если после дедупликации не хватило — добираем кликами.
    if len(result) < need:
        for score, event in positive_scored:
            if len(result) >= need:
                break
            event_id = int(event["id"])
            if event_id in chosen_ids:
                continue
            chosen_ids.add(event_id)
            result.append(("click", event_id, round(float(score), 4)))
    return result


def _clear_synthetic(start_id: int, end_id: int, all_range: bool = False):
    with engine.begin() as conn:
        if all_range:
            conn.execute(
                text("""
                    DELETE FROM user_interactions
                    WHERE is_synthetic = TRUE
                       OR (user_id >= :min_id AND user_id <= :max_id)
                """),
                {"min_id": config.SYNTHETIC_USER_ID_MIN,
                 "max_id": config.SYNTHETIC_USER_ID_MAX},
            )
            conn.execute(
                text("""
                    DELETE FROM synthetic_users
                    WHERE user_id >= :min_id AND user_id <= :max_id
                """),
                {"min_id": config.SYNTHETIC_USER_ID_MIN,
                 "max_id": config.SYNTHETIC_USER_ID_MAX},
            )
        else:
            conn.execute(
                text("""
                    DELETE FROM user_interactions
                    WHERE user_id >= :start_id AND user_id < :end_id
                      AND is_synthetic = TRUE
                """),
                {"start_id": start_id, "end_id": end_id},
            )
            conn.execute(
                text("""
                    DELETE FROM synthetic_users
                    WHERE user_id >= :start_id AND user_id < :end_id
                """),
                {"start_id": start_id, "end_id": end_id},
            )


def create_synthetic_users(
    users: int = 10,
    seed: int = 42,
    model: str | None = None,
    batch_size: int = 10,
    start_id: int = config.SYNTHETIC_USER_ID_MIN,
    likes: int = 4,
    clicks: int = 4,
    skips: int = 4,
    dry_run: bool = False,
    reset_all: bool = False,
):
    model = model or str(config.LLM_MODEL_NAME)
    users = max(0, int(users))
    end_id = start_id + users
    if end_id - 1 > config.SYNTHETIC_USER_ID_MAX:
        raise ValueError("Диапазон synthetic user_id превышает MAX")

    if reset_all and not dry_run:
        _clear_synthetic(start_id, end_id, all_range=True)

    profiles, llm_count, fallback_count = _generate_profiles(
        model, users, seed, batch_size
    )
    events = _pool_events()
    print(
        f"Событий в актуальном пуле для синтетики: {len(events)}; "
        f"профилей: {len(profiles)} (LLM={llm_count}, fallback={fallback_count})."
    )

    user_rows = []
    interaction_rows = []
    action_counts = Counter()
    for idx, profile in enumerate(profiles):
        user_id = start_id + idx
        rng = random.Random(seed + zlib.crc32(f"{profile['name']}:{user_id}".encode("utf-8")))
        plan = _plan_interactions(profile, events, likes, clicks, skips, rng)
        interests = {
            "topics": profile.get("topics", []),
            "artists": profile.get("artists", []),
            "styles": profile.get("styles", []),
            "dislikes": profile.get("dislikes", []),
        }
        user_rows.append({
            "user_id": user_id,
            "name": profile["name"],
            "city": profile["city"],
            "interests": json.dumps(interests, ensure_ascii=False),
            "persona": profile.get("bio", ""),
            "model": model[:200],
        })
        for action, event_id, score in plan:
            interaction_rows.append({
                "user_id": user_id,
                "event_id": event_id,
                "action": action,
                "source": config.SYNTHETIC_SOURCE,
                "meta": json.dumps(
                    {
                        "synthetic": True,
                        "profile": profile["name"],
                        "affinity": score,
                    },
                    ensure_ascii=False,
                ),
                "is_synthetic": True,
            })
            action_counts[action] += 1

    print(
        f"Запланировано действий: {sum(action_counts.values())} "
        f"(like={action_counts['like']}, click={action_counts['click']}, "
        f"skip={action_counts['skip']}) на {len(user_rows)} пользователей."
    )
    if dry_run:
        print("Dry-run: в БД ничего не записано.")
        for prof in profiles[:3]:
            print(
                f"  {prof['name']} ({prof['city']}): "
                f"{', '.join(prof.get('topics', []))}"
            )
        return {
            "users": len(user_rows),
            "interactions": len(interaction_rows),
            "actions": dict(action_counts),
        }

    if not dry_run:
        _clear_synthetic(start_id, end_id, all_range=False)
        with engine.begin() as conn:
            if user_rows:
                conn.execute(
                    text("""
                        INSERT INTO synthetic_users
                            (user_id, name, city, interests, persona, model)
                        VALUES
                            (:user_id, :name, :city,
                             CAST(:interests AS jsonb), :persona, :model)
                        ON CONFLICT (user_id) DO UPDATE SET
                            name = EXCLUDED.name,
                            city = EXCLUDED.city,
                            interests = EXCLUDED.interests,
                            persona = EXCLUDED.persona,
                            model = EXCLUDED.model
                    """),
                    user_rows,
                )
            if interaction_rows:
                conn.execute(
                    text("""
                        INSERT INTO user_interactions
                            (user_id, event_id, action, source,
                             created_at, meta, is_synthetic)
                        VALUES
                            (:user_id, :event_id, :action, :source,
                             CURRENT_TIMESTAMP, CAST(:meta AS jsonb),
                             :is_synthetic)
                        ON CONFLICT (user_id, event_id, action) DO UPDATE SET
                            created_at = EXCLUDED.created_at,
                            source = EXCLUDED.source,
                            meta = EXCLUDED.meta,
                            is_synthetic = EXCLUDED.is_synthetic
                    """),
                    interaction_rows,
                )
    print(
        f"Записано: пользователей {len(user_rows)}, "
        f"действий {len(interaction_rows)} (диапазон {start_id}..{end_id - 1})."
    )
    return {
        "users": len(user_rows),
        "interactions": len(interaction_rows),
        "actions": dict(action_counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сгенерировать искусственных LLM-пользователей и их действия"
    )
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--start-id", type=int, default=config.SYNTHETIC_USER_ID_MIN)
    parser.add_argument("--likes", type=int, default=4)
    parser.add_argument("--clicks", type=int, default=4)
    parser.add_argument("--skips", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--reset-all",
        action="store_true",
        help="перед генерацией удалить всех синтетических пользователей/действия",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="только удалить всех синтетических пользователей/действия и выйти",
    )
    args = parser.parse_args()
    if args.clear:
        _clear_synthetic(0, 0, all_range=True)
        print("Синтетические пользователи и действия удалены.")
    else:
        create_synthetic_users(
            users=args.users,
            seed=args.seed,
            model=args.model,
            batch_size=args.batch_size,
            start_id=args.start_id,
            likes=args.likes,
            clicks=args.clicks,
            skips=args.skips,
            dry_run=args.dry_run,
            reset_all=args.reset_all,
        )
