"""Персональная выдача для бота (5 карточек за раз).

Два режима:
  * cold_start — у пользователя ещё нет click/like: сортировка по
    популярности у эксперта (like с user_id=EXPERT_USER_ID) и дате начала;
  * content_based — усредняем embedding (MiniLM) и image_embedding (CLIP)
    событий, по которым были click/like, и сортируем по гибридному сходству
    (как в retrieval.py), затем по актуальности.

Пул: только актуальные события с текстовым эмбеддингом, без rejected и
мусора/дублей (используются фильтры и дедупликация из serving.py, сам
serving.py не меняется). Город по умолчанию — Санкт-Петербург.
"""

import re
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database.db import engine
from galleries_config import VK_GROUP_CITIES
from config import (
    FEED_SKIP_COOLDOWN_DAYS,
    FEED_VIEW_COOLDOWN_DAYS,
    SYNTHETIC_SOURCE,
    SYNTHETIC_USER_ID_MAX,
    SYNTHETIC_USER_ID_MIN,
)
from src.ranking import predictor
from src.ranking.retrieval import (
    profile_similarity,
    retrieve_collaborative_candidates,
)
from src.ranking.serving import (
    EXCLUDED_FEED_EVENT_TYPES,
    NON_EXHIBITION_EVENT_TYPES,
    _aliases_of,
    _duplicate_priority,
    _is_dated_vk_post,
    _is_llm_garbage,
    _quoted_titles,
    _source_group_key,
    classify_event_type,
    gallery_name,
    normalize_genre,
    normalize_title,
)
from src.user_tags import get_user_tags, match_event_tags

# Эксперт, чьи лайки используются как «популярность» в cold-start.
# Личные лайки 1602713 в глобальные предпочтения не попадают.
EXPERT_USER_ID = 313006830

# Канал, действия из которого формируют личный профиль пользователя.
# Разметка из vk_recs_bot — рабочая, а не вкусовая, поэтому в профиль
# content-based выдачи не попадает (но остаётся в user_interactions).
PROFILE_SOURCE = "vk_bot"

DEFAULT_CITY = "Санкт-Петербург"

# Типы лент vk_bot:
#   for_you — все актуальные события: неоценённые выше, затем like,
#             view/click понижены (cooldown), skip скрыт на cooldown и потом
#             в самом низу; лента не пустеет;
#   new     — только неоценённые (без like/skip); если их 0 — fallback на
#             for_you, чтобы не отдавать пустую ленту;
#   legacy  — прежнее поведение get_feed(include_seen=False): исключить все,
#             с которыми были любые действия.
FEED_TYPE_FOR_YOU = "for_you"
FEED_TYPE_NEW = "new"
FEED_TYPE_LEGACY = "legacy"

# Приоритеты событий в ленте «Для вас» (меньше — выше).
FEED_BUCKET_NEW = "new"              # неоценённое, без view/click
FEED_BUCKET_SEEN = "seen"            # неоценённое, но недавно view/click
FEED_BUCKET_LIKED = "liked"          # like (не исключаем, показываем ниже)
FEED_BUCKET_SKIPPED = "skipped"      # skip старше cooldown — в самом низу
FEED_BUCKET_SKIPPED_RECENT = "skipped_recent"  # skip в cooldown — fallback
_BUCKET_TIER = {
    FEED_BUCKET_NEW: 0,
    FEED_BUCKET_SEEN: 1,
    FEED_BUCKET_LIKED: 2,
    FEED_BUCKET_SKIPPED: 3,
    FEED_BUCKET_SKIPPED_RECENT: 4,
}

# Размер страницы списка «Понравившиеся» (как у избранного).
LIKED_PAGE_SIZE = 4


def _sql_quote(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _effective_city_sql(alias: str = "e") -> str:
    """SQL-выражение города: маппинг VK-группы приоритетнее events.city.

    Для source='vk' с известным доменом всегда возвращается город из
    VK_GROUP_CITIES (даже если сохранён другой city от LLM). Для неизвестных
    доменов и не-VK используется сохранённый city.
    """
    branches = " ".join(
        f"WHEN {_sql_quote(domain)} THEN {_sql_quote(city)}"
        for domain, city in sorted(VK_GROUP_CITIES.items())
    )
    return (
        f"CASE "
        f"WHEN {alias}.source = 'vk' THEN COALESCE(("
        f"CASE LOWER(BTRIM(SPLIT_PART(COALESCE({alias}.source_id, ''), ':', 1))) "
        f"{branches} ELSE NULL END"
        f"), NULLIF(BTRIM({alias}.city), '')) "
        f"ELSE {alias}.city END"
    )


_EFFECTIVE_CITY_SQL = _effective_city_sql("e")


def _event_city_value(event) -> str | None:
    """Город события: маппинг VK-сообщества приоритетнее city события."""
    if event.get("source") == "vk":
        domain = (
            str(event.get("source_id") or "")
            .split(":", 1)[0]
            .strip()
            .lower()
        )
        mapped = VK_GROUP_CITIES.get(domain)
        if mapped:
            return mapped
    city_value = str(event.get("city") or "").strip()
    return city_value or None

# Актуальный пул для выдачи: событие ещё не закончилось (end_date >= сегодня,
# сравниваем с CURRENT_DATE, чтобы события, заканчивающиеся сегодня, оставались
# до конца дня) либо дата окончания неизвестна и оно началось не раньше чем
# 7 дней назад. Реально прошедшие события (end_date < сегодня) не показываем
# даже при недавнем start_date. Старые события (старше 12 месяцев) не
# показываем даже при end_date в будущем — это обычно ошибка парсинга/LLM.
ACTUAL_POOL_SQL = (
    "((e.end_date >= CURRENT_DATE"
    " OR (e.end_date IS NULL"
    " AND e.start_date >= NOW() - INTERVAL '7 days'))"
    " AND COALESCE(e.start_date, e.end_date)"
    " >= NOW() - INTERVAL '12 months')"
)

# Веса сигналов для content-based профиля: like — явный интерес,
# click — слабее. Click по карточке без афиши и с коротким/пустым
# описанием считаем шумным и не учитываем.
LIKE_WEIGHT = 4.0
CLICK_WEIGHT = 1.0
CLICK_MIN_SUMMARY_LEN = 80


_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]*")

# Слова в заголовках, которые не являются именами художников.
_NAME_STOPWORDS = {
    "выставка",
    "выставки",
    "выставке",
    "выставку",
    "выставкой",
    "галерея",
    "галереи",
    "галерее",
    "галерею",
    "ретроспектива",
    "ретроспективы",
    "персональная",
    "персональной",
    "открытие",
    "вернисаж",
    "продление",
    "анонс",
    "проект",
    "проекта",
    "цикл",
    "циклы",
}


def _to_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def _date_range(event) -> tuple[date, date] | None:
    start = _to_date(event.get("start_date")) or _to_date(
        event.get("image_start_date")
    )
    end = _to_date(event.get("end_date")) or _to_date(
        event.get("image_end_date")
    )
    if start is None and end is None:
        return None
    if end is None:
        end = start + timedelta(days=31)
    if start is None:
        start = end
    return start, end


def _artist_name_keys(title) -> set[tuple[str, str]]:
    """Пары «имя фамилия» из заголовка в виде стеммов.

    Стеммим до 5 символов, чтобы «Николай Сажин» и «Николая Сажина»
    давали один и тот же ключ.
    """
    words = _WORD_RE.findall(str(title or ""))
    keys: set[tuple[str, str]] = set()
    prev_stem = None
    for word in words:
        lower = word.lower().replace("ё", "е")
        if (
            word[0].isupper()
            and len(lower) >= 3
            and lower not in _NAME_STOPWORDS
        ):
            stem = lower[:5]
            if prev_stem is not None:
                keys.add((prev_stem, stem))
            prev_stem = stem
        else:
            prev_stem = None
    return keys


def _dedupe_titles_excluding(events, exclude_ids: set[int]):
    """dedupe_events из serving.py с сохранением факта исключения группы.

    Если хотя бы один дубль уже показан/пользователь с ним
    взаимодействовал, представитель группы помечается _hidden и
    скрывается после всех ступеней дедупликации.
    """
    groups: dict[str, list] = defaultdict(list)
    for event in events:
        key = normalize_title(event.get("title")) or f"id:{event.get('id')}"
        groups[key].append(event)

    result = []
    for group_events in groups.values():
        best = max(group_events, key=_duplicate_priority)
        if any(
            int(event["id"]) in exclude_ids
            or event.get("_hidden")
            for event in group_events
        ):
            best["_hidden"] = True
        result.append(best)
    return result


def _dedupe_referenced_posts_excluding(
    events, exclude_ids: set[int]
):
    """dedupe_referenced_posts из serving.py с сохранением _hidden."""
    groups: dict[str, list] = defaultdict(list)
    for event in events:
        groups[_source_group_key(event)].append(event)

    result = []
    for group_events in groups.values():
        ordered = sorted(
            group_events, key=_duplicate_priority, reverse=True
        )
        clusters: list[dict] = []
        alias_owner: dict[str, int] = {}
        for event in ordered:
            ignored = {
                normalize_title(gallery_name(event)),
                normalize_title(
                    (event.get("source_id") or "").split(":", 1)[0]
                ),
            }
            raw_text = " ".join(
                str(event.get(key) or "")
                for key in ("title", "raw_text", "summary")
            )
            references = _quoted_titles(raw_text)
            normalized_raw = normalize_title(raw_text)

            is_hidden = bool(event.get("_hidden")) or (
                int(event["id"]) in exclude_ids
            )
            owner_idx = None
            for alias, idx in alias_owner.items():
                if alias in references or (
                    len(alias) >= 8 and alias in normalized_raw
                ):
                    owner_idx = idx
                    break
            if owner_idx is not None:
                clusters[owner_idx]["hidden"] = (
                    clusters[owner_idx]["hidden"] or is_hidden
                )
                continue

            cluster = {
                "event": event,
                "hidden": is_hidden,
            }
            idx = len(clusters)
            clusters.append(cluster)
            for alias in _aliases_of(event, ignored):
                alias_owner.setdefault(alias, idx)

        for cluster in clusters:
            if cluster["hidden"]:
                cluster["event"]["_hidden"] = True
            result.append(cluster["event"])
    return result


def dedupe_same_artist(events, exclude_ids: set[int] | None = None):
    """Схлопывает посты одного сообщества об одной выставке одного художника.

    Правило: та же галерея/сообщество, пересекаются даты и в заголовках
    есть общее имя художника. Оставляем событие с приоритетом
    serving._duplicate_priority (сайт, наличие end_date, свежесть).
    Вся группа дублей скрывается, если какой-то её участник скрыт/в exclude.
    """
    exclude_ids = exclude_ids or set()
    groups: dict[str, list] = defaultdict(list)
    for event in events:
        groups[_source_group_key(event)].append(event)

    result = []
    for group_events in groups.values():
        ordered = sorted(
            group_events, key=_duplicate_priority, reverse=True
        )
        # [artists, date_range, event, hidden]
        kept: list[list] = []
        for event in ordered:
            artists = _artist_name_keys(event.get("title"))
            date_range = _date_range(event)
            is_hidden = bool(event.get("_hidden")) or (
                int(event["id"]) in exclude_ids
            )
            matched = None
            if artists and date_range is not None:
                for cluster in kept:
                    other_artists, other_range = cluster[0], cluster[1]
                    if not artists & other_artists or other_range is None:
                        continue
                    if (
                        date_range[0] <= other_range[1]
                        and other_range[0] <= date_range[1]
                    ):
                        matched = cluster
                        break
            if matched is not None:
                matched[3] = matched[3] or is_hidden
                continue
            kept.append([artists, date_range, event, is_hidden])
        for cluster in kept:
            event = cluster[2]
            if cluster[3]:
                event.pop("_hidden", None)
                continue
            event.pop("_hidden", None)
            result.append(event)
    return result


def _as_vector(value):
    """pgvector может прийти строкой JSON или уже списком."""
    if value is None:
        return None
    if isinstance(value, str):
        import json

        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _click_weight(row) -> float:
    """Вес click: шумный клик по «пустой» карточке (без картинки и
    короткого описания) не учитываем, обычный click весит меньше like."""
    meta = row.get("meta")
    if isinstance(meta, str):
        import json

        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    if not isinstance(meta, dict):
        meta = {}

    has_image = meta.get("has_image")
    if has_image is None:
        has_image = bool(str(row.get("image_url") or "").strip())

    summary = str(row.get("summary") or "").strip()
    summary_len = meta.get("summary_len")
    if summary_len is None:
        summary_len = len(summary)
    try:
        summary_len = int(summary_len)
    except (TypeError, ValueError):
        summary_len = 0

    # Карточка была содержательной, если была афиша или достаточно
    # длинное описание; иначе click мог быть просто «что это?».
    if has_image or summary_len >= CLICK_MIN_SUMMARY_LEN:
        return CLICK_WEIGHT
    return 0.0


_GENRE_TAGS = {
    "современное": "Современное искусство",
    "классика": "Классика",
    "графика": "Графика",
    "мемориальная": "Мемориальная",
    "другое": "Другое",
}


def _event_tags(category, llm_genre=None) -> list[str]:
    """Теги события: по llm_genre, иначе fallback из category.

    Тег «Современное искусство» ставится только для llm_genre='современное';
    пока жанр NULL (не размечен), работает старый разбор category через
    запятую/слэш/точку с запятой.
    """
    genre = normalize_genre(llm_genre)
    if genre is not None:
        return [_GENRE_TAGS[genre]]
    result = []
    for part in (
        str(category or "").replace(";", ",").replace("/", ",").split(",")
    ):
        tag = part.strip()
        if tag and tag not in result:
            result.append(tag)
    return result


def _is_synthetic_user(user_id) -> bool:
    """Пользователь из отдельного диапазона искусственных LLM-юзеров."""
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return False
    return SYNTHETIC_USER_ID_MIN <= uid <= SYNTHETIC_USER_ID_MAX


def _load_positive_profile(user_id: int):
    """Взвешенные средние text/image-векторы по click/like пользователя.

    like весит LIKE_WEIGHT, click — CLICK_WEIGHT; шумные click по пустым
    карточкам отбрасываются. В профиль реального пользователя попадают
    только не-синтетические действия из PROFILE_SOURCE (vk_bot); для
    синтетического user_id — его действия из SYNTHETIC_SOURCE
    (is_synthetic=TRUE), чтобы не смешивать с реальными.
    Возвращает (has_positive, text_profile, image_profile, profile_tags).
    """
    synthetic = _is_synthetic_user(user_id)
    profile_source = SYNTHETIC_SOURCE if synthetic else PROFILE_SOURCE
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT ui.action, ui.meta,
                       e.embedding AS text_vec,
                       e.image_embedding AS image_vec,
                       e.image_url, e.summary, e.category, e.llm_genre
                FROM user_interactions ui
                JOIN events e ON e.id = ui.event_id
                WHERE ui.user_id = :user_id
                  AND ui.action IN ('click', 'like')
                  AND ui.source = :profile_source
                  AND ui.is_synthetic = :is_synthetic
            """),
            {
                "user_id": int(user_id),
                "profile_source": profile_source,
                "is_synthetic": synthetic,
            },
        ).mappings().all()

    text_acc = None
    text_weight = 0.0
    image_acc = None
    image_weight = 0.0
    tag_weights: dict[str, float] = {}
    meaningful = 0

    for row in rows:
        action = row["action"]
        if action == "like":
            weight = LIKE_WEIGHT
        elif action == "click":
            weight = _click_weight(row)
        else:
            continue
        if weight <= 0:
            continue
        meaningful += 1

        text_vec = _as_vector(row["text_vec"])
        if text_vec is not None:
            arr = np.asarray(text_vec, dtype=float)
            text_acc = arr * weight if text_acc is None else text_acc + arr * weight
            text_weight += weight
        image_vec = _as_vector(row["image_vec"])
        if image_vec is not None:
            arr = np.asarray(image_vec, dtype=float)
            image_acc = arr * weight if image_acc is None else image_acc + arr * weight
            image_weight += weight
        for tag in _event_tags(row.get("category"), row.get("llm_genre")):
            tag_weights[tag] = tag_weights.get(tag, 0.0) + weight

    text_profile = (
        (text_acc / text_weight).tolist()
        if text_acc is not None and text_weight > 0
        else None
    )
    image_profile = (
        (image_acc / image_weight).tolist()
        if image_acc is not None and image_weight > 0
        else None
    )
    return meaningful > 0, text_profile, image_profile, tag_weights


def _load_user_action_states(user_id: int) -> dict[int, dict[str, float]]:
    """event_id -> {action: возраст действия в днях} для ленты.

    Берём последнее действие каждого типа (view/click/like/skip) из
    user_interactions. Возраст считаем на стороне БД, чтобы не зависеть от
    часового пояса контейнера/сессии.
    """
    synthetic = _is_synthetic_user(user_id)
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT ui.event_id, ui.action,
                           EXTRACT(EPOCH FROM (
                               CURRENT_TIMESTAMP - MAX(ui.created_at)
                           )) / 86400.0 AS age_days
                    FROM user_interactions ui
                    WHERE ui.user_id = :user_id
                      AND ui.is_synthetic = :is_synthetic
                      AND ui.action IN ('view', 'click', 'like', 'skip')
                    GROUP BY ui.event_id, ui.action
                """),
                {
                    "user_id": int(user_id),
                    "is_synthetic": synthetic,
                },
            ).all()
    except SQLAlchemyError as e:
        print(f"feed: не удалось прочитать действия user={user_id}: {e}")
        return {}
    states: dict[int, dict[str, float]] = defaultdict(dict)
    for event_id, action, age_days in rows:
        try:
            age = float(age_days) if age_days is not None else 1e9
        except (TypeError, ValueError):
            age = 1e9
        states[int(event_id)][str(action)] = max(age, 0.0)
    return states


def _classify_feed_bucket(
    actions: dict[str, float] | None,
    skip_cooldown_days: float = FEED_SKIP_COOLDOWN_DAYS,
    view_cooldown_days: float = FEED_VIEW_COOLDOWN_DAYS,
) -> str:
    """Класс события для ранжирования ленты (см. _BUCKET_TIER).

    Учитывается последнее из like/skip (если есть оба — побеждает более
    свежее). view/click без like/skip понижают событие только на время
    cooldown, потом оно снова считается неоценённым.
    """
    if not actions:
        return FEED_BUCKET_NEW
    has_like = "like" in actions
    has_skip = "skip" in actions
    if has_like and has_skip:
        rated_action = (
            "like" if actions["like"] <= actions["skip"] else "skip"
        )
    elif has_like:
        rated_action = "like"
    elif has_skip:
        rated_action = "skip"
    else:
        rated_action = None
    if rated_action == "like":
        return FEED_BUCKET_LIKED
    if rated_action == "skip":
        if actions.get("skip", 1e9) < float(skip_cooldown_days):
            return FEED_BUCKET_SKIPPED_RECENT
        return FEED_BUCKET_SKIPPED
    view_ages = [
        actions[action]
        for action in ("view", "click")
        if action in actions
    ]
    if view_ages and min(view_ages) < float(view_cooldown_days):
        return FEED_BUCKET_SEEN
    return FEED_BUCKET_NEW


def _build_explanation(
    event,
    mode: str,
    profile_tags: dict[str, float],
    city: str,
    today: date | None = None,
    user_tags=None,
    feed_type: str | None = None,
    feed_bucket: str | None = None,
) -> dict:
    """Числовые причины, почему событие попало в выдачу (для «🔍 Почему?»)."""
    today = today or date.today()
    start = _to_date(event.get("start_date")) or _to_date(
        event.get("image_start_date")
    )
    end = _to_date(event.get("end_date")) or _to_date(
        event.get("image_end_date")
    )
    days_left = (end - today).days if end else None
    days_to_start = (start - today).days if start else None

    city_value = str(_event_city_value(event) or "").strip()
    city_match = bool(city_value) and (
        city_value == city
        or (city == "Санкт-Петербург" and city_value == "СПб")
    )

    similarity = event.get("similarity")
    similarity_val = (
        round(float(similarity), 4) if similarity is not None else None
    )
    expert_likes = int(event.get("expert_likes") or 0)
    llm_genre = normalize_genre(event.get("llm_genre"))
    tags = _event_tags(event.get("category"), llm_genre)
    matched_tags = [tag for tag in tags if tag in profile_tags]
    selected_user_tags = sorted(
        tag for tag in (user_tags or ()) if tag
    )
    matched_user_tags = match_event_tags(event, selected_user_tags)

    if mode == "content_based":
        score = similarity_val if similarity_val is not None else 0.0
    else:
        score = float(expert_likes)

    model_version = event.get("model_version")
    if not model_version:
        try:
            model_version = predictor.get_active_model_version()
        except Exception:
            model_version = predictor.BASELINE_VERSION
    ranker_score = event.get("ranker_score")
    if ranker_score is not None:
        try:
            ranker_score = round(float(ranker_score), 4)
        except (TypeError, ValueError):
            ranker_score = None

    event_type = event.get("event_type") or classify_event_type(event)
    result = {
        "mode": mode,
        "score": score,
        "similarity": similarity_val,
        "event_type": event_type,
        "city": city_value or None,
        "city_match": city_match,
        "days_left": days_left,
        "days_to_start": days_to_start,
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
        "expert_likes": expert_likes,
        "tags": tags,
        "matched_tags": matched_tags,
        "user_tags": selected_user_tags,
        "matched_user_tags": matched_user_tags,
        "llm_genre": llm_genre,
        "model_version": model_version,
    }
    if feed_type is not None:
        result["feed_type"] = feed_type
    if feed_bucket is not None:
        result["feed_bucket"] = feed_bucket
    if ranker_score is not None:
        result["ranker_score"] = ranker_score
    return result


def _load_interacted_event_ids(user_id: int, actions=None) -> set[int]:
    """event_id, с которыми у пользователя есть действия.

    actions=None — все действия (view/click/like/skip/...); иначе только
    перечисленные (например, ("like", "skip") для «Обновить», чтобы
    вернуть просмотренные/открытые ранее выставки).
    """
    params = {"user_id": int(user_id)}
    sql = (
        "SELECT event_id FROM user_interactions "
        "WHERE user_id = :user_id"
    )
    action_list = tuple(actions or ())
    if action_list:
        placeholders = []
        for idx, action in enumerate(action_list):
            key = f"action_{idx}"
            params[key] = action
            placeholders.append(f":{key}")
        sql += f" AND action IN ({', '.join(placeholders)})"
    with engine.connect() as conn:
        return {
            int(row[0])
            for row in conn.execute(text(sql), params)
        }


def _annotate_and_filter_event_types(events):
    """Проставляет event_type и убирает из ленты open call/ярмарки/акции."""
    result = []
    for event in events:
        event_type = classify_event_type(event)
        event["event_type"] = event_type
        if event_type in EXCLUDED_FEED_EVENT_TYPES:
            continue
        result.append(event)
    return result


def _demote_non_exhibition(events: list[dict]) -> list[dict]:
    """Стабильно опускает не-выставочные события в конец выдачи."""
    regular = [
        event
        for event in events
        if event.get("event_type") not in NON_EXHIBITION_EVENT_TYPES
    ]
    demoted = [
        event
        for event in events
        if event.get("event_type") in NON_EXHIBITION_EVENT_TYPES
    ]
    return regular + demoted


def _event_type_rank(event) -> int:
    return (
        1
        if event.get("event_type") in NON_EXHIBITION_EVENT_TYPES
        else 0
    )


def _fetch_candidates(
    user_id: int,
    text_profile,
    image_profile,
    exclude_ids: set[int],
    city: str,
    expert_id: int = EXPERT_USER_ID,
):
    if text_profile is not None or image_profile is not None:
        mode = "content_based"
        similarity, sim_params = profile_similarity(
            text_profile, image_profile
        )
        order_sql = (
            "similarity DESC NULLS LAST, "
            "COALESCE(e.end_date, e.start_date + INTERVAL '1 month') "
            "ASC NULLS LAST, e.id ASC"
        )
    else:
        mode = "cold_start"
        similarity, sim_params = "NULL::double precision", {}
        order_sql = (
            "expert_likes DESC, "
            "e.start_date ASC NULLS LAST, e.id ASC"
        )

    exclude_set = {int(i) for i in exclude_ids}
    params = {
        "city": city,
        "expert_id": int(expert_id),
        **sim_params,
    }

    sql = text(f"""
        SELECT e.id, e.title, e.url, e.summary, e.category,
               {_EFFECTIVE_CITY_SQL} AS city,
               e.address, e.start_date, e.end_date, e.image_url,
               e.vk_photo_attachment,
               e.source, e.source_id, e.raw_text, e.published_at,
               e.image_start_date, e.image_end_date, e.image_dates_text,
               e.llm_event_type, e.llm_genre,
               {similarity} AS similarity,
               COALESCE(pop.likes, 0) AS expert_likes
        FROM events e
        LEFT JOIN (
            SELECT event_id, count(*) AS likes
            FROM user_interactions
            WHERE user_id = :expert_id
              AND action = 'like'
              AND is_synthetic = FALSE
            GROUP BY event_id
        ) pop ON pop.event_id = e.id
        WHERE e.embedding IS NOT NULL
          AND (e.expert_status IS NULL OR e.expert_status <> 'rejected')
          AND {ACTUAL_POOL_SQL}
          AND (
              e.end_date IS NULL
              OR e.end_date <= e.start_date + INTERVAL '2 years'
          )
          AND (
              {_EFFECTIVE_CITY_SQL} = :city
              OR (:city = 'Санкт-Петербург'
                  AND {_EFFECTIVE_CITY_SQL} = 'СПб')
          )
        ORDER BY {order_sql}
    """)

    with engine.connect() as conn:
        events = [
            dict(row)
            for row in conn.execute(sql, params).mappings().all()
        ]

    events = [
        event
        for event in events
        if not _is_llm_garbage(event) and _is_dated_vk_post(event)
    ]
    # Тип события: open call/ярмарки/акции убираем из ленты, остальные
    # не-выставочные (лекции, фестивали, мастер-классы...) понижаем.
    events = _annotate_and_filter_event_types(events)
    # Те же ступени дедупликации, что и в serving.get_actual_events(),
    # плюс fuzzy-схлопывание одной выставки одного художника в галерее.
    # Дедуп считаем по всему пулу без учёта exclude_set, а затем убираем
    # ровно исключённые id: иначе взаимодействие с одним дублем скрывало
    # бы всю группу и очередь «Далее» обрывалась бы раньше конца пула.
    # В «Для вас»/«Новом» exclude_set обычно пуст (действия применяются
    # приоритетами ниже), в legacy — как раньше.
    events = _dedupe_titles_excluding(events, set())
    events = _dedupe_referenced_posts_excluding(events, set())
    events = dedupe_same_artist(events, set())
    events = [
        event
        for event in events
        if int(event["id"]) not in exclude_set
    ]

    if mode == "content_based":
        events.sort(
            key=lambda event: (
                _event_type_rank(event),
                0 if event.get("similarity") is not None else 1,
                -(
                    float(event["similarity"])
                    if event.get("similarity") is not None
                    else 0.0
                ),
                0 if event.get("start_date") is not None else 1,
                event.get("start_date") or datetime.max,
                event.get("id") or 0,
            )
        )
    else:
        events.sort(
            key=lambda event: (
                _event_type_rank(event),
                -int(event.get("expert_likes") or 0),
                0 if event.get("start_date") is not None else 1,
                event.get("start_date") or datetime.max,
                event.get("id") or 0,
            )
        )

    return mode, events


def rank_candidates(
    events,
    mode: str,
    user_id: int | None = None,
    profile_tags: dict | None = None,
    city: str = DEFAULT_CITY,
    today: date | None = None,
):
    """Второй этап стадии ранжирования: версионный CatBoost или baseline.

    При RANKER_ENABLED=True и доступной активной версии пересортировывает
    кандидатов по CatBoost-score (4 признака: is_contemporary, is_spb,
    has_date, similarity). При любой ошибке (флаг выключен, нет модели/реестра,
    нет catboost/pandas, ошибка инференса) возвращает исходный порядок как
    baseline. На каждое событие ставится model_version ("ranker_vN" или
    "baseline") — он попадает в explain и user_interactions.meta.
    """
    events = list(events)
    version = predictor.BASELINE_VERSION
    try:
        active = predictor.get_active_model_version()
        if active != predictor.BASELINE_VERSION and events:
            similarities = [
                (
                    float(event["similarity"])
                    if event.get("similarity") is not None
                    else 0.0
                )
                for event in events
            ]
            scores = predictor.predict_batch(events, similarities=similarities)
            if scores is not None and len(scores) == len(events):
                indexed = list(enumerate(events))
                indexed.sort(key=lambda pair: (-float(scores[pair[0]]), pair[0]))
                for idx, event in indexed:
                    event["ranker_score"] = float(scores[idx])
                events = [event for _idx, event in indexed]
                version = active
    except Exception as e:
        print(
            f"feed: ошибка ранкера ({e}); остаюсь на baseline.",
            flush=True,
        )
        version = predictor.BASELINE_VERSION
    for event in events:
        try:
            event["model_version"] = version
        except Exception:
            pass
    return events


def _merge_collaborative_candidates(
    events: list[dict],
    user_id: int,
    exclude_ids: set[int],
    city: str,
) -> list[dict]:
    """Добавляет collaborative-кандидатов к content-based пулу (за флагом).

    При COLLAB_ENABLED=False, нехватке реальных пользователей, любой ошибке
    или отсутствии кандидатов возвращает исходный список без изменений
    (fallback на content-based).
    """
    try:
        collab = retrieve_collaborative_candidates(
            user_id,
            limit=50,
            exclude_ids=exclude_ids,
            city=city,
        )
        if not collab:
            return events
        known_ids = {int(event["id"]) for event in events}
        scores_by_id = {}
        for item in collab:
            try:
                event_id = int(item["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if event_id in known_ids or event_id in exclude_ids:
                continue
            scores_by_id[event_id] = float(item.get("collaborative_score") or 0.0)
        if not scores_by_id:
            return events
        ids = sorted(scores_by_id)
        placeholders = ", ".join(f":id{i}" for i in range(len(ids)))
        params = {f"id{i}": event_id for i, event_id in enumerate(ids)}
        sql = text(f"""
            SELECT e.id, e.title, e.url, e.summary, e.category,
                   {_EFFECTIVE_CITY_SQL} AS city,
                   e.address, e.start_date, e.end_date, e.image_url,
                   e.vk_photo_attachment,
                   e.source, e.source_id, e.raw_text, e.published_at,
                   e.image_start_date, e.image_end_date, e.image_dates_text,
                   e.llm_event_type, e.llm_genre,
                   NULL::double precision AS similarity,
                   0 AS expert_likes
            FROM events e
            WHERE e.id IN ({placeholders})
              AND e.embedding IS NOT NULL
              AND (e.expert_status IS NULL OR e.expert_status <> 'rejected')
              AND {ACTUAL_POOL_SQL}
              AND (
                  e.end_date IS NULL
                  OR e.end_date <= e.start_date + INTERVAL '2 years'
              )
              AND (
                  {_EFFECTIVE_CITY_SQL} = :city
                  OR (:city = 'Санкт-Петербург'
                      AND {_EFFECTIVE_CITY_SQL} = 'СПб')
              )
        """)
        with engine.connect() as conn:
            rows = [
                dict(row)
                for row in conn.execute(sql, params).mappings().all()
            ]
        extra = []
        for row in rows:
            if _is_llm_garbage(row) or not _is_dated_vk_post(row):
                continue
            event_type = classify_event_type(row)
            if event_type in EXCLUDED_FEED_EVENT_TYPES:
                continue
            row["event_type"] = event_type
            row["collaborative_score"] = scores_by_id.get(int(row["id"]), 0.0)
            row["source_collab"] = "collaborative"
            extra.append(row)
        if not extra:
            return events
        extra.sort(
            key=lambda row: (
                -float(row.get("collaborative_score") or 0.0),
                int(row["id"]),
            )
        )
        return events + extra
    except Exception as e:
        print(
            f"feed: collaborative недоступен ({e}); fallback на content-based.",
            flush=True,
        )
        return events


def _resolve_feed_type(feed_type, include_seen: bool) -> str:
    if feed_type is None:
        return FEED_TYPE_FOR_YOU if include_seen else FEED_TYPE_LEGACY
    value = str(feed_type).strip().lower()
    aliases = {
        "for_you": FEED_TYPE_FOR_YOU,
        "for-you": FEED_TYPE_FOR_YOU,
        "foryou": FEED_TYPE_FOR_YOU,
        "all": FEED_TYPE_FOR_YOU,
        "для вас": FEED_TYPE_FOR_YOU,
        "все": FEED_TYPE_FOR_YOU,
        "new": FEED_TYPE_NEW,
        "unrated": FEED_TYPE_NEW,
        "новое": FEED_TYPE_NEW,
        "неоценённые": FEED_TYPE_NEW,
        "неоцененные": FEED_TYPE_NEW,
        "legacy": FEED_TYPE_LEGACY,
    }
    if value in aliases:
        return aliases[value]
    return FEED_TYPE_FOR_YOU if include_seen else FEED_TYPE_LEGACY


def get_feed(
    user_id: int,
    limit: int = 5,
    exclude_ids=(),
    city: str = DEFAULT_CITY,
    include_seen: bool = False,
    feed_type: str | None = None,
) -> dict:
    """Персональная подборка: {"mode": ..., "events": [...], ...}.

    limit=None — вернуть весь отсортированный пул (бот кэширует его в
    сессионную очередь и листает «➡️ Далее»/«Показать ещё» без повторов
    до конца, затем пересобирает заново — лента не пустеет).

    feed_type:
      * "for_you" (по умолчанию при include_seen=True) — все события пула,
        отсортированы по приоритету: неоценённые (без view/click) выше,
        недавние view/click понижены (cooldown), like не исключаются и идут
        ниже, skip скрыт на FEED_SKIP_COOLDOWN_DAYS дней (потом — в самом
        низу). Если все события недавно пропущены — они всё равно вернутся,
        чтобы лента не была пустой;
      * "new" — только неоценённые (без like/skip, view/click понижены);
        если их 0 — fallback на "for_you" (в результате fallback_from="new");
      * "legacy" (include_seen=False) — прежнее поведение: исключаются все
        события, с которыми были любые действия (view/click/like/skip).
    """
    feed_type = _resolve_feed_type(feed_type, include_seen)
    legacy = feed_type == FEED_TYPE_LEGACY

    has_positive, text_profile, image_profile, profile_tags = (
        _load_positive_profile(user_id)
    )
    if not has_positive or (
        text_profile is None and image_profile is None
    ):
        text_profile = None
        image_profile = None

    if legacy:
        exclude = _load_interacted_event_ids(user_id)
    else:
        # В «Для вас»/«Новом» ничего не исключаем по действиям навсегда:
        # skip/view/click/like применяются как приоритеты ниже.
        exclude = set()
    exclude.update(int(i) for i in exclude_ids)

    mode, events = _fetch_candidates(
        user_id,
        text_profile,
        image_profile,
        exclude,
        city=city,
    )
    events = _merge_collaborative_candidates(events, user_id, exclude, city)
    events = rank_candidates(
        events,
        mode,
        user_id=user_id,
        profile_tags=profile_tags,
        city=city,
    )
    events = _demote_non_exhibition(events)
    user_tags = get_user_tags(user_id)
    fallback_from = None

    if legacy:
        if user_tags:
            for event in events:
                event["interest_tags"] = match_event_tags(event, user_tags)
            events.sort(
                key=lambda event: (
                    _event_type_rank(event),
                    -len(event.get("interest_tags") or []),
                )
            )
    else:
        action_states = _load_user_action_states(user_id)
        for event in events:
            actions = action_states.get(int(event["id"]))
            event["feed_bucket"] = _classify_feed_bucket(actions)
            event["interest_tags"] = (
                match_event_tags(event, user_tags) if user_tags else []
            )
        # Стабильная сортировка: класс события (выставка/не-выставка),
        # затем приоритет ленты (неоценённые → like → ...), затем интересы.
        events.sort(
            key=lambda event: (
                _event_type_rank(event),
                _BUCKET_TIER.get(event.get("feed_bucket"), 0),
                -len(event.get("interest_tags") or []),
            )
        )
        active_events = [
            event
            for event in events
            if event.get("feed_bucket") != FEED_BUCKET_SKIPPED_RECENT
        ]
        recent_skipped = [
            event
            for event in events
            if event.get("feed_bucket") == FEED_BUCKET_SKIPPED_RECENT
        ]
        if not active_events:
            # Все события недавно пропущены — не отдаём пустую ленту.
            active_events = recent_skipped
        if feed_type == FEED_TYPE_NEW:
            unrated = [
                event
                for event in active_events
                if event.get("feed_bucket")
                in (FEED_BUCKET_NEW, FEED_BUCKET_SEEN)
            ]
            if unrated:
                events = unrated
            else:
                # Неоценённых не осталось — fallback на «Для вас».
                events = active_events
                fallback_from = FEED_TYPE_NEW
        else:
            events = active_events

    if limit is None:
        top_events = events
    else:
        top_events = events[: max(int(limit), 0)]
    for event in top_events:
        event["explain"] = _build_explanation(
            event,
            mode,
            profile_tags,
            city,
            user_tags=user_tags,
            feed_type=feed_type,
            feed_bucket=event.get("feed_bucket"),
        )
    result = {
        "mode": mode,
        "events": top_events,
        "total_candidates": len(events),
        "feed_type": feed_type,
    }
    if fallback_from:
        result["fallback_from"] = fallback_from
    return result


def explain_event(
    user_id: int,
    event_id: int,
    city: str = DEFAULT_CITY,
) -> dict | None:
    """Причины показа события для «🔍 Почему?» (пересчёт без состояния)."""
    has_positive, text_profile, image_profile, profile_tags = (
        _load_positive_profile(user_id)
    )
    if not has_positive or (
        text_profile is None and image_profile is None
    ):
        text_profile = None
        image_profile = None

    if text_profile is not None or image_profile is not None:
        mode = "content_based"
        similarity, sim_params = profile_similarity(
            text_profile, image_profile
        )
    else:
        mode = "cold_start"
        similarity, sim_params = "NULL::double precision", {}

    sql = text(f"""
        SELECT e.id, e.title, e.url, e.summary, e.category,
               {_EFFECTIVE_CITY_SQL} AS city,
               e.address, e.start_date, e.end_date, e.image_url,
               e.source, e.source_id, e.image_start_date, e.image_end_date,
               e.llm_event_type, e.llm_genre,
               {similarity} AS similarity,
               COALESCE(pop.likes, 0) AS expert_likes
        FROM events e
        LEFT JOIN (
            SELECT event_id, count(*) AS likes
            FROM user_interactions
            WHERE user_id = :expert_id
              AND action = 'like'
              AND is_synthetic = FALSE
            GROUP BY event_id
        ) pop ON pop.event_id = e.id
        WHERE e.id = :event_id
    """)
    params = {
        "event_id": int(event_id),
        "expert_id": int(EXPERT_USER_ID),
        **sim_params,
    }
    with engine.connect() as conn:
        row = conn.execute(sql, params).mappings().first()
    if row is None:
        return None
    event = dict(row)
    user_tags = get_user_tags(user_id)
    action_states = _load_user_action_states(user_id)
    feed_bucket = _classify_feed_bucket(
        action_states.get(int(event["id"]))
    )
    return _build_explanation(
        event,
        mode,
        profile_tags,
        city,
        user_tags=user_tags,
        feed_type=FEED_TYPE_FOR_YOU,
        feed_bucket=feed_bucket,
    )


def count_liked_events(user_id: int) -> int:
    """Сколько событий пользователь лайкнул (action='like')."""
    if user_id is None:
        return 0
    synthetic = _is_synthetic_user(user_id)
    try:
        with engine.connect() as conn:
            value = conn.execute(
                text("""
                    SELECT count(DISTINCT ui.event_id)
                    FROM user_interactions ui
                    WHERE ui.user_id = :user_id
                      AND ui.action = 'like'
                      AND ui.is_synthetic = :is_synthetic
                """),
                {
                    "user_id": int(user_id),
                    "is_synthetic": synthetic,
                },
            ).scalar()
        return int(value or 0)
    except SQLAlchemyError as e:
        print(f"feed: ошибка подсчёта liked user={user_id}: {e}")
        return 0


def list_liked_events(
    user_id: int,
    limit: int = LIKED_PAGE_SIZE,
    offset: int = 0,
) -> list[dict]:
    """Страница «Понравившиеся»: события с like, новые лайки сверху.

    Отдельный от favorites и ленты список: like не теряется, даже если
    событие уже прошло или не попало в актуальный пул.
    """
    if user_id is None:
        return []
    synthetic = _is_synthetic_user(user_id)
    try:
        params = {
            "user_id": int(user_id),
            "is_synthetic": synthetic,
            "limit": max(int(limit), 0),
            "offset": max(int(offset), 0),
        }
    except (TypeError, ValueError):
        return []
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text(f"""
                    SELECT * FROM (
                        SELECT DISTINCT ON (ui.event_id)
                               ui.event_id, ui.created_at AS liked_at,
                               e.id, e.title, e.url, e.summary, e.category,
                               {_EFFECTIVE_CITY_SQL} AS city,
                               e.address,
                               COALESCE(e.start_date, e.image_start_date)
                                   AS start_date,
                               COALESCE(e.end_date, e.image_end_date)
                                   AS end_date,
                               e.source, e.source_id
                        FROM user_interactions ui
                        JOIN events e ON e.id = ui.event_id
                        WHERE ui.user_id = :user_id
                          AND ui.action = 'like'
                          AND ui.is_synthetic = :is_synthetic
                        ORDER BY ui.event_id, ui.created_at DESC
                    ) t
                    ORDER BY t.liked_at DESC, t.event_id DESC
                    LIMIT :limit OFFSET :offset
                """),
                params,
            ).mappings().all()
        return [dict(row) for row in rows]
    except SQLAlchemyError as e:
        print(f"feed: ошибка списка liked user={user_id}: {e}")
        return []


def list_history_events(user_id: int, limit: int = 15) -> list[dict]:
    """Опциональная «История»: последние view/click/like/skip пользователя."""
    if user_id is None:
        return []
    synthetic = _is_synthetic_user(user_id)
    try:
        params = {
            "user_id": int(user_id),
            "is_synthetic": synthetic,
            "limit": max(int(limit), 0),
        }
    except (TypeError, ValueError):
        return []
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT * FROM (
                        SELECT DISTINCT ON (ui.event_id)
                               ui.event_id, ui.action,
                               ui.created_at AS last_at,
                               e.title, e.url
                        FROM user_interactions ui
                        JOIN events e ON e.id = ui.event_id
                        WHERE ui.user_id = :user_id
                          AND ui.is_synthetic = :is_synthetic
                          AND ui.action IN ('view', 'click', 'like', 'skip')
                        ORDER BY ui.event_id, ui.created_at DESC
                    ) t
                    ORDER BY t.last_at DESC, t.event_id DESC
                    LIMIT :limit
                """),
                params,
            ).mappings().all()
        return [dict(row) for row in rows]
    except SQLAlchemyError as e:
        print(f"feed: ошибка истории user={user_id}: {e}")
        return []


def save_photo_attachment(event_id: int, attachment: str) -> None:
    """Сохраняет attachment фото в events.vk_photo_attachment.

    Заполняется только если поле ещё пустое: повторные загрузки не
    должны затирать уже работающий attachment.
    """
    if not attachment:
        return
    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE events
                    SET vk_photo_attachment = :attachment
                    WHERE id = :event_id
                      AND (vk_photo_attachment IS NULL
                           OR vk_photo_attachment = '')
                """),
                {"event_id": int(event_id), "attachment": attachment},
            )
    except SQLAlchemyError as e:
        print(
            f"feed: не удалось сохранить vk_photo_attachment "
            f"event={event_id}: {e}"
        )


def get_event_announce(event_id: int) -> dict | None:
    """Данные события для ответа на «Читать анонс»."""
    with engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT id, title, url, image_url, summary, category,
                       city, address, start_date, end_date, source, source_id
                FROM events
                WHERE id = :event_id
            """),
            {"event_id": int(event_id)},
        ).mappings().first()
    return dict(row) if row else None
