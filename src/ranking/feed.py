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
    EXPERT_LIKE_WEIGHT,
    EXPERT_SKIP_PENALTY,
    EXPERT_VK_ID,
    FEED_VIEW_COOLDOWN_DAYS,
    MY_CLICK_WEIGHT,
    MY_LIKE_WEIGHT,
    MY_SKIP_WEIGHT,
    OWNER_VK_ID,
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
    FEED_EVENT_HORIZON_DAYS,
    NON_EXHIBITION_EVENT_TYPES,
    OTHER_EVENT_TYPE,
    _aliases_of,
    _duplicate_priority,
    _is_dated_vk_post,
    _is_llm_garbage,
    _quoted_titles,
    _source_group_key,
    _title_tokens,
    _token_set_ratio,
    _venue_keys,
    _venues_match,
    classify_event_type,
    feed_content_filter_reason,
    gallery_name,
    normalize_genre,
    normalize_title,
)
from src.user_tags import get_user_tags, match_event_tags

# Эксперт, чьи лайки используются как «популярность» в cold-start.
# Личные лайки <OWNER_VK_ID> в глобальные предпочтения не попадают.
EXPERT_USER_ID = EXPERT_VK_ID

# Владелец бота (config.OWNER_VK_ID). Только ему skip-карточки не
# исключаются из ленты, а отдаются отдельным блоком строго после всей
# основной выдачи (см. _split_owner_skipped_block). OWNER_VK_ID=0 →
# правило выключено, чтобы uid=0 («профиль по умолчанию») не получил
# поведение владельца.
OWNER_USER_ID = int(OWNER_VK_ID or 0)

# Канал, действия из которого формируют личный профиль пользователя.
# Разметка из vk_recs_bot — рабочая, а не вкусовая, поэтому в профиль
# content-based выдачи не попадает (но остаётся в user_interactions).
PROFILE_SOURCE = "vk_bot"

DEFAULT_CITY = "Санкт-Петербург"

# Одна лента vk_bot по всему актуальному пулу:
#   new   — неоценённое (без like/skip); сортируется по similarity, как и все;
#   seen  — было view/click (не исключается и не поднимается над similarity);
#   liked — like, не исключается, показывается внизу ленты;
#   skipped — skip, исключается из ленты (fallback, только если пропущено
#             всё и пул иначе был бы пуст).
FEED_BUCKET_NEW = "new"
FEED_BUCKET_SEEN = "seen"
FEED_BUCKET_LIKED = "liked"
FEED_BUCKET_SKIPPED = "skipped"
_BUCKET_TIER = {
    FEED_BUCKET_NEW: 0,
    FEED_BUCKET_SEEN: 0,
    FEED_BUCKET_LIKED: 1,
    FEED_BUCKET_SKIPPED: 2,
}

# Взвешенный скор «одна ли это выставка» вместо бинарного гейта площадки.
# Компоненты: название (0..1), художник (0/1), пересечение дат (0/1),
# площадка (0/1), город (0/1). Веса и порог подобраны по симуляции на
# актуальном пуле: при них схлопывается ровно пара «галерея/агрегатор»
# (Войцеховский), а повышение веса названия даёт ложные дубли.
_DEDUPE_WEIGHTS = {
    "title": 0.60,
    "artists": 0.20,
    "dates": 0.10,
    "venue": 0.10,
    "city": 0.05,
}
_DEDUPE_THRESHOLD = 0.75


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
# 7 дней назад. Если start_date/end_date не заполнены, берём проверенные даты
# с афиши (image_start_date/image_end_date). Реально прошедшие события
# (end_date < сегодня) не показываем даже при недавнем start_date. Старые
# события (старше 12 месяцев) не показываем даже при end_date в будущем —
# это обычно ошибка парсинга/LLM.
ACTUAL_POOL_SQL = (
    "((COALESCE(e.end_date, e.image_end_date) >= CURRENT_DATE"
    " OR (COALESCE(e.end_date, e.image_end_date) IS NULL"
    " AND COALESCE(e.start_date, e.image_start_date)"
    " >= NOW() - INTERVAL '7 days'))"
    " AND COALESCE(e.start_date, e.image_start_date,"
    " e.end_date, e.image_end_date)"
    " >= NOW() - INTERVAL '12 months')"
)

# Сигналы content-based профиля similarity. Веса берутся из config
# (EXPERT_LIKE_WEIGHT / MY_LIKE_WEIGHT / MY_SKIP_WEIGHT / MY_CLICK_WEIGHT);
# my_skip входит со знаком минус. Click по карточке без афиши и с
# коротким/пустым описанием считаем шумным и не учитываем.
PROFILE_SIGNAL_EXPERT_LIKE = "expert_like"
PROFILE_SIGNAL_MY_LIKE = "my_like"
PROFILE_SIGNAL_MY_SKIP = "my_skip"
PROFILE_SIGNAL_MY_CLICK = "my_click"
PROFILE_SIGNAL_ORDER = (
    PROFILE_SIGNAL_EXPERT_LIKE,
    PROFILE_SIGNAL_MY_LIKE,
    PROFILE_SIGNAL_MY_SKIP,
    PROFILE_SIGNAL_MY_CLICK,
)
CLICK_MIN_SUMMARY_LEN = 80


def _profile_weights() -> dict[str, float]:
    """Веса сигналов профиля similarity (my_skip — со знаком минус)."""
    return {
        PROFILE_SIGNAL_EXPERT_LIKE: float(EXPERT_LIKE_WEIGHT),
        PROFILE_SIGNAL_MY_LIKE: float(MY_LIKE_WEIGHT),
        PROFILE_SIGNAL_MY_SKIP: -float(MY_SKIP_WEIGHT),
        PROFILE_SIGNAL_MY_CLICK: float(MY_CLICK_WEIGHT),
    }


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


def _title_similarity(left, right) -> float:
    """0..1: насколько названия — одно и то же (нормализация + token_set).

    Повторяет логику serving._titles_fuzzy_match, но возвращает
    непрерывную оценку для взвешенного скора (порог 86 не меняется и
    остаётся только у _titles_fuzzy_match).
    """
    norm_left, norm_right = normalize_title(left), normalize_title(right)
    if norm_left and norm_right and (
        norm_left == norm_right
        or (
            min(len(norm_left), len(norm_right)) >= 8
            and (norm_left in norm_right or norm_right in norm_left)
        )
    ):
        return 1.0
    left_tokens, right_tokens = _title_tokens(left), _title_tokens(right)
    shared = left_tokens & right_tokens
    if not shared:
        return 0.0
    if len(shared) < 2 and max(len(tok) for tok in shared) < 5:
        return 0.0
    return _token_set_ratio(left, right) / 100.0


def _pair_duplicate_score(event, artists, cluster, venue_keys, group_key):
    """Вес «одна и та же выставка» для пары (event, cluster[4]).

    cluster = [venue_keys, group_key, artists, date_range, event, hidden].
    Возвращает None, если пара запрещена защитой от ложных: название без
    художника И без общей площадки считается дублем только при точном
    названии и том же городе («Рождественская» в разных городах/галереях
    не схлопывается).
    """
    other = cluster[4]
    title_score = _title_similarity(event.get("title"), other.get("title"))
    artists_match = bool(artists and cluster[2] and artists & cluster[2])
    venue_match = (
        bool(venue_keys)
        and bool(cluster[0])
        and _venues_match(venue_keys, cluster[0])
    ) or group_key == cluster[1]
    city_match = str(event.get("city") or "") == str(other.get("city") or "")
    if not artists_match and not venue_match and not (
        city_match and title_score >= 1.0
    ):
        return None
    return (
        _DEDUPE_WEIGHTS["title"] * title_score
        + _DEDUPE_WEIGHTS["artists"] * (1.0 if artists_match else 0.0)
        + _DEDUPE_WEIGHTS["dates"]
        + _DEDUPE_WEIGHTS["venue"] * (1.0 if venue_match else 0.0)
        + _DEDUPE_WEIGHTS["city"] * (1.0 if city_match else 0.0)
    )


def dedupe_same_artist(events, exclude_ids: set[int] | None = None):
    """Схлопывает дубли одной выставки (в т.ч. галерея + агрегатор).

    Правило: пересекаются даты и взвешенный скор совпадения не меньше
    _DEDUPE_THRESHOLD. Скор складывается из названия (_title_similarity),
    художника, пересечения дат, общей площадки (venue из адреса/названия
    галереи, в т.ч. разные source_id/группы вроде art_exhibitions_spb и
    molbertgallery2010) и города. Бинарного гейта площадки больше нет:
    название/художник/даты могут дать дубль и без общей площадки, а
    площадка лишь добавляет вес. Защита от ложных: название без
    художника и без общей площадки — дубль только при точном названии и
    том же городе.
    Оставляем событие с приоритетом serving._duplicate_priority (галерея
    важнее агрегатора, сайт, наличие end_date, свежесть). Вся группа
    дублей скрывается, если какой-то её участник скрыт/в exclude.
    """
    exclude_ids = exclude_ids or set()
    ordered = sorted(events, key=_duplicate_priority, reverse=True)
    # [venue_keys, group_key, artists, date_range, event, hidden]
    kept: list[list] = []
    for event in ordered:
        venue_keys = _venue_keys(event)
        group_key = _source_group_key(event)
        artists = _artist_name_keys(event.get("title"))
        date_range = _date_range(event)
        is_hidden = bool(event.get("_hidden")) or (
            int(event["id"]) in exclude_ids
        )
        matched = None
        if date_range is not None:
            for cluster in kept:
                other_range = cluster[3]
                if other_range is None:
                    continue
                if not (
                    date_range[0] <= other_range[1]
                    and other_range[0] <= date_range[1]
                ):
                    continue
                score = _pair_duplicate_score(
                    event, artists, cluster, venue_keys, group_key
                )
                if score is not None and score >= _DEDUPE_THRESHOLD:
                    matched = cluster
                    break
        if matched is not None:
            matched[5] = matched[5] or is_hidden
            continue
        kept.append(
            [venue_keys, group_key, artists, date_range, event, is_hidden]
        )
    result = []
    for cluster in kept:
        event = cluster[4]
        if cluster[5]:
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


def _is_meaningful_click(row) -> bool:
    """Click по «пустой» карточке (без картинки и короткого описания)
    считаем шумным и в профиль не включаем."""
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
    return bool(has_image or summary_len >= CLICK_MIN_SUMMARY_LEN)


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


def _is_owner(user_id) -> bool:
    """Владелец бота (config.OWNER_VK_ID), без хардкода.

    OWNER_VK_ID=0 (не задан) → правило выключено; None/garbage/uid=0 и
    синтетические id владельцем не считаются.
    """
    if OWNER_USER_ID <= 0:
        return False
    try:
        return int(user_id or 0) == OWNER_USER_ID
    except (TypeError, ValueError):
        return False


def _split_owner_skipped_block(
    events: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Делит отсортированную ленту на (не-skip, skip) для владельца.

    Список уже отсортирован _feed_sort_key, поэтому обе части сохраняют
    обычный порядок ранжирования. Skip-карточки не смешиваются с
    рекомендациями: они идут отдельным блоком строго после основной
    ленты. Каждой карточке проставляется is_skipped для показа пометки.
    """
    non_skipped: list[dict] = []
    skipped: list[dict] = []
    for event in events:
        if event.get("feed_bucket") == FEED_BUCKET_SKIPPED:
            event["is_skipped"] = True
            skipped.append(event)
        else:
            event["is_skipped"] = False
            non_skipped.append(event)
    return non_skipped, skipped


def _load_positive_profile(user_id: int):
    """Взвешенный профиль similarity: экспертные like + действия пользователя.

    Формула (отдельно для text embedding и CLIP image_embedding):
        profile = EXPERT_LIKE_WEIGHT * mean(expert_likes)
                + MY_LIKE_WEIGHT * mean(my_likes)
                - MY_SKIP_WEIGHT * mean(my_skips)
                + MY_CLICK_WEIGHT * mean(my_clicks)

    Экспертные like — user_id=EXPERT_USER_ID, action='like',
    source='vk_recs_bot', is_synthetic=FALSE. Личные like/skip/click —
    действия user_id из PROFILE_SOURCE (vk_bot) для реальных пользователей
    и из SYNTHETIC_SOURCE (is_synthetic=TRUE) для синтетических. Веса
    применяются к средним каждого сигнала; view в профиль не входит,
    шумные click отбрасываются, события expert_status='rejected'
    исключаются из всех сигналов.
    Возвращает (has_profile, text_profile, image_profile, profile_tags,
    profile_weights, profile_counts).
    """
    synthetic = _is_synthetic_user(user_id)
    profile_source = SYNTHETIC_SOURCE if synthetic else PROFILE_SOURCE
    weights = _profile_weights()
    counts = {signal: 0 for signal in PROFILE_SIGNAL_ORDER}
    text_sums = {signal: None for signal in PROFILE_SIGNAL_ORDER}
    text_counts = {signal: 0 for signal in PROFILE_SIGNAL_ORDER}
    image_sums = {signal: None for signal in PROFILE_SIGNAL_ORDER}
    image_counts = {signal: 0 for signal in PROFILE_SIGNAL_ORDER}
    tag_weights: dict[str, float] = {}

    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT ui.user_id, ui.action, ui.source AS action_source,
                       ui.meta,
                       e.embedding AS text_vec,
                       e.image_embedding AS image_vec,
                       e.image_url, e.summary, e.category, e.llm_genre
                FROM user_interactions ui
                JOIN events e ON e.id = ui.event_id
                WHERE (e.expert_status IS NULL
                       OR e.expert_status <> 'rejected')
                  AND (
                      (ui.user_id = :expert_id
                       AND ui.action = 'like'
                       AND ui.source = 'vk_recs_bot'
                       AND ui.is_synthetic = FALSE)
                      OR
                      (ui.user_id = :user_id
                       AND ui.action IN ('like', 'click', 'skip')
                       AND ui.source = :profile_source
                       AND ui.is_synthetic = :is_synthetic)
                  )
            """),
            {
                "user_id": int(user_id),
                "expert_id": int(EXPERT_USER_ID),
                "profile_source": profile_source,
                "is_synthetic": synthetic,
            },
        ).mappings().all()

    for row in rows:
        is_expert = (
            int(row["user_id"]) == int(EXPERT_USER_ID)
            and row["action"] == "like"
            and row["action_source"] == "vk_recs_bot"
        )
        if is_expert:
            signal = PROFILE_SIGNAL_EXPERT_LIKE
        else:
            action = row["action"]
            if action == "like":
                signal = PROFILE_SIGNAL_MY_LIKE
            elif action == "skip":
                signal = PROFILE_SIGNAL_MY_SKIP
            elif action == "click":
                if not _is_meaningful_click(row):
                    continue
                signal = PROFILE_SIGNAL_MY_CLICK
            else:
                continue

        counts[signal] += 1
        weight = weights[signal]
        if weight > 0:
            for tag in _event_tags(
                row.get("category"), row.get("llm_genre")
            ):
                tag_weights[tag] = tag_weights.get(tag, 0.0) + weight

        text_vec = _as_vector(row["text_vec"])
        if text_vec is not None:
            arr = np.asarray(text_vec, dtype=float)
            if text_sums[signal] is None:
                text_sums[signal] = arr
            else:
                text_sums[signal] = text_sums[signal] + arr
            text_counts[signal] += 1
        image_vec = _as_vector(row["image_vec"])
        if image_vec is not None:
            arr = np.asarray(image_vec, dtype=float)
            if image_sums[signal] is None:
                image_sums[signal] = arr
            else:
                image_sums[signal] = image_sums[signal] + arr
            image_counts[signal] += 1

    def _combine(sums, vec_counts):
        profile = None
        for signal in PROFILE_SIGNAL_ORDER:
            n = vec_counts[signal]
            if n <= 0 or sums[signal] is None:
                continue
            mean = sums[signal] / n
            contribution = mean * weights[signal]
            profile = (
                contribution if profile is None else profile + contribution
            )
        if profile is None:
            return None
        if float(np.linalg.norm(profile)) <= 1e-12:
            return None
        return profile.tolist()

    text_profile = _combine(text_sums, text_counts)
    image_profile = _combine(image_sums, image_counts)
    has_profile = text_profile is not None or image_profile is not None
    return (
        has_profile,
        text_profile,
        image_profile,
        tag_weights,
        weights,
        counts,
    )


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
    view_cooldown_days: float = FEED_VIEW_COOLDOWN_DAYS,
) -> str:
    """Класс события для единственной ленты (см. _BUCKET_TIER).

    Учитывается последнее из like/skip (если есть оба — побеждает более
    свежее). view/click без like/skip на время cooldown помечают событие
    как seen (для explain/meta; из ленты не исключается и над similarity
    не поднимается).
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
    feed_bucket: str | None = None,
    profile_weights: dict[str, float] | None = None,
    profile_counts: dict[str, int] | None = None,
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
    raw_llm_event_type = str(event.get("llm_event_type") or "").strip() or None
    weights = dict(profile_weights or _profile_weights())
    counts = {
        signal: int((profile_counts or {}).get(signal, 0))
        for signal in PROFILE_SIGNAL_ORDER
    }
    try:
        expert_skip_penalty = float(
            event.get("expert_skip_penalty") or 0.0
        )
    except (TypeError, ValueError):
        expert_skip_penalty = 0.0
    result = {
        "mode": mode,
        "score": score,
        "similarity": similarity_val,
        "expert_skip_penalty": round(expert_skip_penalty, 4),
        "profile_weights": weights,
        "profile_counts": counts,
        "event_type": event_type,
        "llm_event_type": raw_llm_event_type,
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
    if feed_bucket is not None:
        result["feed_bucket"] = feed_bucket
    if ranker_score is not None:
        result["ranker_score"] = ranker_score
    return result


def _load_expert_skipped_event_ids(
    expert_id: int = EXPERT_USER_ID,
) -> set[int]:
    """event_id, которые эксперт пометил skip в vk_recs_bot.

    Это мягкий негативный сигнал (не rejected): события остаются в ленте,
    но получают штраф EXPERT_SKIP_PENALTY к similarity-рангу.
    """
    try:
        with engine.connect() as conn:
            return {
                int(row[0])
                for row in conn.execute(
                    text("""
                        SELECT DISTINCT event_id
                        FROM user_interactions
                        WHERE user_id = :expert_id
                          AND action = 'skip'
                          AND source = 'vk_recs_bot'
                          AND is_synthetic = FALSE
                    """),
                    {"expert_id": int(expert_id)},
                ).all()
            }
    except SQLAlchemyError as e:
        print(f"feed: не удалось прочитать экспертные skip: {e}")
        return set()


def _annotate_expert_skip_penalty(events) -> None:
    """Проставляет event['expert_skip_penalty'] по экспертным skip."""
    skipped_ids = _load_expert_skipped_event_ids(EXPERT_USER_ID)
    penalty = float(EXPERT_SKIP_PENALTY)
    for event in events:
        try:
            event_id = int(event["id"])
        except (KeyError, TypeError, ValueError):
            event["expert_skip_penalty"] = 0.0
            continue
        event["expert_skip_penalty"] = (
            penalty if event_id in skipped_ids else 0.0
        )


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


def _annotate_and_filter_event_types(
    events,
    filter_stats: dict[str, int] | None = None,
):
    """Проставляет event_type и убирает из ленты open call/ярмарки/акции/«другое»."""
    result = []
    for event in events:
        event_type = classify_event_type(event)
        event["event_type"] = event_type
        if event_type in EXCLUDED_FEED_EVENT_TYPES:
            continue
        if event_type == OTHER_EVENT_TYPE:
            if filter_stats is not None:
                filter_stats["excluded_by_other"] += 1
            continue
        result.append(event)
    return result


def _new_filter_stats() -> dict[str, int]:
    return {
        "excluded_by_content_type": 0,
        "excluded_by_is_single_event": 0,
        "excluded_by_safety_net": 0,
        "excluded_by_far_future": 0,
        "excluded_by_other": 0,
    }


def _filter_feed_content(
    events,
    filter_stats: dict[str, int] | None = None,
):
    """Оставляет в ленте только одиночные event-посты.

    Жёстко исключает content_type <> 'event', is_single_event=false и
    старые NULL по safety-net паттернам; считает причины в filter_stats.
    """
    result = []
    for event in events:
        reason = feed_content_filter_reason(event)
        if reason is not None:
            if filter_stats is not None:
                filter_stats[reason] = filter_stats.get(reason, 0) + 1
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
    """0 — выставки, 1 — пониженные не-выставочные и «другое».

    «Другое» понижается независимо от источника метки: явный
    llm_event_type='другое' (например, анонсы/новости/сборные посты) и
    fallback-«другое» при llm_event_type IS NULL. В топе остаются только
    выставки; лекции, концерты, фестивали и прочее — ниже.
    """
    event_type = event.get("event_type")
    if (
        event_type in NON_EXHIBITION_EVENT_TYPES
        or event_type == OTHER_EVENT_TYPE
    ):
        return 1
    return 0


def _fetch_candidates(
    user_id: int,
    text_profile,
    image_profile,
    exclude_ids: set[int],
    city: str,
    expert_id: int = EXPERT_USER_ID,
    filter_stats: dict[str, int] | None = None,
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
               e.content_type, e.is_single_event,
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
              COALESCE(e.end_date, e.image_end_date) IS NULL
              OR COALESCE(e.end_date, e.image_end_date)
                  <= COALESCE(e.start_date, e.image_start_date)
                     + INTERVAL '2 years'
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

    events = _filter_feed_content(events, filter_stats)
    events = [
        event
        for event in events
        if not _is_llm_garbage(event) and _is_dated_vk_post(event)
    ]
    # Тип события: open call/ярмарки/акции и «другое» убираем из ленты
    # при любом limit, остальные не-выставочные (лекции, фестивали,
    # мастер-классы...) понижаем.
    events = _annotate_and_filter_event_types(events, filter_stats)
    # Те же ступени дедупликации, что и в serving.get_actual_events(),
    # плюс fuzzy-схлопывание одной выставки одного художника в галерее.
    # Дедуп считаем по всему пулу без учёта exclude_set, а затем убираем
    # ровно исключённые id: иначе взаимодействие с одним дублем скрывало
    # бы всю группу и очередь «Далее» обрывалась бы раньше конца пула.
    # exclude_set у ленты обычно пуст (действия применяются приоритетом
    # like/понижением и фильтром skip), используется для exclude_ids.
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
    кандидатов по CatBoost-score (признаки v5: is_contemporary, is_spb,
    days_to_start_at_cutoff, similarity; старые v1/v2/v3/v4 — по
    feature_names_ модели).
    При любой ошибке (флаг выключен, нет модели/реестра,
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
            scores = predictor.predict_batch(
                events, similarities=similarities, today=today
            )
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
    filter_stats: dict[str, int] | None = None,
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
                   e.content_type, e.is_single_event,
                   NULL::double precision AS similarity,
                   0 AS expert_likes
            FROM events e
            WHERE e.id IN ({placeholders})
              AND e.embedding IS NOT NULL
              AND (e.expert_status IS NULL OR e.expert_status <> 'rejected')
              AND {ACTUAL_POOL_SQL}
              AND (
                  COALESCE(e.end_date, e.image_end_date) IS NULL
                  OR COALESCE(e.end_date, e.image_end_date)
                      <= COALESCE(e.start_date, e.image_start_date)
                         + INTERVAL '2 years'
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
        rows = _filter_feed_content(rows, filter_stats)
        rows = [
            row
            for row in rows
            if not _is_llm_garbage(row) and _is_dated_vk_post(row)
        ]
        rows = _annotate_and_filter_event_types(rows, filter_stats)
        for row in rows:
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


def get_feed(
    user_id: int,
    limit: int = 5,
    exclude_ids=(),
    city: str = DEFAULT_CITY,
    include_seen: bool = False,
) -> dict:
    """Единственная лента: весь актуальный пул минус skip.

    limit=None — вернуть весь отсортированный пул (бот кэширует его в
    сессионную очередь и листает «➡️ Далее»/«Показать ещё» без повторов
    до конца; «🔄 Обновить» пересчитывает ленту заново с топ-1).

    Порядок:
      * similarity (или ранжирование cold-start) — главный порядок;
        новые не получают искусственный приоритет и не выше релевантных;
      * view/click не исключаются и не поднимаются над similarity;
      * like — не исключается, показывается внизу ленты;
      * skip — исключён из ленты; если пропущено всё и пул иначе был бы
        пуст — события возвращаются как fallback, чтобы лента не была «0»;
        исключение: владелец бота (config.OWNER_VK_ID) — его skip-карточки
        не исключаются и не смешиваются с рекомендациями: они идут
        отдельным блоком строго после всей основной ленты, с полем
        is_skipped=True (см. _split_owner_skipped_block и skipped_count
        в ответе); остальным пользователям поведение не меняется;
      * не-выставочные (лекция/концерт/фестиваль/...) понижаются ниже
        выставок;
      * «другое» (явная LLM-метка или fallback, включая анонсы/новости)
        исключается при любом limit;
      * экспертный skip (<EXPERT_VK_ID>, vk_recs_bot) не исключается, а мягко
        понижается на EXPERT_SKIP_PENALTY (0.25) к similarity-рангу;
      * open_call/ярмарка/акция исключаются (в т.ч. fallback при NULL).

    include_seen оставлен для совместимости сигнатуры; лента всегда
    строится по всему пулу (действия не исключают, кроме skip).
    """
    exclude = set()
    exclude.update(int(i) for i in exclude_ids)

    (
        has_profile,
        text_profile,
        image_profile,
        profile_tags,
        profile_weights,
        profile_counts,
    ) = _load_positive_profile(user_id)
    if not has_profile or (
        text_profile is None and image_profile is None
    ):
        text_profile = None
        image_profile = None

    filter_stats = _new_filter_stats()
    mode, events = _fetch_candidates(
        user_id,
        text_profile,
        image_profile,
        exclude,
        city=city,
        filter_stats=filter_stats,
    )
    events = _merge_collaborative_candidates(
        events,
        user_id,
        exclude,
        city,
        filter_stats=filter_stats,
    )
    _annotate_expert_skip_penalty(events)
    events = rank_candidates(
        events,
        mode,
        user_id=user_id,
        profile_tags=profile_tags,
        city=city,
    )
    events = _demote_non_exhibition(events)
    user_tags = get_user_tags(user_id)
    action_states = _load_user_action_states(user_id)
    for event in events:
        actions = action_states.get(int(event["id"]))
        event["feed_bucket"] = _classify_feed_bucket(actions)
        event["interest_tags"] = (
            match_event_tags(event, user_tags) if user_tags else []
        )
    # Стабильная сортировка: like внизу, внутри групп similarity — главная
    # (порядок rank_candidates сохраняется), не-выставки понижены; экспертный
    # skip мягко понижает similarity на EXPERT_SKIP_PENALTY (не исключает и
    # не отправляет навсегда вниз), интересы — tie-break; мой skip
    # отбрасывается ниже.
    rank_index = {id(event): idx for idx, event in enumerate(events)}

    def _feed_sort_key(event):
        similarity = event.get("similarity")
        try:
            penalty = float(event.get("expert_skip_penalty") or 0.0)
        except (TypeError, ValueError):
            penalty = 0.0
        if similarity is not None:
            relevance = penalty - float(similarity)
        else:
            relevance = penalty
        return (
            _BUCKET_TIER.get(event.get("feed_bucket"), 0),
            _event_type_rank(event),
            relevance,
            -len(event.get("interest_tags") or []),
            rank_index.get(id(event), 0),
        )

    events.sort(key=_feed_sort_key)
    # Владелец бота (config.OWNER_VK_ID): skip-карточки не исключаются и не
    # смешиваются с рекомендациями — они отдаются отдельным блоком строго
    # после всей основной ленты (после like). Граница явная: skipped_count
    # в ответе и is_skipped=True на карточках блока.
    # Для всех остальных поведение прежнее: skip исключается, с fallback на
    # весь пул, если пропущено всё.
    skipped_count = 0
    if _is_owner(user_id):
        non_skipped, skipped = _split_owner_skipped_block(events)
        events = non_skipped + skipped
        skipped_count = len(skipped)
    else:
        active_events = [
            event
            for event in events
            if event.get("feed_bucket") != FEED_BUCKET_SKIPPED
        ]
        if not active_events and events:
            # Пропущено всё — не отдаём пустую ленту, возвращаем весь пул
            # (skip-события внизу).
            active_events = events
        events = active_events

    top_events = events if limit is None else events[: max(int(limit), 0)]
    if any(filter_stats.values()):
        print(
            "feed: исключено — content_type!=event: "
            f"{filter_stats['excluded_by_content_type']}, "
            "is_single_event=false: "
            f"{filter_stats['excluded_by_is_single_event']}, "
            f"safety-net(NULL): {filter_stats['excluded_by_safety_net']}, "
            f"анонс>+{FEED_EVENT_HORIZON_DAYS}д: "
            f"{filter_stats['excluded_by_far_future']}, "
            "«другое»: "
            f"{filter_stats['excluded_by_other']}",
            flush=True,
        )
    for event in top_events:
        event["explain"] = _build_explanation(
            event,
            mode,
            profile_tags,
            city,
            user_tags=user_tags,
            feed_bucket=event.get("feed_bucket"),
            profile_weights=profile_weights,
            profile_counts=profile_counts,
        )
    return {
        "mode": mode,
        "events": top_events,
        "total_candidates": len(events),
        # Граница основной ленты и skip-блока владельца: skip-карточки
        # идут последними, их ровно skipped_count (для остальных — 0).
        "skipped_count": skipped_count,
        "filter_stats": filter_stats,
    }


def explain_event(
    user_id: int,
    event_id: int,
    city: str = DEFAULT_CITY,
) -> dict | None:
    """Причины показа события для «🔍 Почему?» (пересчёт без состояния)."""
    (
        has_profile,
        text_profile,
        image_profile,
        profile_tags,
        profile_weights,
        profile_counts,
    ) = _load_positive_profile(user_id)
    if not has_profile or (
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
    _annotate_expert_skip_penalty([event])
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
        feed_bucket=feed_bucket,
        profile_weights=profile_weights,
        profile_counts=profile_counts,
    )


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
