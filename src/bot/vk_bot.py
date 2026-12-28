"""VK-бот выдачи: персональные карточки выставок по одной штуке.

Основной бот сообщества (VK_GROUP_TOKEN), чтобы не конфликтовать
с ботом-разметчиком (src/bot/vk_recs_bot.py).

Выдача строится в src/ranking/feed.py::get_feed():
  * cold-start — популярность у эксперта + дата начала;
  * content-based — средний text/CLIP-профиль по click/like пользователя.
Действия пользователя (click/like/skip) пишутся в user_interactions
с source='vk_bot'.
"""

import asyncio
import io
import os
import random
import re
import time
from collections import defaultdict
from datetime import date, datetime

import aiohttp
import requests
from dotenv import load_dotenv
from vkbottle import (
    Callback,
    GroupEventType,
    Keyboard,
    KeyboardButtonColor,
    OpenLink,
    Text,
)
from vkbottle.bot import Bot, Message, MessageEvent

from config import ADMIN_USER_IDS
from src.favorites import (
    FAVORITES_PAGE_SIZE,
    clear_favorites,
    count_favorites,
    is_past_event,
    list_favorites,
    remove_favorite,
    toggle_favorite,
)
from src.feedback import log_interaction
from src.user_tags import (
    TAG_OPTIONS,
    clear_user_tags,
    get_user_tags,
    normalize_tag,
    set_user_tags,
)
from src.ranking.feed import (
    FEED_TYPE_FOR_YOU,
    FEED_TYPE_NEW,
    LIKED_PAGE_SIZE,
    count_liked_events,
    explain_event,
    get_event_announce,
    get_feed,
    list_history_events,
    list_liked_events,
    save_photo_attachment,
)
from src.ranking.serving import gallery_name

load_dotenv()
TOKEN = os.getenv("VK_GROUP_TOKEN")
if not TOKEN:
    raise ValueError(
        "Не задан VK_GROUP_TOKEN в .env "
        "(токен сообщества для бота выдачи)"
    )

bot = Bot(token=TOKEN)

SOURCE = "vk_bot"
TITLE_MAX_LEN = 120

# Сколько ждём фото (скачивание + загрузка в VK) в рамках показа карточки.
# Не успели — отправляем карточку без фото, загрузка продолжается в фоне
# и при успехе заполняет кэш events.vk_photo_attachment.
PHOTO_TIMEOUT = 2.5

# peer_id -> {"shown": set[int], "lock": asyncio.Lock}
user_state: dict[int, dict] = {}

# Несохранённый выбор в меню «⚙️ Интересы»: user_id -> set тегов.
tag_menu_selection: dict[int, set[str]] = {}

# Дедупликация входящих: peer_id -> {message_id: timestamp}
_processed_messages: dict[int, dict[int, float]] = defaultdict(dict)
_PROCESSED_TTL = 600

# Защита от повторной обработки одного входящего события (VK может
# переотправить message_event после сетевого сбоя polling, а старые
# сообщения/кнопки — прийти ещё раз). Ключ — уникальный id события VK
# или сообщения, а не только действие, поэтому TTL можно держать долгим.
_recent_actions: dict[tuple, float] = {}
_ACTION_DEDUP_TTL = 600.0

# URL картинки -> готовый attachment ("photo-123_456")
_photo_cache: dict[str, str] = {}

# Фоновые загрузки фото, не успевшие уложиться в PHOTO_TIMEOUT.
_bg_tasks: set[asyncio.Task] = set()


def _track_bg_task(task: asyncio.Task) -> None:
    _bg_tasks.add(task)

    def _done(done: asyncio.Task) -> None:
        _bg_tasks.discard(done)
        if done.cancelled():
            return
        exc = done.exception()
        if exc is not None:
            print(
                f"vk_bot: ошибка фоновой загрузки фото "
                f"[{type(exc).__name__}]: {exc}",
                flush=True,
            )

    task.add_done_callback(_done)


def _rand_id() -> int:
    return random.randint(1, 2**31 - 1)


def _cleanup_processed(peer_id: int) -> None:
    now = time.time()
    bucket = _processed_messages.get(peer_id)
    if not bucket:
        return
    expired = [mid for mid, ts in bucket.items() if now - ts > _PROCESSED_TTL]
    for mid in expired:
        bucket.pop(mid, None)
    if not bucket:
        _processed_messages.pop(peer_id, None)


def _is_duplicate(message: Message) -> bool:
    _cleanup_processed(message.peer_id)
    bucket = _processed_messages[message.peer_id]
    if message.id in bucket:
        return True
    bucket[message.id] = time.time()
    return False


def _action_identity(target, action: str, payload: dict) -> tuple:
    """Уникальный ключ входящего события: event_id callback-события VK,
    id сообщения или (для синтетических объектов) действие + payload."""
    vk_event_id = getattr(target, "event_id", None)
    if vk_event_id is not None:
        # У callback-событий VK event_id — hex-строка, не int.
        return ("event", str(vk_event_id))
    message_id = getattr(target, "id", None)
    if message_id is not None:
        return ("message", str(message_id))
    return (
        "action",
        _peer_id_of(target),
        _user_id_of(target),
        str(action),
        payload.get("event_id"),
    )


def _is_duplicate_action(target, action: str, payload: dict) -> bool:
    """Не даёт обработать одно и то же событие/нажатие повторно."""
    now = time.time()
    key = _action_identity(target, action, payload)
    for old_key, ts in list(_recent_actions.items()):
        if now - ts > _ACTION_DEDUP_TTL:
            _recent_actions.pop(old_key, None)
    last = _recent_actions.get(key)
    if last is not None:
        print(
            f"vk_bot: пропуск повторного события {key} "
            f"(через {now - last:.2f} с)",
            flush=True,
        )
        return True
    _recent_actions[key] = now
    return False


def _payload_of(message) -> dict:
    payload = getattr(message, "payload", None)
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str) and payload:
        try:
            import json

            return json.loads(payload)
        except Exception:
            return {}
    return {}


def _peer_id_of(target) -> int:
    return int(getattr(target, "peer_id", 0) or 0)


def _user_id_of(target) -> int:
    value = getattr(target, "from_id", None)
    if value is None:
        value = getattr(target, "user_id", 0)
    return int(value or 0)


def _get_state(peer_id: int) -> dict:
    state = user_state.get(peer_id)
    if state is None:
        state = {
            "shown": set(),
            # сессионная очередь (весь отсортированный пул), исключения и
            # кэш объяснений показа
            "queue": [],
            "queue_initialized": False,
            "exclude_ids": set(),
            "lock": asyncio.Lock(),
            # event_id -> объяснение/метрики показа (для логов и «Почему?»)
            "event_meta": {},
            "last_event_id": None,
            "last_refresh_at": None,
            # Текущий тип ленты для «Показать ещё»/«Далее»: for_you или new.
            "feed_type": FEED_TYPE_FOR_YOU,
            "fallback_notified": False,
        }
        user_state[peer_id] = state
    return state


def _reset_feed_state(state: dict) -> None:
    """Полный сброс сессионной выдачи при смене ленты/«🔄 Обновить».

    Сбрасываются очередь, показанные id, exclude_ids и кэш метрик показа:
    следующая карточка строится заново по ранжированию «Для вас»/«Новое»
    (неоценённые выше, like/view/click не теряются, skip по cooldown).
    """
    state["shown"] = set()
    state["queue"] = []
    state["queue_initialized"] = False
    state["exclude_ids"] = set()
    state["event_meta"] = {}
    state["last_event_id"] = None
    state["fallback_notified"] = False


# --- Загрузка афиши в VK ---


def _prepare_photo(data: bytes, content_type: str = "") -> tuple[bytes, str]:
    """Приводит картинку к JPEG (макс. 1280 px), как в боте разметки."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB")
            img.thumbnail((1280, 1280))
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue(), "photo.jpg"
    except Exception as e:
        print(
            f"Pillow не обработал картинку ({content_type}, "
            f"{len(data)} байт): {e}"
        )
        return data, "photo.jpg"


def _optimized_image_url(image_url: str) -> str:
    """Просит у CDN VK превью до 1280 px вместо многомегабайтного оригинала."""
    return re.sub(
        r"([?&]cs=)(\d+)x(\d+)",
        lambda m: (
            f"{m.group(1)}1280x0"
            if int(m.group(2)) > 1280
            else m.group(0)
        ),
        image_url,
    )


async def upload_photo(
    peer_id: int, image_url: str, event_id: int | None = None
) -> str | None:
    """Скачивает картинку, загружает её в сообщения VK и кэширует attachment.

    Кэш: память (_photo_cache по image_url) + events.vk_photo_attachment
    (если передан event_id). При успехе сохраняет attachment в БД.
    """
    if not image_url:
        return None
    cached = _photo_cache.get(image_url)
    if cached:
        if event_id is not None:
            await asyncio.to_thread(
                save_photo_attachment, event_id, cached
            )
        return cached

    started = time.perf_counter()
    download_url = _optimized_image_url(image_url)
    last_error = None
    photo_data = None
    content_type = ""
    for attempt in range(1, 3):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(
                    download_url,
                    timeout=aiohttp.ClientTimeout(total=20),
                ) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    content_type = resp.headers.get("Content-Type", "")
                    photo_data = await resp.read()
            break
        except Exception as e:
            last_error = e
            if attempt < 2:
                await asyncio.sleep(0.5)

    if photo_data is None:
        print(
            f"Ошибка загрузки картинки [{type(last_error).__name__}]: "
            f"{last_error} | url={download_url}",
            flush=True,
        )
        return None

    downloaded = time.perf_counter()
    try:
        data, filename = await asyncio.to_thread(
            _prepare_photo, photo_data, content_type
        )
        attachment = await _upload_photo_to_vk(peer_id, data, filename)
        uploaded = time.perf_counter()
        _photo_cache[image_url] = attachment
        if event_id is not None:
            await asyncio.to_thread(
                save_photo_attachment, event_id, attachment
            )
        print(
            f"vk_bot: фото загружено event={event_id} "
            f"download={downloaded - started:.2f}s "
            f"upload={uploaded - downloaded:.2f}s "
            f"total={uploaded - started:.2f}s",
            flush=True,
        )
        return attachment
    except Exception as e:
        print(
            f"Ошибка выгрузки картинки в VK [{type(e).__name__}]: {e} "
            f"| url={download_url}",
            flush=True,
        )
        return None


def _post_photo_to_server(upload_url: str, data: bytes, filename: str) -> dict:
    """POST афиши на upload-сервер VK (requests: на Windows он стабильнее
    aiohttp именно для pu.vk.ru, который отвечает 405 на aiohttp-запрос)."""
    response = requests.post(
        upload_url,
        files={"photo": (filename, data, "image/jpeg")},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


async def _upload_photo_to_vk(
    peer_id: int, data: bytes, filename: str = "photo.jpg"
) -> str:
    server = await bot.api.request(
        "photos.getMessagesUploadServer",
        {"peer_id": int(peer_id)},
    )
    server_data = server["response"]
    uploaded = await asyncio.to_thread(
        _post_photo_to_server,
        server_data["upload_url"],
        data,
        filename,
    )
    saved = await bot.api.request(
        "photos.saveMessagesPhoto",
        {
            "photo": uploaded["photo"],
            "server": uploaded["server"],
            "hash": uploaded["hash"],
        },
    )
    photo = saved["response"][0]
    attachment = f"photo{photo['owner_id']}_{photo['id']}"
    access_key = photo.get("access_key")
    if access_key:
        attachment += f"_{access_key}"
    return attachment


# --- Форматирование карточек ---


def _as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def _fmt_card_day(value: date) -> str:
    return value.strftime("%d.%m.%Y")


def format_card_dates(event, today: date | None = None) -> str:
    """Даты карточки: «start — end» / «с start» / «до end»."""
    start = _as_date(event.get("start_date"))
    end = _as_date(event.get("end_date"))
    if start and end:
        return f"{_fmt_card_day(start)} — {_fmt_card_day(end)}"
    if start:
        return f"с {_fmt_card_day(start)}"
    if end:
        return f"до {_fmt_card_day(end)}"
    return ""


def _clean_title(title, max_len: int = TITLE_MAX_LEN) -> str:
    text = " ".join(str(title or "").split())
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "Без названия"


def _category_tags(category) -> str:
    if not category:
        return ""
    tags = []
    for part in str(category).replace(";", ",").replace("/", ",").split(","):
        tag = "_".join(part.strip().lower().split())
        if tag:
            tags.append(f"#{tag}")
    return " ".join(tags)


def format_card(event, today: date | None = None) -> str:
    """Карточка события в формате для сообщения VK."""
    lines = [f"🖼️ {_clean_title(event.get('title'))}"]

    place = gallery_name(event)
    address = str(event.get("address") or "").strip()
    if address:
        place = f"{place} — {address}"
    elif event.get("city"):
        place = f"{place}, {event['city']}"
    if place:
        lines.append(f"📍 {place}")

    dates = format_card_dates(event, today)
    if dates:
        lines.append(f"📅 {dates}")

    tags = _category_tags(event.get("category"))
    if tags:
        lines.append(f"🏷️ {tags}")
    return "\n".join(lines)


def format_explanation(meta: dict) -> str:
    """Текст ответа на «🔍 Почему?»: числовые причины показа события."""
    lines = ["🔍 Почему эта выставка?"]
    mode = meta.get("mode")
    if mode == "content_based":
        lines.append("Режим: подбор по вашему профилю (лайки/клики)")
        similarity = meta.get("similarity")
        if similarity is not None:
            lines.append(
                f"Сходство с профилем (cosine): {float(similarity):.4f}"
            )
        else:
            lines.append("Сходство с профилем: нет данных")
    else:
        lines.append("Режим: холодный старт (лайков/кликов пока нет)")
        days_to_start = meta.get("days_to_start")
        start_date = meta.get("start_date") or "не указана"
        if days_to_start is None:
            lines.append(f"Дата начала: {start_date}")
        elif days_to_start > 0:
            lines.append(
                f"Дата начала: {start_date} (через {days_to_start} дн.)"
            )
        elif days_to_start == 0:
            lines.append(f"Дата начала: {start_date} (сегодня)")
        else:
            lines.append(
                f"Дата начала: {start_date} "
                f"({abs(days_to_start)} дн. назад)"
            )

    city = meta.get("city") or "не указан"
    city_match = bool(meta.get("city_match"))
    lines.append(
        f"Город: {city} ({'совпадает' if city_match else 'не совпадает'})"
    )

    days_left = meta.get("days_left")
    end_date = meta.get("end_date")
    if days_left is None:
        lines.append("Окончание: не указано (считаем +1 месяц)")
    elif days_left >= 0:
        lines.append(
            f"До окончания: {days_left} дн. (до {end_date})"
        )
    else:
        lines.append(f"Окончание: {end_date} (уже прошло)")

    lines.append(
        f"Популярность у эксперта: {int(meta.get('expert_likes') or 0)} ❤️"
    )

    matched = meta.get("matched_tags") or []
    tags = meta.get("tags") or []
    if matched:
        lines.append(f"Совпавшие теги: {', '.join(matched)}")
    elif tags:
        lines.append(
            f"Теги события: {', '.join(tags)} "
            f"(совпадений с профилем нет)"
        )
    else:
        lines.append("Теги: нет")
    user_tags = meta.get("user_tags") or []
    matched_interests = meta.get("matched_user_tags") or []
    if user_tags:
        lines.append(
            "Ваши интересы: "
            + ", ".join(f"#{tag}" for tag in user_tags)
        )
        if matched_interests:
            lines.append(
                "Совпали интересы: "
                + ", ".join(f"#{tag}" for tag in matched_interests)
            )
        else:
            lines.append("Совпадений с интересами нет")
    feed_type = meta.get("feed_type")
    feed_bucket = meta.get("feed_bucket")
    if feed_type or feed_bucket:
        feed_labels = {
            "for_you": "Для вас",
            "new": "Новое",
            "legacy": "Лента",
        }
        bucket_labels = {
            "new": "неоценённое (высокий приоритет)",
            "seen": "просмотрено/клик (понижено, cooldown)",
            "liked": "вы поставили ❤️ (повтор ниже неоценённых)",
            "skipped": "пропущено ранее (в самом низу)",
            "skipped_recent": "пропущено недавно (только fallback)",
        }
        feed_line = feed_labels.get(feed_type, feed_type or "")
        if feed_bucket:
            bucket_line = bucket_labels.get(feed_bucket, feed_bucket)
            feed_line = (
                f"{feed_line} · {bucket_line}" if feed_line else bucket_line
            )
        if feed_line:
            lines.append(f"Лента: {feed_line}")
    lines.append(f"Ранкер: {meta.get('model_version') or 'baseline'}")
    event_type = meta.get("event_type")
    if event_type:
        lines.append(f"Тип события: {event_type}")
    llm_genre = meta.get("llm_genre")
    if llm_genre:
        lines.append(f"Жанр: {llm_genre}")
    return "\n".join(lines)


def _is_admin(user_id: int | None) -> bool:
    try:
        return int(user_id or 0) in ADMIN_USER_IDS
    except (TypeError, ValueError):
        return False


def _card_keyboard(event_id: int, user_id: int | None = None) -> str:
    # В inline-клавиатуре VK допустимы только callback/open_link-кнопки
    # и 4 встроенных цвета: PRIMARY (синий), POSITIVE (зелёный),
    # NEGATIVE (красный), SECONDARY (серый).
    keyboard = Keyboard(one_time=False, inline=True)
    keyboard.add(
        Callback(
            "🔗 Анонс",
            payload={"action": "click", "event_id": event_id},
        ),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.add(
        Callback(
            "❤️",
            payload={"action": "like", "event_id": event_id},
        ),
        color=KeyboardButtonColor.POSITIVE,
    )
    keyboard.add(
        Callback(
            "👎",
            payload={"action": "skip", "event_id": event_id},
        ),
        color=KeyboardButtonColor.NEGATIVE,
    )
    keyboard.row()
    keyboard.add(
        Callback(
            "⭐",
            payload={"action": "favorite", "event_id": event_id},
        ),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.add(
        Callback("➡️ Далее", payload={"action": "next"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Callback("🔄", payload={"action": "refresh"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    # Служебная кнопка «?» (объяснение показа) — только для админа;
    # текстовая команда «Почему»/«/why» доступна всем.
    if _is_admin(user_id):
        keyboard.add(
            Callback(
                "?",
                payload={"action": "why", "event_id": event_id},
            ),
            color=KeyboardButtonColor.SECONDARY,
        )
    return keyboard.get_json()


def _refresh_keyboard() -> str:
    keyboard = Keyboard(one_time=False, inline=True)
    keyboard.add(
        Callback("🔄 Обновить", payload={"action": "refresh"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Callback("⭐ Избранное", payload={"action": "favorites"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    return keyboard.get_json()


def _reply_keyboard() -> str:
    """Постоянная нижняя reply-клавиатура vk_bot.

    Ряд 1: Показать ещё / Для вас / 🆕 Новое.
    Ряд 2: ⭐ Избранное / ❤️ Понравившиеся / ⚙️ Интересы.
    «🔄 Обновить» остаётся только inline в карточке/под лентой.
    """
    keyboard = Keyboard(one_time=False, inline=False)
    keyboard.add(
        Text("Показать ещё", payload={"action": "more"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Text("Для вас", payload={"action": "for_you"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Text("🆕 Новое", payload={"action": "new"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.row()
    keyboard.add(
        Text("⭐ Избранное", payload={"action": "favorites"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.add(
        Text("❤️ Понравившиеся", payload={"action": "liked"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.add(
        Text("⚙️ Интересы", payload={"action": "tags"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    return keyboard.get_json()


def _favorites_empty_keyboard() -> str:
    keyboard = Keyboard(one_time=False, inline=True)
    keyboard.add(
        Callback(
            "🎨 Актуальные выставки",
            payload={"action": "show"},
        ),
        color=KeyboardButtonColor.PRIMARY,
    )
    return keyboard.get_json()


def format_favorites_item(
    event: dict, index: int, today: date | None = None
) -> str:
    """Одна строка списка избранного (без фото): место, даты, ссылка."""
    lines = [f"{index}. 🖼️ {_clean_title(event.get('title'))}"]
    place = gallery_name(event)
    address = str(event.get("address") or "").strip()
    if address:
        place = f"{place} — {address}"
    elif event.get("city"):
        place = f"{place}, {event['city']}"
    if place:
        lines.append(f"📍 {place}")

    dates = format_card_dates(event, today)
    if is_past_event(event, today):
        dates = f"{dates} (прошло)" if dates else "прошло"
    if dates:
        lines.append(f"📅 {dates}")

    url = str(event.get("url") or "").strip()
    lines.append(f"🔗 {url}" if url else "🔗 Ссылка недоступна")
    return "\n".join(lines)


def format_favorites_page(
    items: list[dict],
    offset: int = 0,
    total: int | None = None,
    today: date | None = None,
) -> str:
    """Текст страницы «Моего избранного» (без фотографий)."""
    total = len(items) if total is None else total
    page = offset // FAVORITES_PAGE_SIZE + 1
    blocks = [f"⭐ Избранное ({total}) · стр. {page}"]
    for idx, item in enumerate(items, start=offset + 1):
        blocks.append(format_favorites_item(item, idx, today))
    return "\n\n".join(blocks)


def _favorites_keyboard(
    items: list[dict],
    offset: int,
    has_more: bool,
    total: int,
) -> str:
    """Inline-кнопки страницы избранного: удалить / ссылка / ещё / очистить."""
    keyboard = Keyboard(one_time=False, inline=True)
    for idx, item in enumerate(items, start=offset + 1):
        event_id = int(item.get("event_id") or item.get("id"))
        keyboard.add(
            Callback(
                f"🗑 Убрать {idx}",
                payload={
                    "action": "favorite_remove",
                    "event_id": event_id,
                    "offset": offset,
                },
            ),
            color=KeyboardButtonColor.NEGATIVE,
        )
        url = str(item.get("url") or "").strip()
        if url:
            keyboard.add(OpenLink(url, "🔗 Подробнее"))
        keyboard.row()
    if has_more:
        keyboard.add(
            Callback(
                "⬇️ Показать ещё",
                payload={
                    "action": "favorites_more",
                    "offset": offset + FAVORITES_PAGE_SIZE,
                },
            ),
            color=KeyboardButtonColor.PRIMARY,
        )
    if total:
        keyboard.add(
            Callback(
                "🧹 Очистить избранное",
                payload={"action": "favorites_clear"},
            ),
            color=KeyboardButtonColor.NEGATIVE,
        )
    return keyboard.get_json()


# --- Отправка и действия ---


async def _send_to(
    peer_id: int,
    text_content: str,
    keyboard: str | None = None,
    attachment: str | None = None,
) -> None:
    kwargs = {
        "peer_id": peer_id,
        "message": text_content,
        "random_id": _rand_id(),
    }
    if keyboard:
        kwargs["keyboard"] = keyboard
    if attachment:
        kwargs["attachment"] = attachment
    await bot.api.messages.send(**kwargs)


async def _ack_event(event, snackbar: str | None = None) -> None:
    if not hasattr(event, "send_empty_answer"):
        return
    try:
        if snackbar and hasattr(event, "show_snackbar"):
            await event.show_snackbar(snackbar)
        else:
            await event.send_empty_answer()
    except Exception as e:
        print(f"vk_bot: не удалось ответить на callback ({e})")


def _event_id_from_payload(payload: dict) -> int | None:
    value = payload.get("event_id")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _log_action(
    target, event_id: int, action: str, meta: dict | None = None
) -> bool:
    user_id = _user_id_of(target)
    ok = log_interaction(
        user_id=user_id,
        event_id=event_id,
        action=action,
        source=SOURCE,
        meta=meta,
    )
    if not ok:
        print(
            f"vk_bot: не удалось записать {action} "
            f"user={user_id} event={event_id}"
        )
    return ok


def _click_meta(info: dict | None) -> dict:
    """Контекст клика: был ли у карточки контекст (картинка/описание)."""
    if not info:
        return {"has_image": False, "has_summary": False, "summary_len": 0}
    summary = str(info.get("summary") or "").strip()
    image_url = str(info.get("image_url") or "").strip()
    return {
        "has_image": bool(image_url),
        "has_summary": bool(summary),
        "summary_len": len(summary),
    }


def _ranking_meta(target, event_id: int) -> dict:
    """Метрики/объяснение показа события из памяти сессии peer'а."""
    state = user_state.get(_peer_id_of(target))
    if not state:
        return {}
    meta = state.get("event_meta", {}).get(int(event_id))
    return dict(meta) if isinstance(meta, dict) else {}


def _default_model_version() -> str:
    """Текущая версия ранкера для meta, если explain пустой/без версии."""
    try:
        from src.ranking import predictor

        return predictor.get_active_model_version()
    except Exception:
        return "baseline"


async def _resolve_ranking_meta(target, event_id: int) -> dict:
    """Метрики показа: из памяти, а если бот перезапускался — пересчёт.
    model_version гарантированно присутствует в meta для всех действий
    (view/click/like/skip) и в explain."""
    meta = _ranking_meta(target, event_id)
    if not meta:
        try:
            meta = await asyncio.to_thread(
                explain_event, _user_id_of(target), int(event_id)
            )
        except Exception as e:
            print(
                f"vk_bot: не удалось пересчитать объяснение "
                f"event={event_id}: {e}",
                flush=True,
            )
            meta = {}
    meta = dict(meta) if isinstance(meta, dict) else {}
    if not meta.get("model_version"):
        meta["model_version"] = await asyncio.to_thread(
            _default_model_version
        )
    return meta


async def _build_queue(state: dict, user_id: int, feed_type: str):
    """Запрашивает у get_feed полную отсортированную ленту и кэширует её."""
    t_feed = time.perf_counter()
    result = await asyncio.to_thread(
        get_feed,
        user_id,
        limit=None,
        exclude_ids=(),
        include_seen=True,
        feed_type=feed_type,
    )
    feed_dt = time.perf_counter() - t_feed
    events = result["events"]
    state["queue"] = list(events)
    state["queue_initialized"] = True
    return result, feed_dt


async def _send_next(
    target,
    fresh: bool = False,
    feed_type: str | None = None,
) -> None:
    """Отправляет ровно одну следующую карточку (с афишей, если есть).

    Вызывается только по явному действию пользователя:
      * «➡️ Далее»/«Показать ещё» (fresh=False) — следующая карточка из
        сессионной очереди без повторов; если очередь закончилась, лента
        пересобирается заново (по приоритетам cooldown), чтобы не пустеть;
      * «Для вас» / «🎨 Актуальные выставки» / «🔄 Обновить» (fresh=True,
        feed_type="for_you") — все актуальные события: неоценённые выше,
        like/view/click не исключаются навсегда, skip скрыт по cooldown;
      * «🆕 Новое» (fresh=True, feed_type="new") — только неоценённые;
        если их 0 — fallback на «Для вас» (одно уведомление).

    Вся отсортированная лента (get_feed(limit=None)) запрашивается один раз
    за сессию/обновление и кэшируется в state["queue"].
    """
    peer_id = _peer_id_of(target)
    user_id = _user_id_of(target)
    state = _get_state(peer_id)

    async with state["lock"]:
        if fresh:
            _reset_feed_state(state)
            state["feed_type"] = feed_type or FEED_TYPE_FOR_YOU
            state["last_refresh_at"] = datetime.now()
            print(
                f"vk_bot: обновление выдачи peer={peer_id} "
                f"feed_type={state['feed_type']} — очередь, shown и "
                f"exclude_ids сброшены, полный пересчёт get_feed",
                flush=True,
            )
        elif feed_type:
            state["feed_type"] = feed_type

        current_feed_type = state.get("feed_type") or FEED_TYPE_FOR_YOU
        feed_dt = 0.0
        result = None
        if not state.get("queue_initialized"):
            result, feed_dt = await _build_queue(
                state, user_id, current_feed_type
            )
            if fresh:
                events = state["queue"]
                print(
                    f"vk_bot: пересчёт peer={peer_id} "
                    f"feed_type={current_feed_type}: "
                    f"режим={result.get('mode')} "
                    f"кандидатов={result.get('total_candidates')} "
                    f"топ={events[0]['id'] if events else 'нет'}",
                    flush=True,
                )

        queue = state["queue"]
        if not queue and not fresh:
            # Очередь закончилась — пересобираем ленту заново, а не
            # показываем пустоту (старые лайки/просмотры вернутся ниже).
            result, feed_dt = await _build_queue(
                state, user_id, current_feed_type
            )
            queue = state["queue"]
            print(
                f"vk_bot: очередь peer={peer_id} закончилась — пересчёт "
                f"feed_type={current_feed_type}, событий={len(queue)}",
                flush=True,
            )

        if (
            result is not None
            and result.get("fallback_from") == FEED_TYPE_NEW
            and not state.get("fallback_notified")
        ):
            state["fallback_notified"] = True
            await _send_to(
                peer_id,
                "Неоценённых выставок не осталось — показываю «Для вас»: "
                "понравившиеся, просмотренные и новые.",
                keyboard=_reply_keyboard(),
            )

        if not queue:
            text_content = (
                "Сейчас актуальных выставок нет."
                if fresh
                else "Сейчас актуальных выставок нет. Нажмите «🔄 Обновить», "
                "чтобы пересчитать подборку."
            )
            await _send_to(
                peer_id, text_content, keyboard=_refresh_keyboard()
            )
            return

        event = queue.pop(0)
        state["shown"].add(event["id"])
        state["last_event_id"] = event["id"]
        ranking_meta = dict(event.get("explain") or {})
        state["event_meta"][event["id"]] = ranking_meta
        text_content = format_card(event)

        # 1) Кэш из БД — сразу attachment без скачивания/загрузки.
        attachment = (event.get("vk_photo_attachment") or "").strip() or None
        photo_dt = 0.0
        photo_status = "db_cache" if attachment else "none"
        if not attachment and event.get("image_url"):
            image_url = event["image_url"]
            mem_cached = _photo_cache.get(image_url)
            if mem_cached:
                attachment = mem_cached
                photo_status = "mem_cache"
            else:
                t_photo = time.perf_counter()
                # Shield: при таймауте фон продолжает загрузку и при успехе
                # заполняет кэш для следующих показов.
                task = asyncio.create_task(
                    upload_photo(peer_id, image_url, event["id"])
                )
                _track_bg_task(task)
                try:
                    attachment = await asyncio.wait_for(
                        asyncio.shield(task), timeout=PHOTO_TIMEOUT
                    )
                    photo_status = "uploaded" if attachment else "failed"
                except asyncio.TimeoutError:
                    attachment = None
                    photo_status = f"timeout>{PHOTO_TIMEOUT}s"
                    print(
                        f"vk_bot: фото не успело за {PHOTO_TIMEOUT}s "
                        f"event={event['id']} — карточка без фото, "
                        f"загрузка продолжится в фоне",
                        flush=True,
                    )
                photo_dt = time.perf_counter() - t_photo

        print(
            f"vk_bot: карточка peer={peer_id} event={event['id']} "
            f"photo={'да' if attachment else 'нет'} ({photo_status})",
            flush=True,
        )
        t_send = time.perf_counter()
        await _send_to(
            peer_id,
            text_content,
            keyboard=_card_keyboard(event["id"], user_id),
            attachment=attachment,
        )
        send_dt = time.perf_counter() - t_send
        await asyncio.to_thread(
            _log_action, target, event["id"], "view", ranking_meta
        )
        print(
            f"vk_bot: тайминги peer={peer_id} event={event['id']} "
            f"feed={feed_dt:.2f}s photo={photo_dt:.2f}s({photo_status}) "
            f"send={send_dt:.2f}s",
            flush=True,
        )


async def _send_announce(target, event_id: int, info: dict | None) -> None:
    """Короткий ответ со ссылкой: 🔗 <title>\\n<url>."""
    peer_id = _peer_id_of(target)
    if info is None:
        await _send_to(peer_id, "Не нашёл такую выставку 🤔")
        return

    title = _clean_title(info.get("title"))
    url = info.get("url")
    if url:
        await _send_to(
            peer_id, f"🔗 {title}\n{url}", keyboard=_reply_keyboard()
        )
    else:
        await _send_to(
            peer_id,
            f"🔗 {title}\nСсылка недоступна",
            keyboard=_reply_keyboard(),
        )


async def _handle_like(target, payload: dict) -> None:
    """Только логирует like; карточка не меняется."""
    event_id = _event_id_from_payload(payload)
    if event_id is None:
        await _send_to(_peer_id_of(target), "Не понял, что понравилось 🤔")
        return
    meta = await _resolve_ranking_meta(target, event_id)
    await asyncio.to_thread(
        _log_action, target, event_id, "like", meta or None
    )


async def _handle_skip(target, payload: dict) -> None:
    """Только логирует skip; карточка не меняется."""
    event_id = _event_id_from_payload(payload)
    if event_id is None:
        await _send_to(_peer_id_of(target), "Не понял, что пропустить 🤔")
        return
    meta = await _resolve_ranking_meta(target, event_id)
    await asyncio.to_thread(
        _log_action, target, event_id, "skip", meta or None
    )


async def _handle_click(target, payload: dict) -> None:
    """Логирует click с контекстом карточки и присылает короткую ссылку;
    карточка не меняется."""
    event_id = _event_id_from_payload(payload)
    if event_id is None:
        await _send_to(_peer_id_of(target), "Не понял, какой анонс открыть 🤔")
        return
    info = await asyncio.to_thread(get_event_announce, event_id)
    ranking_meta = await _resolve_ranking_meta(target, event_id)
    meta = {**_click_meta(info), **ranking_meta}
    await asyncio.to_thread(
        _log_action, target, event_id, "click", meta
    )
    await _send_announce(target, event_id, info)


async def _send_why(target, payload: dict) -> None:
    """Отвечает на «🔍 Почему?» числовыми причинами показа."""
    event_id = _event_id_from_payload(payload)
    if event_id is None:
        await _send_to(_peer_id_of(target), "Не понял, о какой выставке вопрос 🤔")
        return
    meta = await _resolve_ranking_meta(target, event_id)
    if not meta:
        await _send_to(
            _peer_id_of(target),
            "Не нашёл данные для объяснения 🤔",
        )
        return
    await _send_to(_peer_id_of(target), format_explanation(meta))


# --- Избранное (отдельная таблица favorites) ---


def _offset_from_payload(payload: dict) -> int:
    try:
        offset = int(payload.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0
    return max(0, offset)


async def _toggle_favorite_for(target, payload: dict) -> bool | None:
    """Toggle избранного по payload; None — если event_id некорректен/ошибка."""
    event_id = _event_id_from_payload(payload)
    if event_id is None:
        return None
    return await asyncio.to_thread(
        toggle_favorite, _user_id_of(target), event_id
    )


async def _build_favorites_view(
    user_id: int, offset: int
) -> tuple[str, str]:
    """Текст и клавиатура страницы избранного (без фото)."""
    total = await asyncio.to_thread(count_favorites, user_id)
    if total <= 0:
        return (
            "⭐ В избранном пока ничего нет\n"
            "Нажмите ⭐ в карточке выставки.",
            _favorites_empty_keyboard(),
        )
    offset = max(0, int(offset))
    if offset >= total:
        offset = max(
            0,
            ((total - 1) // FAVORITES_PAGE_SIZE) * FAVORITES_PAGE_SIZE,
        )
    items = await asyncio.to_thread(
        list_favorites, user_id, FAVORITES_PAGE_SIZE, offset
    )
    if not items:
        return (
            "⭐ В избранном пока ничего нет\n"
            "Нажмите ⭐ в карточке выставки.",
            _favorites_empty_keyboard(),
        )
    text_content = format_favorites_page(items, offset, total)
    has_more = offset + len(items) < total
    keyboard = _favorites_keyboard(items, offset, has_more, total)
    return text_content, keyboard


async def _send_favorites(
    target, offset: int = 0, edit: bool = False
) -> None:
    """Отправляет (или обновляет) список «Моё избранное» без картинок."""
    peer_id = _peer_id_of(target)
    user_id = _user_id_of(target)
    text_content, keyboard = await _build_favorites_view(user_id, offset)
    if edit and hasattr(target, "edit_message"):
        try:
            await target.edit_message(
                message=text_content, keyboard=keyboard
            )
            return
        except Exception as e:
            print(
                f"vk_bot: не удалось обновить сообщение избранного ({e}); "
                f"отправляю новое",
                flush=True,
            )
    await _send_to(peer_id, text_content, keyboard=keyboard)


# --- Понравившиеся (like из user_interactions) и История ---


def _liked_keyboard(
    items: list[dict],
    offset: int,
    has_more: bool,
    total: int,
) -> str:
    """Inline-кнопки «Понравившихся»: ссылки на пункты, ещё, «Для вас»."""
    keyboard = Keyboard(one_time=False, inline=True)
    link_buttons = 0
    for idx, item in enumerate(items, start=offset + 1):
        url = str(item.get("url") or "").strip()
        if url:
            keyboard.add(OpenLink(url, f"🔗 {idx}"))
            link_buttons += 1
    if link_buttons:
        keyboard.row()
    if has_more:
        keyboard.add(
            Callback(
                "⬇️ Показать ещё",
                payload={
                    "action": "liked_more",
                    "offset": offset + LIKED_PAGE_SIZE,
                },
            ),
            color=KeyboardButtonColor.PRIMARY,
        )
    keyboard.add(
        Callback(
            "🎨 Для вас",
            payload={"action": "for_you"},
        ),
        color=KeyboardButtonColor.PRIMARY,
    )
    return keyboard.get_json()


async def _build_liked_view(
    user_id: int, offset: int
) -> tuple[str, str]:
    """Текст и клавиатура страницы «Понравившиеся» (без фото)."""
    total = await asyncio.to_thread(count_liked_events, user_id)
    if total <= 0:
        return (
            "❤️ Понравившихся пока нет\n"
            "Нажмите ❤️ в карточке выставки.",
            _favorites_empty_keyboard(),
        )
    offset = max(0, int(offset))
    if offset >= total:
        offset = max(
            0,
            ((total - 1) // LIKED_PAGE_SIZE) * LIKED_PAGE_SIZE,
        )
    items = await asyncio.to_thread(
        list_liked_events, user_id, LIKED_PAGE_SIZE, offset
    )
    if not items:
        return (
            "❤️ Понравившихся пока нет\n"
            "Нажмите ❤️ в карточке выставки.",
            _favorites_empty_keyboard(),
        )
    page = offset // LIKED_PAGE_SIZE + 1
    blocks = [f"❤️ Понравившиеся ({total}) · стр. {page}"]
    for idx, item in enumerate(items, start=offset + 1):
        blocks.append(format_favorites_item(item, idx))
    has_more = offset + len(items) < total
    return "\n\n".join(blocks), _liked_keyboard(
        items, offset, has_more, total
    )


async def _send_liked(
    target, offset: int = 0, edit: bool = False
) -> None:
    """Отправляет (или обновляет) список «Понравившиеся» без картинок."""
    peer_id = _peer_id_of(target)
    user_id = _user_id_of(target)
    text_content, keyboard = await _build_liked_view(user_id, offset)
    if edit and hasattr(target, "edit_message"):
        try:
            await target.edit_message(
                message=text_content, keyboard=keyboard
            )
            return
        except Exception as e:
            print(
                f"vk_bot: не удалось обновить сообщение понравившихся ({e}); "
                f"отправляю новое",
                flush=True,
            )
    await _send_to(peer_id, text_content, keyboard=keyboard)


_HISTORY_ACTION_LABELS = {
    "view": "👁 просмотр",
    "click": "🔗 открыт анонс",
    "like": "❤️ лайк",
    "skip": "👎 пропуск",
}


def format_history(items: list[dict]) -> str:
    """Текст опциональной «Истории» действий (view/click/like/skip)."""
    if not items:
        return (
            "🕘 История пока пустая.\n"
            "Нажмите «🎨 Актуальные выставки», чтобы начать."
        )
    blocks = [f"🕘 История (последние {len(items)})"]
    for item in items:
        action = _HISTORY_ACTION_LABELS.get(
            str(item.get("action")), str(item.get("action") or "")
        )
        last_at = item.get("last_at")
        when = (
            last_at.strftime("%d.%m %H:%M")
            if hasattr(last_at, "strftime")
            else ""
        )
        title = _clean_title(item.get("title"))
        url = str(item.get("url") or "").strip()
        lines = [f"{action} · {when}".strip()]
        lines.append(title)
        if url:
            lines.append(url)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


async def _send_history(target) -> None:
    items = await asyncio.to_thread(
        list_history_events, _user_id_of(target), 8
    )
    await _send_to(
        _peer_id_of(target),
        format_history(items),
        keyboard=_favorites_empty_keyboard(),
    )


# --- Интересы (теги в user_tags) ---


def _tag_menu_text(selected: set[str], note: str | None = None) -> str:
    lines = [
        "⚙️ Интересы",
        "Выберите темы — подходящие выставки будут выше в подборке, "
        "остальные останутся в ленте.",
    ]
    if selected:
        lines.append(
            "Выбрано: " + " ".join(f"#{tag}" for tag in sorted(selected))
        )
    else:
        lines.append("Пока ничего не выбрано.")
    text_content = "\n".join(lines)
    if note:
        text_content = f"{note}\n\n{text_content}"
    return text_content


def _tag_menu_keyboard(selected: set[str]) -> str:
    keyboard = Keyboard(one_time=False, inline=True)
    for idx, tag in enumerate(TAG_OPTIONS):
        if idx and idx % 2 == 0:
            keyboard.row()
        is_selected = tag in selected
        keyboard.add(
            Callback(
                f"{'✅ ' if is_selected else ''}#{tag}",
                payload={"action": "tags_toggle", "tag": tag},
            ),
            color=(
                KeyboardButtonColor.POSITIVE
                if is_selected
                else KeyboardButtonColor.SECONDARY
            ),
        )
    keyboard.row()
    keyboard.add(
        Callback("Сохранить", payload={"action": "tags_save"}),
        color=KeyboardButtonColor.POSITIVE,
    )
    keyboard.add(
        Callback("Сбросить", payload={"action": "tags_reset"}),
        color=KeyboardButtonColor.NEGATIVE,
    )
    return keyboard.get_json()


def _tags_saved_keyboard() -> str:
    keyboard = Keyboard(one_time=False, inline=True)
    keyboard.add(
        Callback("🎨 Актуальные выставки", payload={"action": "show"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Callback("⚙️ Интересы", payload={"action": "tags"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    return keyboard.get_json()


def _tags_saved_text(selected: set[str]) -> str:
    if not selected:
        return (
            "✅ Интересы сохранены: теги не выбраны.\n"
            "Подборка без тематического буста."
        )
    tags_text = " ".join(f"#{tag}" for tag in sorted(selected))
    return (
        f"✅ Интересы сохранены: {tags_text}\n"
        "Подходящие выставки будут выше в подборке."
    )


async def _load_tag_selection(user_id: int) -> set[str]:
    selected = tag_menu_selection.get(user_id)
    if selected is None:
        selected = await asyncio.to_thread(get_user_tags, user_id)
    return set(selected)


async def _invalidate_feed_queue(peer_id: int) -> None:
    """После смены интересов следующий показ пересчитает ленту."""
    state = user_state.get(peer_id)
    if not state:
        return
    async with state["lock"]:
        _reset_feed_state(state)


async def _edit_tag_menu(
    target, selected: set[str], note: str | None = None
) -> None:
    text_content = _tag_menu_text(selected, note=note)
    keyboard = _tag_menu_keyboard(selected)
    if hasattr(target, "edit_message"):
        try:
            await target.edit_message(
                message=text_content, keyboard=keyboard
            )
            return
        except Exception as e:
            print(
                f"vk_bot: не удалось обновить меню интересов ({e}); "
                f"отправляю новое",
                flush=True,
            )
    await _send_to(_peer_id_of(target), text_content, keyboard=keyboard)


async def _send_tag_menu(target) -> None:
    user_id = _user_id_of(target)
    selected = await _load_tag_selection(user_id)
    text_content = _tag_menu_text(selected)
    keyboard = _tag_menu_keyboard(selected)
    await _send_to(_peer_id_of(target), text_content, keyboard=keyboard)


async def _handle_tag_toggle(event, payload: dict) -> None:
    user_id = _user_id_of(event)
    tag = normalize_tag(payload.get("tag"))
    selected = await _load_tag_selection(user_id)
    if tag in TAG_OPTIONS:
        if tag in selected:
            selected.discard(tag)
        else:
            selected.add(tag)
        tag_menu_selection[user_id] = set(selected)
    await _edit_tag_menu(event, selected)


async def _handle_tags_save(event) -> None:
    user_id = _user_id_of(event)
    selected = await _load_tag_selection(user_id)
    ok = await asyncio.to_thread(set_user_tags, user_id, selected)
    if not ok:
        await _ack_event(event, "Не получилось сохранить 🤔")
        return
    tag_menu_selection.pop(user_id, None)
    await _invalidate_feed_queue(_peer_id_of(event))
    await _ack_event(event, "Сохранено")
    text_content = _tags_saved_text(selected)
    keyboard = _tags_saved_keyboard()
    if hasattr(event, "edit_message"):
        try:
            await event.edit_message(
                message=text_content, keyboard=keyboard
            )
            return
        except Exception as e:
            print(
                f"vk_bot: не удалось обновить меню интересов ({e}); "
                f"отправляю новое",
                flush=True,
            )
    await _send_to(_peer_id_of(event), text_content, keyboard=keyboard)


async def _handle_tags_reset(event) -> None:
    user_id = _user_id_of(event)
    ok = await asyncio.to_thread(clear_user_tags, user_id)
    if not ok:
        await _ack_event(event, "Не получилось сбросить 🤔")
        return
    tag_menu_selection[user_id] = set()
    await _invalidate_feed_queue(_peer_id_of(event))
    await _ack_event(event, "Сброшено")
    await _edit_tag_menu(
        event, set(), note="♻️ Интересы сброшены."
    )


# --- Обработчики ---


@bot.on.message(text="/start")
async def start_handler(message: Message):
    if _is_duplicate(message):
        return
    keyboard = Keyboard(one_time=False, inline=True)
    keyboard.add(
        Callback("🎨 Актуальные выставки", payload={"action": "for_you"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.row()
    keyboard.add(
        Callback("🆕 Новое", payload={"action": "new"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    keyboard.add(
        Callback("❤️ Понравившиеся", payload={"action": "liked"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.row()
    keyboard.add(
        Callback("⭐ Избранное", payload={"action": "favorites"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    keyboard.add(
        Callback("⚙️ Интересы", payload={"action": "tags"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    start_text = (
        "Привет! Здесь выставки, которые идут сейчас или ещё не закончились.\n"
        "\n"
        "Как пользоваться:\n"
        "🎨 Актуальные выставки — лента «Для вас»\n"
        "🆕 Новое — неоценённые; ❤️ Понравившиеся — ваши лайки\n"
        "➡️ Далее — следующая; ⭐ — в избранное; ⭐ Избранное — сохранённые\n"
        "❤️/👎 — нравится / не нравится (улучшает рекомендации)\n"
        "⚙️ Интересы — выбрать теги\n"
        "🔍 Почему? — почему эта выставка; 🔄 Обновить — пересчитать ленту"
    )
    await message.answer(
        start_text,
        keyboard=keyboard.get_json(),
        random_id=_rand_id(),
    )
    await message.answer(
        "Кнопки внизу: «Показать ещё» — следующая выставка, "
        "«Для вас» — вся лента, «🆕 Новое» — неоценённые, "
        "«⭐ Избранное» — сохранённые, «❤️ Понравившиеся» — лайки, "
        "«⚙️ Интересы» — выбрать темы.",
        keyboard=_reply_keyboard(),
        random_id=_rand_id(),
    )


# payload_contains, а не payload: в payload кнопки кроме action лежит event_id.
@bot.on.message(payload_contains={"action": "show"})
async def show_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "show", payload):
        return
    await _send_next(message, fresh=True)


# Совместимость со старыми сообщениями, где в /start была кнопка «🚀 Старт»
# (action=start) или alias action=feed: показывает первую карточку ленты.
@bot.on.message(payload_contains={"action": "start"})
async def start_button_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "start", payload):
        return
    await _send_next(message, fresh=True)


@bot.on.message(payload_contains={"action": "feed"})
async def feed_button_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "feed", payload):
        return
    await _send_next(message, fresh=True)


@bot.on.message(payload_contains={"action": "refresh"})
async def refresh_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "refresh", payload):
        return
    await _send_next(message, fresh=True)


@bot.on.message(payload_contains={"action": "for_you"})
async def for_you_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "for_you", payload):
        return
    await _send_next(message, fresh=True, feed_type=FEED_TYPE_FOR_YOU)


@bot.on.message(payload_contains={"action": "new"})
async def new_feed_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "new", payload):
        return
    await _send_next(message, fresh=True, feed_type=FEED_TYPE_NEW)


@bot.on.message(payload_contains={"action": "liked"})
async def liked_list_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "liked", payload):
        return
    await _send_liked(message, offset=0)


@bot.on.message(payload_contains={"action": "liked_more"})
async def liked_more_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "liked_more", payload):
        return
    await _send_liked(
        message, offset=_offset_from_payload(payload)
    )


@bot.on.message(payload_contains={"action": "history"})
async def history_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "history", payload):
        return
    await _send_history(message)


@bot.on.message(payload_contains={"action": "next"})
async def next_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "next", payload):
        return
    await _send_next(message, fresh=False)


# Кнопка нижней reply-клавиатуры «Показать ещё» (и старые кнопки action=more).
@bot.on.message(payload_contains={"action": "more"})
async def more_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "more", payload):
        return
    await _send_next(message, fresh=False)


@bot.on.message(payload_contains={"action": "like"})
async def like_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "like", payload):
        return
    await _handle_like(message, payload)
    await _send_to(_peer_id_of(message), "❤️")


@bot.on.message(payload_contains={"action": "skip"})
async def skip_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "skip", payload):
        return
    await _handle_skip(message, payload)
    await _send_to(_peer_id_of(message), "👎")


@bot.on.message(payload_contains={"action": "click"})
async def click_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "click", payload):
        return
    await _handle_click(message, payload)


# Совместимость со старыми карточками, где payload был action=read.
@bot.on.message(payload_contains={"action": "read"})
async def read_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "read", payload):
        return
    await _handle_click(message, payload)


@bot.on.message(payload_contains={"action": "favorite"})
async def favorite_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "favorite", payload):
        return
    new_state = await _toggle_favorite_for(message, payload)
    if new_state is None:
        await _send_to(
            _peer_id_of(message),
            "Не получилось обновить избранное 🤔",
        )
    elif new_state:
        await _send_to(_peer_id_of(message), "⭐")
    else:
        await _send_to(_peer_id_of(message), "☆")


@bot.on.message(payload_contains={"action": "favorite_remove"})
async def favorite_remove_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "favorite_remove", payload):
        return
    event_id = _event_id_from_payload(payload)
    if event_id is not None:
        await asyncio.to_thread(
            remove_favorite, _user_id_of(message), event_id
        )
    await _send_favorites(
        message, offset=_offset_from_payload(payload), edit=False
    )


@bot.on.message(payload_contains={"action": "favorites"})
async def favorites_list_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "favorites", payload):
        return
    await _send_favorites(message, offset=0)


@bot.on.message(payload_contains={"action": "favorites_more"})
async def favorites_more_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "favorites_more", payload):
        return
    await _send_favorites(
        message, offset=_offset_from_payload(payload)
    )


@bot.on.message(payload_contains={"action": "favorites_clear"})
async def favorites_clear_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "favorites_clear", payload):
        return
    await asyncio.to_thread(clear_favorites, _user_id_of(message))
    await _send_favorites(message, offset=0)


@bot.on.message(payload_contains={"action": "tags"})
async def tags_button_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    if _is_duplicate_action(message, "tags", payload):
        return
    await _send_tag_menu(message)


# Inline callback-кнопки VK присылают не message_new, а событие message_event.
@bot.on.raw_event(GroupEventType.MESSAGE_EVENT, dataclass=MessageEvent)
async def message_event_handler(event: MessageEvent):
    payload = _payload_of(event)
    action = payload.get("action")
    if action and _is_duplicate_action(event, action, payload):
        return

    if action == "like":
        await _ack_event(event, "❤️")
        await _handle_like(event, payload)
        return

    if action == "skip":
        await _ack_event(event, "👎")
        await _handle_skip(event, payload)
        return

    if action == "favorite":
        new_state = await _toggle_favorite_for(event, payload)
        if new_state is None:
            await _ack_event(event, "Не получилось 🤔")
        elif new_state:
            await _ack_event(event, "⭐")
        else:
            await _ack_event(event, "☆")
        return

    if action in ("favorites",):
        await _ack_event(event)
        await _send_favorites(event, offset=0)
        return

    if action == "favorites_more":
        await _ack_event(event)
        await _send_favorites(
            event, offset=_offset_from_payload(payload)
        )
        return

    if action == "favorites_clear":
        await _ack_event(event)
        await asyncio.to_thread(clear_favorites, _user_id_of(event))
        await _send_favorites(event, offset=0, edit=True)
        return

    if action == "favorite_remove":
        event_id = _event_id_from_payload(payload)
        if event_id is not None:
            await asyncio.to_thread(
                remove_favorite, _user_id_of(event), event_id
            )
        await _ack_event(event, "Убрано")
        await _send_favorites(
            event,
            offset=_offset_from_payload(payload),
            edit=True,
        )
        return

    if action == "tags":
        await _ack_event(event)
        await _send_tag_menu(event)
        return

    if action == "tags_toggle":
        await _ack_event(event)
        await _handle_tag_toggle(event, payload)
        return

    if action == "tags_save":
        await _handle_tags_save(event)
        return

    if action == "tags_reset":
        await _handle_tags_reset(event)
        return

    if action in ("click", "read"):
        await _ack_event(event)
        await _handle_click(event, payload)
        return

    if action == "why":
        await _ack_event(event)
        await _send_why(event, payload)
        return

    if action in ("liked",):
        await _ack_event(event)
        await _send_liked(event, offset=0)
        return

    if action == "liked_more":
        await _ack_event(event)
        await _send_liked(
            event, offset=_offset_from_payload(payload)
        )
        return

    if action == "history":
        await _ack_event(event)
        await _send_history(event)
        return

    if action in ("next", "more"):
        await _ack_event(event)
        await _send_next(event, fresh=False)
        return

    if action in ("show", "for_you"):
        await _ack_event(event)
        await _send_next(
            event, fresh=True, feed_type=FEED_TYPE_FOR_YOU
        )
        return

    if action == "new":
        await _ack_event(event)
        await _send_next(event, fresh=True, feed_type=FEED_TYPE_NEW)
        return

    if action in ("start", "feed"):
        await _ack_event(event)
        await _send_next(
            event, fresh=True, feed_type=FEED_TYPE_FOR_YOU
        )
        return

    if action == "refresh":
        await _ack_event(event)
        await _send_next(
            event, fresh=True, feed_type=FEED_TYPE_FOR_YOU
        )
        return

    await _ack_event(event)


@bot.on.message(
    text=[
        "Следующая",
        "➡️ Далее",
        "Далее",
        "Показать ещё",
        "Показать еще",
        "⬇️ Показать ещё",
    ]
)
async def next_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "next", {}):
        return
    await _send_next(message, fresh=False)


@bot.on.message(text=["Почему", "почему", "🔍 Почему", "/why", "/Why"])
async def why_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "why", {}):
        return
    peer_id = _peer_id_of(message)
    state = _get_state(peer_id)
    event_id = state.get("last_event_id")
    if not event_id:
        await _send_to(
            peer_id,
            "Сначала откройте подборку: /start",
        )
        return
    await _send_why(message, {"event_id": int(event_id)})


@bot.on.message(
    text=["🔄 Обновить", "🎨 Актуальные выставки", "Актуальные выставки"]
)
async def refresh_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "refresh", {}):
        return
    await _send_next(
        message, fresh=True, feed_type=FEED_TYPE_FOR_YOU
    )


@bot.on.message(
    text=["Для вас", "✨ Для вас", "/for_you", "/foryou", "/для вас"]
)
async def for_you_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "for_you", {}):
        return
    await _send_next(
        message, fresh=True, feed_type=FEED_TYPE_FOR_YOU
    )


@bot.on.message(
    text=["🆕 Новое", "Новое", "/new", "/новое", "/Новое"]
)
async def new_feed_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "new", {}):
        return
    await _send_next(message, fresh=True, feed_type=FEED_TYPE_NEW)


@bot.on.message(
    text=[
        "❤️ Понравившиеся",
        "Понравившиеся",
        "/liked",
        "/Liked",
        "/likes",
        "/понравившиеся",
        "/Понравившиеся",
    ]
)
async def liked_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "liked", {}):
        return
    await _send_liked(message, offset=0)


@bot.on.message(
    text=["🕘 История", "История", "/history", "/History", "/история"]
)
async def history_text_handler(message: Message):
    if _is_duplicate(message):
        return
    if _is_duplicate_action(message, "history", {}):
        return
    await _send_history(message)


@bot.on.message(
    text=[
        "/favorites clear",
        "/favorites Clear",
        "/Favorites clear",
        "/Favorites Clear",
        "/избранное очистить",
        "/избранное убрать",
    ]
)
async def favorites_clear_command(message: Message):
    if _is_duplicate(message):
        return
    await asyncio.to_thread(clear_favorites, _user_id_of(message))
    await _send_favorites(message, offset=0)


@bot.on.message(
    text=[
        "/favorites",
        "/Favorites",
        "/избранное",
        "/Избранное",
        "Избранное",
        "⭐ Избранное",
    ]
)
async def favorites_command(message: Message):
    if _is_duplicate(message):
        return
    await _send_favorites(message, offset=0)


@bot.on.message(
    text=[
        "/tags clear",
        "/tags Clear",
        "/Tags clear",
        "/Tags Clear",
        "/теги очистить",
    ]
)
async def tags_clear_command(message: Message):
    if _is_duplicate(message):
        return
    user_id = _user_id_of(message)
    await asyncio.to_thread(clear_user_tags, user_id)
    tag_menu_selection.pop(user_id, None)
    await _invalidate_feed_queue(_peer_id_of(message))
    await _send_to(
        _peer_id_of(message),
        "♻️ Интересы сброшены. Выберите новые в «⚙️ Интересы».",
        keyboard=_reply_keyboard(),
    )


@bot.on.message(text=["⚙️ Интересы", "Интересы", "/tags", "/Tags"])
async def tags_command(message: Message):
    if _is_duplicate(message):
        return
    await _send_tag_menu(message)


if __name__ == "__main__":
    import sys
    from src.bot.single_instance import acquire_bot_lock, configure_stdio

    configure_stdio()

    if "--preview" in sys.argv:
        preview_user_id = 0
        pos = sys.argv.index("--preview")
        if pos + 1 < len(sys.argv):
            try:
                preview_user_id = int(sys.argv[pos + 1])
            except ValueError:
                pass
        feed = get_feed(preview_user_id, limit=1, include_seen=True)
        print(
            f"Пользователь: {preview_user_id}, режим: {feed['mode']}, "
            f"кандидатов: {feed['total_candidates']}"
        )
        for i, event in enumerate(feed["events"], start=1):
            print(
                f"\n===== карточка {i} "
                f"(id={event['id']}, similarity={event.get('similarity')}, "
                f"афиша={'да' if event.get('image_url') else 'нет'}) ====="
            )
            print(format_card(event))
    else:
        group_id = acquire_bot_lock(TOKEN, "vk_bot")
        print(
            f"🚀 VK бот выдачи запущен... "
            f"(сообщество {group_id}, PID {os.getpid()})"
        )
        bot.run()
