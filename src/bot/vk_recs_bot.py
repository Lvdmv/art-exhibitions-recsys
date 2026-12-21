"""VK-бот разметки: показывает карточки выставок с кнопками 👍/👎.

Отдельный процесс и отдельный токен сообщества (VK_RECS_GROUP_TOKEN),
чтобы не конфликтовать с ботом выдачи (src/bot/vk_bot.py).
"""

import os
import io
import random
import asyncio
import time
from collections import defaultdict

import aiohttp
from dotenv import load_dotenv
from vkbottle.bot import Bot, Message
from vkbottle import Keyboard, KeyboardButtonColor, Text, PhotoMessageUploader
from sqlalchemy import text

from src.database.db import engine
from src.smart_ranker import get_labeling_queue, count_progress, LABELING_TARGET

load_dotenv()
TOKEN = os.getenv("VK_RECS_GROUP_TOKEN")
if not TOKEN:
    raise ValueError("Не задан VK_RECS_GROUP_TOKEN в .env")

bot = Bot(token=TOKEN)
photo_uploader = PhotoMessageUploader(bot.api)

# --- Состояние ---
# peer_id -> {"queue": [...], "index": int, "lock": asyncio.Lock, "seen": set}
user_state: dict[int, dict] = {}

# Сколько карточек загружаем за раз (раньше было 5 -> бот зацикливался)
QUEUE_BATCH = 50

# Дедупликация входящих: peer_id -> {message_id: timestamp}
_processed_messages: dict[int, dict[int, float]] = defaultdict(dict)
_PROCESSED_TTL = 600  # секунд


def _rand_id() -> int:
    return random.randint(1, 2**31 - 1)


# URL картинки -> готовый attachment ("photo-123_456"), чтобы не грузить дважды
_photo_cache: dict[str, str] = {}


def _prepare_photo(data: bytes, content_type: str = "") -> tuple[bytes, str]:
    """Приводит картинку к JPEG (макс. 1280 px).

    VK не всегда принимает webp и файлы на 2-3 МБ: конвертация решает оба случая.
    Если Pillow не справился — возвращаем исходные байты.
    """
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB")
            img.thumbnail((1280, 1280))
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue(), "photo.jpg"
    except Exception as e:
        print(f"Pillow не обработал картинку ({content_type}, {len(data)} байт): {e}")
        return data, "photo.jpg"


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


def _get_state(peer_id: int) -> dict:
    state = user_state.get(peer_id)
    if state is None:
        state = {
            "queue": [],
            "index": 0,
            "lock": asyncio.Lock(),
            # id всех карточек, показанных в этой сессии: без повторов
            "seen": set(),
        }
        user_state[peer_id] = state
    return state


async def upload_photo(peer_id: int, image_url: str) -> str | None:
    """Скачивает картинку, приводит к JPEG и загружает в сообщения VK.

    Кэш по URL: одна и та же картинка не грузится повторно для каждой карточки.
    """
    if not image_url:
        return None
    cached = _photo_cache.get(image_url)
    if cached:
        return cached

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(image_url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                if resp.status != 200:
                    print(f"Картинка недоступна: HTTP {resp.status} {image_url}")
                    return None
                content_type = resp.headers.get("Content-Type", "")
                photo_data = await resp.read()

        data, filename = _prepare_photo(photo_data, content_type)
        photo_io = io.BytesIO(data)
        photo_io.name = filename
        attachment = await photo_uploader.upload(file_source=photo_io, peer_id=peer_id)
        _photo_cache[image_url] = attachment
        return attachment
    except Exception as e:
        print(f"Ошибка загрузки картинки [{type(e).__name__}]: {e} | url={image_url}")
        return None


async def _load_more(peer_id: int) -> bool:
    """Догружает очередь. Возвращает True, если что-то добавилось."""
    state = _get_state(peer_id)
    exclude = set(state["seen"]) | {e["id"] for e in state["queue"]}
    recs = get_labeling_queue(limit=QUEUE_BATCH, exclude_ids=exclude)
    if not recs:
        return False
    state["queue"].extend(recs)
    state["seen"].update(r["id"] for r in recs)
    return True


def format_event(event, progress) -> str:
    """Текст карточки: что оценивает эксперт + прогресс разметки."""
    parts = [event["title"], ""]
    if event.get("category"):
        parts.append(f"Категория: {event['category']}")
    if event.get("city"):
        parts.append(f"Город: {event['city']}")
    if event.get("start_date"):
        parts.append(f"Начало: {str(event['start_date']).split(' ')[0]}")
    if event.get("end_date"):
        parts.append(f"Окончание: {str(event['end_date']).split(' ')[0]}")

    summary = event.get("summary")
    if summary:
        parts.append("")
        parts.append(" ".join(str(summary).split())[:300])

    parts.append("")
    parts.append(f"Ссылка: {event['url']}")
    parts.append("")
    parts.append(
        f"{'Актуально сейчас' if event.get('in_pool') else 'Архив'}"
        f" · размечено {progress['labeled']}/{LABELING_TARGET}"
        f" (в актуальном пуле {progress['pool_labeled']}/{progress['pool_total']})"
        f" · всего в базе {progress['total']}"
    )
    return "\n".join(parts)


async def send_current_event(peer_id: int) -> None:
    """Отправляет текущую выставку. Идемпотентно в рамках state['lock']."""
    state = _get_state(peer_id)
    async with state["lock"]:
        # если очередь пуста или индекс вышел за пределы — догружаем
        if state["index"] >= len(state["queue"]):
            state["queue"] = []
            state["index"] = 0
            if not await _load_more(peer_id):
                await bot.api.messages.send(
                    peer_id=peer_id,
                    message="Карточки для разметки закончились. "
                    "Напиши /start, чтобы продолжить.",
                    random_id=_rand_id(),
                )
                return

        event = state["queue"][state["index"]]
        event_id = event["id"]
        text_content = format_event(event, count_progress())

        keyboard = Keyboard(one_time=False, inline=False)
        keyboard.add(
            Text("👍 Лайк", payload={"action": "like", "event_id": event_id}),
            color=KeyboardButtonColor.POSITIVE,
        )
        keyboard.add(
            Text("👎 Скип", payload={"action": "skip", "event_id": event_id}),
            color=KeyboardButtonColor.NEGATIVE,
        )
        keyboard.add(
            Text("➡️ Следующая", payload={"action": "next"}),
            color=KeyboardButtonColor.PRIMARY,
        )

        attachment = None
        if event.get("image_url"):
            attachment = await upload_photo(peer_id, event["image_url"])

        kwargs = dict(
            peer_id=peer_id,
            message=text_content,
            keyboard=keyboard.get_json(),
            random_id=_rand_id(),
        )
        if attachment:
            kwargs["attachment"] = attachment
        await bot.api.messages.send(**kwargs)


async def _test_photo(peer_id: int) -> None:
    """Диагностика: скачать и загрузить картинку первой карточки в указанный peer_id."""
    for event in get_labeling_queue(limit=5):
        if not event.get("image_url"):
            continue
        print(f"Карточка id={event['id']}: {event['image_url']}")
        attachment = await upload_photo(peer_id, event["image_url"])
        print("attachment:", attachment or "НЕ ПОЛУЧИЛОСЬ (см. сообщение выше)")
        return
    print("В очереди нет карточек с картинкой")


def _payload_of(message: Message) -> dict:
    # vkbottle может вернуть payload как str или dict
    p = getattr(message, "payload", None)
    if isinstance(p, dict):
        return p
    if isinstance(p, str) and p:
        try:
            import json
            return json.loads(p)
        except Exception:
            return {}
    return {}


async def _mark_event(event_id: int, status: str, user_id: int | None = None) -> bool:
    """Ставит/меняет метку эксперта. True — если запись существует."""
    with engine.begin() as conn:
        res = conn.execute(
            text(
                "UPDATE events SET expert_status = :s, "
                "labeled_at = CURRENT_TIMESTAMP, labeled_by = :by "
                "WHERE id = :id"
            ),
            {"s": status, "id": event_id, "by": user_id},
        )
        return res.rowcount > 0


async def _advance_and_send(peer_id: int) -> None:
    state = _get_state(peer_id)
    async with state["lock"]:
        state["index"] += 1
    await send_current_event(peer_id)


# --- Обработчики ---

@bot.on.message(text="/start")
async def start_handler(message: Message):
    if _is_duplicate(message):
        return
    keyboard = Keyboard(one_time=False, inline=False)
    keyboard.add(Text("🚀 Начать"), color=KeyboardButtonColor.PRIMARY)
    progress = count_progress()
    await message.answer(
        "Привет! Это инструмент разметки выставок: ставь 👍 или 👎, "
        "а «➡️ Следующая» — если не хочешь оценивать.\n\n"
        f"Размечено {progress['labeled']}/{LABELING_TARGET}, "
        f"в актуальном пуле {progress['pool_labeled']}/{progress['pool_total']}.",
        keyboard=keyboard.get_json(),
        random_id=_rand_id(),
    )


@bot.on.message(text="🚀 Начать")
async def start_button_handler(message: Message):
    if _is_duplicate(message):
        return
    state = _get_state(message.peer_id)
    async with state["lock"]:
        # если очередь уже есть — не сбрасываем, чтобы не было дублей
        if state["queue"] and state["index"] < len(state["queue"]):
            already_running = True
        else:
            state["queue"] = []
            state["index"] = 0
            already_running = False
    if already_running:
        await message.answer("Разметка уже идёт выше 👆", random_id=_rand_id())
        return
    await send_current_event(message.peer_id)


@bot.on.message(payload={"action": "like"})
async def like_button_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    event_id = payload.get("event_id")
    state = _get_state(message.peer_id)

    if event_id is None:
        await message.answer("Не понял, что лайкнуть 🤔", random_id=_rand_id())
        return

    # Сверяем с текущей очередью
    async with state["lock"]:
        current = (
            state["queue"][state["index"]]
            if 0 <= state["index"] < len(state["queue"])
            else None
        )
    if current is None or current["id"] != event_id:
        # уже оценено / устарело — не двигаем индекс и не дублируем
        await message.answer("Это уже не актуально 🙂", random_id=_rand_id())
        return

    changed = await _mark_event(event_id, "liked", message.from_id)
    if not changed:
        await message.answer("Не нашёл такую выставку 🤔", random_id=_rand_id())
        return

    await message.answer("👍 Лайк сохранён", random_id=_rand_id())
    await _advance_and_send(message.peer_id)


@bot.on.message(payload={"action": "skip"})
async def skip_button_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    event_id = payload.get("event_id")
    state = _get_state(message.peer_id)

    if event_id is None:
        await message.answer("Не понял, что пропустить 🤔", random_id=_rand_id())
        return

    async with state["lock"]:
        current = (
            state["queue"][state["index"]]
            if 0 <= state["index"] < len(state["queue"])
            else None
        )
    if current is None or current["id"] != event_id:
        await message.answer("Это уже не актуально 🙂", random_id=_rand_id())
        return

    changed = await _mark_event(event_id, "skipped", message.from_id)
    if not changed:
        await message.answer("Не нашёл такую выставку 🤔", random_id=_rand_id())
        return

    await message.answer("👎 Пропуск сохранён", random_id=_rand_id())
    await _advance_and_send(message.peer_id)


@bot.on.message(payload={"action": "next"})
async def next_button_handler(message: Message):
    if _is_duplicate(message):
        return
    await _advance_and_send(message.peer_id)


# --- Резервные текстовые хендлеры (на случай ввода вручную) ---

@bot.on.message(text=["👍 Лайк", "👎 Скип", "➡️ Следующая"])
async def fallback_text_handler(message: Message):
    """Если пользователь ввёл текст кнопки руками — обрабатываем как кнопку."""
    if _is_duplicate(message):
        return
    text_lower = (message.text or "").lower()
    state = _get_state(message.peer_id)
    async with state["lock"]:
        current = (
            state["queue"][state["index"]]
            if 0 <= state["index"] < len(state["queue"])
            else None
        )

    if "лайк" in text_lower:
        if current is None:
            await message.answer("Нечего лайкать 🙂", random_id=_rand_id())
            return
        changed = await _mark_event(current["id"], "liked", message.from_id)
        if not changed:
            await message.answer("Не нашёл такую выставку 🤔", random_id=_rand_id())
            return
        await message.answer("👍 Лайк сохранён", random_id=_rand_id())
        await _advance_and_send(message.peer_id)
        return

    if "скип" in text_lower:
        if current is None:
            await message.answer("Нечего пропускать 🙂", random_id=_rand_id())
            return
        changed = await _mark_event(current["id"], "skipped", message.from_id)
        if not changed:
            await message.answer("Не нашёл такую выставку 🤔", random_id=_rand_id())
            return
        await message.answer("👎 Пропуск сохранён", random_id=_rand_id())
        await _advance_and_send(message.peer_id)
        return

    if "следующая" in text_lower:
        await _advance_and_send(message.peer_id)
        return


if __name__ == "__main__":
    import sys
    from src.bot.single_instance import acquire_bot_lock, configure_stdio

    configure_stdio()

    if "--test-photo" in sys.argv:
        if len(sys.argv) > 2:
            asyncio.run(_test_photo(int(sys.argv[2])))
        else:
            print("Использование: python -m src.bot.vk_recs_bot --test-photo <peer_id>")
    else:
        group_id = acquire_bot_lock(TOKEN, "vk_recs_bot")
        print(
            f"🚀 VK бот разметки запущен... "
            f"(сообщество {group_id}, PID {os.getpid()})"
        )
        bot.run()