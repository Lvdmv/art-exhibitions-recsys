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
from src.smart_ranker import get_next_recommendations

load_dotenv()
TOKEN = os.getenv("VK_GROUP_TOKEN")
if not TOKEN:
    raise ValueError("Не задан VK_GROUP_TOKEN в .env")

bot = Bot(token=TOKEN)
photo_uploader = PhotoMessageUploader(bot.api)

# --- Состояние ---
# peer_id -> {"queue": [...], "index": int, "lock": asyncio.Lock}
user_state: dict[int, dict] = {}

# Дедупликация входящих: peer_id -> {message_id: timestamp}
_processed_messages: dict[int, dict[int, float]] = defaultdict(dict)
_PROCESSED_TTL = 600  # секунд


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


def _get_state(peer_id: int) -> dict:
    state = user_state.get(peer_id)
    if state is None:
        state = {"queue": [], "index": 0, "lock": asyncio.Lock()}
        user_state[peer_id] = state
    return state


async def upload_photo(peer_id: int, image_url: str) -> str | None:
    if not image_url:
        return None
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(image_url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    return None
                photo_data = await resp.read()

        photo_io = io.BytesIO(photo_data)
        photo_io.name = "photo.jpg"  # <-- ДОБАВИТЬ ЭТУ СТРОКУ
        return await photo_uploader.upload(file_source=photo_io, peer_id=peer_id)
    except Exception as e:
        print(f"Ошибка загрузки картинки: {e}")
        return None


async def _load_more(peer_id: int) -> bool:
    """Догружает очередь. Возвращает True, если что-то добавилось."""
    state = _get_state(peer_id)
    recs = get_next_recommendations(limit=5)
    if not recs:
        return False
    # отфильтруем те, что уже в очереди (на всякий случай)
    existing_ids = {e["id"] for e in state["queue"]}
    recs = [r for r in recs if r["id"] not in existing_ids]
    if not recs:
        return False
    state["queue"].extend(recs)
    return True


async def send_current_event(peer_id: int) -> None:
    """Отправляет текущую выставку. Идемпотентно в рамках state['lock']."""
    state = _get_state(peer_id)
    async with state["lock"]:
        # если очередь пуста или индекс вышел за пределы — догружаем
        if state["index"] >= len(state["queue"]):
            # сброс: всё, что показано, уже вне очереди
            if state["index"] >= len(state["queue"]):
                state["queue"] = []
                state["index"] = 0
            if not await _load_more(peer_id):
                await bot.api.messages.send(
                    peer_id=peer_id,
                    message="🎉 Все выставки оценены! Ты молодец.",
                    random_id=_rand_id(),
                )
                return

        # на случай, если после _load_more всё ещё пусто
        if state["index"] >= len(state["queue"]):
            await bot.api.messages.send(
                peer_id=peer_id,
                message="🎉 Все выставки оценены! Ты молодец.",
                random_id=_rand_id(),
            )
            return

        event = state["queue"][state["index"]]
        event_id = event["id"]
        title = event["title"]
        url = event["url"]
        category = event.get("category")
        city = event.get("city")
        start_date = event.get("start_date")

        text_content = f"{title}\n\n"
        if category:
            text_content += f"Категория: {category}\n"
        if city:
            text_content += f"Город: {city}\n"
        if start_date:
            text_content += f"Дата: {str(start_date).split(' ')[0]}\n"
        text_content += f"\nСсылка: {url}"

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


async def _mark_event(event_id: int, status: str) -> bool:
    """Идемпотентная отметка. True — если статус реально изменился."""
    with engine.begin() as conn:
        res = conn.execute(
            text(
                "UPDATE events SET expert_status = :s "
                "WHERE id = :id AND (expert_status IS NULL OR expert_status = '')"
            ),
            {"s": status, "id": event_id},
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
    await message.answer(
        "Привет! Нажми на кнопку «🚀 Начать», чтобы получить рекомендации.",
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
        await message.answer("Рекомендации уже идут выше 👆", random_id=_rand_id())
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

    changed = await _mark_event(event_id, "liked")
    if not changed:
        await message.answer("Уже оценено ранее ✅", random_id=_rand_id())
        return

    await message.answer("🔥 Добавлено в избранное!", random_id=_rand_id())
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

    changed = await _mark_event(event_id, "skipped")
    if not changed:
        await message.answer("Уже оценено ранее ✅", random_id=_rand_id())
        return

    await message.answer("❌ Пропущено.", random_id=_rand_id())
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
        changed = await _mark_event(current["id"], "liked")
        if not changed:
            await message.answer("Уже оценено ранее ✅", random_id=_rand_id())
            return
        await message.answer("🔥 Добавлено в избранное!", random_id=_rand_id())
        await _advance_and_send(message.peer_id)
        return

    if "скип" in text_lower:
        if current is None:
            await message.answer("Нечего пропускать 🙂", random_id=_rand_id())
            return
        changed = await _mark_event(current["id"], "skipped")
        if not changed:
            await message.answer("Уже оценено ранее ✅", random_id=_rand_id())
            return
        await message.answer("❌ Пропущено.", random_id=_rand_id())
        await _advance_and_send(message.peer_id)
        return

    if "следующая" in text_lower:
        await _advance_and_send(message.peer_id)
        return


if __name__ == "__main__":
    print("🚀 VK Бот запущен...")
    bot.run_forever()