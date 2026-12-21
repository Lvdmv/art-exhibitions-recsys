"""VK-бот выдачи: показывает актуальные выставки (без картинок).

Основной бот сообщества (VK_GROUP_TOKEN), чтобы не конфликтовать
с ботом-разметчиком (src/bot/vk_recs_bot.py).

Список строится в src/ranking/serving.py::get_top_events().
"""

import asyncio
import os
import random
import time
from collections import defaultdict
from datetime import date, datetime

from dotenv import load_dotenv
from vkbottle import Keyboard, KeyboardButtonColor, Text
from vkbottle.bot import Bot, Message

from src.ranking.retrieval import effective_end_date
from src.ranking.serving import gallery_name, get_top_events

load_dotenv()
TOKEN = os.getenv("VK_GROUP_TOKEN")
if not TOKEN:
    raise ValueError(
        "Не задан VK_GROUP_TOKEN в .env "
        "(токен сообщества для бота выдачи)"
    )

bot = Bot(token=TOKEN)

# peer_id -> {"pages": [...], "next_page": int, "lock": asyncio.Lock}
user_state: dict[int, dict] = {}

# Дедупликация входящих: peer_id -> {message_id: timestamp}
_processed_messages: dict[int, dict[int, float]] = defaultdict(dict)
_PROCESSED_TTL = 600

HEADER = "🎨 Актуальные выставки"
PAGE_MAX_ITEMS = 20
PAGE_MAX_CHARS = 3500
TITLE_MAX_LEN = 120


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


def _payload_of(message: Message) -> dict:
    if isinstance(message.payload, dict):
        return message.payload
    if isinstance(message.payload, str) and message.payload:
        try:
            import json

            return json.loads(message.payload)
        except Exception:
            return {}
    return {}


def _get_state(peer_id: int) -> dict:
    state = user_state.get(peer_id)
    if state is None:
        state = {
            "pages": [],
            "next_page": 0,
            "lock": asyncio.Lock(),
        }
        user_state[peer_id] = state
    return state


def _as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def _fmt_day(value, today: date) -> str:
    if value is None:
        return ""
    if value.year != today.year:
        return value.strftime("%d.%m.%Y")
    return value.strftime("%d.%m")


def format_dates(event, today: date | None = None) -> str:
    """Короткая строка дат: «до 25.12», «11.12–25.12», «с 22.01 (~до 22.02)»."""
    today = today or date.today()
    start = _as_date(event.get("start_date"))
    end = _as_date(event.get("end_date"))

    if start is None:
        return f"до {_fmt_day(end, today)}" if end else ""

    assumed_end = None
    if end is None:
        eff = effective_end_date(event)
        assumed_end = _as_date(eff)

    if start <= today:
        if end is not None:
            return f"до {_fmt_day(end, today)}"
        if assumed_end is not None:
            return f"до ~{_fmt_day(assumed_end, today)}"
        return f"с {_fmt_day(start, today)}"

    if end is not None:
        return f"{_fmt_day(start, today)}–{_fmt_day(end, today)}"
    if assumed_end is not None:
        return f"с {_fmt_day(start, today)} (~до {_fmt_day(assumed_end, today)})"
    return f"с {_fmt_day(start, today)}"


def _clean_title(title, max_len: int = TITLE_MAX_LEN) -> str:
    text = " ".join(str(title or "").split())
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "Без названия"


def format_event_line(index: int, event, today: date | None = None) -> str:
    """Строка списка: сначала галерея, затем выставка и даты."""
    gallery = gallery_name(event)
    title = _clean_title(event.get("title"))
    dates = format_dates(event, today)
    line = f"{index}. {gallery} — {title}"
    if dates:
        line += f" ({dates})"
    return line


def build_pages(events, today: date | None = None) -> list[dict]:
    """Разбивает список на страницы под лимит сообщения VK (4096 символов)."""
    today = today or date.today()
    if not events:
        return [{"text": "Сейчас актуальных выставок нет.", "start": 0, "end": 0}]

    lines = [
        format_event_line(i, event, today)
        for i, event in enumerate(events, start=1)
    ]

    pages = []
    current: list[str] = []
    page_start = 0
    current_len = len(HEADER)
    for pos, line in enumerate(lines):
        if current and (
            len(current) >= PAGE_MAX_ITEMS
            or current_len + 1 + len(line) > PAGE_MAX_CHARS
        ):
            pages.append(
                {
                    "text": HEADER + "\n\n" + "\n".join(current),
                    "start": page_start,
                    "end": pos,
                }
            )
            current = []
            page_start = pos
            current_len = len(HEADER)
        current.append(line)
        current_len += len(line) + 1

    if current:
        pages.append(
            {
                "text": HEADER + "\n\n" + "\n".join(current),
                "start": page_start,
                "end": len(lines),
            }
        )

    if len(pages) > 1:
        total = len(pages)
        for i, page in enumerate(pages, start=1):
            page["text"] = page["text"].replace(
                HEADER, f"{HEADER} · часть {i}/{total}", 1
            )
    return pages


def _keyboard_for(page_index: int, pages: list[dict]) -> str:
    keyboard = Keyboard(one_time=False, inline=False)
    if page_index + 1 < len(pages):
        keyboard.add(
            Text(
                "Показать ещё",
                payload={"action": "more", "page": page_index + 1},
            ),
            color=KeyboardButtonColor.PRIMARY,
        )
    keyboard.add(
        Text("🔄 Обновить", payload={"action": "refresh"}),
        color=KeyboardButtonColor.SECONDARY,
    )
    return keyboard.get_json()


async def _send_page(message: Message, page_index: int, fresh: bool = False) -> None:
    """Строит (если fresh) список и отправляет страницу page_index."""
    peer_id = message.peer_id
    state = _get_state(peer_id)
    async with state["lock"]:
        if fresh or not state["pages"]:
            events = get_top_events()
            state["pages"] = build_pages(events)
            state["next_page"] = 0

        pages = state["pages"]
        if not 0 <= page_index < len(pages):
            await message.answer(
                "Список устарел — нажмите «🔄 Обновить».",
                random_id=_rand_id(),
            )
            return

        page = pages[page_index]
        state["next_page"] = page_index + 1
        keyboard = _keyboard_for(page_index, pages)

    await message.answer(
        page["text"],
        keyboard=keyboard,
        random_id=_rand_id(),
    )


@bot.on.message(text="/start")
async def start_handler(message: Message):
    if _is_duplicate(message):
        return
    keyboard = Keyboard(one_time=False, inline=False)
    keyboard.add(
        Text("🎨 Актуальные выставки", payload={"action": "show"}),
        color=KeyboardButtonColor.PRIMARY,
    )
    await message.answer(
        "Привет! Здесь можно посмотреть выставки, которые идут сейчас "
        "или ещё не закончились.",
        keyboard=keyboard.get_json(),
        random_id=_rand_id(),
    )


@bot.on.message(payload={"action": "show"})
async def show_handler(message: Message):
    if _is_duplicate(message):
        return
    await _send_page(message, 0, fresh=True)


@bot.on.message(payload={"action": "refresh"})
async def refresh_handler(message: Message):
    if _is_duplicate(message):
        return
    await _send_page(message, 0, fresh=True)


@bot.on.message(payload={"action": "more"})
async def more_handler(message: Message):
    if _is_duplicate(message):
        return
    payload = _payload_of(message)
    page_index = payload.get("page")
    if not isinstance(page_index, int):
        await message.answer(
            "Не понял, какую часть показать. Нажмите «🔄 Обновить».",
            random_id=_rand_id(),
        )
        return

    state = _get_state(message.peer_id)
    async with state["lock"]:
        pages = state["pages"]
        next_page = state["next_page"]
    if not pages:
        await message.answer(
            "Список устарел — нажмите «🔄 Обновить».",
            random_id=_rand_id(),
        )
        return
    if page_index >= len(pages):
        await message.answer(
            "Это все актуальные выставки. Нажмите «🔄 Обновить», "
            "чтобы проверить новые.",
            random_id=_rand_id(),
        )
        return
    if page_index != next_page:
        await message.answer(
            "Этот список уже устарел — нажмите «🔄 Обновить».",
            random_id=_rand_id(),
        )
        return
    await _send_page(message, page_index)


@bot.on.message(text=["Показать ещё", "Показать еще"])
async def more_text_handler(message: Message):
    if _is_duplicate(message):
        return
    state = _get_state(message.peer_id)
    async with state["lock"]:
        pages = state["pages"]
        next_page = state["next_page"]
    if not pages:
        await _send_page(message, 0, fresh=True)
        return
    if next_page < len(pages):
        await _send_page(message, next_page)
    else:
        await message.answer(
            "Это все актуальные выставки. Нажмите «🔄 Обновить», "
            "чтобы проверить новые.",
            random_id=_rand_id(),
        )


@bot.on.message(text=["🔄 Обновить", "🎨 Актуальные выставки", "Актуальные выставки"])
async def refresh_text_handler(message: Message):
    if _is_duplicate(message):
        return
    await _send_page(message, 0, fresh=True)


if __name__ == "__main__":
    import sys
    from src.bot.single_instance import acquire_bot_lock, configure_stdio

    configure_stdio()

    if "--preview" in sys.argv:
        pages = build_pages(get_top_events())
        print(f"Страниц: {len(pages)}")
        for i, page in enumerate(pages, start=1):
            print(f"\n===== страница {i}/{len(pages)} ({len(page['text'])} симв.) =====")
            print(page["text"])
    else:
        group_id = acquire_bot_lock(TOKEN, "vk_bot")
        print(
            f"🚀 VK бот выдачи запущен... "
            f"(сообщество {group_id}, PID {os.getpid()})"
        )
        bot.run()
