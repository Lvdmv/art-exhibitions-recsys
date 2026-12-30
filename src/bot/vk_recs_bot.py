"""VK-бот разметки: показывает карточки выставок с кнопками 👍/👎.

Отдельный процесс и отдельный токен сообщества (VK_RECS_GROUP_TOKEN),
чтобы не конфликтовать с ботом выдачи (src/bot/vk_bot.py).
"""

import os
import io
import random
import re
import asyncio
import time
from collections import defaultdict

import aiohttp
from dotenv import load_dotenv
from vkbottle.bot import Bot, Message, MessageEvent
from vkbottle import (
    VKAPIError,
    Callback,
    GroupEventType,
    Keyboard,
    KeyboardButtonColor,
    PhotoMessageUploader,
    Text,
)
from sqlalchemy import text

from src.bot.vk_anti_spam import VKAntiSpam
from src.database.db import engine
from src.feedback import log_interaction
from src.smart_ranker import (
    get_labeling_queue,
    count_progress,
    save_recs_photo_attachment,
    LABELING_TARGET,
)

load_dotenv()
TOKEN = os.getenv("VK_RECS_GROUP_TOKEN")
if not TOKEN:
    raise ValueError("Не задан VK_RECS_GROUP_TOKEN в .env")

bot = Bot(token=TOKEN)
photo_uploader = PhotoMessageUploader(bot.api)
anti_spam = VKAntiSpam("vk_recs_bot")

# --- Состояние ---
# peer_id -> {"queue": [...], "index": int, "lock": asyncio.Lock, "seen": set}
user_state: dict[int, dict] = {}

# Сколько карточек загружаем за раз (раньше было 5 -> бот зацикливался)
QUEUE_BATCH = 50

# Сколько ждём фото (скачивание + загрузка в VK) в рамках показа карточки.
PHOTO_TIMEOUT = 1.5

# Защита от двойного нажатия «➡️ Следующая» (секунд).
NEXT_DEBOUNCE = 2.0

# Дедупликация входящих: peer_id -> {message_id: timestamp}
_processed_messages: dict[int, dict[int, float]] = defaultdict(dict)
_PROCESSED_TTL = 600  # секунд

# Дедупликация callback-событий VK по event_id (повторная доставка).
_recent_events: dict[str, float] = {}
_EVENT_DEDUP_TTL = 600.0


def _rand_id() -> int:
    return random.randint(1, 2**31 - 1)


async def _send_message(
    peer_id: int,
    message: str,
    *,
    keyboard: str | None = None,
    attachment: str | None = None,
) -> bool:
    """Единая отправка сообщений: лимит на peer_id и обработка VKAPIError."""
    kwargs = {"message": message, "random_id": _rand_id()}
    if keyboard:
        kwargs["keyboard"] = keyboard
    if attachment:
        kwargs["attachment"] = attachment
    return await anti_spam.send(bot.api, peer_id, **kwargs)


# URL картинки -> готовый attachment ("photo-123_456"), чтобы не грузить дважды
_photo_cache: dict[str, str] = {}

# Фоновые загрузки фото, не успевшие уложиться в PHOTO_TIMEOUT.
_bg_tasks: set[asyncio.Task] = set()

# (peer_id, event_id) -> задача скачивания/загрузки фото (в т.ч. предзагрузки)
_inflight_photo_tasks: dict[tuple[int, int], asyncio.Task] = {}


def _track_bg_task(task: asyncio.Task) -> None:
    _bg_tasks.add(task)

    def _done(done: asyncio.Task) -> None:
        _bg_tasks.discard(done)
        if done.cancelled():
            return
        exc = done.exception()
        if exc is not None:
            print(
                f"vk_recs_bot: ошибка фоновой загрузки фото "
                f"[{type(exc).__name__}]: {exc}",
                flush=True,
            )

    task.add_done_callback(_done)


def _start_photo_upload(
    peer_id: int, event_id: int, image_url: str
) -> asyncio.Task:
    """Возвращает существующую или запускает фоновую загрузку фото события."""
    key = (int(peer_id), int(event_id))
    task = _inflight_photo_tasks.get(key)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(upload_photo(peer_id, image_url, event_id))
    _inflight_photo_tasks[key] = task
    _track_bg_task(task)

    def _drop(done: asyncio.Task, key: tuple[int, int] = key) -> None:
        if _inflight_photo_tasks.get(key) is done:
            _inflight_photo_tasks.pop(key, None)

    task.add_done_callback(_drop)
    return task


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


def _is_duplicate_event(event) -> bool:
    event_id = getattr(event, "event_id", None)
    if not event_id:
        return False
    now = time.time()
    for key, ts in list(_recent_events.items()):
        if now - ts > _EVENT_DEDUP_TTL:
            _recent_events.pop(key, None)
    key = str(event_id)
    if key in _recent_events:
        print(
            f"vk_recs_bot: пропуск повторного callback-события {key}",
            flush=True,
        )
        return True
    _recent_events[key] = now
    return False


async def _ack_event(event, snackbar: str | None = None) -> None:
    if not hasattr(event, "send_empty_answer"):
        return
    try:
        if snackbar and hasattr(event, "show_snackbar"):
            await event.show_snackbar(snackbar)
        else:
            await event.send_empty_answer()
    except VKAPIError as e:
        anti_spam.handle_error(e, "callback answer")
    except Exception as e:
        print(f"vk_recs_bot: не удалось ответить на callback ({e})")


def _get_state(peer_id: int) -> dict:
    state = user_state.get(peer_id)
    if state is None:
        state = {
            "queue": [],
            "index": 0,
            "lock": asyncio.Lock(),
            # id всех карточек, показанных в этой сессии: без повторов
            "seen": set(),
            # monotonic-время последнего листания «Следующая»
            "last_next_at": 0.0,
            # id следующей карточки, чьё фото готовится фоном
            "next_event_id": None,
        }
        user_state[peer_id] = state
    return state


async def upload_photo(
    peer_id: int, image_url: str, event_id: int | None = None
) -> str | None:
    """Скачивает картинку, приводит к JPEG, загружает в VK и кэширует.

    Кэш: память (_photo_cache по URL) + events.vk_recs_photo_attachment.
    """
    if not image_url:
        return None
    cached = _photo_cache.get(image_url)
    if cached:
        if event_id is not None:
            await asyncio.to_thread(
                save_recs_photo_attachment, event_id, cached
            )
        return cached

    started = time.perf_counter()
    download_url = _optimized_image_url(image_url)
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(
                download_url,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                if resp.status != 200:
                    print(
                        f"Картинка недоступна: HTTP {resp.status} "
                        f"{download_url}"
                    )
                    return None
                content_type = resp.headers.get("Content-Type", "")
                photo_data = await resp.read()

        downloaded = time.perf_counter()
        data, filename = await asyncio.to_thread(
            _prepare_photo, photo_data, content_type
        )
        photo_io = io.BytesIO(data)
        photo_io.name = filename
        attachment = await photo_uploader.upload(
            file_source=photo_io, peer_id=peer_id
        )
        uploaded = time.perf_counter()
        _photo_cache[image_url] = attachment
        if event_id is not None:
            await asyncio.to_thread(
                save_recs_photo_attachment, event_id, attachment
            )
        print(
            f"vk_recs_bot: фото загружено event={event_id} "
            f"download={downloaded - started:.2f}s "
            f"upload={uploaded - downloaded:.2f}s "
            f"total={uploaded - started:.2f}s",
            flush=True,
        )
        return attachment
    except VKAPIError as e:
        anti_spam.handle_error(e, f"photo upload peer={peer_id}")
        return None
    except Exception as e:
        print(
            f"Ошибка загрузки картинки [{type(e).__name__}]: {e} "
            f"| url={download_url}"
        )
        return None


async def _load_more(peer_id: int) -> bool:
    """Догружает очередь. Возвращает True, если что-то добавилось."""
    state = _get_state(peer_id)
    exclude = set(state["seen"]) | {e["id"] for e in state["queue"]}
    recs = await asyncio.to_thread(
        get_labeling_queue, limit=QUEUE_BATCH, exclude_ids=exclude
    )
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


async def _prefetch_next(peer_id: int, expected_index: int) -> None:
    """Фоном готовит фото следующей карточки к показу.

    Скачивает/заливает в VK и сохраняет vk_recs_photo_attachment в БД,
    чтобы по «➡️ Следующая» отправить карточку без ожидания фото.
    """
    state = _get_state(peer_id)
    next_event = None
    async with state["lock"]:
        if state["index"] != expected_index:
            return
        idx = state["index"]
        if idx + 1 >= len(state["queue"]):
            # Конец текущего батча — заранее догружаем следующий.
            if not await _load_more(peer_id):
                state["next_event_id"] = None
                return
        if idx + 1 < len(state["queue"]):
            next_event = state["queue"][idx + 1]
        if next_event is None:
            state["next_event_id"] = None
            return
        event_id = next_event["id"]
        state["next_event_id"] = event_id
        image_url = (next_event.get("image_url") or "").strip()
        cached = (
            next_event.get("vk_recs_photo_attachment") or ""
        ).strip()

    if not image_url:
        return
    if cached:
        return

    mem_cached = _photo_cache.get(image_url)
    if mem_cached:
        await asyncio.to_thread(
            save_recs_photo_attachment, event_id, mem_cached
        )
        next_event["vk_recs_photo_attachment"] = mem_cached
        return

    started = time.perf_counter()
    task = _start_photo_upload(peer_id, event_id, image_url)
    try:
        attachment = await task
    except Exception as e:
        print(
            f"vk_recs_bot: ошибка предзагрузки event={event_id} "
            f"[{type(e).__name__}]: {e}",
            flush=True,
        )
        return
    if attachment:
        next_event["vk_recs_photo_attachment"] = attachment
        print(
            f"vk_recs_bot: предзагрузка event={event_id} готова за "
            f"{time.perf_counter() - started:.2f}s "
            f"(следующая карточка с фото)",
            flush=True,
        )


def _is_unlabeled_event(event_id: int) -> bool:
    """True, если событие ещё не размечено экспертом (expert_status IS NULL).

    Очередь кэшируется в user_state, поэтому событие из кэша могло получить
    экспертную метку уже после загрузки очереди (другой peer, CLI, повторное
    «🚀 Начать» после 👍/👎). Перед показом перепроверяем статус в БД.
    """
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT expert_status FROM events WHERE id = :id"),
                {"id": int(event_id)},
            ).mappings().first()
    except Exception as e:
        print(
            f"vk_recs_bot: не удалось проверить статус event={event_id} ({e}); "
            f"показываю карточку из кэша",
            flush=True,
        )
        return True
    return row is not None and row["expert_status"] is None


async def send_current_event(peer_id: int) -> None:
    """Отправляет текущую выставку. Идемпотентно в рамках state['lock']."""
    state = _get_state(peer_id)
    async with state["lock"]:
        # Ищем следующую карточку, ещё не размеченную экспертом: если очередь
        # кэшированная и событие уже помечено, пропускаем его.
        while True:
            # если очередь пуста или индекс вышел за пределы — догружаем
            if state["index"] >= len(state["queue"]):
                state["queue"] = []
                state["index"] = 0
                if not await _load_more(peer_id):
                    await _send_message(
                        peer_id,
                        "Карточки для разметки закончились. "
                        "Напиши /start, чтобы продолжить.",
                    )
                    return
            candidate = state["queue"][state["index"]]
            if await asyncio.to_thread(_is_unlabeled_event, candidate["id"]):
                event = candidate
                break
            print(
                f"vk_recs_bot: пропуск уже размеченного event={candidate['id']} "
                f"(expert_status IS NOT NULL) peer={peer_id}",
                flush=True,
            )
            state["index"] += 1
        event_id = event["id"]
        next_idx = state["index"] + 1
        state["next_event_id"] = (
            state["queue"][next_idx]["id"]
            if next_idx < len(state["queue"])
            else None
        )
        t_feed = time.perf_counter()
        progress = await asyncio.to_thread(count_progress)
        feed_dt = time.perf_counter() - t_feed
        text_content = format_event(event, progress)

        keyboard = Keyboard(one_time=False, inline=True)
        keyboard.add(
            Callback(
                "👍 Лайк",
                payload={"action": "like", "event_id": event_id},
            ),
            color=KeyboardButtonColor.POSITIVE,
        )
        keyboard.add(
            Callback(
                "👎 Скип",
                payload={"action": "skip", "event_id": event_id},
            ),
            color=KeyboardButtonColor.NEGATIVE,
        )
        keyboard.add(
            Callback("➡️ Следующая", payload={"action": "next"}),
            color=KeyboardButtonColor.PRIMARY,
        )

        # 1) Кэш из БД — сразу attachment без скачивания/загрузки.
        attachment = (
            event.get("vk_recs_photo_attachment") or ""
        ).strip() or None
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
                task = _start_photo_upload(
                    peer_id, event_id, image_url
                )
                try:
                    attachment = await asyncio.wait_for(
                        asyncio.shield(task), timeout=PHOTO_TIMEOUT
                    )
                    photo_status = "uploaded" if attachment else "failed"
                except asyncio.TimeoutError:
                    attachment = None
                    photo_status = f"timeout>{PHOTO_TIMEOUT}s"
                    print(
                        f"vk_recs_bot: фото не успело за {PHOTO_TIMEOUT}s "
                        f"event={event_id} — карточка без фото, "
                        f"загрузка продолжится в фоне",
                        flush=True,
                    )
                photo_dt = time.perf_counter() - t_photo

        print(
            f"vk_recs_bot: карточка peer={peer_id} event={event_id} "
            f"photo={'да' if attachment else 'нет'} ({photo_status})",
            flush=True,
        )
        t_send = time.perf_counter()
        sent = await _send_message(
            peer_id,
            text_content,
            keyboard=keyboard.get_json(),
            attachment=attachment,
        )
        send_dt = time.perf_counter() - t_send
        print(
            f"vk_recs_bot: тайминги peer={peer_id} event={event_id} "
            f"progress={feed_dt:.2f}s photo={photo_dt:.2f}s({photo_status}) "
            f"send={send_dt:.2f}s sent={'да' if sent else 'нет'} "
            f"next_event_id={state.get('next_event_id')}",
            flush=True,
        )
        if not sent:
            # VK отклонил отправку (flood control/captcha/ошибка):
            # не запускаем фоновую загрузку следующей карточки.
            return
        # Фоном готовим фото следующей карточки, пока пользователь смотрит текущую.
        prefetch_task = asyncio.create_task(
            _prefetch_next(peer_id, state["index"])
        )
        _track_bg_task(prefetch_task)


async def _test_photo(peer_id: int) -> None:
    """Диагностика: скачать и загрузить картинку первой карточки в указанный peer_id."""
    for event in await asyncio.to_thread(get_labeling_queue, limit=5):
        if not event.get("image_url"):
            continue
        print(f"Карточка id={event['id']}: {event['image_url']}")
        attachment = await upload_photo(peer_id, event["image_url"], event["id"])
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


def _event_id_from_payload(payload: dict) -> int | None:
    value = payload.get("event_id")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _mark_event_sync(
    event_id: int, status: str, user_id: int | None = None
) -> bool:
    with engine.begin() as conn:
        res = conn.execute(
            text(
                "UPDATE events SET expert_status = :s, "
                "labeled_at = CURRENT_TIMESTAMP, labeled_by = :by "
                "WHERE id = :id"
            ),
            {"s": status, "id": event_id, "by": user_id},
        )
        changed = res.rowcount > 0

    if changed and user_id is not None:
        action = "like" if status == "liked" else "skip"
        log_interaction(
            user_id=user_id,
            event_id=event_id,
            action=action,
            source="vk_recs_bot",
        )
    return changed


async def _mark_event(event_id: int, status: str, user_id: int | None = None) -> bool:
    """Ставит/меняет метку эксперта и дублирует like/skip в user_interactions."""
    return await asyncio.to_thread(
        _mark_event_sync, event_id, status, user_id
    )


async def _advance_and_send(peer_id: int) -> bool:
    """Переход к следующей карточке (только по «➡️ Следующая»).

    Повторное нажатие в течение NEXT_DEBOUNCE секунд игнорируется,
    чтобы карточка не пролистывалась дважды.
    """
    state = _get_state(peer_id)
    now = time.monotonic()
    async with state["lock"]:
        last = float(state.get("last_next_at") or 0.0)
        if now - last < NEXT_DEBOUNCE:
            print(
                f"vk_recs_bot: пропуск повторной «Следующая» "
                f"peer={peer_id} (через {now - last:.2f} с)",
                flush=True,
            )
            return False
        state["last_next_at"] = now
        state["index"] += 1
    await send_current_event(peer_id)
    return True


# --- Обработчики ---

@bot.on.message(text="/start")
async def start_handler(message: Message):
    if _is_duplicate(message):
        return
    if anti_spam.is_button_debounced(message.peer_id, "start"):
        return
    keyboard = Keyboard(one_time=False, inline=False)
    keyboard.add(Text("🚀 Начать"), color=KeyboardButtonColor.PRIMARY)
    progress = await asyncio.to_thread(count_progress)
    await _send_message(
        message.peer_id,
        "Привет! Это инструмент разметки выставок: ставь 👍 или 👎, "
        "а «➡️ Следующая» — если не хочешь оценивать.\n\n"
        f"Размечено {progress['labeled']}/{LABELING_TARGET}, "
        f"в актуальном пуле {progress['pool_labeled']}/{progress['pool_total']}.",
        keyboard=keyboard.get_json(),
    )


@bot.on.message(text="🚀 Начать")
async def start_button_handler(message: Message):
    if _is_duplicate(message):
        return
    if anti_spam.is_button_debounced(message.peer_id, "start_button"):
        return
    state = _get_state(message.peer_id)
    async with state["lock"]:
        # если очередь уже есть — не сбрасываем, чтобы не было дублей,
        # но текущую карточку пришлём заново с её клавиатурой
        if not state["queue"] or state["index"] >= len(state["queue"]):
            state["queue"] = []
            state["index"] = 0
        state["last_next_at"] = 0.0
    await send_current_event(message.peer_id)


@bot.on.message(payload={"action": "like"})
async def like_button_handler(message: Message):
    if _is_duplicate(message):
        return
    if anti_spam.is_button_debounced(message.peer_id, "like"):
        return
    payload = _payload_of(message)
    event_id = payload.get("event_id")
    state = _get_state(message.peer_id)

    if event_id is None:
        await _send_message(message.peer_id, "Не понял, что лайкнуть 🤔")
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
        await _send_message(message.peer_id, "Это уже не актуально 🙂")
        return

    changed = await _mark_event(event_id, "liked", message.from_id)
    if not changed:
        await _send_message(message.peer_id, "Не нашёл такую выставку 🤔")
        return

    await _send_message(message.peer_id, "❤️")


@bot.on.message(payload={"action": "skip"})
async def skip_button_handler(message: Message):
    if _is_duplicate(message):
        return
    if anti_spam.is_button_debounced(message.peer_id, "skip"):
        return
    payload = _payload_of(message)
    event_id = payload.get("event_id")
    state = _get_state(message.peer_id)

    if event_id is None:
        await _send_message(message.peer_id, "Не понял, что пропустить 🤔")
        return

    async with state["lock"]:
        current = (
            state["queue"][state["index"]]
            if 0 <= state["index"] < len(state["queue"])
            else None
        )
    if current is None or current["id"] != event_id:
        await _send_message(message.peer_id, "Это уже не актуально 🙂")
        return

    changed = await _mark_event(event_id, "skipped", message.from_id)
    if not changed:
        await _send_message(message.peer_id, "Не нашёл такую выставку 🤔")
        return

    await _send_message(message.peer_id, "👎")


@bot.on.message(payload={"action": "next"})
async def next_button_handler(message: Message):
    if _is_duplicate(message):
        return
    if anti_spam.is_button_debounced(message.peer_id, "next"):
        return
    await _advance_and_send(message.peer_id)


# Inline callback-кнопки новых карточек: like/skip показывают snackbar и не
# создают новых сообщений в чате; «Следующая» присылает следующую карточку.
@bot.on.raw_event(GroupEventType.MESSAGE_EVENT, dataclass=MessageEvent)
async def message_event_handler(event: MessageEvent):
    if _is_duplicate_event(event):
        return
    payload = _payload_of(event)
    action = payload.get("action")
    peer_id = int(getattr(event, "peer_id", 0) or 0)
    user_id = int(getattr(event, "user_id", 0) or 0)
    if action and anti_spam.is_button_debounced(peer_id, action):
        return

    if action in ("like", "skip"):
        event_id = _event_id_from_payload(payload)
        if event_id is None:
            await _ack_event(event, "Не понял, что оценить 🤔")
            return
        state = _get_state(peer_id)
        async with state["lock"]:
            current = (
                state["queue"][state["index"]]
                if 0 <= state["index"] < len(state["queue"])
                else None
            )
        if current is None or current["id"] != event_id:
            await _ack_event(event, "Это уже не актуально 🙂")
            return
        if action == "like":
            await _ack_event(event, "❤️")
            await _mark_event(event_id, "liked", user_id)
        else:
            await _ack_event(event, "👎")
            await _mark_event(event_id, "skipped", user_id)
        return

    if action == "next":
        await _ack_event(event)
        await _advance_and_send(peer_id)
        return

    await _ack_event(event)


# --- Резервные текстовые хендлеры (на случай ввода вручную) ---

@bot.on.message(text=["👍 Лайк", "👎 Скип", "➡️ Следующая"])
async def fallback_text_handler(message: Message):
    """Если пользователь ввёл текст кнопки руками — обрабатываем как кнопку."""
    if _is_duplicate(message):
        return
    text_lower = (message.text or "").lower()
    if "следующая" in text_lower:
        action_key = "next"
    elif "лайк" in text_lower:
        action_key = "like"
    elif "скип" in text_lower:
        action_key = "skip"
    else:
        action_key = "text"
    if anti_spam.is_button_debounced(message.peer_id, action_key):
        return
    state = _get_state(message.peer_id)
    async with state["lock"]:
        current = (
            state["queue"][state["index"]]
            if 0 <= state["index"] < len(state["queue"])
            else None
        )

    if current is None and any(
        word in text_lower for word in ("лайк", "скип", "следующая")
    ):
        print(
            f"vk_recs_bot: нет активной карточки "
            f"(peer={message.peer_id}, text={message.text!r}, "
            f"payload={_payload_of(message)!r})",
            flush=True,
        )
        if "следующая" in text_lower:
            await send_current_event(message.peer_id)
            return
        # Карточка потеряна (например, после перезапуска или старый текст
        # без payload) — не тупим, а загружаем/показываем актуальную.
        await send_current_event(message.peer_id)
        return

    if "лайк" in text_lower:
        changed = await _mark_event(current["id"], "liked", message.from_id)
        if not changed:
            await _send_message(message.peer_id, "Не нашёл такую выставку 🤔")
            return
        await _send_message(message.peer_id, "❤️")
        return

    if "скип" in text_lower:
        changed = await _mark_event(current["id"], "skipped", message.from_id)
        if not changed:
            await _send_message(message.peer_id, "Не нашёл такую выставку 🤔")
            return
        await _send_message(message.peer_id, "👎")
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