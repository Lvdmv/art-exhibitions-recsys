import argparse
import ollama
import json
import re
from sqlalchemy import text
from src.database.db import engine
from datetime import date, datetime
import config
from src.utils import is_date_confirmed, validate_dates

_LLM_GARBAGE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_PLACEHOLDER_DATE_RE = re.compile(r"\bYYYY-MM-DD\b", re.IGNORECASE)
_INVALID_TEXT_VALUES = {"", "N/A", "Undefined", "None", "null"}
_ALLOWED_CATEGORIES = {
    "Современное искусство",
    "Классика",
    "Декоративно-прикладное",
    "Фотография",
    "Другое",
}
_ALLOWED_CONTENT_TYPES = {
    "event",
    "digest",
    "news",
    "promo",
    "merch",
    "open_call",
    "other",
}
_CONTENT_TYPE_ALIASES = {
    "событие": "event",
    "анонс": "event",
    "выставка": "event",
    "дайджест": "digest",
    "подборка": "digest",
    "обзор": "digest",
    "новость": "news",
    "новости": "news",
    "промо": "promo",
    "акция": "promo",
    "реклама": "promo",
    "мерч": "merch",
    "сувениры": "merch",
    "опен_колл": "open_call",
    "опенколл": "open_call",
    "другое": "other",
    "прочее": "other",
}
_UNCERTAIN_TOKENS = {
    "",
    "uncertain",
    "unknown",
    "none",
    "null",
    "nil",
    "n/a",
    "na",
    "не_уверен",
    "неуверен",
    "неясно",
    "неизвестно",
    "не_определено",
    "неопределено",
    "?",
}
_LLM_TIMEOUT_SECONDS = 180
_LLM_NUM_PREDICT = 600
_LLM_TEXT_MAX_CHARS = 2000
_SENTENCE_END_RE = re.compile(r"[.!?…](?=\s|$)|\n+")


def truncate_text_for_llm(text_value: str, limit: int = _LLM_TEXT_MAX_CHARS):
    """Обрезает текст по границе предложения (или пробела), не по середине слова.

    Возвращает (текст, был_ли_обрезан).
    """
    text_value = text_value or ""
    if len(text_value) <= limit:
        return text_value, False

    cut = None
    for match in _SENTENCE_END_RE.finditer(text_value[:limit]):
        cut = match.end()
    if cut is None or cut < limit // 2:
        whitespace_cut = text_value.rfind(" ", 0, limit)
        cut = whitespace_cut if whitespace_cut >= limit // 2 else limit
    return text_value[:cut].rstrip(), True

def clean_llm_text(value):
    """Оставляет осмысленную строку от LLM или возвращает None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value in _INVALID_TEXT_VALUES:
        return None
    if _LLM_GARBAGE_RE.search(value) or _PLACEHOLDER_DATE_RE.search(value):
        return None
    return value


def clean_summary(value):
    value = clean_llm_text(value)
    if value and (
        "event not found" in value.lower()
        or "не найдено" in value.lower()
    ):
        return None
    return value


def _norm_token(value):
    value = str(value or "").strip().lower().replace("ё", "е")
    return re.sub(r"[\s_-]+", "_", value)


def clean_content_type(value):
    """Нормализует content_type от LLM; uncertain/NULL/мусор -> None."""
    if isinstance(value, bool) or value is None:
        return None
    token = _norm_token(value)
    if token in _UNCERTAIN_TOKENS:
        return None
    if token in _ALLOWED_CONTENT_TYPES:
        return token
    return _CONTENT_TYPE_ALIASES.get(token)


def clean_is_single_event(value):
    """Нормализует is_single_event от LLM; uncertain/NULL/мусор -> None."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    token = _norm_token(value)
    if token in _UNCERTAIN_TOKENS:
        return None
    if token in {"true", "да", "yes", "1", "один", "одно", "single"}:
        return True
    if token in {
        "false",
        "нет",
        "no",
        "0",
        "несколько",
        "не_одно",
        "multi",
        "compilation",
        "подборка",
        "дайджест",
    }:
        return False
    return None


def classification_params(row, extracted):
    """Готовит content_type/is_single_event, не затирая поля при uncertain."""
    llm_content_type = clean_content_type(extracted.get("content_type"))
    existing_content_type = clean_content_type(row.get("content_type"))
    content_type = llm_content_type or existing_content_type

    llm_is_single = clean_is_single_event(extracted.get("is_single_event"))
    existing_is_single = row.get("is_single_event")
    if not isinstance(existing_is_single, bool):
        existing_is_single = None
    is_single_event = (
        llm_is_single if llm_is_single is not None else existing_is_single
    )
    if content_type == "event":
        if is_single_event is False:
            # Противоречие: модель вернула «event» вместе с
            # is_single_event=false. Событие обязано быть одиночным
            # (audit event_false_or_not_true), поэтому понижаем тип до
            # «other» (согласованный вариант 2b; фид это не расширяет).
            content_type = "other"
        elif is_single_event is None:
            is_single_event = True
    elif content_type is not None:
        is_single_event = False
    return {
        "content_type": content_type,
        "is_single_event": is_single_event,
    }


def _format_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value.isoformat()


def build_image_hint(row):
    """Проверенные vision-данные с афиши — подсказка для текстовой модели."""
    parts = []
    if row.get("image_title"):
        parts.append(f"название: {row['image_title']}")
    if row.get("image_author"):
        parts.append(f"автор: {row['image_author']}")
    start = _format_date(row.get("image_start_date"))
    end = _format_date(row.get("image_end_date"))
    if start or end:
        parts.append(f"даты: {start or '?'} — {end or '?'}")
    return "; ".join(parts)


def _as_plain_date(value):
    """Приводит значение даты/времени к datetime.date (или None)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value).strip()).date()
    except ValueError:
        return None


def _is_placeholder_start(existing_value, reference_date):
    """Существующий start_date — «плейсхолдер» (нет реальной даты начала)?

    Плейсхолдер — это пустое значение или дата, совпадающая с датой
    публикации (парсер/LLM подставили published_at, когда настоящей даты
    начала в источнике не было; см. класс «start_date = published_at»).
    Только такой start_date разрешено перезаписывать датой от LLM.
    """
    if existing_value is None:
        return True
    existing = _as_plain_date(existing_value)
    if existing is None:
        return True
    reference = _as_plain_date(reference_date)
    return reference is not None and existing == reference


def build_update_params(row, extracted):
    """Готовит безопасные поля UPDATE.

    Для полей, которые LLM заполняет содержательно (title, summary,
    category, address, city, content_type/is_single_event), значение LLM —
    источник истины: оно используется, если модель его вернула
    (не NULL/uncertain), иначе сохраняется существующее (см.
    classification_params и обработку title/summary/category ниже).

    Для start_date источник истины — тоже LLM, но с защитой: дата от LLM
    должна быть подтверждена текстом/афишей (is_date_confirmed) и
    перезаписывает существующее значение только если оно «плейсхолдер»
    (пустое или равное дате публикации). Реальную дату начала (сайт-парсер,
    прошлый прогон LLM/vision) не трогаем — она надёжнее текстовой догадки.
    """
    reference_date = row.get("published_at") or row.get("created_at")
    existing_start = row.get("start_date") or row.get("image_start_date")
    raw_llm_start = parse_date(extracted.get("start_date"))
    llm_start = raw_llm_start
    if llm_start is not None and not is_date_confirmed(
        row.get("raw_text"),
        llm_start,
        reference_date=reference_date,
        image_date=row.get("image_start_date"),
    ):
        # LLM могла подставить дату из reference_date (даты публикации/
        # импорта), если в тексте/на афише дат нет: такую дату не используем.
        llm_start = None

    placeholder = _is_placeholder_start(existing_start, reference_date)
    if llm_start is not None and placeholder:
        # LLM — источник истины для начала: перезаписываем плейсхолдер.
        if _as_plain_date(existing_start) != llm_start:
            print(
                f"  start_date: ID {row.get('id')}: LLM {llm_start} "
                f"перезаписывает {existing_start}"
            )
        start_val = llm_start
    else:
        if raw_llm_start is not None and llm_start is None and placeholder:
            print(
                f"  WARNING: ID {row.get('id')}: неподтверждённый start_date "
                f"{raw_llm_start} от LLM не используется"
            )
        start_val = existing_start
    end_val = row.get("end_date")
    end_from_llm = False
    if end_val is None:
        end_val = row.get("image_end_date")
    if end_val is None:
        end_val = parse_date(extracted.get("end_date"))
        end_from_llm = end_val is not None
    start_val, end_val = validate_dates(
        start_val, end_val, row["published_at"]
    )
    if end_from_llm and end_val is not None and not is_date_confirmed(
        row.get("raw_text"),
        end_val,
        reference_date=start_val or reference_date,
        image_date=row.get("image_end_date"),
    ):
        # LLM указала дату окончания, которой нет в тексте поста (часто
        # придуманный год или «последние три дня» -> случайная дата).
        # Не сохраняем неподтверждённую дату: событие получит +1 месяц.
        print(
            f"  WARNING: ID {row.get('id')}: неподтверждённый end_date "
            f"{end_val} от LLM сброшен в NULL"
        )
        end_val = None

    title_val = clean_llm_text(extracted.get("title"))
    if not title_val:
        title_val = (
            clean_llm_text(row.get("image_title"))
            or clean_llm_text(row.get("title"))
            or clean_llm_text(str(row.get("raw_text") or "")[:70])
            or "Без названия"
        )

    summary_val = clean_summary(extracted.get("summary"))
    if summary_val is None:
        summary_val = clean_summary(row.get("summary"))

    category_val = clean_llm_text(extracted.get("category"))
    if category_val not in _ALLOWED_CATEGORIES:
        category_val = clean_llm_text(row.get("category"))
    if category_val not in _ALLOWED_CATEGORIES:
        # Модель распознала событие, но не дала допустимую категорию:
        # не оставляем строку навсегда в очереди (summary IS NULL OR category IS NULL).
        category_val = "Другое"

    if summary_val is None:
        # Fallback, если модель вернула событие без summary: берём сырой текст,
        # чтобы запись завершила LLM-очередь и получила эмбеддинг.
        raw_preview = re.sub(r"\s+", " ", str(row.get("raw_text") or "")).strip()
        summary_val = raw_preview[:300].rstrip() or title_val

    addr_val = (
        clean_llm_text(extracted.get("address"))
        or clean_llm_text(row.get("address"))
    )
    city_val = (
        clean_llm_text(extracted.get("city"))
        or clean_llm_text(row.get("city"))
        or "Санкт-Петербург"
    )
    classification = classification_params(row, extracted)

    return {
        "title": title_val,
        "start_date": start_val,
        "end_date": end_val,
        "address": addr_val,
        "city": city_val,
        "summary": summary_val,
        "category": category_val,
        "content_type": classification["content_type"],
        "is_single_event": classification["is_single_event"],
        "id": row["id"],
    }

def extract_with_llm(
    raw_text: str, image_hint: str = "", reference_date=None
):
    """Просит локальную модель извлечь данные и вернуть JSON.

    reference_date — дата публикации поста: от неё, а не от «сегодня»,
    отсчитываются годы у дат без года, чтобы старые посты не получали
    даты окончания в будущем.
    """
    if not raw_text:
        return None

    ref = reference_date or datetime.now()
    ref_iso = _format_date(ref)
    image_hint_block = image_hint or "нет"
    # Промпт (инструкция) для модели
    prompt = f"""
            Ты — опытный арт-критик и куратор. Твоя задача — проанализировать текст поста и вернуть краткую карточку события или классификацию контента.

            Если это анонс культурного события (выставка, лекция, концерт, экскурсия, мастер-класс, встреча, перформанс), извлеки:
            1. Краткое описание (summary) — напиши 1-2 предложения, которые объясняют СУТЬ события (о чём оно, какие темы поднимает, какие художники участвуют). НЕ ПЕРЕПИСЫВАЙ текст поста, а СФОРМУЛИРУЙ его кратко. Пиши ТОЛЬКО на русском языке, без английских слов.
            2. Название (title) — на основе summary сделай короткий (до 70 символов) и привлекательный заголовок. Если это выставка, укажи её название в кавычках. НЕ КОПИРУЙ первую строку поста и НЕ ПОВТОРЯЙ summary.
            3. Дату начала в формате YYYY-MM-DD (start_date).
            4. Дату окончания в формате YYYY-MM-DD (end_date).
            5. Город (city) — если можешь определить (например, Музей A — Санкт-Петербург, Галерея B — Москва). Если не знаешь, оставь пустую строку.
            6. Адрес (address). Если нет, оставь пустую строку.
            7. Категорию (category) — выбери ОДНО из: "Современное искусство", "Классика", "Декоративно-прикладное", "Фотография", "Другое".
               Не ставь "Современное искусство" для классиков XIX–XX веков, музейных собраний, советской/ленинградской классики, мемориальных/юбилейных выставок и книжной графики классиков — для них выбирай "Классика" (или "Другое", если это лекция/событие, а не выставка). "Современное искусство" — только для актуального современного искусства (живущие/актуальные художники, contemporary art, современные практики).
            8. content_type — выбери ОДНО из: "event", "digest", "news", "promo", "merch", "open_call", "other".
               - "event" — анонс или приглашение на ОДНО конкретное событие/выставку (есть даты, место, призыв прийти). Если в рамках одной выставки упомянуты вернисаж, творческая встреча или медиация — это всё равно event.
               - "digest" — ТОЛЬКО подборка/список/афиша недели/дайджест НЕСКОЛЬКИХ разных выставок или событий (несколько пунктов, площадок, ссылок). Не ставь digest для новости или итогов года.
               - "news" — новость, репортаж о прошедшем событии («состоялся», «прошло», «отпраздновал»), объявление об открытии/назначении/перестановках, итоги года, юбилей, воспоминание. Новость или итоги года — это news, даже если в тексте упомянуто несколько фактов/событий/выставок. Рассказ об одном проекте/событии — news, а не digest.
               - "promo" — акция, скидка, розыгрыш, промокод, подписка, абонемент, клубная/подарочная карта (например, «Карта „Гость“»), призыв купить билет или подписаться. Даже если упоминается событие — это promo.
               - "merch" — мерч, сувениры, свечи, каталог товаров, магазин, товар (пост продаёт или предлагает купить сувенир/товар). Если основная тема поста — выставка или экспонаты, а книга/каталог лишь упомянуты, это event, а не merch.
               - "open_call" — open call, приём заявок, набор участников, конкурс, грант.
               - "other" — не событие: режим/график работы, приветствие, знакомство сообщества, поздравление (в том числе новогоднее, даже если далее указан график и имя художника), благодарность, приглашение к партнёрству/коллаборациям, прочее без конкретного события.
               Если не можешь уверенно определить content_type — верни null.
            9. is_single_event — true или false:
               - true — пост описывает ОДНО конкретное событие/выставку/проект (обычно content_type="event"); несколько мероприятий вокруг одной выставки (вернисаж + встреча + медиация) — это true;
               - false — пост объединяет несколько РАЗНЫХ выставок/событий/площадок, это подборка/дайджест/афиша недели, либо это news/promo/merch/open_call/other.
               Если не уверен — верни null.
            10. Если пост про премию/награду/конкурс как ПРОЦЕСС (этапы, туры, результаты, голосование, объявление или представление участников, «стали известны», приём заявок), а не анонс конкретной выставки — верни content_type="news" (допустимо "promo"/"open_call"/"other"), is_single_event=false. content_type="event" и is_single_event=true оставляй только если пост анонсирует саму выставку (например, «выставка номинантов» с датами и местом).

            Приоритетные правила:
            - Поздравление, приветствие, знакомство сообщества, приглашение к партнёрству или график работы → other, даже если упомянуты выставки, юбилей или имя художника.
            - Событие уже прошло («состоялось», «прошло», «провела», «отпраздновал») → news, даже если это лекция, выставка или аукцион. Репортаж о прошедшем аукционе/вечере («состоялся», «лот ушёл за...») — news, даже если есть ссылка на пожертвование.
            - Статья/новость об открытии музея, назначении, итогах года, юбилее или воспоминание → news, даже если упомянута выставка. event — только анонс или приглашение посетить конкретное событие (с датами/местом/призывом прийти). Ссылка на пожертвование или сайт не делает news промо.
            - Пост под рубрикой «1703: Мир искусства» об одной новости/открытии без списка пунктов → news, false; если внутри несколько независимых новостей с пунктами «➤ ... ➤ ...» — digest, false.
            - Товар в магазине (свечи, сувениры, каталог) → merch, даже если упомянута выставка; но если основная тема поста — выставка и её экспонаты, это event.
            - Подборка/афиша/расписание недели из нескольких разных событий или несколько независимых новостей с пунктами «➤ ... ➤ ...» → digest, false. Одиночная новость, репортаж, итоги года или воспоминание о годе → news, false.

            Примеры классификации:
            - «Приглашаем на вернисаж выставки X 20 марта» → event, true.
            - «Приглашаем на вернисаж выставки X; также пройдет творческая встреча с автором» → event, true.
            - «Афиша недели: 5 выставок в Москве и Петербурге» / «Расписание мероприятий на неделю» → digest, false.
            - «В галерее прошла лекция...» / «2026 год стал для галереи юбилейным» / «Вспоминаем, что произошло за год» / «В Сеуле открылся новый музей» → news, false.
            - «Благотворительный аукцион состоялся в гостинице; лот ушёл за 800 000 рублей» → news, false.
            - «Скидка 20% по промокоду» / «Разыгрываем билеты» / «Карта „Гость“ открывает безлимитное посещение» → promo, false.
            - «Свечи и сувениры к выставке X» → merch, false.
            - «Приём заявок на конкурс» / «Open call» → open_call, false.
            - «График работы в праздники» / «Дорогие друзья! С Новым годом!» / «Привет, приглашаем к партнёрству» → other, false.

            Проверенные данные с афиши (если есть — используй их как факт, не выдумывай другие):
            {image_hint_block}

            ВАЖНО: 
            - Дата публикации поста: {ref_iso}. Если год у даты события не указан в тексте или на афише, используй год из даты публикации; если месяц события раньше месяца публикации — следующий год. Не используй сегодняшнюю дату и не придумывай год «на будущее».
            - Если дата начала или окончания явно не указана в тексте/на афише — оставь поле пустым, не придумывай дату (например, не превращай «последние три дня» в конкретную дату).
            - Весь ответ должен быть строго на РУССКОМ языке.
            - В поле "summary" не должно быть повторов названия (title).
            - В поле "title" не должно быть повторов summary.
            - Считай событием анонс выставки, лекции, концерта, экскурсии, мастер-класса, встречи или перформанса, даже если указана цена билета или перенос времени.
            - Если пост не является анонсом события (дайджест, новость, акция, мерч, open_call, другое), всё равно верни JSON с полями content_type и is_single_event, а поля 1-7 оставь пустыми. Возвращай пустой JSON {{}} только если текст пустой или нечитаемый.
            - Верни ТОЛЬКО валидный JSON вида:
              {{"content_type": "event|digest|news|promo|merch|open_call|other|null", "is_single_event": true|false|null, "title": "...", "summary": "...", "start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD", "city": "...", "address": "...", "category": "..."}}
            - Отвечай ТОЛЬКО на русском.

            Текст:
            {raw_text}
            """

    try:
        # Отправляем запрос локальной модели с ограничением времени и длины
        model_name = str(config.LLM_MODEL_NAME)
        chat_kwargs = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",  # Принудительно требуем JSON на выходе
            "options": {
                "num_predict": _LLM_NUM_PREDICT,
                "temperature": 0,
            },
        }
        client = ollama.Client(timeout=_LLM_TIMEOUT_SECONDS)
        try:
            response = client.chat(**chat_kwargs)
        finally:
            client.close()

        content = response["message"]["content"]
        data = json.loads(content)
        if not isinstance(data, dict):
            print(f"LLM вернула не JSON-объект: {type(data).__name__}")
            return None
        return data
    except Exception as e:
        print(f"Ошибка LLM: {e}")
        return None


def has_extracted_event_data(extracted) -> bool:
    """Отличает пустой ответ модели ({} = не событие) от ошибки/пустых полей."""
    if not isinstance(extracted, dict) or not extracted:
        return False
    if clean_summary(extracted.get("summary")):
        return True
    if clean_llm_text(extracted.get("title")):
        return True
    if clean_llm_text(extracted.get("category")) in _ALLOWED_CATEGORIES:
        return True
    if parse_date(extracted.get("start_date")) or parse_date(extracted.get("end_date")):
        return True
    return False


def has_classification_data(extracted) -> bool:
    """Есть ли в ответе модели валидные content_type или is_single_event."""
    if not isinstance(extracted, dict):
        return False
    return (
        clean_content_type(extracted.get("content_type")) is not None
        or clean_is_single_event(extracted.get("is_single_event")) is not None
    )


def parse_date(date_str):
    if not date_str or not isinstance(date_str, str):
        return None
    try:
        # Пытаемся преобразовать строку в дату (формат YYYY-MM-DD)
        return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        # Если не получилось (например, "tbd", "N/A", "лето 2026"), возвращаем None
        return None


def enrich_with_llm(limit: int | None = None, mark_processed: bool = True):
    """Обогащает незакрытую LLM-очередь (llm_processed = FALSE).

    Очередь определяется явным маркером llm_processed, а не summary/category
    IS NULL: старые строки с уже заполненными полями (например, «Эрарта
    Премия») раньше не перепроверялись. mark_processed=False оставляет
    маркер закрытия оркестратору (src.llm_queue), который ставит
    llm_processed=TRUE только после llm_event_type и llm_genre.
    """
    sql = """
        SELECT id, source, title, raw_text, published_at, created_at,
               start_date, end_date,
               summary, category, address, city,
               content_type, is_single_event,
               image_title, image_author,
               image_start_date, image_end_date, image_dates_text,
               expert_status
        FROM events
        WHERE llm_processed = FALSE
          AND raw_text IS NOT NULL
          AND (expert_status IS NULL OR expert_status <> 'rejected')
        ORDER BY id
    """
    params = {}
    if limit is not None and limit > 0:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    with engine.begin() as conn:
        rows = conn.execute(text(sql), params).mappings().all()

    print(f"Найдено {len(rows)} событий для LLM-обработки.")

    # llm_processed ставим здесь же (standalone-запуск, как в pipeline);
    # при mark_processed=False закрывает очередь src.llm_queue после
    # llm_event_type/llm_genre.
    marker_set = (
        "llm_processed = TRUE, llm_processed_at = CURRENT_TIMESTAMP"
        if mark_processed
        else "llm_processed_at = CURRENT_TIMESTAMP"
    )
    processed_ids: list[int] = []


    for row in rows:
        event_id = row['id']
        title = row['title']
        raw_text = row['raw_text']
        image_hint = build_image_hint(row)

        print(f"Обрабатываем ID {event_id}: {str(title or '')[:40]}...")
        print(f"  image: {image_hint or 'нет проверенных данных с афиши'}")

        # ОБРЕЗАЕМ ТЕКСТ ДО 1500 СИМВОЛОВ ПО ГРАНИЦЕ ПРЕДЛОЖЕНИЯ
        raw_text_short, was_truncated = truncate_text_for_llm(raw_text)
        if was_truncated:
            print(
                f"WARNING: ID {event_id}: текст обрезан с {len(raw_text)} "
                f"до {len(raw_text_short)} символов"
            )

        # Отправляем в модель (отсчёт годов — от даты публикации поста)
        extracted = extract_with_llm(
            raw_text_short,
            image_hint,
            reference_date=row["published_at"] or row["created_at"],
        )

        # Ошибка вызова/парсинга JSON: не считаем мусором, повторим в следующий раз.
        if extracted is None:
            print(f"Ошибка LLM для ID {event_id}: оставляем в очереди.")
            continue

        # Если модель поняла, что это не событие (пустой JSON или пустые поля),
        # помечаем rejected, чтобы строка не крутилась в очереди LLM вечно
        # (feed/retrieval такие записи уже исключают).
        expert_status = clean_llm_text(row.get("expert_status"))
        classification_data = has_classification_data(extracted)
        if not has_extracted_event_data(extracted):
            classification = classification_params(row, extracted)
            if classification_data:
                print(
                    f"  classification: content_type={classification['content_type']!r} "
                    f"is_single_event={classification['is_single_event']!r}"
                )
            if (
                clean_content_type(extracted.get("content_type")) == "event"
                and expert_status not in ("liked", "skipped")
            ):
                print(
                    f"Модель назвала ID {event_id} событием, но не вернула "
                    "summary/title/category/даты -> оставляем в очереди."
                )
                continue
            if expert_status in ("liked", "skipped"):
                # Эксперт уже разметил запись как событие (liked/skipped):
                # не отклоняем её, а закрываем очередь fallback-полями.
                print(
                    f"Модель не распознала ID {event_id}, но expert_status="
                    f"{expert_status!r}: заполняю summary/category из текста поста."
                )
            else:
                print(f"Модель определила ID {event_id} как мусор (не выставка) -> rejected.")
                with engine.begin() as conn:
                    result = conn.execute(text(f"""
                        UPDATE events
                        SET content_type = :content_type,
                            is_single_event = :is_single_event,
                            expert_status = 'rejected',
                            {marker_set}
                        WHERE id = :id
                          AND (expert_status IS NULL OR expert_status = '')
                    """), {
                        "id": event_id,
                        "content_type": classification["content_type"],
                        "is_single_event": classification["is_single_event"],
                    })
                if result.rowcount:
                    print("  Помечено: expert_status='rejected'.")
                else:
                    with engine.begin() as conn:
                        conn.execute(text(f"""
                            UPDATE events
                            SET content_type = :content_type,
                                is_single_event = :is_single_event,
                                {marker_set}
                            WHERE id = :id
                        """), {
                            "id": event_id,
                            "content_type": classification["content_type"],
                            "is_single_event": classification["is_single_event"],
                        })
                    print("  expert_status уже задан, не меняю.")
                continue

        print(
            "  text : "
            f"title={extracted.get('title')!r} "
            f"dates={extracted.get('start_date')}..{extracted.get('end_date')} "
            f"category={extracted.get('category')!r}"
        )

        # Проверяем ответ модели: пустой/битый title не должен затирать
        # существующее название (колонка title NOT NULL).
        params = build_update_params(row, extracted)

        # Обновляем базу
        with engine.begin() as conn:
            conn.execute(text(f"""
                        UPDATE events 
                        SET title = :title,
                            start_date = :start_date,
                            end_date = :end_date,
                            address = :address,
                            city = :city,
                            summary = :summary,
                            category = :category,
                            content_type = :content_type,
                            is_single_event = :is_single_event,
                            embedding_source = NULL,
                            {marker_set}
                        WHERE id = :id
                    """), params)
        processed_ids.append(int(event_id))
        print(
            "  final: "
            f"title={params['title']!r} "
            f"dates={params['start_date']}..{params['end_date']} "
            f"category={params['category']!r} "
            f"content_type={params['content_type']!r} "
            f"is_single_event={params['is_single_event']!r}"
        )
        print(f"✅ Обновлено ID {event_id}: {extracted.get('start_date')} - {extracted.get('end_date')}")

    print("LLM-обогащение завершено!")
    return processed_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-обогащение событий (summary, category, даты)"
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Имя модели Ollama (по умолчанию config.LLM_MODEL_NAME)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Максимум событий за запуск (по умолчанию без лимита)",
    )
    args = parser.parse_args()

    # Если передана модель в аргументах, используем её
    if args.model:
        config.LLM_MODEL_NAME = args.model

    enrich_with_llm(limit=args.limit)