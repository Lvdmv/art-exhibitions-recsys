import argparse
import ollama
import json
import re
from sqlalchemy import text
from src.database.db import engine
from datetime import datetime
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


def build_update_params(row, extracted):
    """Готовит безопасные поля UPDATE, не затирая существующие данные."""
    reference_date = row.get("published_at") or row.get("created_at")
    start_val = row.get("start_date")
    if start_val is None:
        start_val = row.get("image_start_date")
    start_from_llm = False
    if start_val is None:
        start_val = parse_date(extracted.get("start_date"))
        start_from_llm = start_val is not None
    if (
        start_from_llm
        and start_val is not None
        and not is_date_confirmed(
            row.get("raw_text"),
            start_val,
            reference_date=reference_date,
            image_date=row.get("image_start_date"),
        )
    ):
        # LLM могла подставить дату из reference_date (даты публикации/
        # импорта), если в тексте/на афише дат нет. Не сохраняем
        # неподтверждённую текстом/афишей дату начала.
        print(
            f"  WARNING: ID {row.get('id')}: неподтверждённый start_date "
            f"{start_val} от LLM сброшен в NULL"
        )
        start_val = None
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

    return {
        "title": title_val,
        "start_date": start_val,
        "end_date": end_val,
        "address": addr_val,
        "city": city_val,
        "summary": summary_val,
        "category": category_val,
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
            Ты — опытный арт-критик и куратор. Твоя задача — проанализировать текст и сделать из него краткую, ёмкую карточку выставки.

            Если это анонс культурного события (выставка, лекция, концерт, экскурсия, мастер-класс, встреча, перформанс), извлеки:
            1. Краткое описание (summary) — напиши 1-2 предложения, которые объясняют СУТЬ события (о чём оно, какие темы поднимает, какие художники участвуют). НЕ ПЕРЕПИСЫВАЙ текст поста, а СФОРМУЛИРУЙ его кратко. Пиши ТОЛЬКО на русском языке, без английских слов.
            2. Название (title) — на основе summary сделай короткий (до 70 символов) и привлекательный заголовок. Если это выставка, укажи её название в кавычках. НЕ КОПИРУЙ первую строку поста и НЕ ПОВТОРЯЙ summary.
            3. Дату начала в формате YYYY-MM-DD (start_date).
            4. Дату окончания в формате YYYY-MM-DD (end_date).
            5. Город (city) — если можешь определить (например, Gallery 57 — Санкт-Петербург, VK Group G — Москва). Если не знаешь, оставь пустую строку.
            6. Адрес (address). Если нет, оставь пустую строку.
            7. Категорию (category) — выбери ОДНО из: "Современное искусство", "Классика", "Декоративно-прикладное", "Фотография", "Другое".
               Не ставь "Современное искусство" для классиков XIX–XX веков, музейных собраний, советской/ленинградской классики, мемориальных/юбилейных выставок и книжной графики классиков — для них выбирай "Классика" (или "Другое", если это лекция/событие, а не выставка). "Современное искусство" — только для актуального современного искусства (живущие/актуальные художники, contemporary art, современные практики).

            Проверенные данные с афиши (если есть — используй их как факт, не выдумывай другие):
            {image_hint_block}

            ВАЖНО: 
            - Дата публикации поста: {ref_iso}. Если год у даты события не указан в тексте или на афише, используй год из даты публикации; если месяц события раньше месяца публикации — следующий год. Не используй сегодняшнюю дату и не придумывай год «на будущее».
            - Если дата начала или окончания явно не указана в тексте/на афише — оставь поле пустым, не придумывай дату (например, не превращай «последние три дня» в конкретную дату).
            - Весь ответ должен быть строго на РУССКОМ языке.
            - В поле "summary" не должно быть повторов названия (title).
            - В поле "title" не должно быть повторов summary.
            - Считай событием анонс выставки, лекции, концерта, экскурсии, мастер-класса, встречи или перформанса, даже если указана цена билета или перенос времени. Возвращай пустой JSON {{}} только если в тексте нет конкретного события (например, это новость, реклама товара или меню).
            - Верни ТОЛЬКО валидный JSON, без лишних слов.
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


def parse_date(date_str):
    if not date_str or not isinstance(date_str, str):
        return None
    try:
        # Пытаемся преобразовать строку в дату (формат YYYY-MM-DD)
        return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        # Если не получилось (например, "tbd", "N/A", "лето 2026"), возвращаем None
        return None


def enrich_with_llm(limit: int | None = None):
    # Берем события, где не хватает summary/category и они ещё не отклонены.
    sql = """
        SELECT id, source, title, raw_text, published_at, created_at,
               start_date, end_date,
               summary, category, address, city,
               image_title, image_author,
               image_start_date, image_end_date, image_dates_text,
               expert_status
        FROM events
        WHERE raw_text IS NOT NULL
          AND (summary IS NULL OR category IS NULL)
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
        if not has_extracted_event_data(extracted):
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
                    result = conn.execute(text("""
                        UPDATE events
                        SET expert_status = 'rejected'
                        WHERE id = :id
                          AND (expert_status IS NULL OR expert_status = '')
                    """), {"id": event_id})
                if result.rowcount:
                    print("  Помечено: expert_status='rejected'.")
                else:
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
            conn.execute(text("""
                        UPDATE events 
                        SET title = :title,
                            start_date = :start_date,
                            end_date = :end_date,
                            address = :address,
                            city = :city,
                            summary = :summary,
                            category = :category
                        WHERE id = :id
                    """), params)
        print(
            "  final: "
            f"title={params['title']!r} "
            f"dates={params['start_date']}..{params['end_date']} "
            f"category={params['category']!r}"
        )
        print(f"✅ Обновлено ID {event_id}: {extracted.get('start_date')} - {extracted.get('end_date')}")

    print("LLM-обогащение завершено!")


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