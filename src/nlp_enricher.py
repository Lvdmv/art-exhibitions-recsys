from natasha import (
    Segmenter,
    MorphVocab,
    NewsEmbedding,
    NewsNERTagger,
    DatesExtractor,
    AddrExtractor,
    Doc
)
from sqlalchemy import text
from src.database.db import engine

# Инициализируем модели Natasha
segmenter = Segmenter()
morph_vocab = MorphVocab()
emb = NewsEmbedding()
ner_tagger = NewsNERTagger(emb)
dates_extractor = DatesExtractor(morph_vocab)
addr_extractor = AddrExtractor(morph_vocab)


def extract_entities(text: str):
    """Извлекает даты и адреса из текста."""
    if not text:
        return None, None

    # Разбиваем текст на токены
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)

    # Ищем первую дату
    start_date = None
    matches = list(dates_extractor(text))
    if matches:
        # Берем самую первую найденную дату в тексте
        match = matches[0]
        start_date = match.fact

    # Ищем адрес
    address = None
    addr_matches = list(addr_extractor(text))
    if addr_matches:
        match = addr_matches[0]
        address = match.fact.value

    return start_date, address


def enrich_events():
    """Проходит по всем событиям без даты/адреса и пытается их извлечь."""
    with engine.connect() as conn:
        # Ищем посты, где есть raw_text, но нет start_date или address
        query = text("""
            SELECT id, raw_text 
            FROM events 
            WHERE raw_text IS NOT NULL 
              AND (start_date IS NULL OR address IS NULL)
        """)
        rows = conn.execute(query).mappings().all()

    print(f"Найдено {len(rows)} событий для обогащения.")

    for row in rows:
        raw_text = row["raw_text"]
        event_id = row["id"]

        # Извлекаем сущности
        date_obj, address = extract_entities(raw_text)

        # Форматируем дату для SQL (если нашли)
        date_str = None
        if date_obj and hasattr(date_obj, 'year') and date_obj.year:
            try:
                # Natasha возвращает объект с полями year, month, day
                from datetime import datetime
                date_str = datetime(date_obj.year, date_obj.month, date_obj.day)
            except Exception as e:
                pass

        # Обновляем запись в базе
        with engine.connect() as conn:
            update_query = text("""
                UPDATE events 
                SET start_date = COALESCE(:start_date, start_date),
                    address = COALESCE(:address, address)
                WHERE id = :id
            """)
            conn.execute(update_query, {
                "start_date": date_str,
                "address": address,
                "id": event_id
            })
            conn.commit()

    print("Обогащение завершено!")


if __name__ == "__main__":
    enrich_events()