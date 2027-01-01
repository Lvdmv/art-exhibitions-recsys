"""Последовательный LLM-конвейер очереди: enricher → llm_event_type → llm_genre.

Enricher (summary/category/content_type), llm_event_type и llm_genre —
отдельные шаги со своими промптами. Единственный источник маркера
«очередь закрыта» — этот модуль: enricher вызывается с
mark_processed=False, а llm_processed=TRUE ставится одним UPDATE только
после того, как размечены тип и жанр. Иначе llm_processed=TRUE от
enricher означал бы «summary/category готовы, а тип/жанр — нет».

Примеры:
    python -m src.llm_queue --limit 20
    python -m src.llm_queue                     # вся очередь (llm_processed=FALSE)
    python -m src.llm_queue --no-event-type --no-genre   # только enricher
"""

import argparse

import config
from sqlalchemy import text

from src.database.db import engine
from src.llm_enricher import enrich_with_llm
from src.llm_event_type import label_event_types
from src.llm_genre import label_genres


def run_queue(
    limit: int | None = None,
    with_event_type: bool = True,
    with_genre: bool = True,
    model: str | None = None,
) -> list[int]:
    """Обогащает очередь и закрывает её маркером llm_processed."""
    model = model or str(config.LLM_MODEL_NAME)

    processed_ids = enrich_with_llm(limit=limit, mark_processed=False)
    if not processed_ids:
        print("Очередь LLM пуста (llm_processed = FALSE): нечего обрабатывать.")
        return []
    print(f"Enricher обогатил {len(processed_ids)} событий.")

    # Тип и жанр — по конкретным id (не весь пул), чтобы не расширять объём.
    if with_event_type:
        label_event_types(model=model, ids=processed_ids, all_events=True)
    if with_genre:
        label_genres(model=model, ids=processed_ids, all_events=True)

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE events
                SET llm_processed = TRUE,
                    llm_processed_at = CURRENT_TIMESTAMP
                WHERE id = ANY(:ids)
                """
            ),
            {"ids": processed_ids},
        )
    print(f"Маркер llm_processed=TRUE выставлен для {len(processed_ids)} строк.")
    return processed_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "LLM-очередь: enricher → llm_event_type → llm_genre "
            "с единым маркером llm_processed"
        )
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="имя модели Ollama (по умолчанию config.LLM_MODEL_NAME)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--with-event-type",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="размечать llm_event_type (по умолчанию да)",
    )
    parser.add_argument(
        "--with-genre",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="размечать llm_genre (по умолчанию да)",
    )
    args = parser.parse_args()
    run_queue(
        limit=args.limit,
        with_event_type=args.with_event_type,
        with_genre=args.with_genre,
        model=args.model,
    )
