"""Многопользовательская обратная связь: таблица user_interactions.

Действия: view, click, like, skip, open_url.
Повторное действие (user_id, event_id, action) обновляет created_at и source.

Экспертная разметка по-прежнему хранится в events.expert_status; like/skip
из ботов дополнительно пишутся сюда (source — канал: 'vk_bot'/'vk_recs_bot').

Миграция старых экспертных меток:
    python -m src.feedback --migrate-expert <VK_USER_ID> --dry-run
    python -m src.feedback --migrate-expert <VK_USER_ID>
"""

import argparse
import json

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database.db import engine

ACTIONS = ("view", "click", "like", "skip", "open_url")
DEFAULT_SOURCE = "vk_bot"
EXPERT_SOURCE = "vk_recs_bot"


def log_interaction(
    user_id: int,
    event_id: int,
    action: str,
    source: str = DEFAULT_SOURCE,
    meta: dict | None = None,
    is_synthetic: bool = False,
) -> bool:
    """Записывает действие пользователя. При повторе обновляет created_at.

    meta — необязательный JSON-контекст действия (например, для click:
    has_image / has_summary / summary_len). is_synthetic помечает действия
    искусственных LLM-пользователей (отдельный диапазон user_id).
    """
    if action not in ACTIONS:
        raise ValueError(f"Неизвестное действие: {action!r}")
    if user_id is None or event_id is None:
        print(f"feedback: пропущено действие {action!r} без user_id/event_id")
        return False

    meta_json = (
        json.dumps(meta, ensure_ascii=False) if meta is not None else None
    )

    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO user_interactions
                        (user_id, event_id, action, source, created_at,
                         meta, is_synthetic)
                    VALUES
                        (:user_id, :event_id, :action, :source,
                         CURRENT_TIMESTAMP, CAST(:meta AS jsonb),
                         :is_synthetic)
                    ON CONFLICT (user_id, event_id, action) DO UPDATE SET
                        created_at = EXCLUDED.created_at,
                        source = EXCLUDED.source,
                        meta = COALESCE(
                            EXCLUDED.meta, user_interactions.meta
                        ),
                        is_synthetic = EXCLUDED.is_synthetic
                """),
                {
                    "user_id": int(user_id),
                    "event_id": int(event_id),
                    "action": action,
                    "source": source,
                    "meta": meta_json,
                    "is_synthetic": bool(is_synthetic),
                },
            )
        return True
    except SQLAlchemyError as e:
        print(
            f"feedback: ошибка записи {action} "
            f"user={user_id} event={event_id}: {e}"
        )
        return False


def migrate_expert_status(
    user_id: int,
    source: str = EXPERT_SOURCE,
    dry_run: bool = False,
) -> int:
    """Переносит expert_status liked/skipped в user_interactions.

    Автор метки — labeled_by, а если он пуст (старые метки) — user_id.
    liked -> like, skipped -> skip; created_at = labeled_at (или NOW()).
    rejected не переносится. Возвращает количество затронутых меток.
    """
    with engine.begin() as conn:
        if dry_run:
            rows = conn.execute(text("""
                SELECT COALESCE(labeled_by, :user_id) AS author_id,
                       count(*) AS total,
                       count(*) FILTER (WHERE expert_status = 'liked') AS liked,
                       count(*) FILTER (WHERE expert_status = 'skipped') AS skipped,
                       count(*) FILTER (WHERE labeled_by IS NULL) AS defaulted
                FROM events
                WHERE expert_status IN ('liked', 'skipped')
                GROUP BY 1
                ORDER BY 2 DESC
            """), {"user_id": int(user_id)}).mappings().all()
            total = 0
            for row in rows:
                total += int(row["total"])
                print(
                    f"[dry-run] user_id={row['author_id']}: "
                    f"{row['total']} меток "
                    f"(like={row['liked']}, skip={row['skipped']}, "
                    f"labeled_by NULL -> default={row['defaulted']})"
                )
            print(
                f"[dry-run] Всего к переносу: {total} меток "
                f"(default user_id={user_id}, source={source})"
            )
            return total

        result = conn.execute(
            text("""
                INSERT INTO user_interactions
                    (user_id, event_id, action, source, created_at)
                SELECT
                    COALESCE(labeled_by, :default_user_id),
                    id,
                    CASE expert_status
                        WHEN 'liked' THEN 'like'
                        ELSE 'skip'
                    END,
                    :source,
                    COALESCE(labeled_at, CURRENT_TIMESTAMP)
                FROM events
                WHERE expert_status IN ('liked', 'skipped')
                ON CONFLICT (user_id, event_id, action) DO UPDATE SET
                    created_at = EXCLUDED.created_at,
                    source = EXCLUDED.source
            """),
            {"default_user_id": int(user_id), "source": source},
        )
        return result.rowcount


def main():
    parser = argparse.ArgumentParser(
        description="Многопользовательская обратная связь (user_interactions)"
    )
    parser.add_argument(
        "--migrate-expert",
        type=int,
        metavar="USER_ID",
        help="перенести expert_status liked/skipped в user_interactions; "
             "автор — labeled_by, для записей с пустым labeled_by — USER_ID",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="только посчитать метки для переноса, ничего не записывая",
    )
    parser.add_argument(
        "--source",
        default=EXPERT_SOURCE,
        help=f"канал для перенесённых меток (по умолчанию {EXPERT_SOURCE})",
    )
    args = parser.parse_args()

    if args.migrate_expert is None:
        parser.print_help()
        return

    count = migrate_expert_status(
        args.migrate_expert, source=args.source, dry_run=args.dry_run
    )
    if args.dry_run:
        print(f"[dry-run] Ничего не записано (в плане: {count}).")
    else:
        print(f"Перенесено меток: {count}")


if __name__ == "__main__":
    main()
