"""Бэкфилл events.city по маппингу VK-сообществ для source='vk' и city IS NULL.

Идемпотентно: заполняет только пустые city; уже заполненные (LLM/другие
источники) не трогает. Неизвестные домены остаются NULL.
"""

import argparse
from collections import Counter

from sqlalchemy import text

from src.database.db import engine
from galleries_config import VK_GROUP_CITIES

_NULL_CITY_SQL = "(city IS NULL OR TRIM(city) = '')"
_DOMAIN_SQL = (
    "LOWER(TRIM(SPLIT_PART(COALESCE(source_id, ''), ':', 1)))"
)


def backfill_vk_city(dry_run: bool = False):
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"""
                SELECT id, {_DOMAIN_SQL} AS domain
                FROM events
                WHERE source = 'vk'
                  AND {_NULL_CITY_SQL}
            """)
        ).mappings().all()

    by_domain = Counter()
    unknown = Counter()
    by_city = Counter()
    for row in rows:
        domain = row["domain"] or ""
        city = VK_GROUP_CITIES.get(domain)
        if not city:
            unknown[domain] += 1
            continue
        by_domain[domain] += 1
        by_city[city] += 1

    planned = sum(by_domain.values())
    print(
        f"VK-событий с пустым city: {len(rows)}; "
        f"будет заполнено по маппингу: {planned}; "
        f"без маппинга: {sum(unknown.values())}"
    )
    for city, cnt in by_city.most_common():
        print(f"  {city}: {cnt}")
    if unknown:
        print("  без маппинга по доменам:")
        for domain, cnt in unknown.most_common():
            print(f"    {domain or '<пусто>'}: {cnt}")

    if dry_run:
        print("Dry-run: изменения в БД не вносились.")
        return

    updated = 0
    if by_domain:
        with engine.begin() as conn:
            for domain in sorted(by_domain):
                city = VK_GROUP_CITIES[domain]
                result = conn.execute(
                    text(f"""
                        UPDATE events
                        SET city = :city
                        WHERE source = 'vk'
                          AND {_NULL_CITY_SQL}
                          AND {_DOMAIN_SQL} = :domain
                    """),
                    {"city": city, "domain": domain},
                )
                updated += result.rowcount or 0

    with engine.connect() as conn:
        remaining = conn.execute(
            text(f"""
                SELECT count(*)
                FROM events
                WHERE source = 'vk'
                  AND {_NULL_CITY_SQL}
            """)
        ).scalar_one()

    print(
        f"Обновлено записей: {updated}; "
        f"осталось VK-событий с пустым city: {remaining}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Заполнить city VK-событий по маппингу VK_GROUP_CITIES"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, сколько записей будет заполнено",
    )
    args = parser.parse_args()
    backfill_vk_city(dry_run=args.dry_run)
