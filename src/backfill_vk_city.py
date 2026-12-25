"""Бэкфилл/исправление events.city по маппингу VK-сообществ.

Для source='vk' с известным доменом из VK_GROUP_CITIES город перезаписывается
на значение маппинга (маппинг приоритетнее LLM/предыдущих источников) —
идемпотентно: повторный запуск ничего не меняет. Расхождения old != mapped
логируются. Для доменов без маппинга (trianglegallery, cpx.art.gallery и
любые неизвестные) city не трогается: остаётся LLM/текущее значение или NULL.
"""

import argparse
from collections import Counter

from sqlalchemy import text

from src.database.db import engine
from galleries_config import VK_GROUP_CITIES

_BLANK_CITY_SQL = "(city IS NULL OR TRIM(city) = '')"
_DOMAIN_SQL = (
    "LOWER(TRIM(SPLIT_PART(COALESCE(source_id, ''), ':', 1)))"
)


def _count_stats():
    with engine.connect() as conn:
        return conn.execute(
            text(f"""
                SELECT count(*) AS vk_total,
                       count(*) FILTER (WHERE {_DOMAIN_SQL} = ANY(:mapped)) AS mapped_total,
                       count(*) FILTER (WHERE NOT ({_DOMAIN_SQL} = ANY(:mapped))) AS unmapped_total,
                       count(*) FILTER (WHERE {_BLANK_CITY_SQL}) AS blank_total
                FROM events
                WHERE source = 'vk'
            """),
            {"mapped": sorted(VK_GROUP_CITIES)},
        ).mappings().one()


def backfill_vk_city(dry_run: bool = False, verbose: bool = True):
    mapped_domains = set(VK_GROUP_CITIES)

    with engine.connect() as conn:
        rows = conn.execute(
            text(f"""
                SELECT id, source_id, city, {_DOMAIN_SQL} AS domain
                FROM events
                WHERE source = 'vk'
                ORDER BY id
            """)
        ).mappings().all()

    # Планируемые изменения по доменам; unknown_domains — без маппинга.
    changes = []  # (id, domain, old_city, new_city)
    from_null = Counter()
    from_other = Counter()
    by_domain = Counter()
    unknown_domains = Counter()
    unknown_rows = Counter()

    for row in rows:
        domain = row["domain"] or ""
        mapped = VK_GROUP_CITIES.get(domain)
        old_city = row["city"]
        if not mapped:
            unknown_domains[domain] += 1
            unknown_rows[old_city or "<NULL>"] += 1
            continue
        old_clean = "" if old_city is None else str(old_city).strip()
        if old_clean == mapped:
            continue
        changes.append((row["id"], domain, old_city, mapped))
        by_domain[domain] += 1
        if old_clean == "":
            from_null[domain] += 1
        elif old_clean != mapped:
            from_other[domain] += 1

    stats = _count_stats()
    print(
        f"VK-событий всего: {stats['vk_total']}; "
        f"с маппингом: {stats['mapped_total']}; "
        f"без маппинга: {stats['unmapped_total']} "
        f"(не трогаем); пустой city: {stats['blank_total']}"
    )
    if unknown_domains:
        print("  без маппинга по доменам:")
        for domain, cnt in unknown_domains.most_common():
            print(f"    {domain or '<пусто>'}: {cnt}")
        print(
            "  их текущие city (сохраняются): "
            + ", ".join(
                f"{city}={cnt}" for city, cnt in unknown_rows.most_common()
            )
        )

    total_changes = len(changes)
    total_null = sum(from_null.values())
    total_other = sum(from_other.values())
    print(
        f"Расхождений с маппингом: {total_changes} "
        f"(было NULL/пусто: {total_null}, был другой город: {total_other})"
    )
    for domain, cnt in by_domain.most_common():
        print(
            f"  {domain}: {cnt} -> {VK_GROUP_CITIES[domain]} "
            f"(NULL={from_null[domain]}, другой={from_other[domain]})"
        )

    if verbose:
        for event_id, domain, old_city, new_city in changes:
            old_label = "<NULL>" if old_city is None else repr(old_city)
            print(
                f"  [city] id={event_id} {domain}: {old_label} -> "
                f"{new_city!r}"
            )

    if dry_run:
        print("Dry-run: изменения в БД не вносились.")
        return

    updated = 0
    if changes:
        with engine.begin() as conn:
            for domain in sorted(by_domain):
                mapped = VK_GROUP_CITIES[domain]
                result = conn.execute(
                    text(f"""
                        UPDATE events
                        SET city = :city
                        WHERE source = 'vk'
                          AND {_DOMAIN_SQL} = :domain
                          AND (
                              city IS NULL
                              OR TRIM(city) = ''
                              OR TRIM(city) <> :city
                          )
                    """),
                    {"city": mapped, "domain": domain},
                )
                updated += result.rowcount or 0

    after = _count_stats()
    # Сколько известных доменов всё ещё не совпадают с маппингом?
    with engine.connect() as conn:
        left_changes = conn.execute(
            text(f"""
                SELECT count(*)
                FROM events
                WHERE source = 'vk'
                  AND {_DOMAIN_SQL} = ANY(:mapped)
                  AND (
                      city IS NULL
                      OR TRIM(city) = ''
                      OR TRIM(city) <> (
                          CASE {_DOMAIN_SQL}
                              {" ".join(
                                  f"WHEN '{d}' THEN '{c}'"
                                  for d, c in sorted(VK_GROUP_CITIES.items())
                              )}
                              ELSE NULL
                          END
                      )
                  )
            """),
            {"mapped": sorted(mapped_domains)},
        ).scalar_one()

    print(
        f"Обновлено записей: {updated}; "
        f"осталось расхождений с маппингом: {left_changes}; "
        f"осталось пустых city (VK): {after['blank_total']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Исправить city VK-событий по маппингу VK_GROUP_CITIES"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, что будет изменено",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="не печатать каждое расхождение (только сводку)",
    )
    args = parser.parse_args()
    backfill_vk_city(dry_run=args.dry_run, verbose=not args.quiet)
