"""Нагрузочный тест get_feed на синтетических пользователях.

Каждый синтетический пользователь (synthetic_users) вызывает get_feed
указанное число раз; запросы выполняются конкурентно (ThreadPoolExecutor).
Печатает latency (min/median/p95/max), throughput, ошибки и режим выдачи.

Пример:
    python -m src.synthetic_load --concurrency 1,5,10,25,50 --repeat 1
    python -m src.synthetic_load --concurrency 50 --repeat 3 --city auto

Для метрик самого сервера (docker stats, CPU/RAM) запускайте параллельно
`docker stats --no-stream art_exhibitions_db` на VPS — скрипт измеряет
latency/throughput запросов и клиентские ресурсы, не выдавая их за серверные.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time

from sqlalchemy import text

from src.database.db import engine
from src.ranking import feed


def _load_synthetic_users(limit: int | None = None):
    sql = """
        SELECT user_id, name, city
        FROM synthetic_users
        ORDER BY user_id
    """
    params = {}
    if limit:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), params).mappings().all()]


def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[k]


def run_level(users: list[dict], concurrency: int, repeat: int, city_mode: str, limit: int):
    jobs = []
    for _ in range(repeat):
        for user in users[:concurrency]:
            jobs.append(user)
    # Если пользователей меньше, чем concurrency, повторяем их в рамках уровня.
    if len(users) < concurrency:
        idx = 0
        while len(jobs) < concurrency * repeat:
            jobs.append(users[idx % len(users)])
            idx += 1
    jobs = jobs[: max(concurrency * repeat, 1)]

    def one(user):
        city = (
            user.get("city")
            if city_mode == "auto" and user.get("city")
            else feed.DEFAULT_CITY
        )
        t0 = time.perf_counter()
        try:
            result = feed.get_feed(int(user["user_id"]), limit=limit, city=city)
            elapsed = time.perf_counter() - t0
            return {
                "ok": True,
                "latency": elapsed,
                "mode": result.get("mode"),
                "candidates": result.get("total_candidates", 0),
                "events": len(result.get("events", [])),
            }
        except Exception as e:
            return {"ok": False, "latency": time.perf_counter() - t0, "error": repr(e)}

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(concurrency, 1)) as pool:
        for item in pool.map(one, jobs):
            results.append(item)
    wall = time.perf_counter() - t0

    latencies = [r["latency"] for r in results if r["ok"]]
    errors = [r for r in results if not r["ok"]]
    modes = {}
    for r in results:
        if r["ok"]:
            modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    metrics = {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_s": round(wall, 3),
        "qps": round(len(results) / wall, 2) if wall else 0.0,
        "ok": len(latencies),
        "errors": len(errors),
        "latency_ms": {
            "min": round(min(latencies) * 1000, 1) if latencies else 0.0,
            "median": round(statistics.median(latencies) * 1000, 1) if latencies else 0.0,
            "p95": round(_percentile(latencies, 95) * 1000, 1) if latencies else 0.0,
            "max": round(max(latencies) * 1000, 1) if latencies else 0.0,
        },
        "modes": modes,
        "sample_errors": [e.get("error") for e in errors[:3]],
    }
    print(json.dumps(metrics, ensure_ascii=False))
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Нагрузочный тест get_feed на синтетических пользователях"
    )
    parser.add_argument(
        "--concurrency",
        default="1,5,10,25,50",
        help="список уровней конкурентности через запятую",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--city",
        choices=("default", "auto"),
        default="auto",
        help="default — город выдачи по умолчанию (СПб), auto — город профиля",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="ограничить число синтетических пользователей",
    )
    args = parser.parse_args()

    users = _load_synthetic_users(limit=args.max_users)
    if not users:
        raise SystemExit(
            "Нет synthetic_users. Сначала: python -m src.synthetic_users --users 50"
        )
    print(f"Синтетических пользователей в БД: {len(users)}")
    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    for concurrency in levels:
        run_level(
            users,
            concurrency=max(1, concurrency),
            repeat=max(1, args.repeat),
            city_mode=args.city,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
