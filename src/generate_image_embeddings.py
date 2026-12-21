"""CLIP-эмбеддинги афиш (отдельно от текстового embedding).

Запуск:
    python -m src.generate_image_embeddings
    python -m src.generate_image_embeddings --limit 75
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from sqlalchemy import text
from transformers import CLIPModel, CLIPProcessor

from config import IMAGE_EMBEDDING_MODEL_NAME
from src.database.db import engine
from src.image_utils import download_image, prepare_image, prepare_image_url

DEFAULT_BATCH_SIZE = 16
CLIP_DOWNLOAD_MAX_SIDE = 480
DEFAULT_DOWNLOAD_WORKERS = 8
DEFAULT_DOWNLOAD_CHUNK = 64


def _load_rows(limit: int | None = None, retry_errors: bool = False):
    where = [
        "image_url IS NOT NULL",
        "image_url <> ''",
        "image_embedding IS NULL",
    ]
    if retry_errors:
        where.append("image_embedding_error IS NOT NULL")
    else:
        where.append("image_embedding_processed_at IS NULL")

    sql = f"""
        SELECT id, image_url
        FROM events
        WHERE {' AND '.join(where)}
        ORDER BY id
    """
    params = {}
    if limit is not None:
        sql += " LIMIT :limit"
        params["limit"] = limit

    with engine.connect() as conn:
        return conn.execute(text(sql), params).mappings().all()


def _save_vectors(items):
    if not items:
        return
    params = [
        {"id": event_id, "vec": vector}
        for event_id, vector in items
    ]
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE events SET "
                "image_embedding = CAST(:vec AS vector), "
                "image_embedding_processed_at = CURRENT_TIMESTAMP, "
                "image_embedding_error = NULL "
                "WHERE id = :id"
            ),
            params,
        )


def _save_error(event_id: int, error: Exception | str) -> None:
    message = str(error)[:1000]
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE events SET "
                "image_embedding_processed_at = CURRENT_TIMESTAMP, "
                "image_embedding_error = :error "
                "WHERE id = :id"
            ),
            {"id": event_id, "error": message},
        )


def _fetch_image(image_url: str):
    data = download_image(
        prepare_image_url(image_url, CLIP_DOWNLOAD_MAX_SIDE),
        timeout=30,
        attempts=2,
    )
    return prepare_image(data, max_side=512)


def generate(
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    retry_errors: bool = False,
    model_name: str = IMAGE_EMBEDDING_MODEL_NAME,
    download_workers: int = DEFAULT_DOWNLOAD_WORKERS,
    download_chunk: int = DEFAULT_DOWNLOAD_CHUNK,
):
    rows = _load_rows(limit=limit, retry_errors=retry_errors)
    total = len(rows)
    print(f"Картинок для CLIP-эмбеддингов: {total}")
    if not total:
        return

    print(f"Загрузка модели: {model_name}...")
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    saved = 0
    errors = 0
    processed = 0
    batch = []  # [(event_id, PIL.Image)]

    def flush_batch():
        nonlocal saved
        if not batch:
            return
        images = [image for _, image in batch]
        inputs = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            features = model.get_image_features(**inputs)
            # transformers 5 возвращает BaseModelOutputWithPooling
            if hasattr(features, "pooler_output"):
                features = features.pooler_output
            features = features / features.norm(p=2, dim=-1, keepdim=True)
        _save_vectors(
            [(event_id, vector.tolist()) for (event_id, _), vector in zip(batch, features)]
        )
        saved += len(batch)
        batch.clear()
        print(f"  сохранено {saved}/{total}, ошибок {errors}, обработано {processed}/{total}")

    fetch = ThreadPoolExecutor(max_workers=max(1, download_workers)) if download_workers > 1 else None
    try:
        chunk_size = max(1, download_chunk)
        for chunk_start in range(0, total, chunk_size):
            chunk = rows[chunk_start:chunk_start + chunk_size]

            if fetch:
                futures = {
                    fetch.submit(_fetch_image, row["image_url"]): row
                    for row in chunk
                }
                results = []
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        results.append((row, future.result(), None))
                    except Exception as exc:
                        results.append((row, None, exc))
            else:
                results = []
                for row in chunk:
                    try:
                        results.append((row, _fetch_image(row["image_url"]), None))
                    except Exception as exc:
                        results.append((row, None, exc))

            for row, image, error in results:
                if error is not None:
                    errors += 1
                    _save_error(row["id"], error)
                    print(f"  id={row['id']}: ошибка: {error}")
                else:
                    batch.append((row["id"], image))
                processed += 1
                if len(batch) >= batch_size:
                    flush_batch()
        flush_batch()
    finally:
        if fetch:
            fetch.shutdown(wait=False)
    print(f"Готово: сохранено {saved}, ошибок {errors}.")


def main():
    parser = argparse.ArgumentParser(description="CLIP-эмбеддинги афиш")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--download-workers", type=int, default=DEFAULT_DOWNLOAD_WORKERS)
    parser.add_argument("--download-chunk", type=int, default=DEFAULT_DOWNLOAD_CHUNK)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--model", default=IMAGE_EMBEDDING_MODEL_NAME)
    args = parser.parse_args()

    try:
        generate(
            limit=args.limit,
            batch_size=args.batch_size,
            retry_errors=args.retry_errors,
            model_name=args.model,
            download_workers=args.download_workers,
            download_chunk=args.download_chunk,
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        sys.exit(130)


if __name__ == "__main__":
    main()
