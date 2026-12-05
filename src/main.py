from fastapi import FastAPI,HTTPException
from sqlalchemy import text
from src.database.db import engine

app = FastAPI(title="Art Exhibitions API")


@app.get("/")
def read_root():
    return {"message": "API для выставок работает!"}


@app.get("/events")
def get_events(limit: int = 10, source: str = None):
    """Возвращает последние выставки из базы."""
    query = "SELECT id, source, title, start_date, url FROM events"
    params = {"limit": limit}

    if source:
        query += " WHERE source = :source"
        params["source"] = source

    query += " ORDER BY id DESC LIMIT :limit"

    with engine.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()

    return [dict(row) for row in rows]


@app.get("/recommend/{event_id}")
def recommend(event_id: int, limit: int = 5):
    """Возвращает список похожих выставок для заданного event_id."""
    with engine.connect() as conn:
        # Получаем вектор целевой выставки
        target = conn.execute(
            text("SELECT embedding FROM events WHERE id = :id"),
            {"id": event_id}
        ).scalar()

        if not target:
            raise HTTPException(status_code=404, detail="Событие не найдено или у него нет эмбеддинга.")

        # Ищем ближайшие
        query = text("""
            SELECT id, title, 1 - (embedding <=> :target) as similarity, url
            FROM events
            WHERE id != :id AND embedding IS NOT NULL
            ORDER BY embedding <=> :target
            LIMIT :limit;
        """)
        results = conn.execute(query, {"target": target, "id": event_id, "limit": limit}).mappings().all()

    return [dict(row) for row in results]