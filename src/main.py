from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from src.database.db import engine
from src.ranking.retrieval import retrieve_similar_events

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
    results = retrieve_similar_events(event_id, limit=limit)
    if results is None:
        raise HTTPException(status_code=404, detail="Событие не найдено.")
    if not results:
        raise HTTPException(
            status_code=404,
            detail="Событие не найдено или у него нет эмбеддинга.",
        )
    return [dict(row) for row in results]