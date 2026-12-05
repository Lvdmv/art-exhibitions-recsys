from fastapi import FastAPI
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