-- Схема БД art-exhibitions-recsys (PostgreSQL 15 + pgvector).
-- Выполняется через src.database.db.init_db().
-- Соответствует фактической структуре таблицы events в рабочей БД (31 колонка).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS events (
    id            SERIAL PRIMARY KEY,
    source        VARCHAR(50)  NOT NULL,
    source_id     VARCHAR(255),
    title         VARCHAR(500) NOT NULL,
    description   TEXT,
    start_date    TIMESTAMP,
    end_date      TIMESTAMP,
    city          VARCHAR(100),
    address       TEXT,
    url           TEXT,
    raw_text      TEXT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    embedding     vector(384),
    expert_status VARCHAR(20),
    category      VARCHAR(50),
    summary       TEXT,
    image_url     TEXT,
    -- визуальный эмбеддинг афиши (CLIP, 512) + статус обработки
    image_embedding             vector(512),
    image_embedding_processed_at TIMESTAMP,
    image_embedding_error       TEXT,
    -- даты, извлечённые с картинки, и результат их применения
    image_start_date      TIMESTAMP,
    image_end_date        TIMESTAMP,
    image_dates_text      TEXT,
    image_dates_confidence REAL,
    image_dates_processed_at TIMESTAMP,
    image_dates_error     TEXT,
    -- проверенные vision-поля с афиши (только подтверждённые дословно)
    image_title           TEXT,
    image_author          TEXT,
    published_at  TIMESTAMP,
    -- разметка эксперта: когда и кем поставлена метка
    labeled_at    TIMESTAMP,
    labeled_by    BIGINT,
    CONSTRAINT events_source_source_id_key UNIQUE (source, source_id)
);

-- Служебные индексы (используются фильтрами пайплайна и API).
CREATE INDEX IF NOT EXISTS idx_events_city ON events (city);
CREATE INDEX IF NOT EXISTS idx_events_start_date ON events (start_date);

-- Быстрый отбор неразмеченных записей для инструмента разметки (VK-бот).
CREATE INDEX IF NOT EXISTS idx_events_expert_status ON events (expert_status);

-- HNSW-индекс для косинусного поиска по эмбеддингам (pgvector >= 0.5).
-- Размерность vector(384) должна совпадать с config.EMBEDDING_DIM
-- и выходом EMBEDDING_MODEL_NAME.
CREATE INDEX IF NOT EXISTS events_embedding_idx
    ON events USING hnsw (embedding vector_cosine_ops);

-- HNSW-индекс для визуального поиска по афишам.
CREATE INDEX IF NOT EXISTS events_image_embedding_idx
    ON events USING hnsw (image_embedding vector_cosine_ops);
