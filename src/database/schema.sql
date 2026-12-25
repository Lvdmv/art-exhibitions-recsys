-- Схема БД art-exhibitions-recsys (PostgreSQL 15 + pgvector).
-- Выполняется через src.database.db.init_db().
-- Соответствует фактической структуре таблицы events в рабочей БД (34 колонки).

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
    -- источник текста эмбеддинга: 'llm' (summary/category) или 'raw' (fallback)
    embedding_source VARCHAR(16),
    expert_status VARCHAR(20),
    category      VARCHAR(50),
    summary       TEXT,
    image_url     TEXT,
    -- кэш attachment фото, уже загруженного в сообщения VK ("photo-1_2_abc")
    vk_photo_attachment TEXT,
    -- то же для бота разметки (отдельный токен/сообщество)
    vk_recs_photo_attachment TEXT,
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

-- Многопользовательская обратная связь (отдельно от expert_status эксперта).
-- source — канал действия: 'vk_bot' / 'vk_recs_bot'.
-- Повторное действие (user_id, event_id, action) обновляет created_at.
-- meta — JSON-контекст действия (например, для click: has_image/has_summary).
CREATE TABLE IF NOT EXISTS user_interactions (
    user_id    BIGINT       NOT NULL,
    event_id   INTEGER      NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    action     VARCHAR(20)  NOT NULL,
    source     VARCHAR(50)  NOT NULL,
    created_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    meta       JSONB,
    CONSTRAINT user_interactions_user_event_action_key
        UNIQUE (user_id, event_id, action),
    CONSTRAINT user_interactions_action_check
        CHECK (action IN ('view', 'click', 'like', 'skip', 'open_url'))
);

CREATE INDEX IF NOT EXISTS idx_user_interactions_user_created
    ON user_interactions (user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_user_interactions_event
    ON user_interactions (event_id);
