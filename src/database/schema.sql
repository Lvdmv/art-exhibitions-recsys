-- Схема БД art-exhibitions-recsys (PostgreSQL 15 + pgvector).
-- Выполняется через src.database.db.init_db().
-- Соответствует фактической структуре таблицы events в рабочей БД (51 колонка).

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
    -- provenance дат, восстановленных/проверенных отдельным прогоном (vision/text)
    date_source          VARCHAR(20),
    date_confidence      VARCHAR(16),
    year_source          VARCHAR(16),
    day_of_week_check    VARCHAR(8),
    training_eligible    BOOLEAN,
    -- разметка эксперта: когда и кем поставлена метка
    labeled_at    TIMESTAMP,
    labeled_by    BIGINT,
    -- псевдо-разметка LLM для событий БЕЗ expert_status (не заменяет эксперта):
    -- like/skip/uncertain + вероятность лайка 0..1 и модель
    llm_status     VARCHAR(20),
    llm_score      REAL,
    llm_model      VARCHAR(200),
    llm_labeled_at TIMESTAMP,
    CONSTRAINT events_llm_status_check CHECK (
        llm_status IS NULL OR llm_status IN ('like', 'skip', 'uncertain')
    ),
    -- тип события от локальной LLM (Qwen), отдельно от эвристики в коде:
    -- выставка/ярмарка/open_call/акция/лекция/концерт/мастер-класс/
    -- фестиваль/digest/news/promo/другое
    llm_event_type    VARCHAR(30),
    llm_event_type_at TIMESTAMP,
    CONSTRAINT events_llm_event_type_check CHECK (
        llm_event_type IS NULL OR llm_event_type IN (
            'выставка', 'ярмарка', 'open_call', 'акция', 'лекция', 'концерт',
            'мастер-класс', 'фестиваль', 'digest', 'news', 'promo', 'другое'
        )
    ),
    -- жанр события от локальной LLM (Qwen), отдельно от category:
    -- современное/классика/графика/мемориальная/другое
    llm_genre    VARCHAR(30),
    llm_genre_at TIMESTAMP,
    CONSTRAINT events_llm_genre_check CHECK (
        llm_genre IS NULL OR llm_genre IN (
            'современное', 'классика', 'графика', 'мемориальная', 'другое'
        )
    ),
    -- контракт контента (spec.md): NULL у старых записей до бэкфилла
    content_type     TEXT,
    is_single_event  BOOLEAN,
    -- признак «очередь LLM закрыта»: enricher (summary/category/
    -- content_type) + llm_event_type + llm_genre. Раньше очередь
    -- определялась по summary/category IS NULL и старые строки с уже
    -- заполненными полями повторно не проверялись (см. llm_enricher).
    llm_processed    BOOLEAN NOT NULL DEFAULT FALSE,
    llm_processed_at TIMESTAMP,
    CONSTRAINT events_source_source_id_key UNIQUE (source, source_id)
);

-- Миграция существующей таблицы events (init_db() не меняет структуру
-- CREATE TABLE IF NOT EXISTS, поэтому новые колонки добавляем явно).
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_status VARCHAR(20);
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_score REAL;
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_model VARCHAR(200);
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_labeled_at TIMESTAMP;
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_event_type VARCHAR(30);
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_event_type_at TIMESTAMP;
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_genre VARCHAR(30);
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_genre_at TIMESTAMP;
ALTER TABLE events ADD COLUMN IF NOT EXISTS date_source VARCHAR(20);
ALTER TABLE events ADD COLUMN IF NOT EXISTS date_confidence VARCHAR(16);
ALTER TABLE events ADD COLUMN IF NOT EXISTS year_source VARCHAR(16);
ALTER TABLE events ADD COLUMN IF NOT EXISTS day_of_week_check VARCHAR(8);
ALTER TABLE events ADD COLUMN IF NOT EXISTS training_eligible BOOLEAN;
ALTER TABLE events ADD COLUMN IF NOT EXISTS content_type TEXT;
ALTER TABLE events ADD COLUMN IF NOT EXISTS is_single_event BOOLEAN;
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_processed BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE events ADD COLUMN IF NOT EXISTS llm_processed_at TIMESTAMP;

DO $$
BEGIN
    -- Обновляем старый CHECK (без digest/news/promo/акция) до расширенного.
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'events_llm_event_type_check'
          AND conrelid = 'events'::regclass
          AND pg_get_constraintdef(oid) LIKE '%digest%'
    ) THEN
        ALTER TABLE events DROP CONSTRAINT IF EXISTS events_llm_event_type_check;
        ALTER TABLE events ADD CONSTRAINT events_llm_event_type_check
            CHECK (llm_event_type IS NULL OR llm_event_type IN (
                'выставка', 'ярмарка', 'open_call', 'акция', 'лекция', 'концерт',
                'мастер-класс', 'фестиваль', 'digest', 'news', 'promo', 'другое'
            ));
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'events_llm_genre_check'
          AND conrelid = 'events'::regclass
    ) THEN
        ALTER TABLE events ADD CONSTRAINT events_llm_genre_check
            CHECK (llm_genre IS NULL OR llm_genre IN (
                'современное', 'классика', 'графика', 'мемориальная', 'другое'
            ));
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'events_llm_status_check'
          AND conrelid = 'events'::regclass
    ) THEN
        ALTER TABLE events ADD CONSTRAINT events_llm_status_check
            CHECK (llm_status IS NULL
                   OR llm_status IN ('like', 'skip', 'uncertain'));
    END IF;
END $$;

-- Служебные индексы (используются фильтрами пайплайна и API).
CREATE INDEX IF NOT EXISTS idx_events_city ON events (city);
CREATE INDEX IF NOT EXISTS idx_events_start_date ON events (start_date);

-- Быстрый отбор неразмеченных записей для инструмента разметки (VK-бот).
CREATE INDEX IF NOT EXISTS idx_events_expert_status ON events (expert_status);
CREATE INDEX IF NOT EXISTS idx_events_llm_status ON events (llm_status);
CREATE INDEX IF NOT EXISTS idx_events_llm_event_type
    ON events (llm_event_type);
CREATE INDEX IF NOT EXISTS idx_events_llm_genre
    ON events (llm_genre);
CREATE INDEX IF NOT EXISTS idx_events_content_type
    ON events (content_type);

-- Быстрый отбор незакрытой LLM-очереди (llm_processed = FALSE).
CREATE INDEX IF NOT EXISTS idx_events_llm_processed
    ON events (llm_processed) WHERE llm_processed = FALSE;

-- HNSW-индекс для косинусного поиска по эмбеддингам (pgvector >= 0.5).
-- Размерность vector(384) должна совпадать с config.EMBEDDING_DIM
-- и выходом EMBEDDING_MODEL_NAME.
CREATE INDEX IF NOT EXISTS events_embedding_idx
    ON events USING hnsw (embedding vector_cosine_ops);

-- HNSW-индекс для визуального поиска по афишам.
CREATE INDEX IF NOT EXISTS events_image_embedding_idx
    ON events USING hnsw (image_embedding vector_cosine_ops);

-- Многопользовательская обратная связь (отдельно от expert_status эксперта).
-- source — канал действия: 'vk_bot' / 'vk_recs_bot' / 'synthetic'.
-- is_synthetic — действия искусственных LLM-пользователей (отдельный
-- диапазон user_id), не смешиваются с реальными.
-- Повторное действие (user_id, event_id, action) обновляет created_at.
-- meta — JSON-контекст действия (например, для click: has_image/has_summary).
CREATE TABLE IF NOT EXISTS user_interactions (
    user_id      BIGINT       NOT NULL,
    event_id     INTEGER      NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    action       VARCHAR(20)  NOT NULL,
    source       VARCHAR(50)  NOT NULL,
    created_at   TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    meta         JSONB,
    is_synthetic BOOLEAN      NOT NULL DEFAULT FALSE,
    CONSTRAINT user_interactions_user_event_action_key
        UNIQUE (user_id, event_id, action),
    CONSTRAINT user_interactions_action_check
        CHECK (action IN ('view', 'click', 'like', 'skip', 'open_url'))
);

ALTER TABLE user_interactions
    ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_user_interactions_user_created
    ON user_interactions (user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_user_interactions_event
    ON user_interactions (event_id);
CREATE INDEX IF NOT EXISTS idx_user_interactions_synthetic
    ON user_interactions (user_id) WHERE is_synthetic = TRUE;

-- Искусственные пользователи (LLM-персоны) для нагрузочных/отладочных
-- проверок collaborative и ранкера. user_id из отдельного диапазона
-- (config.SYNTHETIC_USER_ID_MIN..MAX), не пересекается с реальными.
CREATE TABLE IF NOT EXISTS synthetic_users (
    user_id    BIGINT PRIMARY KEY,
    name       VARCHAR(200) NOT NULL,
    city       VARCHAR(100),
    interests  JSONB,
    persona    TEXT,
    model      VARCHAR(200),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Избранное пользователя (кнопка «⭐ В избранное» в боте выдачи).
-- Отдельная таблица: favorite НЕ входит в профиль/популярность/ранкер,
-- user_interactions и events для него не изменяются.
CREATE TABLE IF NOT EXISTS favorites (
    user_id    BIGINT    NOT NULL,
    event_id   INTEGER   NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_favorites_user_created
    ON favorites (user_id, created_at DESC);

-- Интересы пользователя (кнопка «⚙️ Интересы» в vk_bot): выбранные теги
-- поднимают подходящие события в ленте (буст, не жёсткий фильтр).
CREATE TABLE IF NOT EXISTS user_tags (
    user_id    BIGINT       NOT NULL,
    tag        VARCHAR(100) NOT NULL,
    created_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_user_tags_user ON user_tags (user_id);
