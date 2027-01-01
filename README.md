# 🎨 Art Exhibitions RecSys

**End-to-end система сбора и рекомендации выставок современного искусства** (парсеры + vision + NLP + LLM-обогащение + RecSys).

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15+-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![pgvector](https://img.shields.io/badge/pgvector-0.7+-blueviolet)](https://github.com/pgvector/pgvector)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📖 О проекте

Классические рекомендательные системы (например, для кино) работают с чёткими жанрами и рейтингами. В мире современного искусства всё иначе: вкусы субъективны, а данные приходят из «грязных» источников (соцсети, сайты галерей).

Этот проект решает задачу **поиска и рекомендации выставок** с нуля:

* Собирает данные из **сообществ ВКонтакте** и **сайтов галерей**.
* Очищает тексты от мусора (навигация, реклама).
* Читает афиши **локальной vision-моделью** (`qwen2.5vl:7b`): название, автор, даты для VK-постов актуального пула.
* Обогащает записи **локальной LLM Qwen 2.5** (даты, категория, город, адрес, краткое описание), используя проверенные данные с афиши как подсказку.
* Строит **раздельные эмбеддинги**: текстовый MiniLM (384) и визуальный CLIP (512).
* Ищет похожие выставки через `pgvector` (гибридное текстовое + визуальное сходство) и отдаёт подборку в **VK-боте** с карточками и кнопками разметки.

---

## 🏗 Архитектура

```text
VK API / сайты галерей
        │  src/parsers/*
        ▼
   PostgreSQL (events)
        │  src/filter_events (мусор; --dry-run без удаления)
        ▼
   src/image_dates (vision qwen2.5vl:7b, только VK и актуальный пул)
        │  image_title / image_author / image_start_date / image_end_date
        ▼
   src/llm_enricher (Qwen 2.5: summary, category, даты, город, адрес)
        │
        ├──► src/generate_embeddings       → embedding vector(384)
        └──► src/generate_image_embeddings → image_embedding vector(512)
        ▼
   src/ranking/retrieval (гибридный профиль: текст + визуал, актуальный пул)
        ▼
   src/ranking/serving → VK-бот выдачи
   VK-бот разметки → expert_status (liked / skipped / rejected)
```

## 🔄 Как работает выдача

```text
Retrieval (кандидаты):
  Актуальный пул: start_date >= сегодня ИЛИ
  COALESCE(end_date, start_date + 1 месяц) >= сегодня;
  если start_date/end_date пусты, берутся проверенные image_start_date/image_end_date;
  отсекаются события старше 12 месяцев (COALESCE(start_date, end_date) < сегодня - 12 мес.),
  битые даты (длительность > 2 лет) и expert_status='rejected'.
  В ленту попадают только одиночные события: content_type='event',
  is_single_event=true (для старых NULL — safety-net по title/raw_text);
  event_type='другое' исключается при любом limit.
  Сходство с профилем считается по косинусу в pgvector:
  текст (embedding, 384) и визуал (image_embedding, 512) смешиваются
  с весом config.IMAGE_SIMILARITY_WEIGHT (по умолчанию 0.5). Профиль ленты:
  1.0*mean(экспертные like, vk_recs_bot) + 0.5*mean(мои like) -
  0.4*mean(мои skip) + 0.25*mean(мои click) (config.EXPERT_LIKE_WEIGHT,
  MY_LIKE_WEIGHT, MY_SKIP_WEIGHT, MY_CLICK_WEIGHT).

Serving:
  Дедупликация дублей (повторные посты, сайт ↔ связанное VK-сообщество,
  галерея ↔ агрегатор): взвешенный скор «одна ли это выставка»
  (название 0.60 / художник 0.20 / даты 0.10 / площадка 0.10 / город 0.05,
  порог 0.75) вместо бинарного гейта площадки; приоритет выжившего —
  галерея, затем сайт, затем свежесть (galleries_config.AGGREGATOR_VK_DOMAINS).
  Далее — группировка по галереям и сортировка по датам.
```

## 🛠 Стек технологий

```text
Компонент          Технологии
─────────────────  ────────────────────────────────────────────────────────
Язык               Python 3.14
База данных        PostgreSQL 15 + pgvector (HNSW-индексы)
Доступ к БД        SQLAlchemy (сырой SQL через text())
Парсинг            requests, BeautifulSoup, VK API
Vision             Ollama: qwen2.5vl:7b
LLM-обогащение     Ollama: Qwen 2.5 7B Instruct (локально)
Текстовые эмбед.   sentence-transformers paraphrase-multilingual-MiniLM-L12-v2 (384)
Визуальные эмбед.  transformers CLIP openai/clip-vit-base-patch32 (512)
Боты               vkbottle (ВКонтакте)
Оркестрация        pipeline.py (subprocess) и Airflow DAG
Контейнеризация    Docker, Docker Compose
```


## 🚀 Быстрый старт

### 1. Клонирование и зависимости

```bash
git clone https://github.com/Lvdmv/art-exhibitions-recsys.git
cd art-exhibitions-recsys
python -m venv .venv
.venv\Scripts\activate        # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

requirements.txt — выгрузка зависимостей. Дополнительно установите: ollama, vkbottle, catboost, pandas, aiohttp, pillow.
```
### 2. Настройка окружения

Скопируйте `.env.example` в `.env` и заполните значения:

```env
POSTGRES_USER=user
POSTGRES_PASSWORD=change_me_strong_password
POSTGRES_DB=exhibitions
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_BIND=127.0.0.1

VK_ACCESS_TOKEN=токен_для_парсинга
VK_GROUP_TOKEN=токен_сообщества_бота_выдачи
VK_RECS_GROUP_TOKEN=токен_сообщества_бота_разметки

ENABLE_LLM=false   # true — если Ollama доступна (image_dates + llm_enricher); false — VPS без LLM
# OLLAMA_HOST=http://host.docker.internal:11434   # для контейнеров Airflow

AIRFLOW_UID=50000
AIRFLOW_GID=0
AIRFLOW_SECRET_KEY=change_me_random_secret
_AIRFLOW_WWW_USER_USERNAME=airflow
_AIRFLOW_WWW_USER_PASSWORD=change_me_airflow_password
AIRFLOW_HTTP_PORT=8080
AIRFLOW_BIND=127.0.0.1
```

Локальную конфигурацию источников `galleries_config.py` скопируйте из шаблона `galleries_config.example.py` и заполните локально (файл в `.gitignore`, в git не хранится).

### 3. База данных и модели

```bash
docker compose up -d
python -c "from src.database.db import init_db; init_db()"

ollama pull "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"
ollama pull qwen2.5vl:7b
```

### 4. Запуск ботов

```bash
# Бот выдачи: актуальные выставки с карточками
python -m src.bot.vk_bot

# Бот разметки (лайки/скипы для профиля и будущего ранкера)
python -m src.bot.vk_recs_bot
```

## ⚙️ Пайплайн

`pipeline.py` и Airflow DAG `air_exhibitions_pipeline` выполняют одну последовательность шагов через `python -m` (всегда из корня репозитория):
1. `src.parsers.universal_gallery_parser` — сайты галерей (включая detail-страницы и фильтр прошедших дат, если задано в `galleries_config.py`).
2. `src.parsers.vk` — посты VK-сообществ.
3. `src.filter_events` — удаление мусорных записей и классификация контента (правила `content_type` ∈ {event, digest, news, promo, merch, open_call, other} и `is_single_event` по title + raw_text; уже заполненные значения не перезаписываются). **Удаляет строки**: перед каждым DELETE логирует количество затрагиваемых строк; `python -m src.filter_events --dry-run` только показывает счётчики без изменений, `--classify-only` заполняет только `content_type`/`is_single_event` (без удаления).
4. `src.image_dates --pool-only` — vision-модель читает афиши VK-постов актуального пула (сайты галерей — только с `--include-sites`, например `--ids ... --include-sites`; поддерживаются сокращения месяцев «25 дек / 1,2,3 янв» и списки дат).
5. `src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"` — обогащение Qwen 2.5 (summary, category, даты, а также `content_type`/`is_single_event`; `uncertain`/`NULL` от LLM не затирают существующие значения и нормализуются по правилам; `content_type="event"` вместе с `is_single_event=false` понижается до `other`). LLM — источник истины для полей: `title`/`summary`/`category`/`address`/`city` берутся от модели, если она их вернула, иначе сохраняется существующее; для `start_date` дата от LLM должна быть подтверждена текстом/афишей (`is_date_confirmed`, reference date = `published_at` или `created_at`) и перезаписывает существующее значение только если оно «плейсхолдер» — пустое или равное дате публикации (класс `start_date = published_at`); реальную дату начала (сайт-парсер, прошлый прогон LLM/vision) не трогаем. `end_date` берётся от LLM при отсутствии существующей. В актуальном пуле при пустых `start_date`/`end_date` используются `image_start_date`/`image_end_date`. Очередь — по маркеру `events.llm_processed` (а не `summary/category IS NULL`), после перезаписи `embedding_source` сбрасывается в `NULL`, чтобы эмбеддинг пересобрался. `src.llm_queue` (enricher → `llm_event_type` → `llm_genre`) закрывает очередь (`llm_processed=TRUE`) только после всех трёх шагов.
6. `src.generate_embeddings` — текстовые эмбеддинги (384).
7. `src.generate_image_embeddings` — CLIP-эмбеддинги афиш (512).


### Эмбеддинги

```bash
python -m src.generate_embeddings
python -m src.generate_image_embeddings
python -m src.generate_image_embeddings --limit 75
python -m src.generate_image_embeddings --retry-errors
```

Текстовый `embedding` (`paraphrase-multilingual-MiniLM-L12-v2`, 384) и визуальный `image_embedding` (`openai/clip-vit-base-patch32`, 512) хранятся и используются раздельно. Ошибки скачивания/обработки картинок пишутся в `image_embedding_error` и не останавливают этап.

---

## 🗓 Airflow

```bash
cd airflow
docker compose --env-file ../.env up -d --build
```

- DAG `art_exhibitions_pipeline` (`0 3 * * *`) — ежедневный пайплайн.
- DAG `audit_weekly` (`0 9 * * 1`, понедельник 9:00) — read-only аудит контент-фильтра: `python scripts/audit_weekly.py`; отчёт в stdout и `logs/audit_weekly_YYYYMMDD.json` (exit code 1 при FAIL).

## 📊 Roadmap

- [x] Инкрементальный парсинг VK и сайтов галерей, включая detail-страницы.
- [x] Очистка от навигации и мусора (`filter_events` с `--dry-run`).
- [x] Vision-чтение афиш и передача проверенных данных в LLM.
- [x] LLM-обогащение Qwen 2.5 с валидацией и защитой существующих полей.
- [x] Текстовые и визуальные эмбеддинги, HNSW-индексы pgvector.
- [x] Гибридный retrieval (текст + CLIP), дедупликация дублей, фильтр `rejected`.
- [x] VK-бот выдачи и VK-бот разметки.
- [x] Автоматический ежедневный запуск через Airflow.
- [x] Версионный ранкер CatBoost (`models/registry.json`, `predictor.py`, `train_ranker.py`): честные временные срезы + baselines + гейт; `RANKER_ENABLED=False` (baseline) до стабильного прироста; `model_version` в explain/meta; откат через CLI/флаг; FEATURES v5 (`is_contemporary`, `is_spb`, `days_to_start_at_cutoff`, `similarity`), кандидаты фичеинжиниринга и Gate 0 — `src/ranking/feature_candidates.py`.
- [x] Collaborative-кандидаты (ItemKNN на numpy) за `COLLAB_ENABLED=False` и `COLLAB_MIN_REAL_USERS=3`, только по реальным `user_interactions`; fallback на content-based.
- [ ] Веса text/CLIP (`IMAGE_SIMILARITY_WEIGHT`) пересчитать по leave-one-user-out, когда появится несколько пользователей (сейчас 0.5; 0.6/0.4 — только после накопления skip/лайков).
- [ ] Включить collaborative в прод после накопления >= 3 реальных пользователей и сотен пересечений (метрики проверить на реальных, не синтетических данных).
- [ ] Включить CatBoost-ранкер в прод (`RANKER_ENABLED=True`) только после прохождения гейта на всех временных срезах (mean NDCG@10 gain >= 0.02) на достаточном числе экспертных меток; при малых данных — warm-start/LLM-метки только в train.
- [ ] При росте пула до десятков тысяч событий — HNSW top-K с `LIMIT`/`ef_search` и SQL-фильтры/дедуп до ANN (сейчас полный скан ~7 мс на ~160 кандидатах).
- [ ] Telegram-бот как альтернативный интерфейс (в планах).

---

## 📄 Лицензия

Проект распространяется под лицензией MIT.
