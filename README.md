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
  Сходство с профилем считается по косинусу в pgvector:
  текст (embedding, 384) и визуал (image_embedding, 512) смешиваются
  с весом config.IMAGE_SIMILARITY_WEIGHT (по умолчанию 0.5). Профиль ленты:
  1.0*mean(экспертные like, vk_recs_bot) + 0.5*mean(мои like) -
  0.4*mean(мои skip) + 0.25*mean(мои click) (config.EXPERT_LIKE_WEIGHT,
  MY_LIKE_WEIGHT, MY_SKIP_WEIGHT, MY_CLICK_WEIGHT).

Serving:
  Дедупликация дублей (повторные посты, сайт ↔ связанное VK-сообщество;
  приоритет у сайта), группировка по галереям и сортировка по датам.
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

У бота выдачи одна лента и нижняя reply-клавиатура: «Показать ещё», «⭐ Избранное», «⚙️ Интересы». Inline на `/start`: «🎨 Актуальные выставки», «⭐ Избранное», «⚙️ Интересы». Интересы хранятся в `user_tags`, поднимают подходящие события в ленте (буст, не жёсткий фильтр); `/tags clear` сбрасывает теги.

Антиспам обоих ботов (`src/bot/vk_anti_spam.py`, `VK_BUTTON_DEBOUNCE=1.5`, `VK_MIN_MESSAGE_INTERVAL=1.5`, `VK_FLOOD_PAUSE_SECONDS=30` в `config.py`): повторное нажатие той же кнопки в течение 1.5 с игнорируется (сообщение не отправляется), между сообщениями одному `peer_id` пауза не меньше 1.5 с, `VKAPIError[9]` (Flood control) логируется и ставит отправку на паузу 30 с без немедленного повтора, `VKAPIError[14]` (Captcha) логируется и останавливает отправку до перезапуска бота; все `VKAPIError` логируются с кодом и сообщением.

Лента «🎨 Актуальные выставки» идёт по всему актуальному пулу: главный порядок — `similarity` (новые события не поднимаются искусственно выше релевантных), `view`/`click` не исключаются, `like` не исключается и показывается внизу ленты, `skip` исключается (если пропущено всё — лента возвращает пул как fallback, а не пустоту). Профиль similarity взвешенный: `EXPERT_LIKE_WEIGHT=1.0` (экспертные like `313006830` из `vk_recs_bot` — ведущий) `*mean(expert_likes)` + `MY_LIKE_WEIGHT=0.5` `*mean(my_likes)` − `MY_SKIP_WEIGHT=0.4` `*mean(my_skips)` + `MY_CLICK_WEIGHT=0.25` `*mean(my_clicks)`; `view` в профиль не входит, `rejected` исключается; `explain` содержит `profile_weights`/`profile_counts`. Экспертный skip (`313006830`, `vk_recs_bot`) не исключает событие, а мягко понижает его similarity-ранг на `EXPERT_SKIP_PENALTY=0.25` (может остаться/подняться в топе при высокой similarity; `explain.expert_skip_penalty`), мой skip исключает событие, `like` — внизу ленты. `open_call`/ярмарки/акции исключаются; лекции/концерты/фестивали и `другое` (как явная LLM-метка, так и fallback при `llm_event_type IS NULL`, включая анонсы/новости) понижаются — в топе остаются выставки. «Показать ещё»/«➡️ Далее» листают всю очередь без повторов, «🔄 Обновить» полностью сбрасывает очередь и пересчитывает ленту заново с топ-1 по `similarity`. «⭐ Избранное» (`favorites`) — отдельный список и не зависит от like/skip.


## ⚙️ Пайплайн

`pipeline.py` и Airflow DAG `air_exhibitions_pipeline` выполняют одну последовательность шагов через `python -m` (всегда из корня репозитория):
1. `src.parsers.universal_gallery_parser` — сайты галерей (включая detail-страницы и фильтр прошедших дат, если задано в `galleries_config.py`).
2. `src.parsers.vk` — посты VK-сообществ.
3. `src.filter_events` — удаление мусорных записей. **Удаляет строки**: перед каждым DELETE логирует количество затрагиваемых строк; `python -m src.filter_events --dry-run` только показывает счётчики без изменений.
4. `src.image_dates --pool-only` — vision-модель читает афиши VK-постов актуального пула (сайты галерей — только с `--include-sites`, например `--ids ... --include-sites`; поддерживаются сокращения месяцев «25 дек / 1,2,3 янв» и списки дат).
5. `src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"` — обогащение Qwen 2.5; даты начала и окончания от LLM сохраняются только при подтверждении текстом/афишей (`is_date_confirmed`), reference date = `published_at` или `created_at`; в актуальном пуле при пустых `start_date`/`end_date` используются `image_start_date`/`image_end_date`.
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

## 📊 Roadmap

- [x] Инкрементальный парсинг VK и сайтов галерей, включая detail-страницы.
- [x] Очистка от навигации и мусора (`filter_events` с `--dry-run`).
- [x] Vision-чтение афиш и передача проверенных данных в LLM.
- [x] LLM-обогащение Qwen 2.5 с валидацией и защитой существующих полей.
- [x] Текстовые и визуальные эмбеддинги, HNSW-индексы pgvector.
- [x] Гибридный retrieval (текст + CLIP), дедупликация дублей, фильтр `rejected`.
- [x] VK-бот выдачи и VK-бот разметки.
- [x] Автоматический ежедневный запуск через Airflow.
- [x] Версионный ранкер CatBoost (`models/registry.json`, `predictor.py`, `train_ranker.py`): честные временные срезы + baselines + гейт; `RANKER_ENABLED=False` (baseline) до стабильного прироста; `model_version` в explain/meta; откат через CLI/флаг.
- [x] Collaborative-кандидаты (ItemKNN на numpy) за `COLLAB_ENABLED=False` и `COLLAB_MIN_REAL_USERS=3`, только по реальным `user_interactions`; fallback на content-based.
- [ ] Веса text/CLIP (`IMAGE_SIMILARITY_WEIGHT`) пересчитать по leave-one-user-out, когда появится несколько пользователей (сейчас 0.5; 0.6/0.4 — только после накопления skip/лайков).
- [ ] Включить collaborative в прод после накопления >= 3 реальных пользователей и сотен пересечений (метрики проверить на реальных, не синтетических данных).
- [ ] Включить CatBoost-ранкер в прод (`RANKER_ENABLED=True`) только после прохождения гейта на всех временных срезах (mean NDCG@10 gain >= 0.02) на достаточном числе экспертных меток; при малых данных — warm-start/LLM-метки только в train.
- [ ] При росте пула до десятков тысяч событий — HNSW top-K с `LIMIT`/`ef_search` и SQL-фильтры/дедуп до ANN (сейчас полный скан ~7 мс на ~160 кандидатах).
- [ ] Telegram-бот как альтернативный интерфейс (в планах).

---

## 📄 Лицензия

Проект распространяется под лицензией MIT.
