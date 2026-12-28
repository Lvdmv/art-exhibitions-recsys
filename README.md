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
  отсекаются события старше 12 месяцев (COALESCE(start_date, end_date) < сегодня - 12 мес.),
  битые даты (длительность > 2 лет) и expert_status='rejected'.
  Сходство с глобальным профилем считается по косинусу в pgvector:
  текст (embedding, 384) и визуал (image_embedding, 512) смешиваются
  с весом config.IMAGE_SIMILARITY_WEIGHT (по умолчанию 0.5).

Serving:
  Дедупликация дублей (повторные посты, сайт ↔ связанное VK-сообщество;
  приоритет у сайта), группировка по галереям и сортировка по датам.
```

В персональной выдаче (`src/ranking/feed.py`) пул дополнительно отсекает уже прошедшие события: `end_date < CURRENT_DATE` не показывается даже при недавнем `start_date` (события, заканчивающиеся сегодня, остаются до конца дня; при `end_date IS NULL` допускаются начавшиеся за последние 7 дней). События старше 12 месяцев исключаются.

Второй этап ранжирования — `feed.rank_candidates(events, mode, user_id, profile_tags, city, today)`: при `config.RANKER_ENABLED=True` и наличии активной версии в `models/registry.json` пересортировывает кандидатов по CatBoost-score (4 признака: `is_contemporary`, `is_spb`, `has_date`, `similarity`), при любой ошибке/выключенном флаге остаётся текущий порядок (baseline). На события ставится `model_version` (`ranker_vN` или `baseline`), он попадает в `explain` и `user_interactions.meta` для всех действий (`view`/`click`/`like`/`skip`). Второй источник кандидатов — `retrieval.retrieve_collaborative_candidates(...)`: работает только при `COLLAB_ENABLED=True` и не менее `COLLAB_MIN_REAL_USERS=3` реальных пользователей (`is_synthetic=FALSE`), иначе `None` (fallback на content-based). Сейчас оба флага выключены (`RANKER_ENABLED=False`, `COLLAB_ENABLED=False`).

Город VK-события определяется по сообществу (`VK_GROUP_CITIES` в `galleries_config.py`) и **приоритетнее LLM**: парсер VK при каждом парсинге передаёт город из маппинга, а `insert_event` для `source='vk'` с известным доменом перезаписывает `city` (в том числе ранее записанный LLM). Для неизвестных доменов (`vk_group_49`, `vk_group_21`) маппинга нет — прежний `city` сохраняется. `feed.py` использует тот же приоритет в SQL/Python (маппинг поверх `events.city`), для не-VK и неизвестных доменов — сохранённый `city`. Для уже накопленных записей есть идемпотентный бэкфилл: он перезаписывает все расхождения `city` с маппингом у известных доменов (логируя `old -> mapped`), неизвестные домены не трогает:

```bash
python -m src.backfill_vk_city --dry-run
python -m src.backfill_vk_city            # --verbose по умолчанию, --quiet скрывает лог
```

Ранкер CatBoost версионируется в `models/` (gitignored): `models/ranker_vN/model.cbm`, `models/ranker_vN/metadata.json`, `models/registry.json` (все версии, активная, метрики по временным срезам, baselines, признаки, параметры CatBoost, вес/кап LLM, число экспертных меток, решение `promoted`/`rejected`). `src/ranking/predictor.py` лениво загружает модель по `config.RANKER_VERSION` или `registry.active_version`; при `RANKER_ENABLED=False` (текущий прод) и любых ошибках инференса используется baseline. Прод-флаг при промоуте автоматически не включается. Откат: `python -m src.ranking.model_registry rollback baseline|ranker_vN` (или `config.RANKER_VERSION` / `RANKER_ENABLED`). Подробнее — раздел «Обучение ранкера».

---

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

---

## 🚀 Быстрый старт

### 1. Клонирование и зависимости

```bash
git clone https://github.com/Lvdmv/art-exhibitions-recsys.git
cd art-exhibitions-recsys
python -m venv .venv
.venv\Scripts\activate        # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> `requirements.txt` — выгрузка `pip freeze` и в ней не хватает части прямых
> зависимостей. Дополнительно установите: `ollama`, `vkbottle`, `catboost`,
> `pandas`, `aiohttp`, `pillow`.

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

`docker-compose.yml` подставляет `POSTGRES_USER/PASSWORD/DB` из `.env` (фолбэки — `user/password/exhibitions`). Если том `postgres_data` уже создан, смена `POSTGRES_PASSWORD` в `.env` пароль в БД не изменит. `POSTGRES_BIND=127.0.0.1` публикует порт Postgres только на localhost. `AIRFLOW_BIND=127.0.0.1` публикует Airflow только на localhost (доступ через SSH-туннель). `ENABLE_LLM=false` пропускает `image_dates` и `llm_enricher` в DAG и `pipeline.py`. Полный список переменных с комментариями — в `.env.example`.

### 3. База данных и модели

```bash
docker compose up -d
python -c "from src.database.db import init_db; init_db()"

ollama pull "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"
ollama pull qwen2.5vl:7b
```

### 4. Полный пайплайн

```bash
python pipeline.py
```

### 5. Запуск ботов

```bash
# Бот выдачи: актуальные выставки с карточками
python -m src.bot.vk_bot

# Бот разметки (лайки/скипы для профиля и будущего ранкера)
python -m src.bot.vk_recs_bot
```

Боту разметки нужен отдельный токен сообщества `VK_RECS_GROUP_TOKEN`: два процесса не могут одновременно использовать один токен в long-poll. Повторный запуск бота с тем же токеном блокируется loopback-портом.

Бот выдачи присылает по одной карточке за сообщение (с афишей, если есть `image_url`) и 6 кнопками в 2 рядах: «🔗 Анонс» (`click` + короткий ответ со ссылкой), «❤️» (`like`), «👎» (`skip`), «⭐» (`favorite`, toggle в таблице `favorites`), «➡️ Далее» (следующая карточка) и «🔄» (пересчёт выдачи); в inline-клавиатуре VK используются только 4 встроенных цвета (`PRIMARY`/`POSITIVE`/`NEGATIVE`/`SECONDARY`): `➡️ Далее` — `PRIMARY`, `❤️` — `POSITIVE`, `👎` — `NEGATIVE`, остальные (`🔗 Анонс`, `⭐`, `🔄`) — `SECONDARY`. Кнопки «⭐ Избранное» в карточке нет (список — через `/favorites` или кнопку в `/start`/пустом экране), «🔍 Почему?» тоже вынесено из карточки в текстовую команду «Почему»/`/why` (показывает объяснение текущей/последней показанной карточки; старый callback `why` поддерживается). Новая карточка приходит только по явному нажатию «➡️ Далее» (продолжение сессионной очереди, сессионные `exclude_ids` + все прошлые действия пользователя в `user_interactions`, без повторов) или «🔄 Обновить» (полный сброс `user_state`: `shown`/`queue`/`exclude_ids`/`event_meta`, затем `get_feed(..., include_seen=True)` заново с нуля: пересчёт профиля по текущим click/like/skip, свежий пул с новыми поступлениями, топ-1; ранее просмотренные/открытые события (`view`/`click`) возвращаются в пул, а исключаются только размеченные `like`/`skip`). like/skip только пишутся в `user_interactions` с `source='vk_bot'` и показывают snackbar, а click сохраняет контекст `meta` (`has_image`/`has_summary`/`summary_len`). При показе, like, skip и click в `meta` также пишутся причины/метрики ранжирования (`mode`, `score`, `similarity`, `event_type`, `city`, `city_match`, `days_left`, `days_to_start`, `start_date`, `end_date`, `expert_likes`, `tags`, `matched_tags`, `model_version` — `baseline` или активная `ranker_vN`; при активном ранкере также `ranker_score`). «Почему» показывает числовые причины: сходство с профилем (cosine) или популярность/дату для cold-start, город, сколько дней осталось до окончания, лайки эксперта, совпадение тегов с профилем, версию ранкера (`model_version`) и тип события (`event_type`). Выдача (`src/ranking/feed.py::get_feed`) работает по актуальному пулу СПб: при отсутствии click/like — cold-start по лайкам эксперта и дате начала, иначе — content-based по среднему текстовому и CLIP-профилю пользователя (`like` весит 4, `click` — 1; шумные click по карточкам без афиши и короткого описания не учитываются; в профиль попадают только действия из `source='vk_bot'`, рабочая разметка `vk_recs_bot` в персональный профиль не входит). Тип события (`src/ranking/serving.py::classify_event_type` по заголовку и `summary`) отсекает из ленты не-выставочные события: `open_call` (опен-колл, приём заявок, грант, набор участников), `ярмарка` (ярмарка/базар/маркет/Garage Sail/распродажа) и `акция` (скидка/Пушкинская карта) исключаются из кандидатов; `фестиваль`, `лекция`, `мастер-класс`, `концерт`, `спектакль`, `экскурсия` стабильно понижаются в конец выдачи (не попадают в топ, пока есть выставки); similarity/профиль не меняются, `event_type` пишется в explain/meta. Избранное: кнопка `⭐` в карточке делает toggle (`INSERT ... ON CONFLICT DO NOTHING` / `DELETE`, подтверждение коротким snackbar `⭐`/`☆`, без слов «Сохранено»); команда `/favorites` (или кнопка «⭐ Избранное» в `/start`, конце ленты или пустом экране) присылает список без фото (🖼️ название, 📍 место, 📅 даты, 🔗 ссылка), новые сверху (`created_at DESC`), по 10 на страницу с кнопкой «⬇️ Показать ещё» (пагинация только здесь), кнопками «🗑 Убрать N», «🔗 Подробнее» (open_link) и «🧹 Очистить избранное»; прошедшие события (`end_date < сегодня`) не удаляются, а помечаются «(прошло)»; `/favorites clear` очищает всё; пусто — «В избранном пока ничего нет». `favorite` хранится только в `favorites` и не влияет на профиль/популярность/ранкер. Фото: attachment кэшируется в `events.vk_photo_attachment` после первой успешной загрузки и дальше отправляется сразу без скачивания; на скачивание+загрузку карточка ждёт не больше 2.5 с, иначе уходит без фото, а загрузка догружается в фоне и заполняет кэш. Синхронные вызовы БД/NumPy в async-хендлерах выполняются через `asyncio.to_thread`. Предпросмотр: `python -m src.bot.vk_bot --preview [USER_ID]`.

Очередь разметки берёт только LLM-обогащённые записи (`embedding IS NOT NULL`), применяет фильтры качества выдачи (`_is_llm_garbage`, `_is_dated_vk_post`), исключает дубли уже размеченных событий и схлопывает одноимённые/ссылающиеся на одну выставку посты. Как и в боте выдачи, attachment фото кэшируется в БД (`events.vk_recs_photo_attachment`, отдельно из-за другого токена/сообщества): повторный показ отправляет фото сразу, а на скачивание+загрузку карточка ждёт не больше 1.5 с, иначе уходит без фото с фоновой догрузкой; синхронные вызовы БД/NumPy вынесены в `asyncio.to_thread`.

---

## ⚙️ Пайплайн

`pipeline.py` и Airflow DAG `air_exhibitions_pipeline` выполняют одну последовательность шагов через `python -m` (всегда из корня репозитория):

1. `src.parsers.universal_gallery_parser` — сайты галерей (включая detail-страницы и фильтр прошедших дат, если задано в `galleries_config.py`).
2. `src.parsers.vk` — посты VK-сообществ.
3. `src.filter_events` — удаление мусорных записей. **Удаляет строки**: перед каждым DELETE логирует количество затрагиваемых строк; `python -m src.filter_events --dry-run` только показывает счётчики без изменений.
4. `src.image_dates --pool-only` — vision-модель читает афиши VK-постов актуального пула.
5. `src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"` — обогащение Qwen 2.5.
6. `src.generate_embeddings` — текстовые эмбеддинги (384).
7. `src.generate_image_embeddings` — CLIP-эмбеддинги афиш (512).

### Обработка афиш: vision-этап

```bash
python -m src.image_dates --pool-only --dry-run   # посмотреть без записи
python -m src.image_dates --pool-only             # применить
python -m src.image_dates --ids 1,2,3             # конкретные id вне пула
python -m src.image_dates --retry-errors          # повторить ошибочные
```

* Обрабатываются только VK-посты актуального пула с `image_url`.
* Модель сначала распознаёт весь текст (`recognized_text`), затем возвращает `title`/`author`/`dates_text` как дословные подстроки этого текста; неподтверждённые поля отбрасываются, `author` дополнительно фильтруется от организаций и площадок.
* Даты применяются к `start_date`/`end_date`, только если день и месяц подтверждены в `recognized_text`, модель уверена (`IMAGE_DATES_MIN_CONFIDENCE`), диапазон корректен и годы разумны относительно `published_at`.
* Подтверждённые данные сохраняются в `image_title`, `image_author`, `image_start_date`, `image_end_date`, `image_dates_text`, `image_dates_confidence`; ошибки — в `image_dates_error` (повтор флагом `--retry-errors`).

### LLM-обогащение

* Модель: позиционный аргумент `model` или `config.LLM_MODEL_NAME`; `--limit N` ограничивает число событий за запуск (по умолчанию без лимита).
* Текст длиннее 2000 символов обрезается по границе предложения (или пробела) с `WARNING` в лог.
* Проверенные данные афиши передаются в промпт как факт-подсказка.
* Годы у дат без года отсчитываются от даты публикации поста (`published_at`), а не от «сегодня»; если дата не указана в тексте/на афише, модель должна оставить поле пустым.
* `end_date` от LLM дополнительно проверяется `src/utils.py::is_date_confirmed` (явная дата в `raw_text` или совпадение с `image_end_date`; для даты без года — правдоподобный год относительно `start_date`/`published_at`). Неподтверждённая дата сбрасывается в `NULL`.
* Ответ модели валидируется: пустые/битые значения не затирают уже сохранённые `title`, `summary`, `category`, даты.
* Записи с `expert_status='rejected'` пропускаются и не удаляются.
* Пустой JSON `{}` (или ответ без полей события) означает «это не событие»: неразмеченная запись получает `expert_status='rejected'` (такие и так исключались из выдачи), чтобы не крутиться в LLM-очереди вечно. Если запись уже размечена экспертом (`liked`/`skipped`), `expert_status` не меняется, а `summary`/`category` заполняются fallback-значениями из текста поста. Ошибка вызова Ollama или невалидный JSON оставляют запись в очереди.

### Эмбеддинги

```bash
python -m src.generate_embeddings
python -m src.generate_image_embeddings
python -m src.generate_image_embeddings --limit 75
python -m src.generate_image_embeddings --retry-errors
```

Текстовый `embedding` (`paraphrase-multilingual-MiniLM-L12-v2`, 384) и визуальный `image_embedding` (`openai/clip-vit-base-patch32`, 512) хранятся и используются раздельно. Ошибки скачивания/обработки картинок пишутся в `image_embedding_error` и не останавливают этап.

* Текстовый эмбеддинг считается для всех событий: если есть `summary`/`category` — по `title + summary + category`, иначе fallback по `title + description/raw_text[:500]`. Колонка `embedding_source` (`llm` / `raw`) хранит, по какому тексту он построен.
* `generate_embeddings` берёт строки с `embedding IS NULL` и строки с `embedding_source='raw'`, у которых появились `summary`/`category` (пересчёт после LLM-обогащения). Поэтому события без LLM-полей не выпадают из рекомендаций, а после обогащения эмбеддинг обновляется.

---

## 👥 Обратная связь пользователей

Экспертная разметка хранится в `events.expert_status` (`liked`/`skipped`/`rejected`). Для пользовательских сценариев есть отдельная таблица `user_interactions`:

* поля: `user_id`, `event_id`, `action` (`view`/`click`/`like`/`skip`/`open_url`), `source` (канал: `vk_bot`/`vk_recs_bot`/`synthetic`), `created_at`, `meta` (JSONB-контекст действия, например `has_image`/`has_summary` для `click`), `is_synthetic` (по умолчанию `FALSE`);
* `UNIQUE(user_id, event_id, action)` — повторное действие обновляет `created_at`, `source` и `is_synthetic`;
* `src/feedback.py::log_interaction(user_id, event_id, action, source, is_synthetic=False)` пишет действие; бот разметки дублирует свои like/skip с `source='vk_recs_bot'`;
* миграция накопленных экспертных меток (`user_id` берётся из `labeled_by`, а для старых записей с пустым `labeled_by` — указанный при запуске id):

```bash
python -m src.feedback --migrate-expert <VK_USER_ID> --dry-run
python -m src.feedback --migrate-expert <VK_USER_ID>
```

### Избранное (`favorites`)

Отдельная таблица для кнопки «⭐» (не входит в `user_interactions` и не влияет на профиль/популярность/ранкер/выдачу):

* схема в `src/database/schema.sql`: `favorites(user_id BIGINT NOT NULL, event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (user_id, event_id))` + индекс `idx_favorites_user_created (user_id, created_at DESC)`; миграция применяется `init_db()`;
* `src/favorites.py`: `toggle_favorite` (есть → `DELETE`, нет → `INSERT ... ON CONFLICT DO NOTHING`), `remove_favorite`, `clear_favorites`, `count_favorites`, `is_favorite`, `list_favorites` (сортировка `created_at DESC`, пагинация `limit/offset`), `is_past_event` (`end_date < сегодня`);
* бот: одна кнопка `⭐` в карточке (toggle, короткий snackbar `⭐`/`☆`), `/favorites` / кнопка «⭐ Избранное» — список без фото по 10 на страницу с «⬇️ Показать ещё» (пагинация), «🗑 Убрать N», «🔗 Подробнее» (ссылка) и «🧹 Очистить избранное»; `/favorites clear` — очистка; прошедшие показываются с пометкой «(прошло)».

### Псевдо-разметка LLM (`events.llm_*`)

Для warm-start ранкера события **без** `expert_status` можно оценить локальной LLM (`llm_status`: `like`/`skip`/`uncertain`, `llm_score` 0..1, `llm_model`, `llm_labeled_at`). Это не экспертная метка: `expert_status` не изменяется, а при его появлении LLM-метка перестаёт учитываться (обучение выбирает LLM-строки только с `expert_status IS NULL`).

```bash
# Профиль пользователя 1602713 строится из его реальных click/like/skip (source='vk_bot').
# Оцениваются события актуального пула с embedding IS NOT NULL и expert_status IS NULL.
python -m src.llm_user_labeler --dry-run --limit 10
python -m src.llm_user_labeler --batch-size 8          # модель по умолчанию config.LLM_MODEL_NAME
python -m src.llm_user_labeler --all --batch-size 8 --resume --progress-every 10
python -m src.llm_user_labeler --all --reprocess --user-id 1602713
```

`--all` берёт все события без `expert_status`/`embedding` (не только актуальный пул); `--resume` (поведение по умолчанию) продолжает только неразмеченные (`llm_status IS NULL`), `--reprocess` переоценивает уже размеченные LLM. В лог печатается прогресс/скорость/ETA (`--progress-every N` — раз в N пачек). Ошибки Ollama/JSON оставляют строку в очереди и не портят имеющиеся поля; запись идёт только в `llm_*` и только при `expert_status IS NULL`.

### Обучение и версионирование ранкера

```bash
# Честная временная оценка без сохранения артефактов:
python -m src.ranking.train_ranker --eval-only
# Обучение без LLM (v1):
python -m src.ranking.train_ranker --version ranker_v1 --llm-weight 0
# С LLM-псевдо-метками (v2, warm-start; uncertain исключён):
python -m src.ranking.train_ranker --with-llm-labels --llm-weight 0.25 --llm-cap-ratio 1.0
# Автопереобучение: новая версия, только если с прошлого обучения >= 50 новых экспертных меток
python -m src.ranking.train_ranker --auto
# Реестр и откат активной версии в models/registry.json
python -m src.ranking.model_registry list
python -m src.ranking.model_registry show ranker_v1
python -m src.ranking.model_registry rollback baseline
# Диагностика качества данных/фичей и утечек (EDA, importance/SHAP, P@10/R@10/MRR/AUC):
python -m src.ranking.diagnostics --json-out models/diagnostics_v1.json
python -m src.ranking.diagnostics --with-llm-labels --llm-weight 0.25 --json-out models/diagnostics_v2.json
```

Оценка: временные срезы `60/40`, `70/30`, `80/20` по `labeled_at` экспертных меток + фиксированный срез «до/после 22.12» (2026-12-22 00:00). Профиль `similarity` строится только по train-лайкам (без утечки теста), sampled-негативы и LLM-строки берутся только из событий, созданных до cutoff; тест — **только** экспертные `liked`/`skipped` после cutoff (LLM и sampled в тест не попадают). Baselines на том же test: `baseline_similarity` (текущая content-based выдача: similarity+дата), `baseline_rank` (cold-start: популярность эксперта в train+дата) и `baseline_retrieval` (`retrieval.baseline_rank()`). По срезам считается NDCG@10 CatBoost/baselines/дельта + precision@10, recall@10, MRR, ROC AUC, сводка mean/min/max/std.

Диагностика (`src/ranking/diagnostics.py`, только отчёт, ничего не включает и не меняет baseline): EDA признаков train/test (пропуски, квантили, доли 0/1, константы, KS/PSI), CatBoost feature importance и SHAP (mean|SHAP| + топ-5 событий) по срезам и на полной модели, проверки утечек (train-only профиль similarity, train-only `expert_likes`, отсутствие sampled/LLM в тесте, cutoff по `created_at`, отсутствие time/LLM-признаков в `FEATURES`, корреляции LLM-меток с признаками), сводка по БД (NULL summary/category/city/end_date/embedding, `embedding_source` llm/raw, дубли, rejected, пересечения expert×llm). JSON сохраняется в `--json-out` (по умолчанию `models/diagnostics.json`, gitignored).

Экспертные метки всегда приоритетнее: LLM-строки (`llm_status IN ('like','skip')`, без `expert_status`) идут только в train с `sample_weight = --llm-weight` (по умолчанию `config.LLM_LABEL_WEIGHT=0.25`), не попадают в тест; при `--with-llm-labels` события с LLM `like`/`skip` исключаются из sampled-негативов (чтобы не быть одновременно меткой и негативом). Без `--with-llm-labels` LLM-метки не используются, поэтому sampled-негативы не зависят от их статуса. `uncertain` как метка не обучается, но как неразмеченное событие может попасть в sampled-пул. Cap на вклад LLM: суммарный вес LLM-строк <= `--llm-cap-ratio` (по умолчанию 1.0) × вес экспертных train-строк; при превышении LLM-строки детерминированно сабсэмплируются (seed 42).

Гейт промоута: CatBoost выше лучшего baseline **на всех** срезах (минимум `RANKER_MIN_SPLITS=3`) и средний прирост NDCG@10 >= `RANKER_MIN_NDCG_GAIN=0.02`. Иначе версия сохраняется в `models/ranker_vN/` и `registry.json` со статусом `rejected`, а `active_version` не меняется (baseline остаётся); даже при `promoted` продовый `RANKER_ENABLED` автоматически не включается. При малом числе экспертных меток (224) версии — только эксперимент/warm-start.

### Синтетические пользователи (только для проверок)

LLM-персоны и их действия лежат отдельно от реальных пользователей: таблица `synthetic_users(user_id, name, city, interests JSONB, persona, model, created_at)`, а действия в `user_interactions` помечаются `is_synthetic=TRUE`, `source='synthetic'`, `user_id` из диапазона `config.SYNTHETIC_USER_ID_MIN..MAX` (`9_000_000_000..9_999_999_999`). Они **не смешиваются** с реальными профилями (в `feed.py` профиль и популярность эксперта фильтруют `is_synthetic=FALSE`; для синтетического id профиль строится только из `source='synthetic'`), не используются в проде и не меняют `expert_status`.

```bash
python -m src.synthetic_users --users 50 --seed 42 --batch-size 10 --dry-run
python -m src.synthetic_users --users 50 --seed 42 --batch-size 10
python -m src.synthetic_users --clear                 # удалить всех синтетических пользователей/действия
```

Профили генерирует Ollama (`config.LLM_MODEL_NAME`; при ошибке — fallback-персоны), затем скрипт раскладывает `like`/`click`/`skip` по событиям актуального пула. Проверки (не подключены к продовой выдаче; `retrieval.retrieve_collaborative_candidates` работает только за `COLLAB_ENABLED=True` и при >= `COLLAB_MIN_REAL_USERS=3` реальных пользователях, синтетику не использует; `synthetic_check collab` дополнительно печатает состояние гейта collaborative):

```bash
# ItemKNN/ALS (src/ranking/collab.py, чистый numpy) с holdout и CatBoost на 4 признаках; нужны sklearn/pandas/catboost
python -m src.synthetic_check collab
python -m src.synthetic_check ranker
python -m src.synthetic_check all --k 10

# Нагрузка get_feed: конкурентные запросы синтетических пользователей, JSON с latency/QPS/ошибками
python -m src.synthetic_load --concurrency 1,5,10,25,50 --repeat 1 --limit 5 --city auto
```

Синтетические метрики (`synthetic_check`) годятся только для проверки работоспособности пайплайна collaborative/ранкера — они оптимистичны по построению (действия сгенерированы из тех же профилей/эвристик) и не являются оценкой качества на реальных пользователях. Нагрузочный скрипт измеряет клиентскую latency/QPS через свой пул БД (по умолчанию у движка SQLAlchemy `pool_size=5, max_overflow=10`), поэтому при высокой конкурентности возможны клиентские таймауты `QueuePool`; ресурсы сервера (`CPU`, `RAM`) смотрите отдельно через `docker stats --no-stream`.

---

## 🗓 Airflow

Отдельный стек в `airflow/` (веб-сервер `:8080`). DAG `art_exhibitions_pipeline` запускается ежедневно в 03:00 и повторяет шаги `pipeline.py`, включая `image_dates` и `generate_image_embeddings`. Контейнеры используют внешнюю сеть `art-exhibitions-recsys_default` корневого compose-проекта (имя зафиксировано в `docker-compose.yml`) и монтируют репозиторий в `/opt/airflow/project`. Приложение в контейнерах ходит в БД по хосту `art_exhibitions_db` (DNS Docker), а к Ollama на хосте — через `host.docker.internal:11434` (`extra_hosts: host-gateway`).

Корневой `.env` подключается к контейнерам через `env_file: ../.env`; для подстановки переменных compose (`AIRFLOW_UID`, `AIRFLOW_SECRET_KEY`, `_AIRFLOW_WWW_USER_*`, `OLLAMA_HOST`) запускайте стек с `--env-file`:

```bash
cd airflow
docker compose --env-file ../.env up -d --build
```

---

## 🚀 Deploy на VPS

Порядок для чистого Linux-сервера (Ubuntu 22.04/24.04) с Docker Engine и плагином `docker compose`. Сам VPS и домены здесь не настраиваются — только шаги деплоя проекта.

### 1. Создание ВМ и клонирование

* Вариант 1: **VPS только для Postgres + Airflow + ботов + парсинга/эмбеддингов, без LLM**. Рекомендуемая конфигурация: **8 ГБ RAM / 2 vCPU / 40–60 ГБ NVMe** (комфортно; минимум 4 ГБ RAM + swap). LLM/vision (`image_dates`, `llm_enricher`) выполняются локально на ПК или вручную.
* Создайте Ubuntu 22.04/24.04 ВМ у провайдера (например, Timeweb/Selectel/Hetzner), добавьте SSH-ключ, откройте наружу только SSH (22); порты 5432/8080/11434 не открывайте.
* Установите Docker Engine, плагин `docker compose` и `git`:

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"   # перелогиньтесь
docker --version && docker compose version
```

* Клонируйте репозиторий и перейдите в него:

```bash
git clone https://github.com/Lvdmv/art-exhibitions-recsys.git
cd art-exhibitions-recsys
```

### 2. `.env`

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Обязательно заполните/проверьте для VPS:

* `POSTGRES_USER`, `POSTGRES_PASSWORD` (надёжный пароль **до первого** `docker compose up -d`; при уже созданном томе смена в `.env` пароль в БД не изменит), `POSTGRES_DB`;
* `POSTGRES_HOST=localhost`, `POSTGRES_PORT=5432`, `POSTGRES_BIND=127.0.0.1` — порт Postgres только на localhost;
* `VK_ACCESS_TOKEN`, `VK_GROUP_TOKEN`, `VK_RECS_GROUP_TOKEN`;
* `ENABLE_LLM=false` — VPS без локальной LLM/vision (DAG пропускает `image_dates` и `llm_enricher`);
* `AIRFLOW_UID=$(id -u)`, `AIRFLOW_GID=$(id -g)` (обычно 0), `AIRFLOW_SECRET_KEY=$(openssl rand -hex 32)`, `_AIRFLOW_WWW_USER_USERNAME`, `_AIRFLOW_WWW_USER_PASSWORD`;
* `AIRFLOW_HTTP_PORT=8080`, `AIRFLOW_BIND=127.0.0.1` — доступ к Airflow только через SSH-туннель/Tailscale;
* `OLLAMA_HOST`/`OLLAMA_API_KEY` можно не задавать (на VPS LLM-шаги выключены; при необходимости удалённой Ollama — см. п. 4).

`.env`, `backups/` и логи не коммитятся (см. `.gitignore`).

### 3. База данных, перенос с ПК, боты

Экспортируйте текущую БД на ПК (custom-format `pg_dump -Fc`) и перенесите дамп на VPS:

```powershell
# На Windows-ПК (контейнер art_exhibitions_db должен быть запущен):
.\scripts\export_db.ps1 -OutFile backups\exhibitions_transfer.dump
scp backups\exhibitions_transfer.dump user@VPS_IP:/opt/art-exhibitions-recsys/backups/
```

На Linux-ПК вместо `.ps1`: `bash scripts/export_db.sh backups/exhibitions_transfer.dump`.

На VPS:

```bash
# 1) Только PostgreSQL (pgvector/pg15), порт опубликован на 127.0.0.1:5432
docker compose up -d
docker compose ps

# 2) Импорт дампа с ПК (схема, данные, expert_status, user_interactions, эмбеддинги).
#    Если дампа нет (чистая установка) — вместо импорта создайте схему:
#    docker compose --profile bots run --rm --no-deps vk_bot \
#      python -c "from src.database.db import init_db; init_db()"
mkdir -p backups
bash scripts/import_db.sh backups/exhibitions_transfer.dump

# 3) Собрать образ ботов и запустить оба VK-бота (24/7, restart: unless-stopped)
docker compose --profile bots build
docker compose --profile bots up -d --build
```

`import_db.sh` копирует дамп в контейнер, проверяет формат (`pg_restore --list`) и восстанавливает с `--clean --if-exists --no-owner` (на Linux-ПК также доступен `scripts/import_db.ps1`). Восстановление делайте до запуска ботов/Airflow; при повторном импорте на работающей БД сначала остановите ботов и Airflow (`docker compose --profile bots stop vk_bot vk_recs_bot`, в `airflow/` — `docker compose --env-file ../.env stop airflow-webserver airflow-scheduler`).

Сервисы ботов вынесены в профиль `bots`, поэтому обычный `docker compose up -d` поднимает только БД и не конфликтует с локально запущенными ботами. Контейнеры ботов ходят в БД по `POSTGRES_HOST=db` (переопределяется в compose).

### 4. DAG без LLM (`ENABLE_LLM=false`) и локальные LLM/vision

Флаг `ENABLE_LLM` читается при парсинге DAG из окружения контейнера Airflow (передаётся через `env_file: ../.env`) и из окружения `pipeline.py` (`.env`):

* **`ENABLE_LLM=false` (VPS)** — в DAG остаются `parse_galleries → parse_vk → filter_events → generate_embeddings → generate_image_embeddings`; задачи `image_dates` и `llm_qwen` в DAG не создаются (и пропускаются в `pipeline.py`). Ollama на VPS не нужна, образ Airflow CPU-only.
* **`ENABLE_LLM=true` (ПК с Ollama)** — полная цепочка из 7 задач: `parse_galleries → parse_vk → filter_events → image_dates → llm_qwen → generate_embeddings → generate_image_embeddings`.
* Если переменная не задана, в коде используется `true` (обратная совместимость); в `.env.example` стоит `false` для VPS.

После изменения `ENABLE_LLM` в `.env` пересоздайте контейнеры Airflow (`cd airflow && docker compose --env-file ../.env up -d`), чтобы scheduler перечитал окружение.

Проверка состава задач после запуска Airflow:

```bash
cd airflow
docker compose --env-file ../.env exec airflow-scheduler airflow tasks list art_exhibitions_pipeline
# при ENABLE_LLM=false: parse_galleries, parse_vk, filter_events, generate_embeddings, generate_image_embeddings
# при ENABLE_LLM=true:  плюс image_dates и llm_qwen
```

**Локальные LLM/vision на ПК (вручную, к БД на VPS через SSH-туннель):**

```powershell
# На ПК: туннель к Postgres VPS на локальный порт 5433 (чтобы не конфликтовать с локальным Docker)
ssh -L 5433:127.0.0.1:5432 user@VPS_IP

# В другом окне на ПК: направить локальный Python на БД VPS и локальную Ollama
$env:POSTGRES_HOST="127.0.0.1"; $env:POSTGRES_PORT="5433"
$env:POSTGRES_USER="user"; $env:POSTGRES_PASSWORD="<пароль VPS>"; $env:POSTGRES_DB="exhibitions"
$env:OLLAMA_HOST="http://127.0.0.1:11434"; $env:ENABLE_LLM="true"
.venv\Scripts\python.exe -m src.image_dates --pool-only
.venv\Scripts\python.exe -m src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"
```

После локального LLM/vision-обогащения эмбеддинги для новых записей догенерируются следующим запуском DAG на VPS (или вручную на ПК, если настроены модели CLIP/MiniLM). На VPS в `.env` при этом остаётся `ENABLE_LLM=false`.

Удобный запуск этих шагов одной командой (сам поднимает SSH-туннель на `127.0.0.1:5433`, читает `POSTGRES_USER/PASSWORD/DB` из `.env` VPS, проверяет Ollama и модели, запускает `image_dates --pool-only` → `llm_enricher` → опционально `generate_embeddings`, пишет лог в `logs/llm_local_*.log` и показывает очередь до/после):

```powershell
$env:VPS_SSH_TARGET = "ubuntu@<VPS_IP>"   # или передавайте -SshTarget
.\scripts\llm_local.ps1                  # image_dates --pool-only + llm_enricher
.\scripts\llm_local.ps1 -WithEmbeddings  # плюс пересчёт эмбеддингов после LLM
.\scripts\llm_local.ps1 -CheckOnly       # только проверить туннель, БД и очередь
.\scripts\llm_local.ps1 -DryRun -ImageDatesLimit 1
.\scripts\llm_local.ps1 -SkipImageDates  # только llm_enricher
.\scripts\llm_local.ps1 -SkipImageDates -WithEmbeddings
.\scripts\llm_local.ps1 -LlmLimit 50 -ImageDatesLimit 10
.\scripts\llm_local.ps1 -AllVision -ImageDatesLimit 10  # vision по всем VK-постам, не только пул
```

Параметры: `-SshTarget` (по умолчанию из `VPS_SSH_TARGET`), `-SshKey`, `-LocalPort`, `-Model`, `-VisionModel`, `-OllamaHost`, `-SkipImageDates`, `-SkipLlm`, `-WithEmbeddings`, `-LlmLimit` (`0` = без лимита), `-ImageDatesLimit` (`0` = без лимита), `-AllVision` (снимает `--pool-only`), `-RetryErrors`, `-DryRun`, `-CheckOnly`, `-SkipTunnel`, `-SkipOllamaCheck`. Если SSH нестабилен, можно указать `-SshProxyCommand "C:/path/to/python.exe C:/path/to/ssh_proxy.py %h %p"` (используется и для команд, и для туннеля). При ошибке шага (чаще всего — обрыв туннеля) скрипт перезапускает туннель и повторяет идемпотентный шаг (до 5 попыток).

Особенности очередей:
* `llm_enricher` берёт `(summary IS NULL OR category IS NULL) AND raw_text IS NOT NULL AND expert_status <> 'rejected'`; `--limit N` ограничивает выборку. Пустой ответ модели (`{}` или поля без события) для неразмеченных записей помечается `expert_status='rejected'` (в выдаче такие и так исключались), чтобы очередь закрывалась; если запись уже размечена экспертом (`liked`/`skipped`), она не отклоняется, а получает fallback `summary` из текста и `category='Другое'`. Ошибка вызова Ollama/JSON оставляет запись в очереди.
* `image_dates` по умолчанию идёт с `--pool-only` (актуальный пул). Старые VK-посты вне пула копятся в `vision_всего_в_очереди` и обрабатываются только с `-AllVision` (может занять часы).
* `generate_embeddings` считает эмбеддинги для новых записей и пересчитывает `embedding_source='raw'` → `'llm'` после появления `summary`/`category`.

### 4a. Ollama / LLM и vision (опционально, если Ollama на VPS)

Для варианта 1 (`ENABLE_LLM=false`) этот раздел не нужен. Если всё же размещаете Ollama рядом с Airflow, пайплайну нужны две модели (см. `config.py`):

```bash
ollama pull "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"
ollama pull qwen2.5vl:7b
```

Варианты размещения:

1. **Ollama на хосте VPS (GPU, рекомендуется).** Установите Ollama, чтобы контейнеры Airflow могли достучаться до неё через `host.docker.internal` (`host-gateway`), Ollama должна слушать не только `127.0.0.1`:

   ```bash
   sudo systemctl edit ollama
   # [Service]
   # Environment="OLLAMA_HOST=0.0.0.0:11434"
   sudo systemctl daemon-reload && sudo systemctl restart ollama
   ```

   В `.env` оставьте `OLLAMA_HOST=http://host.docker.internal:11434` (значение по умолчанию в `airflow/docker-compose.yaml`). Порт `11434` наружу не открывайте: доступ нужен только с хоста/Docker-сети (фаервол / ufw).
2. **Ollama в Docker с GPU.** Запустите контейнер `ollama/ollama` с `--gpus all` (нужен `nvidia-container-toolkit`), подключите его к сети `art-exhibitions-recsys_default` (`docker network connect art-exhibitions-recsys_default ollama`), опубликуйте порт только на `127.0.0.1` и задайте в `.env` `OLLAMA_HOST=http://ollama:11434`.
3. **Без GPU / удалённый Ollama-совместимый endpoint.** На CPU модели 7B будут работать очень медленно. Можно направить `OLLAMA_HOST` на удалённый Ollama-сервер через приватную сеть/VPN/SSH-туннель (и задать `OLLAMA_API_KEY`, если endpoint требует ключ). Текущий код использует Python-клиент `ollama`, поэтому принимается Ollama-совместимый API; OpenAI-only API без правки кода не подойдёт.

### 5. Airflow

Сначала должен быть запущен корневой `docker compose` (он создаёт сеть и `art_exhibitions_db`). Затем:

```bash
cd airflow
docker compose --env-file ../.env up -d --build
docker compose --env-file ../.env ps
```

Проверка:

```bash
# webserver health endpoint
curl -fsS http://127.0.0.1:8080/health

# связность Airflow → art_exhibitions_db (пароль/пользователь/БД из общего .env)
docker compose --env-file ../.env exec airflow-scheduler python -c \
  "import os, psycopg2; c=psycopg2.connect(host=os.environ['POSTGRES_HOST'], port=os.environ['POSTGRES_PORT'], user=os.environ['POSTGRES_USER'], password=os.environ['POSTGRES_PASSWORD'], dbname=os.environ['POSTGRES_DB']); c.close(); print('DB OK')"

# состав DAG с учётом ENABLE_LLM из ../.env
docker compose --env-file ../.env exec airflow-scheduler airflow tasks list art_exhibitions_pipeline
```

После старта Airflow проверьте ботов и healthcheck: `docker compose --profile bots ps`, `cd airflow && docker compose --env-file ../.env ps`, `bash scripts/healthcheck.sh`. Затем включите DAG (`airflow dags unpause art_exhibitions_pipeline`) и запустите проверочный прогон: `docker compose --env-file ../.env exec airflow-scheduler airflow dags trigger art_exhibitions_pipeline`. При `ENABLE_LLM=false` в логах DAG не должно быть задач `image_dates` и `llm_qwen`.

Веб-интерфейс по умолчанию опубликован только на `127.0.0.1:8080` (`AIRFLOW_BIND` в `.env`), доступ — через SSH-туннель `ssh -L 8080:127.0.0.1:8080 user@host` и `http://127.0.0.1:8080` (учётные данные из `_AIRFLOW_WWW_USER_*`). Для прямого доступа по Tailscale/LAN задайте `AIRFLOW_BIND` (например, IP Tailscale-интерфейса или `0.0.0.0` в доверенной сети); наружу порт не открывайте. `airflow-init` выполняет миграции метабазы и создаёт пользователя; DAG `art_exhibitions_pipeline` создаётся на паузе — включите его в UI или командой `docker compose --env-file ../.env exec airflow-scheduler airflow dags unpause art_exhibitions_pipeline` и при необходимости запустите вручную `airflow dags trigger art_exhibitions_pipeline`. Логи задач пишутся в `airflow/logs/` (bind-mount в контейнеры).

Образ Airflow ставит CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`), без CUDA-пакетов (`nvidia`/`triton`), т.к. в контейнерах нет GPU; кэш HF-моделей вынесен в named volume `hf-cache` (`/home/airflow/.cache`) и переживает пересоздание контейнеров.

### 6. Порты и SSH-туннели

* **5432** — наружу не открывать. В compose порт привязан к `127.0.0.1` (`POSTGRES_BIND`), с ноутбука доступ через туннель:

  ```bash
  ssh -L 5432:127.0.0.1:5432 user@VPS_IP
  ```

* **8080** (Airflow) — по умолчанию привязан к `127.0.0.1` (`AIRFLOW_BIND=127.0.0.1`), наружу не открывать. Доступ через SSH-туннель:

  ```bash
  ssh -L 8080:127.0.0.1:8080 user@VPS_IP
  ```

  В сети Tailscale/VPN можно задать в `.env` `AIRFLOW_BIND=100.x.y.z` (IP Tailscale-интерфейса) или `0.0.0.0`, закрыв порт фаерволом для всех, кроме VPN/LAN.

* **11434** (Ollama) — только localhost/Docker-сеть, наружу не публиковать.

### 7. Бэкапы и восстановление

Скрипты создают сжатый custom-format дамп (`pg_dump -Fc`) через `docker exec` в `backups/` (на хост, не в Docker volume) и удаляют файлы старше `KEEP_DAYS` (по умолчанию 14 дней):

```bash
bash scripts/backup_db.sh          # Linux/VPS
# .\scripts\backup_db.ps1         # Windows/PowerShell
```

Для переноса на VPS есть отдельные скрипты экспорта/импорта:
* `scripts/export_db.sh [output.dump]` / `scripts/export_db.ps1 [-OutFile ...]` — `pg_dump -Fc` в указанный файл (без аргумента — в `backups/` с меткой времени);
* `scripts/import_db.sh <dump-file>` / `scripts/import_db.ps1 -DumpFile ...` — `pg_restore --clean --if-exists --no-owner` в контейнер `art_exhibitions_db` (с проверкой формата через `pg_restore --list`; `RESTORE_CLEAN=0` / `-NoClean` — без `--clean`).

Пример cron на VPS (ежедневно в 04:17, лог в `backups/backup.log`):

```bash
mkdir -p backups
crontab -e
# 17 4 * * * cd /opt/art-exhibitions-recsys && bash scripts/backup_db.sh >> backups/backup.log 2>&1
```

Бэкапы стоит периодически копировать за пределы VPS. Восстановление (остановите писателей — ботов и при необходимости планировщик Airflow):

```bash
docker compose --profile bots stop vk_bot vk_recs_bot

# восстановление через скрипт (проверяет формат, копирует дамп, делает pg_restore --clean --if-exists --no-owner)
bash scripts/import_db.sh backups/exhibitions_YYYYmmdd_HHMMSS.dump

# или вручную:
# docker cp backups/exhibitions_YYYYmmdd_HHMMSS.dump art_exhibitions_db:/tmp/restore.dump
# docker exec art_exhibitions_db \
#   pg_restore -U user -d exhibitions --clean --if-exists --no-owner /tmp/restore.dump
# docker exec art_exhibitions_db rm -f /tmp/restore.dump
bash scripts/healthcheck.sh
```

Проверить результат можно, например: `docker exec art_exhibitions_db psql -U user -d exhibitions -c "SELECT count(*) FROM events;"`.

### 8. Логи и healthcheck

* Боты и БД: `docker compose logs -f db`, `docker compose logs -f vk_bot vk_recs_bot` (Docker json-file с ротацией 10 МБ × 5 файлов настроен в compose).
* Airflow: `cd airflow && docker compose --env-file ../.env logs -f airflow-scheduler airflow-webserver`; логи задач — в `airflow/logs/`.
* Проверка состояния: `bash scripts/healthcheck.sh` — проверяет контейнер БД, `pg_isready`, `SELECT 1`, запущенные боты (если профиль `bots` поднят) и Airflow `/health`/healthcheck'и (если стек Airflow запущен). Для Airflow также доступен HTTP-endpoint `http://127.0.0.1:8080/health`.

### 9. Обновление

```bash
git pull
docker compose --profile bots up -d --build
cd airflow && docker compose --env-file ../.env up -d --build
```

Перед обновлением сделайте бэкап (`bash scripts/backup_db.sh`). При изменении схемы БД обновите `src/database/schema.sql` и примените изменения к живой БД (см. раздел про схему).

---

## 🖥️ Windows-ПК как сервер (без VPS)

Проект можно держать на локальном Windows-ПК с Docker Desktop (WSL2): измеренное потребление — ~1.5–1.8 ГБ RAM idle (Postgres + Airflow metadata DB + webserver + scheduler) и пик ~2.5–3 ГБ при `generate_embeddings`/CLIP; с двумя VK-ботами в Docker и ОС — комфортно от 8 ГБ RAM, минимум 4 ГБ RAM + swap, 20+ ГБ свободного SSD. Для Ollama локально нужен GPU ~8–12 ГБ VRAM (для RTX 3060 Laptop 6 ГБ 7B-модели работают частично на CPU и медленно).

### Сосуществование с другими сервисами (например, торговым ботом)

* Не смешивайте Python-окружения: проект — в Docker (свой образ), сторонние боты — в своих `.venv`. Не запускайте их из одного venv.
* Порты проекта по умолчанию локальные: Postgres — `127.0.0.1:5432` (`POSTGRES_BIND`), Airflow — `127.0.0.1:8080` (`AIRFLOW_BIND`). Перед запуском проверьте занятые порты: `Get-NetTCPConnection -State Listen | Sort-Object LocalPort` (Windows) или `ss -tlnp` (Linux). При конфликте поменяйте `POSTGRES_PORT`/`AIRFLOW_HTTP_PORT` в `.env`, не трогая чужой сервис.
* Docker-имена проекта фиксированы и уникальны: `art_exhibitions_db`, `art_exhibitions_vk_bot`, `art_exhibitions_vk_recs_bot`, `airflow-*`, сеть `art-exhibitions-recsys_default`. Проверьте отсутствие пересечений: `docker ps -a`, `docker network ls`, `docker volume ls`.
* Если сторонний сервис работает 24/7, закладывайте его RAM/CPU/диск к бюджету ПК; при нехватке RAM ограничьте WSL2 (`%APPDATA%\Docker\settings-store.json` или Docker Desktop → Resources).

### Автозапуск

* Контейнеры проекта уже имеют `restart: unless-stopped` (корневой `docker-compose.yml` и `airflow/docker-compose.yaml`). Боты запускаются профилем: `docker compose --profile bots up -d --build` — отдельный Task Scheduler для них не нужен.
* Docker Desktop: Settings → General → **Start Docker Desktop when you sign in**. Проверьте, что `AutoStart` включён; при полностью автоматическом перезапуске без входа пользователя нужен авто-вход Windows (или запуск Docker Desktop задачей планировщика при входе). Без входа в систему Docker Desktop обычно не стартует.
* Питание: отключите сон/гибернацию/закрытие крышки ноутбука (`powercfg /change standby-timeout-ac 0`, `powercfg /change hibernate-timeout-ac 0`, схема электропитания → действие при закрытии крышки — «Ничего не делать»).
* Сторонний торговый бот, если он должен работать 24/7 и запускается вручную, добавьте отдельной задачей планировщика (не меняя его файлы), например:

  ```powershell
  # Запуск от имени пользователя при входе в систему (пути/интерпретатор подставьте свои)
  schtasks /Create /TN "RenkoTradingBot" /SC ONLOGON /RL LIMITED `
    /TR "\"C:\Users\lvdmv\PycharmProjects\renko_model\.venv\Scripts\python.exe\" -m v4.py"
  # Рабочую папку задайте в GUI Task Scheduler (Action → Start in) или через XML/Import-ScheduledTask.
  ```

### Удалённый доступ: Tailscale (рекомендуется)

Публичный IP за NAT роутера (локальный адрес `192.168.x.x`) не подходит для проброса портов; Tailscale даёт приватный IP `100.x.y.z` и работает за NAT без настройки роутера.

1. Установите Tailscale на ПК и на клиентские устройства (Windows: `winget install Tailscale.Tailscale` или установщик с tailscale.com), войдите в один и тот же аккаунт.
2. На ПК узнайте адрес: `tailscale ip -4` (обычно `100.x.y.z`).
3. Поставьте OpenSSH Server (Параметры → Дополнительные компоненты → OpenSSH Server, служба `sshd`, автозапуск) и подключайтесь только по ключу:
   `ssh -L 8080:127.0.0.1:8080 user@100.x.y.z` (или включите Tailscale SSH).
4. Airflow: оставьте `AIRFLOW_BIND=127.0.0.1` и ходите через туннель; либо задайте `AIRFLOW_BIND=100.x.y.z`/`0.0.0.0` и ограничьте порт фаерволом только для Tailscale/LAN. Postgres и Ollama наружу не публиковать.
5. В Tailscale ACL ограничьте доступ только нужными устройствами/пользователями; Windows Firewall оставьте включённым.

Альтернативы:
* **Cloudflare Tunnel** — удобно для HTTP-веб-интерфейса без клиента на телефоне/другом ПК, но трафик идёт через Cloudflare, нужен домен/токен; для SSH и Postgres сложнее и избыточно.
* **WireGuard** — self-hosted VPN, максимальный контроль и производительность, но нужно поднимать сервер/конфиги и пробрасывать UDP-порт (за NAT сложнее). Tailscale — проще всего для ПК за NAT.

### Бэкапы на ПК

Скрипты `scripts/backup_db.ps1`/`backup_db.sh` делают `pg_dump -Fc` через `docker exec` в обычную папку на хосте (не в Docker volume) с ротацией `KEEP_DAYS` (по умолчанию 14 дней). Задайте `BACKUP_DIR` на отдельную папку/OneDrive/внешний диск (на ПК с одним диском — обязательно копия вне ПК, например OneDrive или Yandex Object Storage):

```powershell
# Разовый бэкап в папку OneDrive
$env:BACKUP_DIR = "$env:USERPROFILE\OneDrive\Backups\exhibitions"
.\scripts\backup_db.ps1

# Ежедневная задача в 04:17 (переменная BACKUP_DIR — системная или в команде)
schtasks /Create /TN "ArtExhibitionsBackup" /SC DAILY /ST 04:17 /RL LIMITED `
  /TR "powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\lvdmv\PycharmProjects\art-exhibitions-recsys\scripts\backup_db.ps1"
```

Для выгрузки в Yandex Object Storage (S3-совместимый, стоит копейки) можно после бэкапа использовать `aws s3 cp` (AWS CLI) или `mc` с ключами в переменных окружения и отдельным бакетом; гранты Яндекса не покрывают Object Storage. Восстановление — `pg_restore` по инструкции выше (остановите ботов на время восстановления).

### Проверка

* `.\scripts\healthcheck.ps1` (Windows) или `bash scripts/healthcheck.sh` (Linux) — контейнеры, `pg_isready`, `SELECT 1`, боты, Airflow `/health`.
* Логи: `docker compose logs -f db`, `docker compose --profile bots logs -f vk_bot vk_recs_bot`, `cd airflow && docker compose --env-file ../.env logs -f airflow-scheduler airflow-webserver`.

---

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
