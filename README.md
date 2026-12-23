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

Второй этап ранжирования вынесен в интерфейс `feed.rank_candidates(events, mode, user_id, profile_tags, city, today)` — сейчас это identity (retrieval-only). Второй источник кандидатов — `retrieval.retrieve_collaborative_candidates(...)`, пока возвращает `None`. Оба хука оставлены под будущие ALS/ItemKNN и CatBoost/rule-based ранкер; сейчас они не подключены.

Ранкер CatBoost (`src/ranking/predictor.py`, `ranker_model.pkl`, `catboost_info/`) — **задел под будущее ранжирование**: он обучается `train_ranker.py`, но в текущей выдаче не используется. Перед подключением надо исправить рассинхрон признаков (обучение на 4, `predictor.py` строит 3).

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
POSTGRES_PASSWORD=password
POSTGRES_DB=exhibitions
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

VK_ACCESS_TOKEN=токен_для_парсинга
VK_GROUP_TOKEN=токен_сообщества_бота_выдачи
VK_RECS_GROUP_TOKEN=токен_сообщества_бота_разметки

AIRFLOW_UID=50000
```

Логин/пароль/БД в `docker-compose.yml` заданы жёстко (`user/password/exhibitions`) — значения в `.env` должны с ними совпадать.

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

Бот выдачи присылает по одной карточке за сообщение (с афишей, если есть `image_url`) и кнопками «Читать анонс» (`click` + короткий ответ со ссылкой), «❤️ Нравится» (`like`), «Пропустить» (`skip`), «🔍 Почему?» (объяснение показа), «Следующая» и «🔄 Обновить». Новая карточка приходит только по явному нажатию «Следующая» (сессионные `exclude_ids`, без повторов) или «🔄 Обновить» (сброс очереди и пересчёт выдачи); like/skip только пишутся в `user_interactions` с `source='vk_bot'` и показывают snackbar, а click сохраняет контекст `meta` (`has_image`/`has_summary`/`summary_len`). При показе, like, skip и click в `meta` также пишутся причины/метрики ранжирования (`mode`, `score`, `similarity`, `city`, `city_match`, `days_left`, `days_to_start`, `start_date`, `end_date`, `expert_likes`, `tags`, `matched_tags`). «🔍 Почему?» показывает числовые причины: сходство с профилем (cosine) или популярность/дату для cold-start, город, сколько дней осталось до окончания, лайки эксперта и совпадение тегов с профилем. Выдача (`src/ranking/feed.py::get_feed`) работает по актуальному пулу СПб: при отсутствии click/like — cold-start по лайкам эксперта и дате начала, иначе — content-based по среднему текстовому и CLIP-профилю пользователя (`like` весит 4, `click` — 1; шумные click по карточкам без афиши и короткого описания не учитываются). Фото: attachment кэшируется в `events.vk_photo_attachment` после первой успешной загрузки и дальше отправляется сразу без скачивания; на скачивание+загрузку карточка ждёт не больше 2.5 с, иначе уходит без фото, а загрузка догружается в фоне и заполняет кэш. Синхронные вызовы БД/NumPy в async-хендлерах выполняются через `asyncio.to_thread`. Предпросмотр: `python -m src.bot.vk_bot --preview [USER_ID]`.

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

* Модель: аргумент `sys.argv[1]` или `config.LLM_MODEL_NAME`.
* Текст длиннее 2000 символов обрезается по границе предложения (или пробела) с `WARNING` в лог.
* Проверенные данные афиши передаются в промпт как факт-подсказка.
* Годы у дат без года отсчитываются от даты публикации поста (`published_at`), а не от «сегодня»; если дата не указана в тексте/на афише, модель должна оставить поле пустым.
* `end_date` от LLM дополнительно проверяется `src/utils.py::is_date_confirmed` (явная дата в `raw_text` или совпадение с `image_end_date`; для даты без года — правдоподобный год относительно `start_date`/`published_at`). Неподтверждённая дата сбрасывается в `NULL`.
* Ответ модели валидируется: пустые/битые значения не затирают уже сохранённые `title`, `summary`, `category`, даты.
* Записи с `expert_status='rejected'` пропускаются и не удаляются.
* Пустой JSON `{}` означает «это не событие».

### Эмбеддинги

```bash
python -m src.generate_embeddings
python -m src.generate_image_embeddings
python -m src.generate_image_embeddings --limit 75
python -m src.generate_image_embeddings --retry-errors
```

Текстовый `embedding` (`paraphrase-multilingual-MiniLM-L12-v2`, 384) и визуальный `image_embedding` (`openai/clip-vit-base-patch32`, 512) хранятся и используются раздельно. Ошибки скачивания/обработки картинок пишутся в `image_embedding_error` и не останавливают этап.

---

## 👥 Обратная связь пользователей

Экспертная разметка хранится в `events.expert_status` (`liked`/`skipped`/`rejected`). Для будущих пользовательских сценариев добавлена отдельная таблица `user_interactions`:

* поля: `user_id`, `event_id`, `action` (`view`/`click`/`like`/`skip`/`open_url`), `source` (канал: `vk_bot`/`vk_recs_bot`), `created_at`, `meta` (JSONB-контекст действия, например `has_image`/`has_summary` для `click`);
* `UNIQUE(user_id, event_id, action)` — повторное действие обновляет `created_at` и `source`;
* `src/feedback.py::log_interaction(user_id, event_id, action, source)` пишет действие; бот разметки дублирует свои like/skip с `source='vk_recs_bot'`;
* миграция накопленных экспертных меток (`user_id` берётся из `labeled_by`, а для старых записей с пустым `labeled_by` — указанный при запуске id):

```bash
python -m src.feedback --migrate-expert <VK_USER_ID> --dry-run
python -m src.feedback --migrate-expert <VK_USER_ID>
```

---

## 🗓 Airflow

Отдельный стек в `airflow/` (`docker compose` внутри папки; веб-сервер :8080). DAG `art_exhibitions_pipeline` запускается ежедневно в 03:00 и повторяет шаги `pipeline.py`, включая `image_dates` и `generate_image_embeddings`. Контейнеры используют внешнюю сеть `art-exhibitions-recsys_default` корневого compose-проекта и монтируют репозиторий в `/opt/airflow/project`.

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
- [x] Хуки под будущее ранжирование: `rank_candidates` (identity) и `retrieve_collaborative_candidates` (`None`).
- [ ] Веса text/CLIP (`IMAGE_SIMILARITY_WEIGHT`) пересчитать по leave-one-user-out, когда появится несколько пользователей (сейчас 0.5; 0.6/0.4 — только после накопления skip/лайков).
- [ ] Collaborative-кандидаты (ALS / ItemKNN) в `retrieve_collaborative_candidates` и объединение с content-based пулом (нужно несколько пользователей и сотни пересечений).
- [ ] CatBoost или rule-based ранкер внутри `rank_candidates` (обучение на `expert_status` + `user_interactions`; rule-based бонусы тег/`expert_likes`/`days_left` сейчас не включаем — переобучение на 1 пользователе).
- [ ] При росте пула до десятков тысяч событий — HNSW top-K с `LIMIT`/`ef_search` и SQL-фильтры/дедуп до ANN (сейчас полный скан ~7 мс на ~160 кандидатах).
- [ ] Telegram-бот как альтернативный интерфейс (в планах).

---

## 📄 Лицензия

Проект распространяется под лицензией MIT.
