# 🎨 Art Exhibitions RecSys

**End-to-end система сбора и рекомендации выставок современного искусства** (парсеры + NLP + LLM-обогащение + RecSys).

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15+-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![pgvector](https://img.shields.io/badge/pgvector-0.7+-blueviolet)](https://github.com/pgvector/pgvector)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📖 О проекте

Классические рекомендательные системы (например, для кино) работают с чёткими жанрами и рейтингами. В мире современного искусства всё иначе: вкусы субъективны, а данные приходят из «грязных» источников (соцсети, сайты галерей).

Этот проект решает задачу **поиска и рекомендации выставок** с нуля:

* Собирает данные из **16+ сообществ ВКонтакте** и **сайтов галерей**.
* Очищает тексты от мусора (навигация, реклама).
* Использует **локальные LLM** (Qwen 2.5 + DeepSeek) для извлечения дат, категорий и написания кратких описаний.
* Строит **векторные эмбеддинги** и ищет похожие выставки через `pgvector`.
* Выдаёт персонализированные рекомендации в **VK-боте** с картинками и кнопками для фидбека.

---

## 🏗 Архитектура

```bash
    A -->[VK API / Сайты галерей] -->|Парсинг| B[(PostgreSQL)]
    B -->|Фильтрация мусора| C[Filter Events]
    C -->|LLM Обогащение| D[Qwen 2.5]
    D -->|Сложные случаи| E[DeepSeek R1]
    E -->|Генерация векторов| F[pgvector]
    F -->|Retrieval (Кандидаты)| G[Smart Ranker]
    G -->|Ranking (Финальный топ)| H[VK Bot / Telegram Bot]
    H -->|Фидбек| B
```

## 🔄 Как работает система (две стадии)

```text
Retrieval (Кандидатогенерация):
  Когда вы запрашиваете выставки, система ищет в pgvector топ-50 наиболее
  похожих на ваш профиль выставок (по косинусному сходству эмбеддингов).
  Это быстрый этап, который отсеивает явно нерелевантные варианты.

Ranking (Финальное ранжирование):
  Из этих 50 кандидатов система выбирает топ-1 для показа.
  Сейчас используется Content-Based подход (близость к вашему профилю
  лайков/дизлайков). В будущем планируется обучить CatBoost-ранкер на
  собранном фидбеке (лайки/скипы), чтобы учитывать не только сходство,
  но и вероятность, что выставка вам понравится.
```

---

## 🛠 Стек технологий

```text
Компонент          Технологии
─────────────────  ────────────────────────────────────────────────────────
Язык               Python 3.14
База данных        PostgreSQL 15 + pgvector (HNSW индекс)
ORM                SQLAlchemy 2.0
Парсинг            requests, BeautifulSoup, VK API
LLM                Ollama (Qwen 2.5 7B, DeepSeek R1 7B) — работают локально
Эмбеддинги         sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2)
Бот                vkbottle (ВКонтакте)
Оркестрация        Python subprocess (кастомный пайплайн)
Контейнеризация    Docker, Docker Compose
```

---

## 🚀 Быстрый старт

### 1. Клонирование и настройка

```bash
git clone https://github.com/Lvdmv/art-exhibitions-recsys.git
cd art-exhibitions-recsys
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Настройка окружения

Создайте файл `.env` в корне проекта:

```env
# База данных
POSTGRES_USER=user
POSTGRES_PASSWORD=password
POSTGRES_DB=exhibitions
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

# ВКонтакте
VK_ACCESS_TOKEN=ваш_токен_для_парсинга
VK_GROUP_TOKEN=ваш_токен_для_бота_выдачи
VK_RECS_GROUP_TOKEN=ваш_токен_для_бота_разметки
```

### 3. Запуск базы данных

```bash
docker-compose up -d
```

### 4. Инициализация БД и запуск пайплайна

```bash
# Создать таблицы
python -c "from src.database.db import init_db; init_db()"

# Запустить полный пайплайн (парсинг -> фильтрация -> афиши -> LLM -> эмбеддинги)
python pipeline.py
```

### 5. Запуск ботов

```bash
# Бот выдачи: список актуальных выставок
python -m src.bot.vk_bot

# Бот-разметчик (лайки/скипы для обучения ранкера)
python -m src.bot.vk_recs_bot
```

Боту разметки нужен отдельный токен сообщества `VK_RECS_GROUP_TOKEN`: два процесса
не могут одновременно использовать один токен в long-poll.

### 6. Обработка афиш: визуальные эмбеддинги и даты с картинок

Текстовый `embedding` (`paraphrase-multilingual-MiniLM-L12-v2`, 384) и
визуальный `image_embedding` (CLIP `openai/clip-vit-base-patch32`, 512).
```bash
# CLIP-эмбеддинги картинок (инкрементально, по image_url)
python -m src.generate_image_embeddings
python -m src.generate_image_embeddings --limit 75

# Метаданные и даты с афиш через vision-модель Ollama (qwen2.5vl:7b)
ollama pull qwen2.5vl:7b
python -m src.image_dates --pool-only --dry-run   # сначала посмотреть, не меняя БД
python -m src.image_dates --pool-only             # применить адекватные даты
python -m src.image_dates --ids 1,2,3             # конкретные id вне актуального пула
```

Эти шаги также входят в `pipeline.py` и ежедневный DAG Airflow: vision-этап
идёт до `llm_enricher`, а проверенные данные с афиши передаются текстовой Qwen
как подсказка (в логах видны оба варианта — image и text).

Vision-модель (`VISION_MODEL_NAME` в `config.py`) отдельная от текстовой Qwen:
`Qwen2.5-7B-Instruct` изображения не принимает. Обрабатываются только VK-посты
актуального пула. Модель сначала распознаёт `recognized_text`, затем возвращает
`title`/`author`/`dates_text` как дословные подстроки этого текста; неподтверждённые
поля отбрасываются, а `author` дополнительно фильтруется от организаций и площадок.
Даты применяются к `start_date`/`end_date`, только если они подтверждены в
`recognized_text`, модель уверена (`IMAGE_DATES_MIN_CONFIDENCE`), диапазон корректен,
а годы разумны относительно даты публикации. Проверенные поля сохраняются в
`image_title`, `image_author`, `image_start_date`, `image_end_date`,
`image_dates_text`, `image_dates_confidence`; ошибки — в `image_dates_error`,
чтобы не обрабатывать запись повторно (повтор — флагом `--retry-errors`).
Записи, помеченные `expert_status='rejected'`, пропускаются `llm_enricher` и не
попадают в выдачу.

---

## 📊 Что уже сделано (Roadmap)

- [x] Инкрементальный парсинг VK (по дате) и галерей (по URL).
- [x] Очистка текстов от навигации и мусора.
- [x] Двухуровневое LLM-обогащение (Qwen + DeepSeek).
- [x] Извлечение дат, категорий, городов и генерация summary.
- [x] Векторный поиск через pgvector (HNSW).
- [x] Content-Based рекомендации (учёт лайков и дизлайков).
- [x] VK-бот с картинками и кнопками разметки (текущий интерфейс).
- [ ] Обучение CatBoost-ранкера на собранном фидбеке (второй этап ранжирования).
- [ ] Telegram-бот как альтернативный интерфейс (в планах).
- [ ] Автоматизация запуска через Airflow (ежедневное обновление).
---
## 📄 Лицензия

Этот проект распространяется под лицензией MIT.

