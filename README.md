# Art Exhibitions RecSys

End-to-end система сбора и рекомендации выставок современного искусства (парсеры + NLP + RecSys).

## 🚀 Текущий статус (MVP)
- [x] Сбор данных из ВКонтакте (парсер на Python + VK API)
- [x] Хранение данных в PostgreSQL (Docker)
- [x] Отдача данных через FastAPI (эндпоинт `/events`)

## 🛠️ Стек технологий
- **Язык:** Python 3.14
- **База данных:** PostgreSQL 15 (в Docker)
- **ORM:** SQLAlchemy
- **Веб-фреймворк:** FastAPI + Uvicorn
- **Парсинг:** Requests, VK API
- **NLP (в процессе):** Natasha, Razdel

## 📦 Как запустить локально
1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/Lvdmv/art-exhibitions-recsys.git
   cd art-exhibitions-recsys

2. Создайте виртуальное окружение и установите зависимости:
   ```bash
   python -m venv venv
   source venv/bin/activate  # для Windows: venv\Scripts\activate
   pip install -r requirements.txt
4. Запустите базу данных:
   ```bash
   docker-compose up -d
6. Инициализируйте БД:
   ```bash
   python -c "from src.database.db import init_db; init_db()" 
8. Запустите API:
   ```bash
   uvicorn src.main:app --reload

📈 Планы по развитию:
- [x] Извлечение сущностей (даты, адреса) из текстов постов (NLP)
- [x] Интеграция с Telegram-каналами галерей
- [x] Построение эмбеддингов для семантического поиска (Qdrant)
- [x] Разработка рекомендательной системы (Content-Based + Ranking)

