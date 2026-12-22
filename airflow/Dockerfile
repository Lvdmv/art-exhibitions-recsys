FROM apache/airflow:2.9.0

# Устанавливаем библиотеки от имени пользователя airflow
USER airflow
RUN pip install --no-cache-dir \
    ollama \
    sqlalchemy \
    psycopg2-binary \
    requests \
    beautifulsoup4 \
    python-dotenv \
    sentence-transformers \
    pgvector \
    numpy \
    vkbottle
RUN pip install --no-cache-dir pillow