FROM apache/airflow:2.9.0

# Устанавливаем библиотеки от имени пользователя airflow
USER airflow

# CPU-only PyTorch: в контейнерах нет GPU (torch.cuda.is_available() == False),
# ставим отдельно, чтобы sentence-transformers не подтянул CUDA-пакеты (nvidia/triton).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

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

# Каталог кэша HF-моделей (владелец airflow), чтобы named volume унаследовал права
# и /home/airflow/.cache не попадал в writable layer контейнера.
RUN mkdir -p /home/airflow/.cache
