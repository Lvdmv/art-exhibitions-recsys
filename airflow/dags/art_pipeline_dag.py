import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

# ENABLE_LLM=false (например, на VPS без GPU/Ollama) исключает из DAG
# шаги image_dates (vision) и llm_qwen (LLM-обогащение).
# По умолчанию (переменная не задана) LLM-шаги включены.
ENABLE_LLM = os.getenv("ENABLE_LLM", "true").strip().lower() not in ("0", "false", "no", "off")

# Аргументы по умолчанию
default_args = {
    'owner': 'lvdmv',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Определяем DAG (запускать каждый день в 3:00)
with DAG(
    'art_exhibitions_pipeline',
    default_args=default_args,
    description='Пайплайн сбора и обогащения выставок',
    schedule_interval='0 3 * * *',  # каждый день в 3:00
    start_date=datetime(2026, 12, 1),
    catchup=False,
    tags=['art', 'recsys'],
) as dag:

    # Задача 1: Парсинг галерей
    parse_galleries = BashOperator(
        task_id='parse_galleries',
        bash_command='cd /opt/airflow/project && python -m src.parsers.universal_gallery_parser',
    )

    # Задача 2: Парсинг VK
    parse_vk = BashOperator(
        task_id='parse_vk',
        bash_command='cd /opt/airflow/project && python -m src.parsers.vk',
    )

    # Задача 3: Фильтрация мусора
    filter_events = BashOperator(
        task_id='filter_events',
        bash_command='cd /opt/airflow/project && python -m src.filter_events',
    )

    if ENABLE_LLM:
        # Задача 4: Метаданные и даты с афиш (vision-модель, только VK и актуальный пул)
        image_dates = BashOperator(
            task_id='image_dates',
            bash_command='cd /opt/airflow/project && python -m src.image_dates --pool-only',
        )

        # Задача 5: LLM-обогащение (Qwen получает проверенные данные с афиши)
        llm_qwen = BashOperator(
            task_id='llm_qwen',
            bash_command='cd /opt/airflow/project && python -m src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"',
        )

    # Задача 6: Генерация эмбеддингов
    generate_embeddings = BashOperator(
        task_id='generate_embeddings',
        bash_command='cd /opt/airflow/project && python -m src.generate_embeddings',
    )

    # Задача 7: CLIP-эмбеддинги афиш
    generate_image_embeddings = BashOperator(
        task_id='generate_image_embeddings',
        bash_command='cd /opt/airflow/project && python -m src.generate_image_embeddings',
    )

    # Определяем порядок выполнения
    if ENABLE_LLM:
        (
            parse_galleries
            >> parse_vk
            >> filter_events
            >> image_dates
            >> llm_qwen
            >> generate_embeddings
            >> generate_image_embeddings
        )
    else:
        (
            parse_galleries
            >> parse_vk
            >> filter_events
            >> generate_embeddings
            >> generate_image_embeddings
        )