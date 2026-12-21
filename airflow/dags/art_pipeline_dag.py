from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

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

    # Задача 4: LLM-обогащение (Qwen)
    llm_qwen = BashOperator(
        task_id='llm_qwen',
        bash_command='cd /opt/airflow/project && python -m src.llm_enricher "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"',
    )

    # Задача 5: LLM-обогащение (DeepSeek)
    llm_deepseek = BashOperator(
        task_id='llm_deepseek',
        bash_command='cd /opt/airflow/project && python -m src.llm_enricher "deepseek-r1:7b"',
    )

    # Задача 6: Очистка пустых записей
    cleanup_nulls = BashOperator(
        task_id='cleanup_nulls',
        bash_command='cd /opt/airflow/project && python -m src.cleanup_nulls',
    )

    # Задача 7: Генерация эмбеддингов
    generate_embeddings = BashOperator(
        task_id='generate_embeddings',
        bash_command='cd /opt/airflow/project && python -m src.generate_embeddings',
    )

    # Задача 8: CLIP-эмбеддинги афиш
    generate_image_embeddings = BashOperator(
        task_id='generate_image_embeddings',
        bash_command='cd /opt/airflow/project && python -m src.generate_image_embeddings',
    )

    # Задача 9: Даты с афиш (vision-модель, только актуальный пул)
    image_dates = BashOperator(
        task_id='image_dates',
        bash_command='cd /opt/airflow/project && python -m src.image_dates --pool-only',
    )

    # Определяем порядок выполнения
    (
        parse_galleries
        >> parse_vk
        >> filter_events
        >> llm_qwen
        >> llm_deepseek
        >> cleanup_nulls
        >> generate_embeddings
        >> generate_image_embeddings
        >> image_dates
    )