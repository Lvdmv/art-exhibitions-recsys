from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    'owner': 'lvdmv',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'audit_weekly',
    default_args=default_args,
    description='Еженедельный read-only аудит контент-фильтра ленты',
    schedule_interval='0 9 * * 1',  # понедельник 9:00
    start_date=datetime(2026, 12, 28),
    catchup=False,
    tags=['art', 'recsys', 'audit'],
) as dag:
    run_audit_weekly = BashOperator(
        task_id='run_audit_weekly',
        bash_command=(
            'cd /opt/airflow/project && '
            'PYTHONIOENCODING=utf-8 PYTHONUTF8=1 '
            'python scripts/audit_weekly.py'
        ),
    )
