"""Airflow DAG — daily data + feedback loop for the betting agent.

ingest results -> grade yesterday's predictions -> run harness gates
Uses DockerOperator-free BashOperator calls into the compose stack so it runs
on the same host; swap for KubernetesPodOperator in a cluster.
"""
# =============================================================================
# CONFIG
# =============================================================================
PROJECT_DIR = "/opt/betting-agent"
SCHEDULE = "30 4 * * *"          # 04:30 daily, after overnight matches finish
OWNER = "ssewanh"
# =============================================================================

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

COMPOSE = f"cd {PROJECT_DIR} && docker compose"

with DAG(
    dag_id="betting_agent_daily",
    schedule=SCHEDULE,
    start_date=datetime(2026, 10, 1),
    catchup=False,
    default_args={"owner": OWNER, "retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["betting-agent"],
) as dag:
    ingest = BashOperator(task_id="ingest_results", bash_command=f"{COMPOSE} --profile jobs run --rm ingest")
    grade = BashOperator(task_id="grade_predictions",
                         bash_command=f"{COMPOSE} run --rm api python -m app.jobs.grade_predictions")
    evals = BashOperator(task_id="harness_gates", bash_command=f"{COMPOSE} --profile jobs run --rm evals")
    ingest >> grade >> evals
