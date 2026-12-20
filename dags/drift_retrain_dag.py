"""DAG drift_retrain: проверка дрейфа PSI/KS и ветвление сценариев.

Цепочка: load_data → check_drift → branch_on_drift →
{no_drift_end | retrain_automl}.

Вариант current (clean/drifted) выбирается параметром ручного запуска DAG,
по умолчанию drifted; оба сценария запускаются из UI без правки кода.
retrain_automl — временный EmptyOperator-маркер: PyCaret и регистрация
модели B подключаются на следующем шаге.
"""

import logging

import pendulum
from airflow.models.dag import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

from src.common import data, drift_sim
from src.drift import psi_ks

log = logging.getLogger(__name__)

VALID_VARIANTS = ("clean", "drifted")


def _load_frames(variant: str):
    """reference = train из существующего split; current по варианту."""
    df = data.transform(data.load_credit_g())
    reference, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)
    return reference, clean if variant == "clean" else drifted


def load_data_task(variant: str, **context) -> dict:
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Неизвестный вариант: {variant}")
    reference, current = _load_frames(variant)
    info = {"variant": variant, "n_reference": len(reference), "n_current": len(current)}
    log.info("load_data: %s", info)
    return info


def check_drift_task(variant: str, **context) -> dict:
    reference, current = _load_frames(variant)
    summary, metrics = psi_ks.run_variant(reference, current, variant)
    summary_path, features_path = psi_ks.save_reports(variant, summary, metrics)
    log.info(
        "check_drift variant=%s: drift_detected=%s, max_psi=%.4f (%s),"
        " признаков с PSI > %.2f: %s; сохранено %s, %s",
        variant,
        summary["drift_detected"],
        summary["max_psi"],
        summary["max_psi_feature"],
        summary["psi_threshold"],
        summary["drifted_features"],
        summary_path.name,
        features_path.name,
    )
    return summary


def branch_on_drift(ti, **context) -> str:
    summary = ti.xcom_pull(task_ids="check_drift")
    return summary["branch"]


with DAG(
    dag_id="drift_retrain",
    description="Проверка дрейфа PSI/KS и ветвление clean/retrain",
    schedule="@daily",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    params={"variant": "drifted"},
    tags=["drift", "psi", "ks"],
) as dag:
    load_data = PythonOperator(
        task_id="load_data",
        python_callable=load_data_task,
        op_kwargs={"variant": "{{ params.variant }}"},
    )
    check_drift = PythonOperator(
        task_id="check_drift",
        python_callable=check_drift_task,
        op_kwargs={"variant": "{{ params.variant }}"},
    )
    branch_on_drift_task = BranchPythonOperator(
        task_id="branch_on_drift",
        python_callable=branch_on_drift,
    )
    no_drift_end = EmptyOperator(task_id="no_drift_end")
    retrain_automl = EmptyOperator(task_id="retrain_automl")

    load_data >> check_drift >> branch_on_drift_task >> [no_drift_end, retrain_automl]
