# credit-ml-monitoring

Каркас проекта мониторинга ML-моделей кредитного скоринга (шаг 0).

## Структура

```text
src/
├── common/       # общие утилиты и константы
├── monitoring/   # мониторинг метрик и алертов
├── drift/        # детекция дрейфа данных
├── automl/       # AutoML-пайплайн
├── registry/     # реестр моделей
└── ab/           # A/B-тестирование
```

## Установка

```bash
poetry install
poetry run pre-commit install
```

## Проверки

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest
poetry run pre-commit run --all-files
```

## Обучение базовой модели

```bash
poetry run python -m src.monitoring.train_baseline
```

Модель сохраняется в `models/catboost_v1.cbm`, отчёты — в `reports/hw5/`.

Графики в `reports/hw5/`:

- `metrics_comparison.png` — качество модели до и после дрейфа;
- `confusion_matrices.png` — confusion matrix на чистых и дрейфовых данных;
- `feature_importance.png` — топ-15 признаков (CatBoost PredictionValuesChange);
- `eda_categorical.png` — распределения категориальных признаков (train);
- `eda_numeric.png` — гистограммы числовых признаков (train).

## Отчёты Evidently

```bash
poetry run python -m src.drift.evidently_reports
```

Отчёты: `reports/hw5/evidently_clean.html`, `reports/hw5/evidently_drift.html`
и JSON-сводки `evidently_clean_summary.json`, `evidently_drift_summary.json`.

Порог Dataset Drift — `drift.evidently_drift_share` в `config.yaml` (0.15);
вердикт в сводке — поле `dataset_drift_detected` (сравнение `share >= порог`,
семантика evidently).

## Fairness-анализ

```bash
poetry run python -m src.monitoring.fairness
```

Требует модель `models/catboost_v1.cbm` (артефакт `train_baseline`).
Отчёты: `reports/hw5/fairness.csv`, `fairness_summary.json`, `fairness.png`.
Различия считаются в порядке male − female; различия описательны и не являются
выводом о дискриминации.

## Демонстрация алерта ModelF1Low (Prometheus)

Подготовка артефактов (`data/raw/` и `models/` не в Git):

```bash
poetry run python -m src.monitoring.train_baseline
```

Запуск сервисов `monitor` (порт 8000) и `prometheus` (порт 9090):

```bash
docker compose up -d --build
```

Проверка экспорта:

```bash
curl -s localhost:8000/metrics | grep model_f1
```

UI Prometheus и состояние алерта: http://localhost:9090/alerts.
Тайминги демонстрации: scrape/evaluation 5s; фаза clean 30s; `for` алерта 20s;
фаза drift 60s; полный цикл ~90s. Остановка: `docker compose down`.

## Регистрация модели A в MLflow

Базовая модель `models/catboost_v1.cbm` регистрируется в MLflow Model Registry
как `credit_g_model` и переводится в стадию Production.

Подготовка (один раз): локальный `.env` из `.env.example` и пустой файл базы
`mlflow.db` (без него Docker создаст каталог вместо файла и sqlite не запустится):

```bash
cp .env.example .env
touch mlflow.db
```

Запуск сервера MLflow (образ `ghcr.io/mlflow/mlflow:v2.22.4`, host-порт 5001,
поскольку 5000 занят AirPlay Receiver на macOS; серверный образ v2.22.5 не
публиковался, клиент mlflow 2.22.5 совместим с сервером 2.22.4):

```bash
docker compose up -d mlflow
curl -s localhost:5001/health
```

Регистрация модели с фактическими baseline-метриками — одноразовый сервис
`register` в Docker (подключается к серверу MLflow по внутреннему адресу
`http://mlflow:5000`, артефакты пишет в общий volume `./mlruns`):

```bash
docker compose run --rm register
```

Скрипт идемпотентен: отпечаток файла модели (SHA-256) пишется в параметры run.
При повторном запуске версия с тем же отпечатком не создаётся заново — если она
уже в Production, печатается сообщение и выход без дублей; если на другой
стадии — она переводится в Production. При изменении файла модели создаётся
новая версия, а прежние Production-версии архивируются.

Проверка в UI: http://localhost:5001 → Models → `credit_g_model` → версия 1,
Stage = Production; внутри — параметры (`model_fingerprint`, `random_seed=42`)
и метрики (f1 = 0.8444 и др.). Эксперимент: `credit-ml-monitoring`.

База (`mlflow.db`) и артефакты (`mlruns/`) хранятся локально в корне проекта и
не попадают в Git (см. `.gitignore`).

## Airflow: DAG проверки дрейфа (шаг 7)

DAG `drift_retrain` проверяет дрейф числовых признаков (PSI по 10 квантильным
бинам reference, KS-тест — диагностика) и ветвится по результату:

```text
load_data → check_drift → branch_on_drift → {no_drift_end | retrain_automl}
```

Дрейф фиксируется, если PSI хотя бы одного числового признака строго больше
порога `drift.psi_threshold` (0.2 в `config.yaml`). `retrain_automl` —
временный EmptyOperator-маркер (PyCaret подключается на следующем шаге).
Вариант current выбирается параметром запуска: `clean` (чистый current) или
`drifted` (результат `simulate_drift`), по умолчанию `drifted`.

Airflow запускается только в Docker (образ `apache/airflow:2.10.5-python3.11`
+ закреплённые пакеты из `Dockerfile.airflow`; в Poetry его нет), standalone:
SQLite + SequentialExecutor, webserver и scheduler в одном контейнере.

Подготовка (один раз): переменные Airflow в `.env` (см. `.env.example`) и
пустой файл базы `airflow.db` (без него Docker создаст каталог вместо файла):

```bash
touch airflow.db
docker compose up -d --build airflow
```

Вход в UI: http://localhost:8080, логин и пароль — `AIRFLOW_ADMIN_USER` и
`AIRFLOW_ADMIN_PASSWORD` из `.env`. Примеры DAG отключены.

Ручной запуск сценария: UI → DAG `drift_retrain` → **Trigger DAG w/ config** →
в поле `Conf` указать `{"variant": "clean"}` или `{"variant": "drifted"}`
(по умолчанию `drifted`). Ключи conf верхнего уровня переопределяют параметры
DAG (`core.dag_run_conf_overrides_params = True`). Оба сценария запускаются из
UI без изменения кода. Расписание — `@daily`.

Результаты каждого запуска сохраняются в `reports/hw4/`:

- `drift_<variant>_summary.json` — variant, размеры reference/current,
  `psi_threshold`, максимальный PSI и признак, список признаков с PSI > 0.2,
  `drift_detected`, выбранная ветка;
- `drift_<variant>_features.csv` — по каждому числовому признаку: PSI,
  KS statistic, KS p-value, превышение порога.

Остановка Airflow:

```bash
docker compose stop airflow
```

## Документация ДЗ 5

- [Отчёт ДЗ 5](docs/hw5_report.md) — данные, метрики, дрейф, fairness, мониторинг, ограничения;
- [Схема пайплайна](docs/hw5_BPMN.md) — Mermaid-схема от credit-g до реакции инженера.

## Конфигурация

- Параметры проекта — в `config.yaml`.
- Пример переменных окружения — в `.env.example`.
