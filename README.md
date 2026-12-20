# credit-ml-monitoring

Каркас проекта мониторинга ML-моделей кредитного скоринга (шаг 0).

### Презентация для защиты

[Скачать презентацию ДЗ 4 + ДЗ 5 (PPTX, 15 слайдов)](docs/presentation_hw4_hw5.pptx)

- Проект: мониторинг и жизненный цикл кредитной ML-модели;
- Автор: Сычёв Иван Александрович;
- В презентации: ДЗ 5, ДЗ 4, A/B-результаты, 122 теста и переходы к трём
  BPMN-схемам в репозитории.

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

## Airflow: DAG проверки дрейфа и переобучения (шаги 7-8)

DAG `drift_retrain` проверяет дрейф числовых признаков (PSI по 10 квантильным
бинам reference, KS-тест — диагностика) и ветвится по результату:

```text
load_data → check_drift → branch_on_drift → {no_drift_end | retrain_automl → register_staging}
```

Дрейф фиксируется, если PSI хотя бы одного числового признака строго больше
порога `drift.psi_threshold` (0.2 в `config.yaml`).
Вариант current выбирается параметром запуска: `clean` (чистый current) или
`drifted` (результат `simulate_drift`), по умолчанию `drifted`.

- **clean** — завершается через `no_drift_end`, PyCaret не запускается.
- **drifted** — `retrain_automl` реально переобучает модель через PyCaret,
  затем `register_staging` регистрирует кандидата в MLflow Registry.

### Переобучение (retrain_automl) и наборы retrain / A-B

Существующий `current=300` дополнительно делится стратифицированно
(`data.split_retrain_ab`, `random_state=42`) на:

- **180 строк** — вход для drift/retrain; после `simulate_drift` → **108**;
- **120 строк** — независимый **A/B holdout**; после `simulate_drift` → **72**.

Наборы не пересекаются, строки не дублируются, исходный DataFrame не меняется.
A/B holdout в переобучение не передаётся — он для последующего A/B-тестирования.

`retrain_automl` объединяет `reference=700` и `retrain drifted=108` (итого 808)
и запускает PyCaret: `setup(target="target", session_id=42,
log_experiment=True, experiment_name="credit_g_automl", html=False,
verbose=False, n_jobs=1)` → `compare_models(sort="F1")` → `finalize_model` →
`save_model` в `models/automl_b.pkl`. Лучшая модель выбирается по F1.

Метрика для порога Staging — **holdout F1** лучшей модели на внутреннем 30%
holdout PyCaret (модель отобрана на 70%, holdout в обучении не участвовал).

### Регистрация модели B (register_staging)

Кандидат (sklearn-pipeline из PyCaret) логируется через `mlflow.sklearn`
(флейвор, который впоследствии сможет загрузить Flask) и регистрируется как
новая версия `credit_g_model`. Перевод в **Staging** выполняется, если
holdout F1 ≥ `mlflow.min_f1_staging` (0.76 в `config.yaml` — согласован с
порогом алерта Prometheus `ModelF1Low`); иначе версия создаётся, но в Staging
не переводится (честный результат в логе). Версия 1 (Production) и Archived
не изменяются (`archive_existing_versions=False`).

**Идемпотентность:** отпечаток = SHA-256(байты `models/automl_b.pkl` +
отпечаток обучающего набора). Повторный запуск с теми же данными и моделью
находит существующую версию с тем же отпечатком и не создаёт новую.

### Результаты

В `reports/hw4/`:

- `drift_<variant>_summary.json` — variant, размеры reference/current,
  `psi_threshold`, максимальный PSI и признак, список признаков с PSI > 0.2,
  `drift_detected`, выбранная ветка; `drift_<variant>_features.csv` — по
  каждому числовому признаку: PSI, KS statistic, KS p-value, превышение порога;
- `data_split.json` — размеры наборов, `random_state`, доли классов,
  отпечатки, подтверждение отсутствия пересечения retrain/A-B;
- `automl_models.csv` — таблица `compare_models` (leaderboard PyCaret);
- `automl_summary.json` — лучший класс модели, F1 кросс-валидации, holdout F1,
  размеры данных, отпечатки модели и обучающего набора.

Модель — в `models/automl_b.pkl`. Проверка Staging: MLflow UI
(http://localhost:5001) → Models → `credit_g_model` → новая версия,
Stage = Staging; Production остаётся у версии 1.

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

Остановка Airflow:

```bash
docker compose stop airflow
```

## A/B-роутер (ab-api) и симуляция трафика (шаг 9)

Flask-сервис `ab-api` загружает две версии зарегистрированной модели
`credit_g_model` из MLflow Registry (Production — модель A, Staging — модель B)
и детерминированно маршрутизирует трафик между ними по SHA256(user_id). Доля
трафика B меняется на лету через `POST /config` без перезапуска. Стадии MLflow
сервис не изменяет (только чтение Registry).

### Запуск ab-api

```bash
docker compose up -d --build ab-api
```

Сервис доступен на http://localhost:5050 (поднят MLflow: `docker compose up -d mlflow`).
Модели загружаются из общего `mlruns` при старте; если стадия Production или
Staging отсутствует либо неоднозначна, сервис честно завершается с понятной
ошибкой, а не работает с одной моделью вместо двух.

### API

- `GET /health` — status, имя модели, версии A/B, текущая доля `traffic_b`.
- `POST /predict` — предсказание по пользователю. Вход: `user_id` и 20 исходных
  признаков credit-g (`target` и `sex` не принимаются). Маршрутизация детерминирована
  по SHA256(user_id): при фиксированной доле один пользователь всегда в одной группе.
- `POST /config` — смена доли трафика B (`traffic_b`, число от 0 до 1) без перезапуска.

Пример запроса `/predict` (без секретов):

```bash
curl -X POST http://localhost:5050/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user-123",
    "features": {
      "checking_status": "< 0", "duration": 12, "credit_history": "critical",
      "purpose": "car", "credit_amount": 1000, "savings_status": "< 100",
      "employment": "employed", "installment_commitment": 2,
      "personal_status": "male div/dep/mar", "other_parties": "none",
      "residence_since": 2, "property_magnitude": "real estate", "age": 35,
      "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
      "job": "skilled", "num_dependents": 1, "own_telephone": "none",
      "foreign_worker": "yes"
    }
  }'
```

Ответ: `request_id`, `user_id`, `group` (A/B), `model_version`, `prediction`,
`probability_good`, `traffic_b`. Ошибка входа (пропущенные/лишние признаки,
`target`/`sex`, невалидная доля) возвращает 400 с понятным сообщением.

Смена доли трафика B:

```bash
curl -X POST http://localhost:5050/config \
  -H "Content-Type: application/json" -d '{"traffic_b": 0.5}'
```

### Симуляция трафика

`scripts/simulate_traffic.py` берёт независимый A/B holdout после `simulate_drift`
(72 записи через существующие `data.split_retrain_ab` и `drift_sim.simulate_drift`),
формирует стабильный `user_id` для каждой записи и отправляет только `user_id` и
20 признаков (`target` и `sex` в API не передаются). Модели не дублируются и не
дообучаются, retrain-набор не изменяется.

```bash
# зафиксировать фазу 0.50 и прогнать симуляцию
curl -X POST http://localhost:5050/config \
  -H "Content-Type: application/json" -d '{"traffic_b": 0.5}'
poetry run python -m scripts.simulate_traffic
```

### Логи и результаты

- `logs/ab_requests.csv` — лог запросов (пишет ab-api): timestamp, request_id,
  user_id, group, model_version, `traffic_b`, 20 признаков, prediction,
  probability_good. Истинного `target` в этом логе НЕТ.
- `logs/ab_ground_truth.csv` — истинные ответы отдельно (пишет симуляция):
  request_id, user_id, target.
- `reports/hw4/traffic_summary.json` — сводка прогона: число отправленных и
  успешных запросов, ошибки, `traffic_b`, количество и доля A/B, версии моделей,
  пути к логам.

### Выбор фазы 0.50 для A/B-анализа

В каждый лог записывается `traffic_b`, поэтому фазы 0.30 и 0.50 разделяются.
Для A/B-анализа берутся только записи с `traffic_b == 0.5` (чётко обозначенная
фаза) и соединяются с `logs/ab_ground_truth.csv` по `request_id`. При смене доли
группа пользователя может измениться — это допустимо; в анализ попадает только
фаза 0.50. Фактические доли A/B показываются как есть, без подгонки.

## Статистический и бизнес-анализ A/B (шаг 10)

```bash
poetry run python -m src.ab.analyze
```

Анализирует только фазу `traffic_b=0.50`. Перед расчётами проверяет:
уникальность `request_id`, ровно 72 запроса и 72 ground truth, отсутствие
пропусков в group/prediction/probability_good/target, соответствие группы
маршрутизации SHA256(user_id) (значит, target не участвовал в маршрутизации)
и по одной версии на группу (A=v1, B=v2). При несоответствии анализ
останавливается с понятной ошибкой и логи не подгоняет.

Считает ML-метрики по группам (accuracy, precision, recall, F1, ROC-AUC,
TP/FP/FN/TN — через существующую `src.monitoring.metrics.compute_metrics`),
основной тест правильности ответов (chi2_contingency без поправки, если все
ожидаемые частоты ≥ 5, иначе точный тест Фишера), вспомогательный Welch
t-test по `probability_good` (на решение не влияет) и бизнес-метрики:
conversion rate, стоимость ошибок FP=5 и FN=1 условных единиц (не фактическая
выручка), экономию B относительно A.

Отчёты в `reports/hw4/`:

- `ab_metrics.csv` — ML-метрики и confusion по группам;
- `ab_statistics.json` — фаза, таблица 2×2, основной и дополнительный тесты;
- `ab_business.csv` — conversion, FP/FN, стоимость, экономия;
- `ab_decision.json` — recommendation, выполнение каждого условия, ограничения;
- `ab_comparison.png` — график метрик и стоимости ошибок;
- `ab_report.md` — полный отчёт.

Правило решения (зафиксировано до просмотра результата): `promote_B` только
если одновременно accuracy_B > accuracy_A, primary_p_value < 0.05, F1_B >= F1_A
и cost_B <= cost_A; иначе `keep_A`. Если различие статистически незначимо —
«данных недостаточно для подтверждения преимущества», а не «модели одинаковы».

Анализ не импортирует mlflow и не меняет стадии Registry: v1 остаётся
Production, v2 — Staging. Перевод модели B в Production выполняется только
после отдельного просмотра отчёта пользователем и отдельного подтверждения.

## Документация ДЗ 4

- [Отчёт ДЗ 4](docs/hw4_report.md) — данные, Airflow, PyCaret, MLflow, A/B-роутер, статистический и бизнес-анализ, решение;
- [Схема ДЗ 4](docs/hw4_BPMN.md) — Mermaid-схема от проверки дрейфа до решения о выпуске;
- [Сквозная схема жизненного цикла](docs/overall_BPMN.md) — ДЗ 5 и ДЗ 4 как единый замкнутый цикл.

## Документация ДЗ 5

- [Отчёт ДЗ 5](docs/hw5_report.md) — данные, метрики, дрейф, fairness, мониторинг, ограничения;
- [Схема пайплайна](docs/hw5_BPMN.md) — Mermaid-схема от credit-g до реакции инженера.

## Конфигурация

- Параметры проекта — в `config.yaml`.
- Пример переменных окружения — в `.env.example`.
