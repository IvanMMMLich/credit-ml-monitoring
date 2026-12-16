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

## Документация ДЗ 5

- [Отчёт ДЗ 5](docs/hw5_report.md) — данные, метрики, дрейф, fairness, мониторинг, ограничения;
- [Схема пайплайна](docs/hw5_BPMN.md) — Mermaid-схема от credit-g до реакции инженера.

## Конфигурация

- Параметры проекта — в `config.yaml`.
- Пример переменных окружения — в `.env.example`.
