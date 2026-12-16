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

## Конфигурация

- Параметры проекта — в `config.yaml`.
- Пример переменных окружения — в `.env.example`.
