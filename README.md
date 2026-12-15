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

## Конфигурация

- Параметры проекта — в `config.yaml`.
- Пример переменных окружения — в `.env.example`.
