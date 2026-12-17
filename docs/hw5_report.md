# ДЗ 5: мониторинг кредитной модели

## 1. Цель и задачи

Цель — собрать минимальный контур мониторинга кредитной скоринговой модели:
детекция дрейфа данных, fairness-анализ по полу и алерт на падение F1 в Prometheus.

Задачи:

- подготовить данные credit-g и имитацию дрейфа;
- обучить базовый CatBoost и оценить его на чистых и дрейфовых данных;
- выполнить EDA по train;
- настроить дрейф-детекцию Evidently с учебным порогом;
- провести fairness-анализ по полу;
- экспортировать F1 в Prometheus и продемонстрировать алерт ModelF1Low;
- задокументировать результаты и команды воспроизведения.

Схема пайплайна — в [docs/hw5_BPMN.md](hw5_BPMN.md).

## 2. Данные

- credit-g (OpenML, версия 1): 1000 строк, 20 признаков; цель good = 1 / bad = 0
  (в исходном датасете значения `good` / `bad`);
- стратифицированный split 70/30, random_state=42: train = 700, current = 300;
- имитация дрейфа (`src/common/drift_sim.py`): в дрейфовую копию возраст увеличивается
  на 5, классы балансируются undersampling-ом good до 50/50 без дублирования строк —
  drifted current = 180 строк (90 good + 90 bad);
- пол извлекается из `personal_status` и используется только для fairness-анализа,
  в признаки модели не передаётся.

## 3. Базовая модель

`CatBoostClassifier(random_seed=42)`, дефолтные параметры, без подбора гиперпараметров;
категориальные признаки передаются через `cat_features`. Модель сохраняется в
`models/catboost_v1.cbm` (в Git не попадает).

## 4. Качество до и после дрейфа

| Метрика | Чистый current (n=300) | Drifted current (n=180) |
|---|---|---|
| accuracy | 0.7667 | 0.6667 |
| precision | 0.7917 | 0.6119 |
| recall | 0.9048 | 0.9111 |
| F1 | 0.8444 | 0.7321 |
| ROC-AUC | 0.7827 | 0.7625 |

Confusion matrix (строки — предсказание, столбцы — факт; порядок good=1, bad=0):
чистые данные TP=190, FP=50, FN=20, TN=40; дрейфовые TP=82, FP=52, FN=8, TN=38.

![Confusion matrix до и после дрейфа](../reports/hw5/confusion_matrices.png)

![Сравнение метрик до и после дрейфа](../reports/hw5/metrics_comparison.png)

Важность признаков (CatBoost PredictionValuesChange), топ-5: checking_status 15.01,
purpose 9.81, credit_history 8.11, duration 8.01, savings_status 7.43.

![Важность признаков](../reports/hw5/feature_importance.png)

## 5. EDA по train

Категориальные признаки (train, 700 заявок): checking_status — no checking 274,
отрицательный баланс 201, от 0 до 200 DM 179, 200 DM и более 46; purpose —
телевизор или радио 195, новый автомобиль 158, мебель и оборудование 137 и т.д.;
credit_history — действующие кредиты выплачиваются исправно 372, просрочки или другие
кредиты 214 и т.д.; housing — собственное жильё 504, аренда 122, бесплатное 74.

Числовые признаки: медианы age = 33 года, duration = 18 месяцев,
credit_amount = 2290 DM, installment_commitment = 3%; распределения скошены вправо.

![Категориальные признаки](../reports/hw5/eda_categorical.png)

![Числовые признаки](../reports/hw5/eda_numeric.png)

## 6. Дрейф-детекция Evidently

- чистый current: 2 из 20 признаков = 10% (credit_history p=0.033, savings_status
  p=0.021); target p=1.0 — дрейфа нет;
- drifted current: 3 из 20 = 15% (credit_history p=4.1e-05, property_magnitude
  p=0.009, age p=5.5e-07); target p=4.4e-07 — дрейф есть, следствие undersampling;
- статистические тесты: числовые — K-S, категориальные с более чем двумя категориями —
  chi-square, бинарные — Z-test; порог 0.05;
- отчёты: [evidently_clean.html](../reports/hw5/evidently_clean.html),
  [evidently_drift.html](../reports/hw5/evidently_drift.html);
  сводки: [clean](../reports/hw5/evidently_clean_summary.json),
  [drift](../reports/hw5/evidently_drift_summary.json).

### Учебный порог Dataset Drift = 0.15

Порог выбран для демонстрации обоих вердиктов: чистый прогон 10% < 15% — NOT
detected; дрейфовый 15% ≥ 15% — detected (сравнение evidently нестрогое). Это не
продакшн-порог: при дефолтном 0.5 ни один прогон не сработал бы. Значение зафиксировано
в `config.yaml` (`drift.evidently_drift_share`).

## 7. Fairness по полу

| Набор | Группа | n | good | bad | Selection rate | TPR | FPR | F1 |
|---|---|---|---|---|---|---|---|---|
| clean | male | 204 | 147 | 57 | 0.809 | 0.905 | 0.561 | 0.853 |
| clean | female | 96 | 63 | 33 | 0.781 | 0.905 | 0.545 | 0.826 |
| drift | male | 123 | 66 | 57 | 0.756 | 0.909 | 0.579 | 0.755 |
| drift | female | 57 | 24 | 33 | 0.719 | 0.917 | 0.576 | 0.677 |

Различия в порядке male − female: clean — demographic parity +0.028, equal opportunity
+0.000; drift — demographic parity +0.037, equal opportunity −0.008.

Оговорка: различия описательны; размеры групп невелики (female 96 и 57). Из-за
небольших размеров групп различия могут быть связаны с выборочной вариативностью. Для
статистических выводов потребуются доверительные интервалы и больше данных; вывод о
дискриминации не делается.

![Fairness по полу](../reports/hw5/fairness.png)

Данные: [fairness.csv](../reports/hw5/fairness.csv),
[fairness_summary.json](../reports/hw5/fairness_summary.json).

## 8. Высокий FPR как общая проблема качества

FPR составляет 0.545–0.579 у обеих групп и в обоих наборах: модель одобряет примерно
55–58% фактических bad-заёмщиков. Это общая проблема качества модели, а не различие
между группами. Причины высокого FPR и возможная настройка порога решения требуют
отдельного анализа.

## 9. Мониторинг F1 в Prometheus

- экспортёр (`src/monitoring/exporter.py`): gauge-метрики `model_f1_score`,
  `model_f1_baseline`, `model_f1_threshold`; порт 8000;
- порог алерта = 0.8444 × 0.9 = 0.76 (`monitoring.f1_drop_alert_pct: 10` в config.yaml);
- демонстрация: фаза clean 30 s, затем drift 60 s, цикл ~90 s;
- фактический жизненный цикл алерта ModelF1Low (UTC): Inactive до 21:23:41;
  Pending в 21:23:46 (value 0.7321); Firing в 21:24:08 (истекло `for: 20s`);
  Inactive в 21:24:47 после возврата к clean;
- docker compose: сервисы `monitor` (порт 8000) и `prometheus` v2.53.0 (порт 9090).

### Отсутствие Alertmanager

Сознательное упрощение: ДЗ не требует внешних уведомлений (почта, мессенджеры),
состояние алерта проверяется в UI Prometheus (http://localhost:9090/alerts).
Alertmanager не изменил бы логику демонстрации.

## 10. Команды воспроизведения

```bash
poetry run python -m src.monitoring.train_baseline
poetry run python -m src.drift.evidently_reports
poetry run python -m src.monitoring.fairness
docker compose up -d --build
curl -s localhost:8000/metrics | grep model_f1
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest
poetry run pre-commit run --all-files
```

Артефакты `data/raw/` и `models/` в Git не хранятся: их создаёт `train_baseline`.

## 11. Ограничения

- датасет 1000 строк и группы fairness 57–204: различия в пределах шума;
- дрейф искусственный (age+5, undersampling), а не реальный продакшн-дрейф;
- пороги Dataset Drift 0.15 и F1 0.76 — учебные;
- одна версия модели, нет Alertmanager и реального трафика;
- HTML-отчёты Evidently (~4 МБ каждый) лежат в репозитории как демонстрационные
  артефакты.

## 12. Артефакты

- отчёты и графики: `reports/hw5/` (CSV, JSON, PNG, HTML);
- схема пайплайна: [docs/hw5_BPMN.md](hw5_BPMN.md);
- код: `src/common/`, `src/monitoring/`, `src/drift/`;
- конфиги: `config.yaml`, `prometheus.yml`, `alert_rules.yml`, `docker-compose.yml`.
