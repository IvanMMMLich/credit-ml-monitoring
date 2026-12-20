# ДЗ 4: жизненный цикл модели — дрейф, переобучение, A/B и выпуск

## 1. Цель и задача

Цель — построить замкнутый жизненный цикл кредитной модели: от обнаружения дрейфа
до безопасного решения о выпуске новой версии в Production.

Задачи:

- оркестрировать ежедневную проверку дрейфа в Airflow (PSI/KS);
- при дрейфе переобучить кандидата через PyCaret AutoML;
- зарегистрировать кандидата в MLflow Registry со стадией Staging;
- сравнить две версии моделей на трафике через Flask A/B-роутер;
- провести статистический и бизнес-анализ A/B-теста;
- принять решение о выпуске по заранее зафиксированному правилу;
- задокументировать результаты и команды воспроизведения.

Схема пайплайна — в [docs/hw4_BPMN.md](hw4_BPMN.md); сквозная схема ДЗ 5 + ДЗ 4 —
в [docs/overall_BPMN.md](overall_BPMN.md).

## 2. Чем ДЗ 4 отличается от ДЗ 5

ДЗ 5 — контур **наблюдаемости**: он отвечает на вопросы «деградирует ли качество
модели» и «изменились ли данные». Инструменты: Evidently (дрейф распределений),
fairness-анализ по полу, экспорт F1 в Prometheus и алерт ModelF1Low. Наблюдается
одна модель, реакция — сообщение инженеру.

ДЗ 4 — контур **реакции и выпуска**: он отвечает на вопросы «что делать при
дрейфе» и «какую модель оставить в Production». Инструменты: Airflow (оркестрация
и ветвление), PyCaret (переобучение кандидата), MLflow Registry (версии и стадии),
Flask A/B-роутер (сравнение на трафике), статистический и бизнес-анализ (решение
о выпуске). Управляются две модели (A и B) и их стадии.

Иначе говоря: ДЗ 5 наблюдает, ДЗ 4 решает и выпускает. ДЗ 5 заканчивается
сработавшим алертом, ДЗ 4 продолжает цепочку автоматической реакцией.

## 3. Архитектура решения

```text
credit-g → split 70/30 → CatBoost A → MLflow Registry (v1 Production)
                │
                └→ current 300 → split_retrain_ab → retrain 180 / A-B 120
                          │                │
                          ▼                ▼
              Airflow: PSI/KS по reference   simulate_drift → 108 / 72
                          │
              PSI > 0.2 → PyCaret (reference + retrain = 808)
                          │
              holdout F1 ≥ 0.76 → MLflow Staging (v2)
                          │
              Flask ab-api: A (Production) vs B (Staging), SHA256(user_id)
                          │
              симуляция трафика → логи запросов + ground truth
                          │
              src.ab.analyze → метрики, chi2/Fisher, Welch, стоимость
                          │
              правило выпуска → keep_A (фактический результат)
```

Компоненты и их роли:

- **Airflow** (`dags/drift_retrain_dag.py`) — оркестрация: ежедневный запуск,
  проверка дрейфа, ветвление сценариев;
- **PyCaret** (`src/automl/retrain.py`) — переобучение кандидата, не дообучение
  CatBoost;
- **MLflow Registry** (`src/registry/`) — версии и стадии моделей;
- **Flask ab-api** (`src/ab/app.py`) — безопасное сравнение моделей на трафике;
- **анализ** (`src/ab/analyze.py`) — статистика, бизнес-метрики и решение.

## 4. Данные и предотвращение утечки

- датасет credit-g (OpenML): 1000 строк, 20 признаков; цель good=1 / bad=0;
- стратифицированный split 70/30 (`random_state=42`): reference/train = 700,
  current = 300;
- current дополнительно делится стратифицированно (`data.split_retrain_ab`,
  `random_state=42`) на **retrain_input = 180** и **ab_holdout = 120**;
- `simulate_drift` применяется отдельно к каждому набору: после имитации
  дрейфа **retrain_drifted = 108**, **ab_drifted = 72** (баланс 50/50 без
  дублирования строк);
- обучающий набор модели B: reference (700) + retrain_drifted (108) = **808**;
- **A/B holdout в переобучение не передаётся** — он independence-набор для
  последующего A/B-тестирования;
- пересечение наборов отсутствует: в `reports/hw4/data_split.json`
  `no_overlap.retrain_vs_ab_clean = true` и `no_overlap.retrain_vs_ab_drifted = true`,
  индексы пересечения пустые; наборы закреплены отпечатками (SHA-256);
- пол извлекается из `personal_status` и используется только для fairness
  (ДЗ 5), в признаки моделей не передаётся;
- истинный `target` не попадает в лог запросов ab-api и хранится отдельно
  в `logs/ab_ground_truth.csv`.

## 5. Baseline-модель A в Production

- `CatBoostClassifier(random_seed=42)`, дефолтные параметры, без подбора
  гиперпараметров; артефакт `models/catboost_v1.cbm` (в Git не попадает);
- регистрация в MLflow Registry как `credit_g_model` версия 1 со стадией
  **Production** (`docker compose run --rm register`, идемпотентно по
  отпечатку файла модели);
- baseline-качество на исходном clean current (n=300): **F1 = 0.8444**
  (accuracy 0.7667, precision 0.7917, recall 0.9048, ROC-AUC 0.7827);
- на drifted current качество падает до F1 = 0.7321 — это и есть сигнал,
  который в ДЗ 4 обрабатывает контур реакции.

## 6. Airflow и обнаружение дрейфа PSI/KS

DAG `drift_retrain` (`dags/drift_retrain_dag.py`): расписание `@daily`,
`catchup=False`, плюс ручной запуск из UI с параметром `variant`
(`clean` или `drifted`, по умолчанию `drifted`):

```text
load_data → check_drift → branch_on_drift → {no_drift_end | retrain_automl → register_staging}
```

- **PSI** (Population Stability Index) считается по **10 квантильным бинам**
  reference для числовых признаков (`src/drift/psi_ks.py`, `N_BINS=10`);
- дрейф фиксируется, если PSI хотя бы одного числового признака **строго больше**
  порога `drift.psi_threshold` (0.2 в `config.yaml`);
- **KS-тест** (`scipy.stats.ks_2samp`) — дополнительная диагностика: его
  статистика и p-value пишутся в отчёт, но **на ветвление не влияют**;
- фактические результаты:
  - `clean`: максимальный PSI = 0.039 (признак `duration`) — дрейфа нет,
    ветка `no_drift_end`, PyCaret не запускается;
  - `drifted`: PSI(`age`) = 1.008 (KS p-value = 5.5e-07) — дрейф обнаружен,
    ветка `retrain_automl → register_staging`;
- отчёты: `reports/hw4/drift_<variant>_summary.json` и
  `drift_<variant>_features.csv` (PSI, KS statistic, KS p-value по признакам).

## 7. PyCaret AutoML и выбор модели B

- вход: reference (700) + retrain_drifted (108) = 808 строк; A/B holdout
  исключён;
- `pycaret.classification.setup(target="target", session_id=42,
  log_experiment=True, experiment_name="credit_g_automl", html=False,
  verbose=False, n_jobs=1)`;
- отбор: `compare_models(sort="F1")`;
- лучший кандидат — **LogisticRegression**; CV F1 = **0.8127**;
- метрика для порога Staging — **holdout F1 = 0.8232** на внутреннем 30%
  holdout PyCaret (модель отобрана на 70%, holdout в обучении не участвовал);
- `finalize_model` + `save_model` в `models/automl_b.pkl`; лидерборд —
  `reports/hw4/automl_models.csv`, сводка — `reports/hw4/automl_summary.json`;
- запуск PyCaret — ленивый импорт внутри задачи Airflow, чтобы парсинг DAG
  не замедлялся; для совместимости PyCaret 3.3.2 с mlflow 2.22.5 применяется
  точечный патч логгера (`_patch_pycaret_mlflow_logger`), версии пакетов
  не меняются.

## 8. MLflow Registry и стадии

- кандидат регистрируется через `mlflow.sklearn` как новая версия
  `credit_g_model`;
- перевод в **Staging** выполняется, если holdout F1 ≥ `mlflow.min_f1_staging`
  (0.76 в `config.yaml`); иначе версия создаётся, но в Staging не переводится
  (честный результат в логе);
- фактический результат: holdout F1 = 0.8232 ≥ 0.76 → версия **v2 в Staging**;
  **Production остаётся у v1** (`archive_existing_versions=False`);
- **идемпотентность**: отпечаток = SHA-256(байты `models/automl_b.pkl` +
  отпечаток обучающего набора); повторный запуск с теми же данными находит
  существующую версию и **не создаёт v3**;
- стадии на момент завершения проекта: `credit_g_model` v1 = Production,
  v2 = Staging.

## 9. Flask A/B-роутер и логирование

- сервис `ab-api` на **localhost:5050** загружает из MLflow Registry Production
  (модель A, v1) и Staging (модель B, v2); Registry читается только, стадии
  сервис не изменяет;
- маршрутизация детерминирована: **SHA256(user_id)** (первые 8 байт digest /
  2^64), а не встроенный `hash()` Python, нестабильный между процессами;
  один и тот же `user_id` всегда в одной группе;
- доля трафика B меняется на лету через `POST /config` **без перезапуска**
  (в проекте: 0.30 → 0.50);
- `POST /predict` пишет в `logs/ab_requests.csv`: timestamp, request_id,
  user_id, group, model_version, traffic_b, 20 признаков, prediction,
  probability_good — **без истинного target**;
- истинные ответы симуляция пишет отдельно в `logs/ab_ground_truth.csv`
  (request_id, user_id, target);
- фактический прогон фазы 0.50: **72 успешных запроса, 0 ошибок, A=36, B=36**
  (`reports/hw4/traffic_summary.json`).

## 10. ML-метрики A/B

Анализируется только фаза `traffic_b=0.50`; логи объединяются по `request_id`;
72 запроса, A=36 (v1), B=36 (v2); good=1, bad=0.

| Метрика | A (v1, Production) | B (v2, Staging) |
|---|---|---|
| n | 36 | 36 |
| accuracy | 0.7222 | 0.6389 |
| precision | 0.6923 | 0.5714 |
| recall | 0.9000 | 0.7500 |
| F1 | 0.7826 | 0.6486 |
| ROC-AUC | 0.8594 | 0.7562 |
| TP / FP / FN / TN | 18 / 8 / 2 / 8 | 12 / 9 / 4 / 11 |
| доля правильных / неправильных | 0.7222 / 0.2778 | 0.6389 / 0.3611 |

Confusion A: TP=18, FP=8, FN=2, TN=8. Confusion B: TP=12, FP=9, FN=4, TN=11.
Модель A выигрывает по всем метрикам; у B выше доля FP (9 против 8) и FN
(4 против 2).

![Сравнение метрик и стоимости ошибок A/B](../reports/hw4/ab_comparison.png)

## 11. Статистический анализ

Основной тест сравнивает правильность ответов A и B (таблица 2×2
группа × верно/неверно: A = 26/10, B = 23/13):

- выбранный тест — **chi-square без поправки** (`chi2_contingency,
  correction=False`), χ² = 0.5750, **p-value = 0.4483**;
- условие выбора: все ожидаемые частоты ≥ 5 (минимальная **11.50**); при
  меньших частотах использовался бы точный тест Фишера (реализован и
  покрыт тестами, но в этом прогоне не потребовался);
- дополнительный тест — **Welch t-test** по `probability_good`
  (`equal_var=False`): t = 1.4950, **p-value = 0.1396** (средние A = 0.6823,
  B = 0.5884). Это вспомогательная проверка распределения вероятностей,
  а не тест превосходства по accuracy; **на решение не влияет**;
- интерпретация: p = 0.4483 ≥ 0.05 — различие статистически незначимо.
  Это означает **недостаток данных для подтверждения преимущества** B,
  а не доказательство равенства моделей.

## 12. Бизнес-анализ

Стоимость ошибок в условных единицах потерь: FP (bad → good) = 5,
FN (good → bad) = 1, TP и TN = 0. Это условные единицы, а не фактическая
выручка.

| Группа | Conversion rate | FP | FN | Общая стоимость | Стоимость на заявку |
|---|---|---|---|---|---|
| A | 0.7222 | 8 | 2 | 42 | 1.1667 |
| B | 0.5833 | 9 | 4 | 49 | 1.3611 |

Экономия B относительно A: cost_A − cost_B = **−7** условных единиц, то есть
B **дороже** A при том же числе заявок.

## 13. Итоговое решение

Правило зафиксировано до просмотра результата: `promote_B` только если
одновременно accuracy_B > accuracy_A, primary_p_value < 0.05, F1_B ≥ F1_A
и cost_B ≤ cost_A; иначе `keep_A`.

| Условие | Значение | Выполнено |
|---|---|---|
| accuracy_B > accuracy_A | 0.6389 < 0.7222 | нет |
| primary_p_value < 0.05 | 0.4483 | нет |
| F1_B ≥ F1_A | 0.6486 < 0.7826 | нет |
| cost_B ≤ cost_A | 49 > 42 | нет |

**Recommendation: `keep_A`.** Ни одно условие продвижения не выполнено;
помимо незначимости, B уступает по accuracy, F1 и стоимости ошибок.

Фактическое состояние после анализа:

- `credit_g_model` v1 остаётся **Production**;
- `credit_g_model` v2 остаётся **Staging**;
- Production и Archived на этом запуске **не менялись**;
- перевод B в Production возможен только после отдельного просмотра отчёта
  и отдельного подтверждения — автоматически он не выполняется.

## 14. Ограничения

- маленькая выборка A/B: 72 наблюдения (по 36 на группу), низкая статистическая
  мощность;
- дрейф синтетический (`simulate_drift`: age+5 и баланс 50/50), а не реальный
  продакшн-дрейф;
- трафик — учебная симуляция на A/B holdout, а не реальные заявки;
- пороги (PSI 0.2, Dataset Drift 0.15, F1 0.76) учебные и не являются
  универсальными production-настройками;
- Airflow standalone + SQLite используется для демонстрации, а не как
  промышленное развёртывание;
- отсутствие статистической значимости не доказывает эквивалентность моделей:
  это недостаток данных для подтверждения преимущества;
- стоимость ошибок — условные единицы, а не финансовые потери;
- fairness-различия ДЗ 5 описательны из-за малых размеров групп.

## 15. Воспроизведение и проверки

Команды из README (реально использовались):

```bash
# данные и baseline-модель A
poetry run python -m src.monitoring.train_baseline

# MLflow Registry и регистрация v1 в Production
cp .env.example .env
touch mlflow.db
docker compose up -d mlflow
docker compose run --rm register

# Airflow: проверка дрейфа и переобучение (UI → DAG drift_retrain →
# Trigger DAG w/ config → {"variant": "clean"} или {"variant": "drifted"})
touch airflow.db
docker compose up -d --build airflow

# A/B-роутер и симуляция трафика
docker compose up -d --build ab-api
curl -X POST http://localhost:5050/config \
  -H "Content-Type: application/json" -d '{"traffic_b": 0.5}'
poetry run python -m scripts.simulate_traffic

# статистический и бизнес-анализ A/B
poetry run python -m src.ab.analyze

# проверки
poetry run pytest
poetry run ruff check .
poetry run ruff format --check .
poetry run pre-commit run --all-files
```

Артефакты `data/raw/`, `models/`, `mlruns/`, базы и `logs/` в Git не хранятся.

## 16. Ссылки на артефакты

- отчёты анализа: [ab_report.md](../reports/hw4/ab_report.md),
  [ab_metrics.csv](../reports/hw4/ab_metrics.csv),
  [ab_statistics.json](../reports/hw4/ab_statistics.json),
  [ab_business.csv](../reports/hw4/ab_business.csv),
  [ab_decision.json](../reports/hw4/ab_decision.json),
  [ab_comparison.png](../reports/hw4/ab_comparison.png);
- дрейф и данные: [drift_clean_summary.json](../reports/hw4/drift_clean_summary.json),
  [drift_drifted_summary.json](../reports/hw4/drift_drifted_summary.json),
  [data_split.json](../reports/hw4/data_split.json),
  [traffic_summary.json](../reports/hw4/traffic_summary.json);
- AutoML: [automl_summary.json](../reports/hw4/automl_summary.json),
  [automl_models.csv](../reports/hw4/automl_models.csv);
- код: `dags/drift_retrain_dag.py`, `src/common/`, `src/drift/psi_ks.py`,
  `src/automl/retrain.py`, `src/registry/`, `src/ab/`, `scripts/simulate_traffic.py`;
- схемы: [hw4_BPMN.md](hw4_BPMN.md), [overall_BPMN.md](overall_BPMN.md),
  [hw5_BPMN.md](hw5_BPMN.md);
- отчёт ДЗ 5: [hw5_report.md](hw5_report.md).