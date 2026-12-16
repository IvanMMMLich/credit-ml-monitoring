# Схема пайплайна ДЗ 5

Порядок шагов: credit-g → split train/current → current остаётся чистым и отдельно
превращается в drifted → CatBoost обучается на train → модель оценивается на чистых и
дрейфовых данных → метрики, Evidently и fairness → экспортёр F1 → Prometheus →
решение алерта → реакция инженера.

```mermaid
flowchart TD
    A["credit-g: 1000 строк, 20 признаков, good=1/bad=0"] --> B["split: train 700 / current 300"]
    B --> C["current остаётся чистым: 300"]
    B --> D["имитация дрейфа: age+5, undersampling 50/50, drifted 180"]
    B --> E["обучение CatBoost на train, random_seed=42"]
    C --> F["оценка модели на чистых и дрейфовых данных"]
    D --> F
    E --> F
    F --> G["метрики, Evidently и fairness: F1, confusion matrix, важность признаков, дрейф 10% и 15%, различия по полу"]
    G --> H["экспортёр F1: model_f1_score, порог 0.76"]
    H --> I["Prometheus: scrape 5s, правила ModelF1Low"]
    I --> J{"score ниже порога?"}
    J -->|нет| K["Inactive"]
    J -->|да| L["Pending, for 20s"]
    L --> M["Firing"]
    M --> N["реакция инженера: отчёты, пересмотр порога, переобучение"]
```

## Пояснение к схеме

- `A → B`: исходный датасет credit-g и стратифицированный split 70/30 (random_state=42);
- `B → C, B → D`: current не изменяется (чистые данные) и параллельно из него
  строится дрейфовая копия (age+5, undersampling good до баланса 50/50, 180 строк);
- `B → E`: CatBoost обучается только на train;
- `C, D, E → F`: оценка модели на чистом и дрейфовом current;
- `F → G`: метрики качества, дрейф-детекция Evidently и fairness-анализ по полу;
- `G → H → I`: F1 экспортируется в Prometheus, который скрапит экспортёр каждые 5 s
  и применяет правила алертов;
- `I → J → K/L/M`: решение алерта ModelF1Low (`model_f1_score < model_f1_threshold`,
  порог 0.76): Inactive → Pending (20 s) → Firing;
- `M → N`: реакция инженера — просмотр отчётов, пересмотр порога, переобучение.

Тайминги демонстрации: scrape/evaluation 5 s; фаза clean 30 s; `for` алерта 20 s;
фаза drift 60 s; полный цикл ~90 s.