import pandas as pd
import numpy as np

from model_baseline import predict_baseline
from model_ridge import create_ridge_model
from model_random_forest import create_random_forest_model

# Загрузка данных
data = pd.read_csv("ai_industries_prepared.csv")
data = data[data["year"].between(2020, 2025)]
data = data.sort_values(["industry", "year"])

# Формирование признака предыдущего года
data["lag_1"] = data.groupby("industry")["ai_share"].shift(1)

# Подготовка обучающей выборки
train = data.dropna(subset=["lag_1"]).copy()

features = ["year", "industry", "lag_1"]

X_train = train[features]
y_train = train["ai_share"]

# Подготовка данных для прогноза на 2026 год
future = data[data["year"] == 2025][
    ["industry", "ai_share"]
].copy()

future = future.rename(columns={"ai_share": "lag_1"})
future["year"] = 2026

X_future = future[features]

# Подключение моделей
models = {
    "Ridge": create_ridge_model(),
    "Random Forest": create_random_forest_model()
}

# Формирование таблицы результатов
results = pd.DataFrame({
    "Отрасль": future["industry"].to_numpy(),
    "Факт 2025": future["lag_1"].to_numpy(),
    "Baseline": predict_baseline(future)
})

# Обучение и прогнозирование
for name, model in models.items():

    model.fit(X_train, y_train)

    results[name] = np.clip(
        model.predict(X_future), 0, 100
    )

# Вывод результатов
print("ЭКСПЕРИМЕНТ №1. БЕЗ ЭКОНОМИЧЕСКИХ ФАКТОРОВ")
print("\nПРОГНОЗ НА 2026 ГОД\n")

print(results.round(3).to_string(index=False))

# Сохранение результатов
results.to_csv(
    "forecast_2026_without_factors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nРезультаты успешно сохранены.")