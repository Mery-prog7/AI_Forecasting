import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# Подключение моделей
from model_baseline import predict_baseline
from model_ridge import create_ridge_model
from model_random_forest import create_random_forest_model

# Загрузка и подготовка данных
data = pd.read_csv("ai_industries_prepared.csv")
data = data.sort_values(["industry", "year"])

# Значение показателя за предыдущий год
data["lag_1"] = data.groupby("industry")["ai_share"].shift(1)
prepared = data.dropna(subset=["lag_1"]).copy()

# Входные признаки
features = ["year", "industry", "lag_1"]

# Разделение данных
train = prepared[prepared["year"] < 2025]
test = prepared[prepared["year"] == 2025]

X_train = train[features]
y_train = train["ai_share"]

X_test = test[features]
y_test = test["ai_share"]


# Расчет метрик качества
def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE": mean_absolute_percentage_error(actual, predicted) * 100
    }


# Создание моделей
models = {
    "Ridge": create_ridge_model(),
    "Random Forest": create_random_forest_model()
}

# Прогноз Baseline
predictions = {
    "Baseline": predict_baseline(test)
}

# Обучение и прогнозирование
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions[name] = np.clip(
        model.predict(X_test), 0, 100
    )

# Списки для хранения результатов
metrics = []
all_predictions = []

print("ЭКСПЕРИМЕНТ №1. БЕЗ ЭКОНОМИЧЕСКИХ ФАКТОРОВ")
print("ПРОВЕРКА ПРОГНОЗОВ НА 2025 ГОД")

# Оценка каждой модели
for name, predicted in predictions.items():

    result = calculate_metrics(y_test, predicted)

    metrics.append({
        "Год проверки": 2025,
        "Модель": name,
        **result
    })

    results = pd.DataFrame({
        "Год": 2025,
        "Отрасль": test["industry"].to_numpy(),
        "Модель": name,
        "Факт": y_test.to_numpy(),
        "Прогноз": predicted,
        "Ошибка": abs(y_test.to_numpy() - predicted)
    })

    all_predictions.append(results)

    # Подробный вывод по каждой модели
    print(f"\nМОДЕЛЬ {name.upper()}\n")

    print(
        results[["Отрасль", "Факт", "Прогноз", "Ошибка"]]
        .round(3)
        .to_string(index=False)
    )

    print("\nМЕТРИКИ КАЧЕСТВА")
    print(f"MAE: {result['MAE']:.3f} п.п.")
    print(f"RMSE: {result['RMSE']:.3f} п.п.")
    print(f"MAPE: {result['MAPE']:.3f}%")

# Формирование итоговых таблиц
metrics_df = pd.DataFrame(metrics).sort_values("MAE")

summary_df = metrics_df.drop(columns=["Год проверки"])

predictions_df = pd.concat(
    all_predictions, ignore_index=True
)

# Итоговое сравнение
print("\nИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
print(summary_df.round(3).to_string(index=False))

print("\nЛучшая модель по MAE:")
print(summary_df.iloc[0]["Модель"])

# Сохранение результатов
metrics_df.to_csv(
    "validation_metrics_by_year.csv",
    index=False,
    encoding="utf-8-sig"
)

summary_df.to_csv(
    "validation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

predictions_df.to_csv(
    "validation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nРезультаты успешно сохранены.")