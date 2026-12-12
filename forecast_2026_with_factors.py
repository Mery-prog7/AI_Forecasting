from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

folder = Path(__file__).resolve().parent

# 1. Загрузка данных

data = pd.read_csv(
    folder / "ai_industries_with_factors.csv"
)

data = data.sort_values(
    ["industry", "year"]
).reset_index(drop=True)

assert len(data) == 102

assert data.groupby("industry")["year"].apply(
    lambda s: s.tolist() == list(range(2020, 2026))
).all()

assert not data[
    ["ai_share", "gva_index", "big_data_share"]
].isna().any().any()


# 2. Создание признаков предыдущего года

lag_columns = {
    "ai_share": "lag_1",
    "gva_index": "gva_lag_1",
    "big_data_share": "big_data_lag_1"
}

for source, lag in lag_columns.items():

    data[lag] = data.groupby(
        "industry"
    )[source].shift(1)

train = data.dropna(
    subset=list(lag_columns.values())
).copy()

numeric = [
    "year",
    "lag_1",
    "gva_lag_1",
    "big_data_lag_1"
]

features = numeric + ["industry"]


# 3. Подготовка данных для прогноза на 2026 год

last = data[data["year"] == 2025].copy()

future = last[
    [
        "industry",
        "ai_share",
        "gva_index",
        "big_data_share"
    ]
].rename(columns=lag_columns)

future["year"] = 2026

assert len(train) == 85
assert len(future) == 17


# 4. Создание моделей

def create_pipeline(regressor):

    return Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", StandardScaler(), numeric),

            ("category",
             OneHotEncoder(handle_unknown="ignore"),
             ["industry"])
        ])),

        ("regression", regressor)
    ])


models = {

    "Ridge": create_pipeline(
        Ridge(
            alpha=1.0,
            solver="lsqr"
        )
    ),

    "Random Forest": create_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42
        )
    )
}


# 5. Прогнозирование

result = pd.DataFrame({

    "Отрасль": future["industry"].to_numpy(),

    "Факт 2025": future["lag_1"].to_numpy(),

    "Baseline": future["lag_1"].to_numpy()

})

for name, model in models.items():

    model.fit(
        train[features],
        train["ai_share"]
    )

    result[name] = np.clip(
        model.predict(future[features]),
        0,
        100
    )


# 6. Сохранение результатов

result.to_csv(
    folder / "forecast_2026_with_factors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Обучающих наблюдений:", len(train))

print("Прогнозируемых отраслей:", len(future))

print("\nПРОГНОЗ НА 2026 ГОД С ФАКТОРАМИ\n")

print(
    result.round(3).to_string(index=False)
)

print(
    "\nРезультаты сохранены: "
    "forecast_2026_with_factors.csv"
)