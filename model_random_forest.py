from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# Создание модели Random Forest
def create_random_forest_model(numeric_features=None):

    if numeric_features is None:
        numeric_features = ["year", "lag_1"]

    # Предобработка признаков
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["industry"])
    ])

    # Формирование модели
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42
        ))
    ])

    return model