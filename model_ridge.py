from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# Создание модели Ridge
def create_ridge_model(numeric_features=None):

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
        ("regression", Ridge(alpha=1.0, solver="lsqr"))
    ])

    return model