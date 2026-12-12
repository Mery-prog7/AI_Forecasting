from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

ROOT = Path(__file__).resolve().parent
# Рабочая таблица: ВДС образования в целом; часть долей Big Data расчётная.
data = pd.read_csv(ROOT / 'ai_industries_with_factors.csv')
data = data.sort_values(['industry', 'year']).reset_index(drop=True)
assert len(data) == 102 and not data.duplicated(['industry', 'year']).any()
assert not data[['ai_share', 'gva_index', 'big_data_share']].isna().any().any()

# Для прогноза используем исключительно показатели предыдущего года.
for source, lag in [('ai_share', 'lag_1'), ('gva_index', 'gva_lag_1'),
                    ('big_data_share', 'big_data_lag_1')]:
    data[lag] = data.groupby('industry')[source].shift(1)

prepared = data.dropna(subset=['lag_1', 'gva_lag_1', 'big_data_lag_1'])
train = prepared[prepared['year'] < 2025]
test = prepared[prepared['year'] == 2025]
assert len(train) == 68 and len(test) == 17


def create_models(numeric):
    def pipeline(regressor):
        return Pipeline([
            ('preprocessor', ColumnTransformer([
                ('numeric', StandardScaler(), numeric),
                ('category', OneHotEncoder(handle_unknown='ignore'), ['industry'])
            ])),
            ('regression', regressor)
        ])
    return {
        'Ridge': pipeline(Ridge(alpha=1.0, solver='lsqr')),
        'Random Forest': pipeline(RandomForestRegressor(
            n_estimators=200, max_depth=3, min_samples_leaf=2, random_state=42))
    }


metrics = []
rows = []
for experiment, numeric in [
    ('Без факторов', ['year', 'lag_1']),
    ('С факторами', ['year', 'lag_1', 'gva_lag_1', 'big_data_lag_1'])
]:
    features = numeric + ['industry']
    predictions = {'Baseline': test['lag_1'].to_numpy()}
    for name, model in create_models(numeric).items():
        model.fit(train[features], train['ai_share'])
        predictions[name] = np.clip(model.predict(test[features]), 0, 100)
    actual = test['ai_share'].to_numpy()
    for name, predicted in predictions.items():
        metrics.append({'Эксперимент': experiment, 'Модель': name,
                        'MAE': mean_absolute_error(actual, predicted),
                        'RMSE': np.sqrt(mean_squared_error(actual, predicted)),
                        'MAPE': mean_absolute_percentage_error(actual, predicted)*100})
        for industry, fact, pred in zip(test['industry'], actual, predicted):
            rows.append({'Год': 2025, 'Эксперимент': experiment, 'Отрасль': industry,
                         'Модель': name, 'Факт': fact, 'Прогноз': pred,
                         'Ошибка': abs(fact-pred)})

summary = pd.DataFrame(metrics)
print('Обучение:', len(train), '| Проверка:', len(test))
print(summary.round(3).to_string(index=False))
summary.to_csv(ROOT / 'validation_comparison_factors.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(rows).to_csv(ROOT / 'validation_predictions_comparison_factors.csv',
                          index=False, encoding='utf-8-sig')
