from pathlib import Path

import pandas as pd

# Загрузка рабочей таблицы и преобразование в длинный формат.
folder = Path(__file__).resolve().parent
wide = pd.read_excel(folder / 'ai_industries_working.xlsx', sheet_name='Данные')
wide.columns = [str(col).rstrip('*') for col in wide.columns]
wide = wide.rename(columns={'Код ОКВЭД2': 'code', 'Вид деятельности': 'industry'})
# Оставляем 17 отраслевых категорий, включая высшее образование.
# Общероссийский итог не является отдельной отраслью.
# Высшее образование включено условно: охват категории требует сверки.
codes = list('ABCDEFGHIJKLMOQR') + ['85.22 / 85.23']
wide = wide[wide['code'].isin(codes)].copy()
# Краткое название для таблиц и графиков; исходный Excel не изменяется.
wide.loc[wide['code'].eq('85.22 / 85.23'), 'industry'] = 'Высшее образование'
years = [str(year) for year in range(2020, 2026)]
data = wide.melt(id_vars=['code', 'industry'], value_vars=years,
                 var_name='year', value_name='ai_share')
data['year'] = data['year'].astype(int)
data['ai_share'] = pd.to_numeric(data['ai_share'], errors='raise')
data = data.sort_values(['code', 'year']).reset_index(drop=True)
assert set(data['code']) == set(codes)
assert len(data) == len(codes) * len(years) and not data.duplicated(['code', 'year']).any()
assert data['ai_share'].notna().all() and data['ai_share'].between(0, 100).all()
assert data.groupby('code')['year'].nunique().eq(6).all()
data.to_csv(folder / 'ai_industries_prepared.csv', index=False, encoding='utf-8-sig')
print('\nОтраслей:', data['code'].nunique())
print('Наблюдений:', len(data))
print('Пропусков:', data.isna().sum().sum())
print('Дубликатов:', data.duplicated(['code', 'year']).sum())
print('Подготовка завершена.')
