from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

folder = Path(__file__).resolve().parent

# 1. Загрузка данных

data = pd.read_csv(
    folder / "ai_industries_with_factors.csv"
)

data = data.sort_values(
    ["industry", "year"]
).copy()


# 2. Подготовка признаков

for source, target in [
    ("ai_share", "lag_1"),
    ("gva_index", "gva_lag_1"),
    ("big_data_share", "big_data_lag_1")
]:

    data[target] = data.groupby(
        "industry"
    )[source].shift(1)

base = ["year", "lag_1"]

full = base + [
    "gva_lag_1",
    "big_data_lag_1"
]

data = data.dropna(subset=full)

train = data[data["year"] < 2025]
test = data[data["year"] == 2025]

assert len(train) == 68
assert len(test) == 17


# 3. Создание и обучение Ridge

def fit_ridge(numeric):

    model = Pipeline([

        ("preprocessor", ColumnTransformer([

            ("numeric",
             StandardScaler(),
             numeric),

            ("category",
             OneHotEncoder(handle_unknown="ignore"),
             ["industry"])

        ])),

        ("regression", Ridge(
            alpha=1.0,
            solver="lsqr"
        ))
    ])

    features = numeric + ["industry"]

    model.fit(
        train[features],
        train["ai_share"]
    )

    forecast = np.clip(
        model.predict(test[features]),
        0,
        100
    )

    mae = mean_absolute_error(
        test["ai_share"],
        forecast
    )

    return model, mae


# 4. Исследование дополнительных факторов

variants = [

    ("Без факторов", base),

    ("Только ВДС",
     base + ["gva_lag_1"]),

    ("Только Big Data",
     base + ["big_data_lag_1"]),

    ("ВДС и Big Data", full)

]

print("АНАЛИЗ ВЛИЯНИЯ ФАКТОРОВ НА RIDGE\n")
print("Проверка прогноза на 2025 год\n")

results = []

for title, numeric in variants:

    model, mae = fit_ridge(numeric)

    results.append({
        "Признаки": title,
        "MAE": mae
    })

table = pd.DataFrame(results)

base_mae = table.iloc[0]["MAE"]

table["Снижение ошибки, %"] = (
    (base_mae - table["MAE"]) / base_mae * 100
)

print(table.round(3).to_string(index=False))

table.to_csv(
    folder / "ridge_factors_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)


# 5. Коэффициенты полной модели

coefficients = model.named_steps[
    "regression"
].coef_[:len(full)]

labels = [

    "Год",
    "ИИ за предыдущий год",
    "Индекс ВДС за предыдущий год",
    "Big Data за предыдущий год"

]

print("\nКОЭФФИЦИЕНТЫ RIDGE\n")

for label, value in zip(labels, coefficients):

    print(f"{label:35s} {value:+.3f}")


# 6. График эффективности факторов

fig, (ax, info) = plt.subplots(
    1, 2,
    figsize=(12, 5.8),
    sharey=True,
    gridspec_kw={
        "width_ratios": [3.4, 1.15]
    }
)

y = np.arange(len(table))

values = table["MAE"].to_numpy()

reduction = table[
    "Снижение ошибки, %"
].to_numpy()

colors = [
    "#29466B",
    "#8798AF",
    "#8798AF",
    "#A13D63"
]

ax.barh(
    y,
    values,
    height=0.52,
    color=colors,
    zorder=3
)

ax.set_yticks(
    y,
    table["Признаки"],
    fontsize=13
)

ax.set_ylim(len(y) - 0.6, -0.6)

ax.set_xlim(
    0,
    values.max() * 1.20
)

ax.set_xlabel(
    "Средняя абсолютная ошибка (MAE), п. п.",
    fontsize=12,
    labelpad=12
)

ax.grid(
    axis="x",
    color="#E0E4E9",
    zorder=0
)

ax.tick_params(
    axis="y",
    length=0,
    pad=12
)

for spine in ["top", "right", "left"]:

    ax.spines[spine].set_visible(False)

# Подписи значений MAE

for i, v in enumerate(values):

    ax.annotate(
        f"{v:.3f}",
        (v, i),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

# Снижение ошибки в процентах

info.set_xlim(0, 1)
info.axis("off")

info.text(
    0.5,
    1.04,
    "Снижение ошибки\n"
    "относительно модели без факторов",
    transform=info.transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
    color="#505761"
)

for i, v in enumerate(reduction):

    info.text(
        0.5,
        i,
        "—" if i == 0 else f"{v:.1f}%",
        ha="center",
        va="center",
        fontsize=15,
        color="#505761" if i == 0 else "#32865C",
        fontweight="bold" if i == 3 else "normal"
    )

# Заголовки

fig.suptitle(
    "Как дополнительные факторы улучшили Ridge",
    fontsize=20,
    fontweight="bold",
    y=0.97
)

fig.text(
    0.5,
    0.89,
    "Проверка прогноза на 2025 год по всем 17 отраслям",
    ha="center",
    fontsize=12,
    color="#505761"
)

fig.text(
    0.5,
    0.04,
    "Наименьшая ошибка получена при совместном "
    "использовании ВДС и Big Data: "
    f"снижение на {reduction[-1]:.1f}%.",
    ha="center",
    fontsize=11,
    color="#505761"
)

fig.subplots_adjust(
    left=0.23,
    right=0.97,
    top=0.73,
    bottom=0.19,
    wspace=0.04
)

fig.savefig(
    folder / "ridge_factors_mae.png",
    dpi=300,
    facecolor="white"
)

plt.show()