"""Train the India electricity demand forecaster (one-hour-ahead).

Usage:  python train.py
Needs:  data/india_electricity_load.csv  (see README for the download link)
Writes: model.joblib, results.md, results.csv, two charts, data/hourly.csv,
        data/sample_hourly.csv (a small slice used by the demo app)
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "india_electricity_load.csv"
HOURLY = ROOT / "data" / "hourly.csv"
SAMPLE = ROOT / "data" / "sample_hourly.csv"
TARGET = "national_demand_mw"
SAMPLE_HOURS = 24 * 14          # two weeks, enough for the demo chart
HOLDOUT_MONTHS = 6              # final six months are never used for fitting

FEATURES = [
    "hour", "dayofweek", "month", "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "avg_temp_c", "max_temp_c", "min_temp_c", "rainfall_mm", "gdp_constant_crores",
    "lag_1", "lag_2", "lag_24", "lag_48", "lag_168", "roll24", "roll168",
]

# Kept small so model.joblib stays well under GitHub's file-size limits.
MODEL_PARAMS = dict(n_estimators=30, min_samples_leaf=5, n_jobs=-1, random_state=42)


def build_features() -> pd.DataFrame:
    d = pd.read_csv(RAW, parse_dates=["datetime"]).set_index("datetime").sort_index()
    d["hour"] = d.index.hour
    d["dayofweek"] = d.index.day_of_week
    d["month"] = d.index.month
    d["sin_hour"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["cos_hour"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["sin_dow"] = np.sin(2 * np.pi * d["dayofweek"] / 7)
    d["cos_dow"] = np.cos(2 * np.pi * d["dayofweek"] / 7)
    for lag in (1, 2, 24, 48, 168):
        d[f"lag_{lag}"] = d[TARGET].shift(lag)
    # shift(1) so a row's rolling mean only uses hours BEFORE that row
    d["roll24"] = d[TARGET].shift(1).rolling(24).mean()
    d["roll168"] = d[TARGET].shift(1).rolling(168).mean()
    d = d.dropna()
    d.to_csv(HOURLY)
    d.tail(SAMPLE_HOURS).to_csv(SAMPLE)
    return d


def metrics(name, actual, pred):
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    return {
        "Model": name,
        "MAE (MW)": mean_absolute_error(actual, pred),
        "RMSE (MW)": np.sqrt(mean_squared_error(actual, pred)),
        "MAPE (%)": mape,
        "R2": r2_score(actual, pred),
    }


def main():
    d = build_features()
    cutoff = d.index.max() - pd.DateOffset(months=HOLDOUT_MONTHS)
    train, test = d[d.index < cutoff], d[d.index >= cutoff]
    actual = test[TARGET].to_numpy()

    model = ExtraTreesRegressor(**MODEL_PARAMS).fit(train[FEATURES], train[TARGET])
    pred = model.predict(test[FEATURES])

    res = pd.DataFrame([
        metrics("baseline: same hour yesterday", actual, test["lag_24"].to_numpy()),
        metrics("baseline: previous hour", actual, test["lag_1"].to_numpy()),
        metrics("Extra Trees (30 trees)", actual, pred),
    ])
    res.to_csv(ROOT / "results.csv", index=False)

    best_base = res.iloc[:2]["MAE (MW)"].min()
    gain = (1 - res.iloc[2]["MAE (MW)"] / best_base) * 100
    rows = "\n".join(
        f"| {r['Model']} | {r['MAE (MW)']:,.0f} | {r['RMSE (MW)']:,.0f} | "
        f"{r['MAPE (%)']:.2f} | {r['R2']:.3f} |" for _, r in res.iterrows()
    )
    (ROOT / "results.md").write_text(
        "# Results\n\n"
        f"Data: all-India hourly demand, {d.index.min():%Y-%m-%d} to {d.index.max():%Y-%m-%d}.\n\n"
        f"Train: up to {train.index.max():%Y-%m-%d %H:%M} ({len(train):,} hours). "
        f"Holdout (never used for fitting): {test.index.min():%Y-%m-%d %H:%M} onward "
        f"({len(test):,} hours).\n\n"
        "| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R2 |\n|---|---|---|---|---|\n"
        f"{rows}\n\n"
        f"MAE reduction of Extra Trees vs the best baseline: **{gain:.1f}%**.\n\n"
        "Task: one-hour-ahead forecast. The model sees demand up to the previous hour.\n",
        encoding="utf-8",
    )

    week = pd.DataFrame({"actual": test[TARGET], "predicted": pred}).iloc[:168]
    ax = week.plot(figsize=(12, 4), title="India electricity demand: actual vs predicted (holdout week)")
    ax.set_ylabel("MW"); ax.figure.tight_layout()
    ax.figure.savefig(ROOT / "actual_vs_predicted.png", dpi=150); plt.close(ax.figure)

    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    ax = imp.plot.barh(figsize=(8, 6), title="Extra Trees feature importance")
    ax.set_xlabel("Importance"); ax.figure.tight_layout()
    ax.figure.savefig(ROOT / "feature_importance.png", dpi=150); plt.close(ax.figure)

    joblib.dump(model, ROOT / "model.joblib", compress=3)
    print(res.round(3).to_string(index=False))
    print(f"\nMAE reduction vs best baseline: {gain:.1f}%")


if __name__ == "__main__":
    main()
