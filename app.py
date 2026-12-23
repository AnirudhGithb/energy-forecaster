from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="India Electricity Load Forecaster", page_icon="⚡")
st.title("India Electricity Load Forecaster")
st.caption("One-hour-ahead forecast of all-India electricity demand (Extra Trees).")

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "hour", "dayofweek", "month", "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "avg_temp_c", "max_temp_c", "min_temp_c", "rainfall_mm", "gdp_constant_crores",
    "lag_1", "lag_2", "lag_24", "lag_48", "lag_168", "roll24", "roll168",
]
TARGET = "national_demand_mw"

# The full dataset is not committed; the repo ships a small sample for the demo.
full, sample = ROOT / "data" / "hourly.csv", ROOT / "data" / "sample_hourly.csv"
data_path = full if full.exists() else sample
data = pd.read_csv(data_path, index_col=0, parse_dates=True)
model = joblib.load(ROOT / "model.joblib")   # only load model files you trained yourself

hours = st.slider("Hours to show", 24, min(len(data), 24 * 14), 24 * 7, step=24)
view = data.tail(hours).copy()
view["predicted"] = model.predict(view[FEATURES])

st.line_chart(view[[TARGET, "predicted"]], y_label="MW")

latest = float(view["predicted"].iloc[-1])
actual = float(view[TARGET].iloc[-1])
c1, c2 = st.columns(2)
c1.metric(f"Predicted demand, hour ending {view.index[-1]:%d %b %Y %H:%M} (MW)", f"{latest:,.0f}")
c2.metric("Actual demand that hour (MW)", f"{actual:,.0f}", f"{latest - actual:+,.0f} error")

if latest > data[TARGET].quantile(0.9):
    st.warning("High demand: above the 90th percentile of the data shown here.")
st.caption("Demo uses historical data (last hours of the dataset), not a live feed.")
