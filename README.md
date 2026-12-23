# India Electricity Load Forecaster

A one-hour-ahead forecaster for all-India electricity demand, built on six years of hourly data (Jan 2019 to Jun 2025) and served through a small Streamlit app.

<!-- Add after deploying: **Live demo:** https://your-app.streamlit.app -->

## Results

Evaluated on a chronological holdout: the final six months (4,369 hours) were never used for fitting.

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R² |
|---|---|---|---|---|
| Baseline: same hour yesterday | 5,913 | 8,987 | 3.06 | 0.804 |
| Baseline: previous hour | 4,674 | 6,522 | 2.41 | 0.897 |
| **Extra Trees (30 trees)** | **2,622** | **4,101** | **1.34** | **0.959** |

Against the stronger baseline (previous hour), MAE drops by **43.9%**.

![Actual vs predicted](actual_vs_predicted.png)
![Feature importance](feature_importance.png)

## Approach

- **Features:** demand lags (1, 2, 24, 48, 168 hours), rolling means (24 h, 168 h), cyclical hour and day-of-week encodings, temperature, rainfall and GDP.
- **No leakage:** rolling means use only earlier hours, and the split is by time, not random.
- **Model:** `ExtraTreesRegressor`, kept small (about 11 MB) so the repository stays light.

## Limitations

- This is a **one-hour-ahead** forecast. The previous hour's demand is the most important feature, and the weather features add very little here. A day-ahead forecast would be harder, and weather would likely matter more.
- Weather values are the observed ones for each hour. A real deployment would have to use weather forecasts instead.
- The demo app replays historical data. It is not a live feed.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py           # works straight away with the bundled sample
```

To retrain, download `india_electricity_load.csv` from the dataset repository below into `data/`, then:

```bash
python train.py
```

This rewrites `model.joblib`, `results.md`, `results.csv` and both charts. Tested with Python 3.12.

## Data

Source: [All-India Electricity Load Forecasting dataset](https://github.com/prajakta40281/Electricity_load_forecasting) (hourly national demand with weather, rainfall and GDP). That repository does not state a licence, so the full dataset is not included here. Only a two-week sample (`data/sample_hourly.csv`) is committed to run the demo. All credit for the data goes to its author.

## Project layout

```
app.py              Streamlit demo
train.py            feature engineering, training, evaluation, charts
model.joblib        trained model
data/sample_hourly.csv   two-week sample used by the demo
results.md / .csv   metrics
```

Note: `model.joblib` is a pickle file. Only load model files you trained yourself or trust.
