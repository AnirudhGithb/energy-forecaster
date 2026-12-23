# Results

Data: all-India hourly demand, 2019-01-08 to 2025-06-24.

Train: up to 2024-12-24 22:00 (52,271 hours). Holdout (never used for fitting): 2024-12-24 23:00 onward (4,369 hours).

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R2 |
|---|---|---|---|---|
| baseline: same hour yesterday | 5,913 | 8,987 | 3.06 | 0.804 |
| baseline: previous hour | 4,674 | 6,522 | 2.41 | 0.897 |
| Extra Trees (30 trees) | 2,622 | 4,101 | 1.34 | 0.959 |

MAE reduction of Extra Trees vs the best baseline: **43.9%**.

Task: one-hour-ahead forecast. The model sees demand up to the previous hour.
