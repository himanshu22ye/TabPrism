# CPU pilot | 2026-12-27

Five frozen datasets, three seed-42 folds each, one CPU thread on AMD64 Family 23 Model 24. All 75 keys were unique. All 75 produced scores. Historical records for 45 attempts with missing packages and 15 XGBoost 3.5.0 failures are excluded.

| Model | Scored | Failed | Total fit + prediction seconds |
|---|---:|---:|---:|
| Logistic Regression | 15 | 0 | 1.028 |
| Random Forest | 15 | 0 | 7.014 |
| CatBoost | 15 | 0 | 4.300 |
| LightGBM | 15 | 0 | 1.595 |
| XGBoost | 15 | 0 | 1.156 |

The 75 successful folds averaged 4.97 folds per second of timed work. perf_counter covers training and prediction including preprocessing. This excludes imports, loading, scoring and persistence.

All models use training medians for numeric gaps and training modes plus one-hot encoding for categorical columns. Unseen categories map to zeros. Only Logistic Regression standardizes numeric features. Tree models use 100 trees or boosting rounds. Exact parameters and versions are in results/runs.

Dataset 31 was tested first on fold 0 and then all folds for Logistic Regression and Random Forest. Logistic fold 0 gave balanced accuracy 0.6388034188034188 on 334 rows in both independent fits. Restarting python benchmark.py --retry-failed skipped all 75 records in 0.356 seconds. Six unit tests passed.

## Verified versions

CatBoost 1.2.10, LightGBM 4.7.0 and XGBoost 3.0.5 each completed 15 folds. Windows Application Control blocked the earlier attempt with XGBoost 3.5.0.
