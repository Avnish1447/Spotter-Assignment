# Loom Walkthrough Script (Target: ~2m 40s)

## [0:00 - 0:20] Problem Overview
"Hi, I'm walking through my solution for the Spotter Freight Rate Prediction Challenge. The goal is to predict `posted_rate` from 48,000 historical loads in `train-test.csv`, generate out-of-sample predictions for 12,000 loads in `validation.csv`, and forecast 31 daily rates for a fixed Lexington to Fort Wayne Dry Van lane in December 2025."

## [0:20 - 0:55] EDA & Data-Quality Findings
"Three findings from `scripts/audit_data.py` and `scripts/run_eda.py` shaped the entire pipeline:
1. **Temporal structure:** `train-test.csv` spans January through October 2025, while `validation.csv` spans November and December 2025—so this is a 2-month out-of-time forecasting problem.
2. **Data quality:** We found 292 negative `weight` rows in train and 145 in validation, down to -47,500 lb. Checking `abs(weight)` gave a mean of 31,724 lb, matching valid positive weights at 31,415 lb—confirming sign flips, which we fixed with `abs(weight)` plus a `weight_was_negative` indicator, alongside train-median imputation for missing `weight` and `market_index`.
3. **Unseen cities & December schema gap:** `validation.csv` introduces 8 unseen cities and 736 unseen lanes, making lat/lon spatial features essential. Meanwhile, `december-chart-inputs.csv` omits lat/lon, `market_index`, and `quote_signal`—so we built a dual-schema pipeline."

## [0:55 - 1:30] Validation Strategy & Leakage Prevention
"Because `validation.csv` is strictly in the future, random K-fold splitting would leak future market regimes—especially since `market_index` peaked at 1.30 in May–June before cooling to 0.89–0.96 in September–October and 0.92–0.93 in November–December. Instead, we used 3 expanding-window 2-month temporal folds (`src/validation.py`), ending with a September–October holdout of 9,523 loads. All imputers, city coordinate lookups, and Bayesian-smoothed `rate_per_mile` encodings fit strictly inside each training fold."

## [1:30 - 2:05] Feature Engineering & Model Selection
"In `src/train.py`, we compared DummyMedian, Ridge, ElasticNet, RandomForest, ExtraTrees, and HistGradientBoosting across direct, `rate_per_mile`, and `log1p(posted_rate)` targets. Transforming the target with `log1p` reduced skew and cut OOT error significantly. Targeted tuning in `src/tune.py` showed stronger regularization (`learning_rate=0.03`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2=5.0`) generalized best: achieving OOT Fold 3 RMSE of $649.96 (MedAE $64.94, MAPE 6.55%, R² 0.8186) on the full schema, and RMSE $643.03 (MAE $139.46, R² 0.8225) on the December schema."

## [2:05 - 2:40] Code Walkthrough & Final Deliverables
"In the repo, `src/feature_engineering.py` handles both the 45-feature validation schema and 39-feature December schema cleanly. `src/train_final.py` retrains both models on all 48,000 rows, and `src/predict.py` writes `validation_predictions.csv` aligned by `load_id` plus `december-chart-inputs.csv` while keeping an untouched backup. Finally, running `score.py` validates all 12,000 validation predictions and all 31 December predictions, producing `scorer_results/candidate_december.png` alongside our full report in `reports/freight_rate_assessment_report.pdf`. Thanks!"
