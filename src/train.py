"""Multi-model temporal CV benchmarking for freight rate prediction."""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED
from src.data_loader import load_train_test
from src.evaluate import LOG_PATH, evaluate_model_cv
from src.utils import get_logger

logger = get_logger("train")


def run_benchmark() -> pd.DataFrame:
    """Run standardized 3-fold expanding temporal CV across candidate models."""
    df = load_train_test()

    candidates = [
        # Full-feature schema (13 raw cols -> 45 engineered features)
        (
            "ElasticNet",
            "full",
            "none",
            {"alpha": 1.0, "l1_ratio": 0.5},
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("enet", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000, random_state=RANDOM_SEED)),
            ]),
        ),
        (
            "RandomForest",
            "full",
            "none",
            {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 5},
            lambda: RandomForestRegressor(
                n_estimators=150,
                max_depth=16,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "ExtraTrees",
            "full",
            "none",
            {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 5},
            lambda: ExtraTreesRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "HistGBR_direct",
            "full",
            "none",
            {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 20},
            lambda: HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "HistGBR_log1p",
            "full",
            "log1p",
            {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 20},
            lambda: HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "HistGBR_rpm",
            "full",
            "rpm",
            {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 20},
            lambda: HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        # December-compatible schema (7 raw cols -> 39 engineered features)
        (
            "HistGBR_direct",
            "december",
            "none",
            {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 20},
            lambda: HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "HistGBR_log1p",
            "december",
            "log1p",
            {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 20},
            lambda: HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "ExtraTrees",
            "december",
            "none",
            {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 5},
            lambda: ExtraTreesRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
    ]

    results = []
    for name, fs, tt, params, factory in candidates:
        res = evaluate_model_cv(
            factory,
            df,
            model_name=name,
            feature_set=fs,
            target_transform=tt,
            params=params,
        )
        results.append(res)

    board = pd.read_csv(LOG_PATH).sort_values(["feature_set", "oot_fold3_rmse"])
    print("\n=== EXPERIMENT LEADERBOARD (sorted by feature_set, oot_fold3_rmse) ===")
    cols = ["model_name", "feature_set", "target_transform", "cv_mean_rmse", "oot_fold3_rmse", "oot_fold3_mae", "oot_fold3_r2", "train_seconds"]
    print(board[cols].to_string(index=False))
    return board


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark freight rate regression models.")
    parser.add_argument("--benchmark", action="store_true", help="Run full multi-model benchmark")
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark()
    else:
        run_benchmark()


if __name__ == "__main__":
    main()
