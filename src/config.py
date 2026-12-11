"""Centralized configuration for paths, seeds, and dataset schemas."""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]

# Actual dataset paths in repository root
TRAIN_PATH: Path = ROOT / "train-test.csv"
VAL_PATH: Path = ROOT / "validation.csv"
DEC_PATH: Path = ROOT / "december-chart-inputs.csv"
DEC_BACKUP_PATH: Path = ROOT / "december-chart-inputs.original.csv"
TEMPLATE_PATH: Path = ROOT / "validation-predictions-template.csv"
OUTPUT_PRED_PATH: Path = ROOT / "validation_predictions.csv"

# Artifact directories
MODELS_DIR: Path = ROOT / "models"
EXPERIMENTS_DIR: Path = ROOT / "experiments"
REPORTS_DIR: Path = ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RANDOM_SEED: int = 42
TARGET_COL: str = "posted_rate"
ID_COL: str = "load_id"
DATE_COL: str = "date"

EQUIPMENT_LEVELS: tuple[str, ...] = ("Dry Van", "Flatbed", "Reefer")
OOT_CUTOFF_DATE: str = "2025-09-01"
