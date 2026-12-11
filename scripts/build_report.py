"""Build the final Freight Rate ML Assessment PDF report with embedded figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "reports" / "freight_rate_assessment_report.pdf"


def _add_text_page(
    pdf: PdfPages,
    title: str,
    sections: list[tuple[str, str]],
    footer: str = "Spotter ML Engineering Assessment | Freight Rate Prediction",
) -> None:
    fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
    ax.axis("off")

    y = 0.98
    ax.text(0.0, y, title, fontsize=16, fontweight="bold", color="#064A56", va="top")
    y -= 0.035
    ax.plot([0, 1], [y, y], color="#064A56", linewidth=1.5, transform=ax.transAxes)
    y -= 0.03

    for heading, body in sections:
        ax.text(0.0, y, heading, fontsize=11.5, fontweight="bold", color="#1F7A8C", va="top")
        y -= 0.026
        ax.text(0.0, y, body, fontsize=9.3, color="#1E293B", va="top", linespacing=1.42)
        n_lines = body.count("\n") + 1
        y -= 0.022 * n_lines + 0.022

    fig.text(0.5, 0.025, footer, ha="center", fontsize=8, color="#64748B")
    pdf.savefig(fig)
    plt.close(fig)


def _add_figure_page(
    pdf: PdfPages,
    title: str,
    caption: str,
    img_paths: list[tuple[str, Path]],
) -> None:
    n = len(img_paths)
    fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
    fig.patch.set_facecolor("white")
    fig.text(0.07, 0.94, title, fontsize=15, fontweight="bold", color="#064A56")
    fig.text(0.07, 0.905, caption, fontsize=9.5, color="#334155")

    if n == 1:
        ax = fig.add_axes([0.07, 0.14, 0.86, 0.72])
        ax.imshow(mpimg.imread(img_paths[0][1]))
        ax.set_title(img_paths[0][0], fontsize=10.5, fontweight="bold", color="#1F7A8C", pad=8)
        ax.axis("off")
    else:
        for idx, (sub_title, path) in enumerate(img_paths[:2]):
            bottom = 0.50 if idx == 0 else 0.08
            ax = fig.add_axes([0.07, bottom, 0.86, 0.36])
            ax.imshow(mpimg.imread(path))
            ax.set_title(sub_title, fontsize=10.5, fontweight="bold", color="#1F7A8C", pad=6)
            ax.axis("off")

    fig.text(
        0.5,
        0.025,
        "Spotter ML Engineering Assessment | Freight Rate Prediction",
        ha="center",
        fontsize=8,
        color="#64748B",
    )
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT_PDF) as pdf:
        # Page 1: Overview, Data Audit & Cleaning/FE
        _add_text_page(
            pdf,
            "1. Problem Overview, Data Audit & Feature Engineering",
            [
                (
                    "1.1 Objective & Dataset Structure",
                    "Predict freight load rates (posted_rate) using 48,000 historical loads (train-test.csv, 2025-01-01 to\n"
                    "2025-10-31) and generate predictions for 12,000 out-of-time loads (validation.csv, 2025-11-01 to\n"
                    "2025-12-31) plus 31 fixed-lane December 2025 inputs (december-chart-inputs.csv).",
                ),
                (
                    "1.2 Key Data Quality & Schema Findings",
                    "- Negative weights: 292 train rows and 145 validation rows had negative weights (min -47,500 lb).\n"
                    "  Mean abs(weight) on negative rows (31,724 lb) matches valid positive rows (31,415 lb), confirming\n"
                    "  sign flips; handled via abs(weight) + weight_was_negative indicator.\n"
                    "- Missing values: weight (300 train / 165 val) and market_index (374 train / 249 val) imputed strictly\n"
                    "  with training-fold medians + missingness indicators. Zero duplicate rows or load_ids.\n"
                    "- Unseen validation cities: validation.csv introduces 8 unseen cities (736 unseen lanes), requiring\n"
                    "  coordinate-based spatial features rather than raw city IDs alone.\n"
                    "- December schema gap: december-chart-inputs.csv omits pickup_lat/lon, delivery_lat/lon,\n"
                    "  market_index, and quote_signal, motivating a dual-schema pipeline (45 full vs 39 December features).",
                ),
                (
                    "1.3 Feature Engineering (Leak-Free Pipeline)",
                    "- Distance & load: distance, log1p(distance), sqrt(distance), weight_clean, weight_per_mile, is_heavy_load.\n"
                    "- Spatial: train-derived city coordinates (for December), Haversine miles, circuity ratio, delta lat/lon, bearing.\n"
                    "- Temporal: month, day_of_week, day_of_year, is_weekend, cyclical sin/cos encodings.\n"
                    "- Historical lane priors: Bayesian-smoothed (m=20) rate_per_mile encodings fit strictly on train folds.",
                ),
            ],
        )

        # Page 2: EDA Figures
        _add_figure_page(
            pdf,
            "2. Exploratory Data Analysis",
            "Target right-skewness (mean $2,373.98, median $2,030.76) and 2025 seasonal market_index wave.",
            [
                ("Target & Rate-per-Mile Distributions", ROOT / "reports" / "figures" / "target_distribution.png"),
                ("Daily Rate, Market Index & Quote Signal Trends (2025)", ROOT / "reports" / "figures" / "temporal_trends.png"),
            ],
        )

        # Page 3: Validation Strategy & Model Selection
        _add_text_page(
            pdf,
            "3. Validation Strategy & Model Selection",
            [
                (
                    "3.1 Out-of-Time Temporal Validation Design",
                    "Because train-test.csv covers Jan-Oct 2025 and validation.csv covers Nov-Dec 2025, random K-fold\n"
                    "splitting would leak future market regimes. We used 3 expanding-window 2-month temporal folds\n"
                    "(Fold 1: Jan-Apr -> May-Jun; Fold 2: Jan-Jun -> Jul-Aug; Fold 3 OOT: Jan-Aug -> Sep-Oct, n=9,523),\n"
                    "strictly fitting all imputers, coordinate lookups, and smoothed encodings inside each training fold.",
                ),
                (
                    "3.2 Model Comparison (OOT Fold 3: Sep-Oct 2025)",
                    "Model                        | Schema   | Target | CV Mean RMSE | OOT RMSE | OOT MAE | OOT R2\n"
                    "HistGBR_log1p (tuned)        | december | log1p  | $653.46      | $643.03  | $139.46 | 0.8225\n"
                    "HistGBR_log1p (tuned)        | full     | log1p  | $650.44      | $649.96  | $155.62 | 0.8186\n"
                    "ElasticNet                   | full     | none   | $649.77      | $652.91  | $169.45 | 0.8170\n"
                    "ExtraTrees                   | full     | none   | $666.84      | $661.89  | $150.03 | 0.8119\n"
                    "HistGBR_direct               | full     | none   | $681.36      | $665.89  | $169.13 | 0.8096\n"
                    "Ridge                        | full     | none   | $694.68      | $667.37  | $216.47 | 0.8088\n"
                    "RandomForest                 | full     | none   | $681.03      | $668.01  | $158.41 | 0.8084\n"
                    "DummyMedian                  | full     | none   | $1,572.59    | $1,569.42| $1,148.92| -0.0577",
                ),
                (
                    "3.3 Final Model Selection & Residual Insights",
                    "Selected regularized HistGradientBoostingRegressor on log1p(posted_rate) (max_iter=600, lr=0.03,\n"
                    "max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5.0) for both schemas.\n"
                    "OOT Fold 3 MedAE is $64.94 (MAPE 6.55%). On 300-800 mi loads (matching the 360 mi December lane),\n"
                    "OOT MAE is $78.54 (RMSE $278.28). Both models were retrained on all 48,000 rows for final inference.",
                ),
            ],
        )

        # Page 4: Residual Diagnostics
        _add_figure_page(
            pdf,
            "4. Out-of-Time Residual & Slice Diagnostics",
            "Sep-Oct 2025 OOT holdout performance (R2 = 0.8186, MedAE = $64.94, MAPE = 6.55%).",
            [
                ("OOT Residual Diagnostics (Fold 3)", ROOT / "reports" / "figures" / "residual_diagnostics.png"),
            ],
        )

        # Page 5: Official December Chart & Conclusion
        _add_figure_page(
            pdf,
            "5. Official December 2025 Prediction Chart & Conclusion",
            "Generated by score.py: Lexington -> Fort Wayne (360 mi, Dry Van, 32,000 lb), range $793.15-$815.97.",
            [
                ("Official Scorer Output (scorer_results/candidate_december.png)", ROOT / "scorer_results" / "candidate_december.png"),
            ],
        )

    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
