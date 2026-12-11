"""Build a restrained, editorial-grade 6-page Freight Rate ML Assessment PDF report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "reports" / "freight_rate_assessment_report.pdf"

# Unslop neutral ramp + single Spotter accent (#064A56 from score.py)
ACCENT = "#064A56"
INK = "#0F172A"
INK_SEC = "#334155"
INK_MUTED = "#64748B"
SURFACE = "#F8FAFC"
HEADER_BG = "#F1F5F9"
WIN_TINT = "#F2F7F8"
HAIRLINE = "#E2E8F0"
TOTAL_PAGES = 6


def _new_page(page_num: int, section_label: str) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if page_num > 1:
        ax.text(0.06, 0.954, section_label, fontsize=8.5, fontweight="normal", color=INK_MUTED)
        ax.text(0.94, 0.954, "Spotter ML assessment", fontsize=8.5, color=INK_MUTED, ha="right")
        ax.plot([0.06, 0.94], [0.942, 0.942], color=HAIRLINE, linewidth=0.7)

    ax.plot([0.06, 0.94], [0.048, 0.048], color=HAIRLINE, linewidth=0.7)
    ax.text(0.06, 0.030, "Freight rate prediction challenge", fontsize=7.8, color=INK_MUTED)
    ax.text(0.94, 0.030, f"{page_num} / {TOTAL_PAGES}", fontsize=7.8, color=INK_MUTED, ha="right")
    return fig, ax


def _panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = SURFACE,
    edgecolor: str = HAIRLINE,
    lw: float = 0.7,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(box)


def _heading(ax: plt.Axes, y: float, title: str, subtitle: str | None = None) -> float:
    ax.text(0.06, y, title, fontsize=13.5, fontweight="bold", color=INK, va="top")
    if subtitle:
        ax.text(0.06, y - 0.025, subtitle, fontsize=8.8, color=INK_MUTED, va="top")
        return y - 0.052
    return y - 0.034


def _editorial_table(
    fig: plt.Figure,
    bbox: list[float],
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    highlight_rows: set[int] | None = None,
    right_align_cols: set[int] | None = None,
    font_size: float = 8.0,
) -> None:
    tax = fig.add_axes(bbox)
    tax.axis("off")
    table = tax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.48)

    highlight_rows = highlight_rows or set()
    right_align_cols = right_align_cols or set()

    for (r, c), cell in table.get_celld().items():
        cell.visible_edges = "TB"
        cell.set_edgecolor(HAIRLINE)
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor(HEADER_BG)
            cell.set_edgecolor(ACCENT)
            cell.set_linewidth(0.9)
            cell.set_text_props(color=INK, fontweight="bold")
        else:
            if (r - 1) in highlight_rows:
                cell.set_facecolor(WIN_TINT)
                cell.set_text_props(color=ACCENT, fontweight="bold")
            else:
                cell.set_facecolor("white")
                cell.set_text_props(color=INK_SEC)
        if c in right_align_cols:
            cell.get_text().set_ha("right")


def _embed_figure(fig: plt.Figure, bbox: list[float], img_path: Path, title: str, caption: str | None = None) -> None:
    x, y, w, h = bbox
    fig.text(x, y + h + 0.008, title, fontsize=9.5, fontweight="bold", color=INK)
    iax = fig.add_axes([x, y, w, h])
    iax.imshow(mpimg.imread(img_path))
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_edgecolor(HAIRLINE)
        spine.set_linewidth(0.7)
    if caption:
        fig.text(x, y - 0.018, caption, fontsize=7.9, color=INK_MUTED)


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT_PDF) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Quiet Editorial Cover, KPI Strip, Overview & Key Findings
        # ------------------------------------------------------------------
        fig, ax = _new_page(1, "Executive summary")

        # Quiet paper header with single thin accent rule
        ax.text(0.06, 0.935, "Spotter ML engineering assessment", fontsize=9, fontweight="normal", color=ACCENT, va="top")
        ax.text(0.06, 0.908, "Freight rate prediction challenge", fontsize=21, fontweight="bold", color=INK, va="top")
        ax.text(
            0.06,
            0.865,
            "Out-of-time regression modeling for Spotter load pricing (train-test, validation, and December 2025 forecast)",
            fontsize=9.4,
            color=INK_MUTED,
            va="top",
        )
        ax.plot([0.06, 0.94], [0.838, 0.838], color=ACCENT, linewidth=1.4)

        # 4 quiet KPI cells
        kpis = [
            ("48,000", "Development loads", "Jan–Oct 2025 (train-test.csv)"),
            ("0.8186", "OOT Fold 3 R²", "RMSE $649.96  ·  MAE $155.62"),
            ("$64.94", "OOT median error", "6.55% MAPE  ·  Dec R² 0.8225"),
            ("12,000 + 31", "Verified predictions", "score.py exit 0  ·  Dec chart"),
        ]
        kw = 0.205
        gap = 0.02
        for i, (val, lbl, sub) in enumerate(kpis):
            kx = 0.06 + i * (kw + gap)
            _panel(ax, kx, 0.715, kw, 0.098, facecolor=SURFACE, edgecolor=HAIRLINE)
            ax.text(kx + 0.014, 0.796, val, fontsize=15, fontweight="bold", color=ACCENT if i == 1 else INK, va="top")
            ax.text(kx + 0.014, 0.758, lbl, fontsize=8.4, fontweight="normal", color=INK, va="top")
            ax.text(kx + 0.014, 0.735, sub, fontsize=7.1, color=INK_MUTED, va="top")

        # Section 1: Problem overview
        _heading(ax, 0.680, "1. Problem overview and dataset scope")
        _panel(ax, 0.06, 0.550, 0.88, 0.092, facecolor=SURFACE, edgecolor=HAIRLINE)
        ax.text(
            0.078,
            0.628,
            "Predict posted_rate from 48,000 historical loads in train-test.csv (2025-01-01 to 2025-10-31), generate predictions for\n"
            "12,000 out-of-time loads in validation.csv (2025-11-01 to 2025-12-31), and forecast 31 daily rates for a fixed December\n"
            "2025 lane (Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb). All CSVs reside in the project root with hyphenated\n"
            "filenames matching score.py rather than the data/ underscore paths referenced in the assessment prompt.",
            fontsize=8.5,
            color=INK_SEC,
            va="top",
            linespacing=1.45,
        )

        # Section 2: Four critical audit discoveries
        _heading(ax, 0.515, "2. Four audit and schema discoveries")
        discoveries = [
            (
                "Out-of-time forecasting horizon",
                "train-test.csv spans Jan–Oct 2025 while validation.csv spans Nov–Dec 2025. market_index rose to 1.30 in May–Jun\n"
                "before cooling to 0.89–0.96 in Sep–Oct and 0.92–0.93 in Nov–Dec. Random K-fold would leak future market regimes.",
            ),
            (
                "Sign-flipped negative weights and missingness",
                "292 train rows and 145 validation rows had negative weights (down to -47,500 lb). Their abs(weight) mean (31,724 lb)\n"
                "matches valid positive weights (31,415 lb), confirming sign flips. Exact duplicate rows and load_id overlaps are zero.",
            ),
            (
                "8 unseen cities in validation (736 unseen lanes)",
                "train-test.csv has 64 pickup/delivery cities whereas validation.csv has 72. Coordinate-based spatial features\n"
                "(pickup_lat/lon, delivery_lat/lon, Haversine distance, circuity, bearing) are required to generalize to unseen markets.",
            ),
            (
                "December 6-column schema gap",
                "december-chart-inputs.csv omits pickup_lat, pickup_lon, delivery_lat, delivery_lon, market_index, and quote_signal.\n"
                "A dual-schema pipeline builds 45 features for validation.csv and 39 features (with train-derived coords) for December.",
            ),
        ]
        cy = 0.402
        for title_d, body_d in discoveries:
            _panel(ax, 0.06, cy, 0.88, 0.072, facecolor="white", edgecolor=HAIRLINE)
            ax.text(0.078, cy + 0.060, title_d, fontsize=9.0, fontweight="bold", color=INK, va="top")
            ax.text(0.078, cy + 0.038, body_d, fontsize=8.0, color=INK_SEC, va="top", linespacing=1.35)
            cy -= 0.084

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: Data Cleaning, Feature Engineering & Leakage Control
        # ------------------------------------------------------------------
        fig, ax = _new_page(2, "Data cleaning and feature engineering")
        _heading(
            ax,
            0.915,
            "3. Data quality audit and cleaning decisions",
            "Every anomaly identified in scripts/audit_data.py was resolved with train-fitted transformations",
        )

        _editorial_table(
            fig,
            [0.06, 0.64, 0.88, 0.21],
            ["Issue / column", "Observed scope", "Root cause", "Implemented treatment"],
            [
                ["Negative weight", "292 train / 145 val", "Sign-flipped values (abs mean 31,724 lb)", "abs(weight) + weight_was_negative flag"],
                ["Missing weight", "300 train / 165 val", "0.62% train / 1.38% val missing", "Train-fold median by equipment + missing flag"],
                ["Missing market_index", "374 train / 249 val", "0.78% train / 2.08% val missing", "Train-fold median + market_index_missing flag"],
                ["Unseen cities/lanes", "8 cities / 736 lanes", "New markets in Nov–Dec validation.csv", "Spatial lat/lon features + smoothed RPM priors"],
                ["December schema gap", "6 columns omitted", "No lat/lon, market_index, quote_signal", "Dedicated 39-feature December model + city coords"],
                ["Duplicates / IDs", "0 exact / 0 overlap", "Clean TR- and TE- identifiers", "Aligned validation_predictions by load_id"],
            ],
            [0.20, 0.18, 0.30, 0.32],
            font_size=7.9,
        )

        _heading(
            ax,
            0.605,
            "4. Dual-schema feature engineering pipeline",
            "Implemented in src/preprocessing.py and src/feature_engineering.py (45 full features, 39 December features)",
        )

        fe_groups = [
            (
                "Load and distance geometry",
                "• distance, log1p(distance), sqrt(distance)\n"
                "• weight_clean, weight_per_mile, is_heavy_load (>=40k lb)\n"
                "• weight_missing, weight_was_negative indicators",
            ),
            (
                "Spatial and route features",
                "• pickup_lat/lon, delivery_lat/lon (train lookup for Dec)\n"
                "• haversine_miles, circuity_ratio (dist / haversine)\n"
                "• delta_lat/lon, abs_delta_lat/lon, bearing_sin/cos",
            ),
            (
                "Temporal and seasonality",
                "• month, day_of_week, day_of_year, is_weekend\n"
                "• Cyclical encodings: doy_sin, doy_cos, dow_sin, dow_cos\n"
                "• Equipment one-hots: Dry Van, Flatbed, Reefer",
            ),
            (
                "Train-only priors and market signals",
                "• Bayesian-smoothed (m=20) rate_per_mile for lane/city/eq\n"
                "• expected_rate_prior = distance × lane_rpm_enc\n"
                "• Full schema adds market_index, quote_signal & interactions",
            ),
        ]
        for idx, (gtitle, gbody) in enumerate(fe_groups):
            col = idx % 2
            row = idx // 2
            gx = 0.06 + col * 0.45
            gy = 0.388 - row * 0.142
            _panel(ax, gx, gy, 0.43, 0.122, facecolor=SURFACE, edgecolor=HAIRLINE)
            ax.text(gx + 0.016, gy + 0.106, gtitle, fontsize=9.2, fontweight="bold", color=INK, va="top")
            ax.text(gx + 0.016, gy + 0.078, gbody, fontsize=8.0, color=INK_SEC, va="top", linespacing=1.42)

        _panel(ax, 0.06, 0.102, 0.88, 0.102, facecolor=WIN_TINT, edgecolor=HAIRLINE)
        ax.text(0.078, 0.188, "Zero-leakage guarantee", fontsize=9.3, fontweight="bold", color=ACCENT, va="top")
        ax.text(
            0.078,
            0.160,
            "All stateful transformations—imputation medians, city coordinate lookup dictionaries, category frequencies, and smoothed\n"
            "rate-per-mile target statistics—are implemented as scikit-learn transformers fitted strictly on the training portion of each fold.\n"
            "Unseen validation cities fall back to the global/equipment prior without touching validation labels or distributions.",
            fontsize=8.1,
            color=INK_SEC,
            va="top",
            linespacing=1.4,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 3: Exploratory Data Analysis (Visuals Carry the Richness)
        # ------------------------------------------------------------------
        fig, ax = _new_page(3, "Exploratory data analysis")
        _heading(
            ax,
            0.915,
            "5. Exploratory data analysis",
            "Target right-skewness (mean $2,373.98, median $2,030.76, max $25,533.00) and 2025 market_index wave",
        )

        _embed_figure(
            fig,
            [0.06, 0.50, 0.88, 0.31],
            ROOT / "reports" / "figures" / "target_distribution.png",
            "Target (posted_rate), log1p(posted_rate), and rate-per-mile ($/mi) distributions",
            "distance correlates strongly with posted_rate (Pearson r = 0.9085, Spearman ρ = 0.9760); log1p stabilizes right-skewed tail",
        )
        _embed_figure(
            fig,
            [0.06, 0.10, 0.88, 0.33],
            ROOT / "reports" / "figures" / "temporal_trends.png",
            "Daily freight rate, market index, and quote signal trends across 2025",
            "market_index cooled from 1.30 (May–Jun) to 0.89–0.96 (Sep–Oct) and 0.92–0.93 (Nov–Dec), motivating out-of-time validation",
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 4: Validation Strategy & Model Selection Benchmark
        # ------------------------------------------------------------------
        fig, ax = _new_page(4, "Validation and model selection")
        _heading(
            ax,
            0.915,
            "6. Out-of-time temporal validation strategy",
            "3 expanding-window 2-month folds mirroring the Nov–Dec 2025 evaluation horizon (max train_date < min val_date)",
        )

        _editorial_table(
            fig,
            [0.06, 0.72, 0.88, 0.12],
            ["Fold", "Training window", "Validation window (2 months)", "Train rows", "Val rows"],
            [
                ["Fold 1", "2025-01-01 → 2025-04-30", "2025-05-01 → 2025-06-30", "19,110", "9,696"],
                ["Fold 2", "2025-01-01 → 2025-06-30", "2025-07-01 → 2025-08-31", "28,806", "9,671"],
                ["Fold 3 (primary OOT)", "2025-01-01 → 2025-08-31", "2025-09-01 → 2025-10-31", "38,477", "9,523"],
            ],
            [0.20, 0.28, 0.28, 0.12, 0.12],
            highlight_rows={2},
            right_align_cols={3, 4},
            font_size=8.0,
        )

        _heading(
            ax,
            0.675,
            "7. Multi-model benchmark and tuning results",
            "All models evaluated under identical temporal folds and logged to experiments/experiment_log.csv",
        )

        _editorial_table(
            fig,
            [0.06, 0.30, 0.88, 0.31],
            ["Model", "Schema", "Target", "CV mean RMSE", "OOT RMSE", "OOT MAE", "OOT R²"],
            [
                ["HistGBR_log1p (tuned)", "december", "log1p", "$653.46", "$643.03", "$139.46", "0.8225"],
                ["HistGBR_log1p (tuned)", "full", "log1p", "$650.44", "$649.96", "$155.62", "0.8186"],
                ["ElasticNet", "full", "none", "$649.77", "$652.91", "$169.45", "0.8170"],
                ["ExtraTrees", "full", "none", "$666.84", "$661.89", "$150.03", "0.8119"],
                ["HistGBR_rpm", "full", "rpm", "$674.20", "$662.89", "$152.19", "0.8113"],
                ["HistGBR_direct", "full", "none", "$681.36", "$665.89", "$169.13", "0.8096"],
                ["Ridge (alpha=10)", "full", "none", "$694.68", "$667.37", "$216.47", "0.8088"],
                ["RandomForest", "full", "none", "$681.03", "$668.01", "$158.41", "0.8084"],
                ["DummyMedian", "full", "none", "$1,572.59", "$1,569.42", "$1,148.92", "-0.0577"],
            ],
            [0.24, 0.12, 0.10, 0.15, 0.13, 0.13, 0.13],
            highlight_rows={0, 1},
            right_align_cols={3, 4, 5, 6},
            font_size=7.9,
        )

        _panel(ax, 0.06, 0.10, 0.88, 0.142, facecolor=SURFACE, edgecolor=HAIRLINE)
        ax.text(0.078, 0.226, "Final model selection and hyperparameters", fontsize=9.3, fontweight="bold", color=INK, va="top")
        ax.text(
            0.078,
            0.198,
            "• Architecture: HistGradientBoostingRegressor trained on log1p(posted_rate) for full (45 features) and december (39 features).\n"
            "• Tuned hyperparameters: max_iter=600, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5.0.\n"
            "• Regularization effect: Stronger leaf/L2 regularization prevented overfitting to May–Jun market_index spikes and improved\n"
            "  out-of-time generalization across every fold. Both final models were retrained on all 48,000 rows (models/model_*.joblib).",
            fontsize=8.0,
            color=INK_SEC,
            va="top",
            linespacing=1.42,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 5: Residual & Slice Error Diagnostics
        # ------------------------------------------------------------------
        fig, ax = _new_page(5, "Residual and slice diagnostics")
        _heading(
            ax,
            0.915,
            "8. Out-of-time residual and slice error analysis (Fold 3)",
            "Overall OOT Fold 3 (full): RMSE $649.96  ·  MAE $155.62  ·  MedAE $64.94  ·  MAPE 6.55%  ·  R² 0.8186",
        )

        _editorial_table(
            fig,
            [0.06, 0.61, 0.42, 0.22],
            ["Equipment", "Count", "RMSE", "MAE", "R²"],
            [
                ["Dry Van", "5,360", "$666.58", "$140.11", "0.7951"],
                ["Flatbed", "1,770", "$531.70", "$162.81", "0.8770"],
                ["Reefer", "2,393", "$690.50", "$185.04", "0.8191"],
            ],
            [0.24, 0.16, 0.21, 0.21, 0.18],
            right_align_cols={1, 2, 3, 4},
            font_size=7.8,
        )

        _editorial_table(
            fig,
            [0.51, 0.61, 0.43, 0.22],
            ["Distance band", "Count", "RMSE", "MAE", "R²"],
            [
                ["0–300 mi", "780", "$108.11", "$31.84", "0.6703"],
                ["300–800 mi", "3,126", "$278.28", "$78.54", "0.4963"],
                ["800–1500 mi", "2,916", "$632.35", "$156.24", "0.2626"],
                ["1500+ mi", "2,701", "$982.20", "$279.91", "0.3600"],
            ],
            [0.26, 0.15, 0.20, 0.20, 0.19],
            highlight_rows={1},
            right_align_cols={1, 2, 3, 4},
            font_size=7.8,
        )

        _embed_figure(
            fig,
            [0.06, 0.09, 0.88, 0.46],
            ROOT / "reports" / "figures" / "residual_diagnostics.png",
            "OOT Fold 3 diagnostic plots: actual vs predicted, residuals vs distance, distribution, and equipment MAE",
            "Errors are tightest in short/medium hauls (300–800 mi MAE $78.54, covering the 360 mi December lane); tail variance concentrates in 1500+ mi spot spikes",
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 6: Official December 2025 Chart & Conclusion
        # ------------------------------------------------------------------
        fig, ax = _new_page(6, "December forecast and conclusion")
        _heading(
            ax,
            0.915,
            "9. Official December 2025 prediction chart (score.py)",
            "Generated by score.py for Lexington to Fort Wayne (360 mi, Dry Van, 32,000 lb, Dec 1–31, 2025)",
        )

        _embed_figure(
            fig,
            [0.06, 0.48, 0.88, 0.34],
            ROOT / "scorer_results" / "candidate_december.png",
            "scorer_results/candidate_december.png",
            "December daily predictions span $793.15–$815.97 (mean $806.54, median $806.49, ~$2.24/mi), capturing smooth day-of-week variation",
        )

        _heading(ax, 0.415, "10. Final verification, limitations, and next steps")
        _panel(ax, 0.06, 0.235, 0.43, 0.135, facecolor=SURFACE, edgecolor=HAIRLINE)
        ax.text(0.078, 0.354, "Verified deliverables", fontsize=9.3, fontweight="bold", color=ACCENT, va="top")
        ax.text(
            0.078,
            0.326,
            "• validation_predictions.csv: 12,000 rows aligned\n"
            "  by load_id ($211.66–$6,545.72, median $2,030.00).\n"
            "• december-chart-inputs.csv: 31 positive predictions\n"
            "  with untouched backup preserved.\n"
            "• score.py exited 0 and generated official chart.",
            fontsize=8.0,
            color=INK_SEC,
            va="top",
            linespacing=1.4,
        )

        _panel(ax, 0.51, 0.235, 0.43, 0.135, facecolor=SURFACE, edgecolor=HAIRLINE)
        ax.text(0.528, 0.354, "Limitations and next steps", fontsize=9.3, fontweight="bold", color=INK, va="top")
        ax.text(
            0.528,
            0.326,
            "• Long-haul spot spikes (1500+ mi) drive most\n"
            "  of the RMSE tail; quantile/conformal intervals\n"
            "  could quantify rate uncertainty.\n"
            "• Incorporating external diesel/macro indices\n"
            "  would further sharpen multi-month drift.",
            fontsize=8.0,
            color=INK_SEC,
            va="top",
            linespacing=1.4,
        )

        _panel(ax, 0.06, 0.095, 0.88, 0.105, facecolor=WIN_TINT, edgecolor=HAIRLINE)
        ax.text(0.078, 0.184, "Conclusion", fontsize=9.8, fontweight="bold", color=ACCENT, va="top")
        ax.text(
            0.078,
            0.155,
            "By grounding validation in an expanding out-of-time split, resolving sign-flipped weights and unseen-city generalization\n"
            "via spatial features, and addressing the December schema gap with a dedicated 39-feature pipeline, the final\n"
            "HistGradientBoosting (log1p) solution delivers strong out-of-sample accuracy (OOT R² 0.8186, MedAE $64.94) and full reproducibility.",
            fontsize=8.1,
            color=INK_SEC,
            va="top",
            linespacing=1.4,
        )

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
