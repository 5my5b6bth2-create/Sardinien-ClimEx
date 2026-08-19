#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Scatterplot and correlation analysis for annual ensemble means.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr, linregress

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_FILE = (
    PROJECT
    / "7_tables"
    / "30_basic_period_changes"
    / "30_basic_period_changes_by_run.csv"
)

TABLE_DIR = PROJECT / "7_tables" / "35_scatterplot_correlation_analysis"
FIGURE_DIR = PROJECT / "6_figures" / "35_scatterplot_correlation_analysis"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_CORR = TABLE_DIR / "35_correlation_statistics.csv"
OUT_CORR_ROUNDED = TABLE_DIR / "35_correlation_statistics_rounded.csv"

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

PERIOD_ORDER = [
    "reference_1981_2010",
    "near_2011_2039",
    "mid_2040_2069",
    "far_2070_2099",
]

PERIOD_LABELS = {
    "reference_1981_2010": "1981–2010 Reference",
    "near_2011_2039": "2011–2039 Near Future",
    "mid_2040_2069": "2040–2069 Mid Future",
    "far_2070_2099": "2070–2099 Far Future",
}

VAR_LABELS = {
    "tas": "Temperature",
    "pr": "Precipitation",
    "hurs": "Relative humidity",
}

VAR_UNITS = {
    "tas": "°C",
    "pr": "mm/year",
    "hurs": "%",
}

PAIRS = [
    ("tas", "pr"),
    ("tas", "hurs"),
    ("pr", "hurs"),
]

PAIR_NAMES = {
    ("tas", "pr"): "temperature_vs_precipitation",
    ("tas", "hurs"): "temperature_vs_relative_humidity",
    ("pr", "hurs"): "precipitation_vs_relative_humidity",
}

PAIR_TITLES = {
    ("tas", "pr"): "Temperature vs precipitation",
    ("tas", "hurs"): "Temperature vs relative humidity",
    ("pr", "hurs"): "Precipitation vs relative humidity",
}

POINT_COLOR = "#0072B2"
LINE_COLOR = "#D55E00"

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def significance_label(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def strength_label(r):
    ar = abs(r)
    if ar >= 0.8:
        return "very strong"
    if ar >= 0.6:
        return "strong"
    if ar >= 0.4:
        return "moderate"
    if ar >= 0.2:
        return "weak"
    return "very weak"


def prepare_period_table(df, period):
    sub = df[df["period"] == period].copy()

    wide = (
        sub
        .pivot_table(index="run", columns="variable", values="value")
        .reset_index()
    )

    return wide


def calculate_correlation(wide, xvar, yvar, period):
    sub = wide[["run", xvar, yvar]].dropna().copy()
    n = len(sub)

    if n < 3:
        return None

    x = sub[xvar].values
    y = sub[yvar].values

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_r, spearman_p = spearmanr(x, y)

    reg = linregress(x, y)

    return {
        "period": period,
        "period_label": PERIOD_LABELS[period],
        "x_variable": xvar,
        "y_variable": yvar,
        "x_label": VAR_LABELS[xvar],
        "y_label": VAR_LABELS[yvar],
        "x_unit": VAR_UNITS[xvar],
        "y_unit": VAR_UNITS[yvar],
        "n_runs": n,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "pearson_r2": pearson_r ** 2,
        "pearson_strength": strength_label(pearson_r),
        "pearson_significance": significance_label(pearson_p),
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "slope": reg.slope,
        "intercept": reg.intercept,
        "regression_p": reg.pvalue,
        "regression_r2": reg.rvalue ** 2,
        "std_err_slope": reg.stderr,
    }


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

if not IN_FILE.exists():
    raise FileNotFoundError(f"Input file not found:\n{IN_FILE}")

df = pd.read_csv(IN_FILE)

df = df[
    df["period"].isin(PERIOD_ORDER)
    & df["variable"].isin(["tas", "pr", "hurs"])
].copy()

expected_pairs = {
    (variable, period)
    for variable in ["tas", "pr", "hurs"]
    for period in PERIOD_ORDER
}
available_pairs = set(zip(df["variable"], df["period"]))
missing_pairs = sorted(expected_pairs - available_pairs)

if missing_pairs:
    missing_text = "\n".join(
        f"  - {variable}: {period}"
        for variable, period in missing_pairs
    )
    raise ValueError(
        "Input data are incomplete. Missing variable-period combinations:\n"
        + missing_text
    )

# ---------------------------------------------------------
# Calculate correlations
# ---------------------------------------------------------

correlation_rows = []

for period in PERIOD_ORDER:
    wide = prepare_period_table(df, period)

    for xvar, yvar in PAIRS:
        result = calculate_correlation(wide, xvar, yvar, period)

        if result is not None:
            correlation_rows.append(result)

corr = pd.DataFrame(correlation_rows)
corr["period_order"] = corr["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
corr.to_csv(OUT_CORR, index=False)
corr.round(4).to_csv(OUT_CORR_ROUNDED, index=False)

# ---------------------------------------------------------
# Plot individual scatterplots
# ---------------------------------------------------------

for period in PERIOD_ORDER:
    wide = prepare_period_table(df, period)

    for xvar, yvar in PAIRS:
        sub = wide[["run", xvar, yvar]].dropna().copy()

        if len(sub) < 3:
            continue

        result = corr[
            (corr["period"] == period) &
            (corr["x_variable"] == xvar) &
            (corr["y_variable"] == yvar)
        ].iloc[0]

        x = sub[xvar].values
        y = sub[yvar].values

        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = result["intercept"] + result["slope"] * x_line

        fig, ax = plt.subplots(figsize=(7.5, 5.5))

        ax.scatter(
            x,
            y,
            s=55,
            color=POINT_COLOR,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
            label="Ensemble runs",
        )

        ax.plot(
            x_line,
            y_line,
            color=LINE_COLOR,
            linewidth=2,
            label="Linear regression",
        )

        # Add run labels next to points
        for _, row in sub.iterrows():
            ax.annotate(
                row["run"],
                (row[xvar], row[yvar]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=8,
                alpha=0.75,
            )

        ax.set_title(f"{PAIR_TITLES[(xvar, yvar)]}\n{PERIOD_LABELS[period]}", pad=12)
        ax.set_xlabel(f"{VAR_LABELS[xvar]} ({VAR_UNITS[xvar]})")
        ax.set_ylabel(f"{VAR_LABELS[yvar]} ({VAR_UNITS[yvar]})")

        text = (
            f"Pearson r = {result['pearson_r']:.2f} "
            f"({result['pearson_significance']})\n"
            f"R² = {result['pearson_r2']:.2f}, p = {result['pearson_p']:.3g}"
        )

        ax.text(
            0.03,
            0.97,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.9),
        )

        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, loc="best")

        fig.tight_layout()

        out_name = f"35_{PAIR_NAMES[(xvar, yvar)]}_{period}.png"
        fig.savefig(FIGURE_DIR / out_name, dpi=300)
        fig.savefig(FIGURE_DIR / out_name.replace(".png", ".pdf"))
        plt.close(fig)

# ---------------------------------------------------------
# Plot multi-panel overview per variable pair
# ---------------------------------------------------------

for xvar, yvar in PAIRS:
    fig, axes = plt.subplots(1, len(PERIOD_ORDER), figsize=(18, 4.5), sharey=False)

    for ax, period in zip(axes, PERIOD_ORDER):
        wide = prepare_period_table(df, period)
        sub = wide[["run", xvar, yvar]].dropna().copy()

        if len(sub) < 3:
            ax.set_title(PERIOD_LABELS[period])
            ax.axis("off")
            continue

        result = corr[
            (corr["period"] == period) &
            (corr["x_variable"] == xvar) &
            (corr["y_variable"] == yvar)
        ].iloc[0]

        x = sub[xvar].values
        y = sub[yvar].values

        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = result["intercept"] + result["slope"] * x_line

        ax.scatter(
            x,
            y,
            s=45,
            color=POINT_COLOR,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.7,
        )

        ax.plot(
            x_line,
            y_line,
            color=LINE_COLOR,
            linewidth=1.8,
        )

        ax.set_title(PERIOD_LABELS[period], fontsize=11)
        ax.set_xlabel(f"{VAR_LABELS[xvar]} ({VAR_UNITS[xvar]})", fontsize=10)

        if ax == axes[0]:
            ax.set_ylabel(f"{VAR_LABELS[yvar]} ({VAR_UNITS[yvar]})", fontsize=10)

        ax.text(
            0.04,
            0.96,
            f"r={result['pearson_r']:.2f}\nR²={result['pearson_r2']:.2f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.8", alpha=0.9),
        )

        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(PAIR_TITLES[(xvar, yvar)], fontsize=18, y=1.05)
    fig.tight_layout()

    out_name = f"35_overview_{PAIR_NAMES[(xvar, yvar)]}.png"
    fig.savefig(FIGURE_DIR / out_name, dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / out_name.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------
# Create compact text summary
# ---------------------------------------------------------

summary_file = TABLE_DIR / "35_correlation_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:
    f.write("Scatterplot and correlation analysis\n")
    f.write("=" * 80 + "\n\n")

    for xvar, yvar in PAIRS:
        f.write(f"{PAIR_TITLES[(xvar, yvar)]}\n")
        f.write("-" * 80 + "\n")

        subcorr = corr[
            (corr["x_variable"] == xvar) &
            (corr["y_variable"] == yvar)
        ].sort_values("period_order")

        for _, row in subcorr.iterrows():
            f.write(
                f"{row['period_label']}: "
                f"Pearson r={row['pearson_r']:.3f}, "
                f"R²={row['pearson_r2']:.3f}, "
                f"p={row['pearson_p']:.4g}, "
                f"slope={row['slope']:.3f} {row['y_unit']} per {row['x_unit']} "
                f"({row['pearson_strength']}, {row['pearson_significance']})\n"
            )

        f.write("\n")

# ---------------------------------------------------------
# Print output
# ---------------------------------------------------------

print("\nSaved:")
print(OUT_CORR)
print(OUT_CORR_ROUNDED)
print(summary_file)

print("\nFigures saved in:")
print(FIGURE_DIR)

print("\nTables saved in:")
print(TABLE_DIR)

print("\nCorrelation overview:")
print(
    corr[[
        "period_label",
        "x_label",
        "y_label",
        "n_runs",
        "pearson_r",
        "pearson_r2",
        "pearson_p",
        "spearman_r",
        "slope",
        "pearson_strength",
        "pearson_significance",
    ]]
    .round(3)
    .to_string(index=False)
)