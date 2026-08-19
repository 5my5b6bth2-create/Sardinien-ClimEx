#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 14:00:04 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

TABLE_DIR = PROJECT / "7_tables" / "33_ensemble_characterization"
FIGURE_DIR = PROJECT / "6_figures" / "33_ensemble_characterization"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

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
    "reference_1981_2010": "1981–2010\nReference",
    "near_2011_2039": "2011–2039\nNear Future",
    "mid_2040_2069": "2040–2069\nMid Future",
    "far_2070_2099": "2070–2099\nFar Future",
}

VARIABLE_SETTINGS = {
    "tas": {
        "ylabel": "Temperature (°C)",
        "title": "Ensemble spread of mean annual temperature",
        "ranking_title": "Ranking of ensemble runs: Far Future temperature",
        "higher_label": "warmest",
        "lower_label": "coldest",
        "unit": "°C",
    },
    "pr": {
        "ylabel": "Precipitation (mm/year)",
        "title": "Ensemble spread of annual precipitation",
        "ranking_title": "Ranking of ensemble runs: Far Future precipitation",
        "higher_label": "wettest",
        "lower_label": "driest",
        "unit": "mm/year",
    },
    "hurs": {
        "ylabel": "Relative humidity (%)",
        "title": "Ensemble spread of mean relative humidity",
        "ranking_title": "Ranking of ensemble runs: Far Future relative humidity",
        "higher_label": "most humid",
        "lower_label": "least humid",
        "unit": "%",
    },
}

COLOR = "#0072B2"

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# ---------------------------------------------------------
# Load annual period means by run
# ---------------------------------------------------------

if not IN_FILE.exists():
    raise FileNotFoundError(f"Input file not found:\n{IN_FILE}")

df = pd.read_csv(IN_FILE)
df = df[df["period"].isin(PERIOD_ORDER)].copy()

expected_pairs = {
    (variable, period)
    for variable in VARIABLE_SETTINGS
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

df["period_order"] = df["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})

# ---------------------------------------------------------
# Descriptive ensemble statistics
# ---------------------------------------------------------

stats = (
    df
    .groupby(["variable", "unit", "period", "start_year", "end_year"], as_index=False)
    .agg(
        n_runs=("value", "count"),
        mean=("value", "mean"),
        median=("value", "median"),
        minimum=("value", "min"),
        maximum=("value", "max"),
        std=("value", "std"),
        variance=("value", "var"),
        q1=("value", lambda x: x.quantile(0.25)),
        q3=("value", lambda x: x.quantile(0.75)),
    )
)

stats["range"] = stats["maximum"] - stats["minimum"]
stats["iqr"] = stats["q3"] - stats["q1"]
stats["cv_percent"] = (stats["std"] / stats["mean"]) * 100
stats["period_order"] = stats["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
stats = stats.sort_values(["variable", "period_order"])

stats.to_csv(TABLE_DIR / "33_ensemble_descriptive_statistics.csv", index=False)

# ---------------------------------------------------------
# Ranking of ensemble members for each variable and period
# ---------------------------------------------------------

ranking_rows = []

for variable in df["variable"].unique():
    for period in PERIOD_ORDER:
        sub = df[(df["variable"] == variable) & (df["period"] == period)].copy()
        sub = sub.sort_values("value")

        sub["rank_low_to_high"] = range(1, len(sub) + 1)
        sub["rank_high_to_low"] = sub["value"].rank(ascending=False, method="first").astype(int)

        ranking_rows.append(sub)

rankings = pd.concat(ranking_rows, ignore_index=True)
rankings.to_csv(TABLE_DIR / "33_ensemble_run_rankings_all_periods.csv", index=False)

# ---------------------------------------------------------
# IQR-based outlier check
# ---------------------------------------------------------

outlier_rows = []

for variable in df["variable"].unique():
    for period in PERIOD_ORDER:
        sub = df[(df["variable"] == variable) & (df["period"] == period)].copy()

        q1 = sub["value"].quantile(0.25)
        q3 = sub["value"].quantile(0.75)
        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        sub["q1"] = q1
        sub["q3"] = q3
        sub["iqr"] = iqr
        sub["lower_outlier_limit"] = lower_limit
        sub["upper_outlier_limit"] = upper_limit
        sub["is_outlier"] = (sub["value"] < lower_limit) | (sub["value"] > upper_limit)

        outlier_rows.append(sub)

outliers = pd.concat(outlier_rows, ignore_index=True)
outliers.to_csv(TABLE_DIR / "33_ensemble_outlier_check_iqr.csv", index=False)

# ---------------------------------------------------------
# Compact extreme-run summary
# ---------------------------------------------------------

extreme_rows = []

for variable, settings in VARIABLE_SETTINGS.items():
    for period in PERIOD_ORDER:
        sub = df[(df["variable"] == variable) & (df["period"] == period)].copy()

        low = sub.loc[sub["value"].idxmin()]
        high = sub.loc[sub["value"].idxmax()]

        extreme_rows.append({
            "variable": variable,
            "period": period,
            "lowest_run": low["run"],
            "lowest_value": low["value"],
            "lowest_label": settings["lower_label"],
            "highest_run": high["run"],
            "highest_value": high["value"],
            "highest_label": settings["higher_label"],
            "unit": settings["unit"],
        })

extreme_summary = pd.DataFrame(extreme_rows)
extreme_summary.to_csv(TABLE_DIR / "33_extreme_runs_summary.csv", index=False)

# ---------------------------------------------------------
# Boxplots per variable
# ---------------------------------------------------------

for variable, settings in VARIABLE_SETTINGS.items():
    sub = df[df["variable"] == variable].copy()

    data = [
        sub[sub["period"] == period]["value"].dropna().values
        for period in PERIOD_ORDER
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.boxplot(
        data,
        labels=[PERIOD_LABELS[p] for p in PERIOD_ORDER],
        showmeans=True,
        patch_artist=True,
        boxprops={"facecolor": "#DDEBF7", "edgecolor": "0.25"},
        medianprops={"color": "0.15", "linewidth": 2},
        meanprops={"marker": "o", "markerfacecolor": COLOR, "markeredgecolor": COLOR},
        whiskerprops={"color": "0.25"},
        capprops={"color": "0.25"},
    )

    ax.set_title(settings["title"], pad=14)
    ax.set_ylabel(settings["ylabel"])
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"33_{variable}_boxplot_periods.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"33_{variable}_boxplot_periods.pdf")
    plt.close(fig)

# ---------------------------------------------------------
# Delta boxplots relative to reference
# ---------------------------------------------------------

for variable, settings in VARIABLE_SETTINGS.items():
    sub = df[
        (df["variable"] == variable) &
        (df["period"] != "reference_1981_2010")
    ].copy()

    data = [
        sub[sub["period"] == period]["delta_absolute"].dropna().values
        for period in PERIOD_ORDER[1:]
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.boxplot(
        data,
        labels=[PERIOD_LABELS[p] for p in PERIOD_ORDER[1:]],
        showmeans=True,
        patch_artist=True,
        boxprops={"facecolor": "#DDEBF7", "edgecolor": "0.25"},
        medianprops={"color": "0.15", "linewidth": 2},
        meanprops={"marker": "o", "markerfacecolor": COLOR, "markeredgecolor": COLOR},
        whiskerprops={"color": "0.25"},
        capprops={"color": "0.25"},
    )

    ax.axhline(0, color="0.6", linewidth=1)
    ax.set_title(f"{settings['title']} change", pad=14)

    if variable == "tas":
        ax.set_ylabel("Change relative to 1981–2010 (°C)")
    elif variable == "hurs":
        ax.set_ylabel("Change relative to 1981–2010 (percentage points)")
    else:
        ax.set_ylabel("Change relative to 1981–2010 (mm/year)")

    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"33_{variable}_delta_boxplot_periods.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"33_{variable}_delta_boxplot_periods.pdf")
    plt.close(fig)

# ---------------------------------------------------------
# Ranked run plots for Far Future
# ---------------------------------------------------------

for variable, settings in VARIABLE_SETTINGS.items():
    sub = df[
        (df["variable"] == variable) &
        (df["period"] == "far_2070_2099")
    ].copy()

    sub = sub.sort_values("value")

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.barh(sub["run"], sub["value"], color=COLOR, alpha=0.85)

    ax.set_title(settings["ranking_title"], pad=14)
    ax.set_xlabel(settings["ylabel"])
    ax.set_ylabel("Run")
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"33_{variable}_far_future_ranked_runs.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"33_{variable}_far_future_ranked_runs.pdf")
    plt.close(fig)

# ---------------------------------------------------------
# Save rounded presentation tables
# ---------------------------------------------------------

stats.round(3).to_csv(
    TABLE_DIR / "33_ensemble_descriptive_statistics_rounded.csv",
    index=False,
)

extreme_summary.round(3).to_csv(
    TABLE_DIR / "33_extreme_runs_summary_rounded.csv",
    index=False,
)

print("\nSaved figures in:")
print(FIGURE_DIR)

print("\nSaved tables in:")
print(TABLE_DIR)

print("\nExtreme runs:")
print(extreme_summary.round(3).to_string(index=False))