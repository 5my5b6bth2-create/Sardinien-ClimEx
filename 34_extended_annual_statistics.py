#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calculate extended annual ensemble statistics and create summary figures.
"""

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

TABLE_DIR = PROJECT / "7_tables" / "34_extended_annual_statistics"
FIGURE_DIR = PROJECT / "6_figures" / "34_extended_annual_statistics"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_STATS = TABLE_DIR / "34_extended_annual_statistics.csv"
OUT_PRESENTATION = TABLE_DIR / "34_extended_annual_statistics_presentation.csv"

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

VARIABLE_LABELS = {
    "tas": "Temperature",
    "pr": "Precipitation",
    "hurs": "Relative humidity",
}

VARIABLE_UNITS = {
    "tas": "°C",
    "pr": "mm/year",
    "hurs": "%",
}

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 11,
})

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

df["period_order"] = df["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
df["period_label"] = df["period"].map(PERIOD_LABELS)

# ---------------------------------------------------------
# Extended statistics
# ---------------------------------------------------------

rows = []

for variable in ["tas", "pr", "hurs"]:
    for period in PERIOD_ORDER:
        sub = df[(df["variable"] == variable) & (df["period"] == period)].copy()
        values = sub["value"].dropna()

        n = len(values)

        mean = values.mean()
        median = values.median()
        std = values.std(ddof=1)
        variance = values.var(ddof=1)
        minimum = values.min()
        maximum = values.max()
        value_range = maximum - minimum

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        cv_percent = (std / mean) * 100 if mean != 0 else np.nan
        se = std / np.sqrt(n) if n > 0 else np.nan

        if n > 1:
            from scipy.stats import t

            t_critical = t.ppf(0.975, df=n - 1)
            ci95_low = mean - t_critical * se
            ci95_high = mean + t_critical * se
        else:
            ci95_low = np.nan
            ci95_high = np.nan

        skewness = values.skew()
        kurtosis = values.kurtosis()

        rows.append({
            "variable": variable,
            "variable_label": VARIABLE_LABELS[variable],
            "unit": VARIABLE_UNITS[variable],
            "period": period,
            "period_label": PERIOD_LABELS[period],
            "n_runs": n,
            "mean": mean,
            "median": median,
            "std": std,
            "variance": variance,
            "minimum": minimum,
            "maximum": maximum,
            "range": value_range,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "cv_percent": cv_percent,
            "standard_error": se,
            "ci95_low": ci95_low,
            "ci95_high": ci95_high,
            "skewness": skewness,
            "kurtosis": kurtosis,
        })

stats = pd.DataFrame(rows)
stats["period_order"] = stats["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
stats = stats.sort_values(["variable", "period_order"])

stats.to_csv(OUT_STATS, index=False)

# ---------------------------------------------------------
# Presentation table with rounded values
# ---------------------------------------------------------

presentation = stats.copy()

for col in [
    "mean", "median", "std", "variance", "minimum", "maximum",
    "range", "q1", "q3", "iqr", "cv_percent",
    "standard_error", "ci95_low", "ci95_high", "skewness", "kurtosis"
]:
    presentation[col] = presentation[col].round(3)

presentation.to_csv(OUT_PRESENTATION, index=False)

# ---------------------------------------------------------
# Compact figure for meeting: CV and range by period
# ---------------------------------------------------------

for variable in ["tas", "pr", "hurs"]:
    sub = stats[stats["variable"] == variable].copy().sort_values("period_order")

    x = np.arange(len(sub))
    labels = [PERIOD_LABELS[p].replace(" Reference", "\nReference").replace(" Near Future", "\nNear Future").replace(" Mid Future", "\nMid Future").replace(" Far Future", "\nFar Future") for p in sub["period"]]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.bar(
        x,
        sub["cv_percent"],
        color="#0072B2",
        alpha=0.8,
        label="Coefficient of variation",
    )

    ax.set_title(f"Relative ensemble spread: {VARIABLE_LABELS[variable]}", pad=14)
    ax.set_ylabel("Coefficient of variation (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"34_{variable}_coefficient_of_variation.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"34_{variable}_coefficient_of_variation.pdf")
    plt.close(fig)

# ---------------------------------------------------------
# One compact summary plot: CV comparison between variables
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5.5))

for variable in ["tas", "pr", "hurs"]:
    sub = stats[stats["variable"] == variable].copy().sort_values("period_order")

    ax.plot(
        range(len(sub)),
        sub["cv_percent"],
        marker="o",
        linewidth=2.4,
        label=f"{VARIABLE_LABELS[variable]}",
    )

ax.set_title("Relative ensemble spread across variables", pad=14)
ax.set_ylabel("Coefficient of variation (%)")
ax.set_xticks(range(len(PERIOD_ORDER)))
ax.set_xticklabels([PERIOD_LABELS[p].replace(" Reference", "\nReference").replace(" Near Future", "\nNear Future").replace(" Mid Future", "\nMid Future").replace(" Far Future", "\nFar Future") for p in PERIOD_ORDER])
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True)

fig.tight_layout()
fig.savefig(FIGURE_DIR / "34_cv_comparison_variables.png", dpi=300)
fig.savefig(FIGURE_DIR / "34_cv_comparison_variables.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Print compact overview
# ---------------------------------------------------------

print("\nSaved:")
print(OUT_STATS)
print(OUT_PRESENTATION)

print("\nFigures saved in:")
print(FIGURE_DIR)

print("\nTables saved in:")
print(TABLE_DIR)

print("\nCompact overview:")
overview = stats[[
    "variable",
    "period_label",
    "n_runs",
    "mean",
    "std",
    "range",
    "iqr",
    "cv_percent",
    "ci95_low",
    "ci95_high",
]].copy()

print(overview.round(3).to_string(index=False))