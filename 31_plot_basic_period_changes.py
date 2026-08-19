#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 12:09:25 2026

@author: simonrein
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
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
    / "30_basic_period_changes_ensemble_summary.csv"
)
TABLE_DIR = PROJECT / "7_tables" / "31_basic_period_change_plots"
FIGURE_DIR = PROJECT / "6_figures" / "31_basic_period_change_plots"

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
        "title": "Mean annual temperature",
        "ylabel": "Temperature (°C)",
        "outfile": "tas_period_change_pretty.png",
    },
    "pr": {
        "title": "Annual precipitation",
        "ylabel": "Precipitation (mm/year)",
        "outfile": "pr_period_change_pretty.png",
    },
    "hurs": {
        "title": "Mean relative humidity",
        "ylabel": "Relative humidity (%)",
        "outfile": "hurs_period_change_pretty.png",
    },
}

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

df = pd.read_csv(IN_FILE)
df = df[df["period"].isin(PERIOD_ORDER)].copy()
df["period_order"] = df["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
df = df.sort_values("period_order")


# ---------------------------------------------------------
# Validate completeness
# ---------------------------------------------------------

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

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# ---------------------------------------------------------
# Plot one figure per variable
# ---------------------------------------------------------

for variable, settings in VARIABLE_SETTINGS.items():
    sub = df[df["variable"] == variable].copy().sort_values("period_order")

    x = list(range(len(sub)))
    labels = [PERIOD_LABELS[p] for p in sub["period"]]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.fill_between(
        x,
        sub["ensemble_min"],
        sub["ensemble_max"],
        alpha=0.18,
        label="Ensemble range",
    )

    ax.plot(
        x,
        sub["ensemble_mean"],
        marker="o",
        linewidth=2.5,
        label="Ensemble mean",
    )

    ax.plot(
        x,
        sub["ensemble_median"],
        marker="s",
        linewidth=1.8,
        linestyle="--",
        label="Ensemble median",
    )

    ax.set_title(settings["title"], pad=14)
    ax.set_ylabel(settings["ylabel"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / settings["outfile"], dpi=300)
    fig.savefig(FIGURE_DIR / settings["outfile"].replace(".png", ".pdf"))
    plt.close(fig)

# ---------------------------------------------------------
# Combined delta figure
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5.5))

for variable in ["tas", "pr", "hurs"]:
    sub = df[df["variable"] == variable].copy().sort_values("period_order")

    if variable == "tas":
        y = sub["delta_mean"]
        label = "Temperature change (°C)"
    elif variable == "pr":
        y = sub["delta_percent_mean"]
        label = "Precipitation change (%)"
    else:
        y = sub["delta_mean"]
        label = "Relative humidity change (percentage points)"

    ax.plot(
        range(len(sub)),
        y,
        marker="o",
        linewidth=2.5,
        label=label,
    )

ax.axhline(0, linewidth=1, color="0.6", alpha=0.8)
ax.set_title("Mean climate change relative to 1981–2010", pad=14)
ax.set_xticks(range(len(PERIOD_ORDER)))
ax.set_xticklabels([PERIOD_LABELS[p] for p in PERIOD_ORDER])
ax.set_ylabel("Change")
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True)

fig.tight_layout()
fig.savefig(FIGURE_DIR / "combined_delta_period_change_pretty.png", dpi=300)
fig.savefig(FIGURE_DIR / "combined_delta_period_change_pretty.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Save rounded presentation table
# ---------------------------------------------------------

presentation = df[[
    "variable",
    "period",
    "ensemble_mean",
    "ensemble_min",
    "ensemble_max",
    "delta_mean",
    "delta_min",
    "delta_max",
    "delta_percent_mean",
]].copy()

presentation["period_label"] = presentation["period"].map(PERIOD_LABELS)
presentation = presentation.round(2)

presentation.to_csv(
    TABLE_DIR / "basic_period_changes_presentation_table_pretty.csv",
    index=False,
)

print("\nSaved figures in:")
print(FIGURE_DIR)
print("\nSaved table in:")
print(TABLE_DIR / "basic_period_changes_presentation_table_pretty.csv")