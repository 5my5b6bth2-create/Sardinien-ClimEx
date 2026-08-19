#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_DIR = PROJECT / "6_sensitivity_analysis" / "daily_inputs"
OUT_DIR = PROJECT / "6_sensitivity_analysis" / "indices"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EOBS_FILE = IN_DIR / "sensitivity_daily_eobs_reference_1981_2010.csv"
CLIMEX_FILE = IN_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv"

OUT_ALL = OUT_DIR / "sensitivity_indices_all_runs_1981_2010.csv"
OUT_SUMMARY = OUT_DIR / "sensitivity_indices_summary_1981_2010.csv"

WET_DAY_THRESHOLD = 1.0

def max_consecutive_dry_days(pr_values):
    dry = pr_values < WET_DAY_THRESHOLD
    max_run = 0
    current = 0

    for is_dry in dry:
        if is_dry:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0

    return max_run

def calculate_yearly_indices(df):
    rows = []

    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month

    for (dataset, run, version, year), g in df.groupby(["dataset", "run", "version", "year"]):
        pr = g["pr"]
        wet = pr >= WET_DAY_THRESHOLD

        annual_pr = pr.sum()
        wet_day_pr = pr[wet].sum()
        wet_day_count = wet.sum()

        rows.append({
            "dataset": dataset,
            "run": run,
            "version": version,
            "year": year,

            # Precipitation indices
            "PRCPTOT_mm": annual_pr,
            "R10mm_days": (pr >= 10).sum(),
            "R20mm_days": (pr >= 20).sum(),
            "Rx1day_mm": pr.max(),
            "SDII_mm_per_wet_day": wet_day_pr / wet_day_count if wet_day_count > 0 else np.nan,
            "CDD_days": max_consecutive_dry_days(pr.values),

            # Humidity indices
            "HURS_mean_percent": g["hurs"].mean(skipna=True),
            "HURS_JJA_mean_percent": g[g["month"].isin([6, 7, 8])]["hurs"].mean(skipna=True),
        })

    return pd.DataFrame(rows)

print("Loading E-OBS...")
eobs = pd.read_csv(EOBS_FILE)

print("Loading ClimEx...")
climex = pd.read_csv(CLIMEX_FILE)

print("Calculating yearly indices...")
all_data = pd.concat([eobs, climex], ignore_index=True)
indices = calculate_yearly_indices(all_data)

indices.to_csv(OUT_ALL, index=False)

# Ensemble / reference summary over years and runs
summary_rows = []

index_cols = [
    "PRCPTOT_mm",
    "R10mm_days",
    "R20mm_days",
    "Rx1day_mm",
    "SDII_mm_per_wet_day",
    "CDD_days",
    "HURS_mean_percent",
    "HURS_JJA_mean_percent",
]

for index in index_cols:
    # E-OBS reference: mean over years
    eobs_ref = indices[
        (indices["dataset"] == "EOBS") &
        (indices["version"] == "reference")
    ]

    eobs_value = eobs_ref[index].mean()

    for version in ["original", "monthly_bias_corrected"]:
        subset = indices[
            (indices["dataset"] == "ClimEx") &
            (indices["version"] == version)
        ]

        # First mean over years per run, then ensemble mean across runs
        per_run = subset.groupby("run")[index].mean()

        summary_rows.append({
            "index": index,
            "version": version,
            "eobs_reference": eobs_value,
            "climex_ensemble_mean": per_run.mean(),
            "climex_ensemble_min": per_run.min(),
            "climex_ensemble_max": per_run.max(),
            "n_runs": per_run.notna().sum(),
            "bias_vs_eobs": per_run.mean() - eobs_value,
            "absolute_bias_vs_eobs": abs(per_run.mean() - eobs_value),
        })

summary = pd.DataFrame(summary_rows)

# Add improvement: corrected absolute bias compared to original absolute bias
original_bias = summary[summary["version"] == "original"][["index", "absolute_bias_vs_eobs"]]
original_bias = original_bias.rename(columns={"absolute_bias_vs_eobs": "original_absolute_bias"})

summary = summary.merge(original_bias, on="index", how="left")
summary["change_in_absolute_bias"] = summary["absolute_bias_vs_eobs"] - summary["original_absolute_bias"]
summary["bias_reduction_percent"] = (
    (summary["original_absolute_bias"] - summary["absolute_bias_vs_eobs"])
    / summary["original_absolute_bias"]
) * 100

summary.to_csv(OUT_SUMMARY, index=False)

print("\nDone.")
print("Saved:")
print(OUT_ALL)
print(OUT_SUMMARY)

print("\nSummary:")
print(summary.to_string(index=False))
