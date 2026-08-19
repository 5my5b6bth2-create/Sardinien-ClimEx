#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

INDICES_DIR = PROJECT / "6_sensitivity_analysis" / "indices"
DAILY_DIR = PROJECT / "6_sensitivity_analysis" / "daily_inputs"
OUT_DIR = PROJECT / "6_sensitivity_analysis" / "diagnostics_problem_indices"

OUT_DIR.mkdir(parents=True, exist_ok=True)

PRECIP_ALL = INDICES_DIR / "sensitivity_indices_all_runs_1981_2010.csv"
TEMP_ALL = INDICES_DIR / "sensitivity_temperature_extreme_indices_all_runs_1981_2010.csv"
DAILY_CLIMEX = DAILY_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv"

OUT_RUN = OUT_DIR / "problem_indices_per_run_original_vs_corrected.csv"
OUT_SUMMARY = OUT_DIR / "problem_indices_diagnostic_summary.csv"
OUT_CDD_CROSS = OUT_DIR / "cdd_threshold_crossing_diagnostics.csv"

PROBLEM_INDICES = [
    ("Rx1day_mm", "precipitation"),
    ("CDD_days", "precipitation"),
    ("TN20_days", "temperature"),
]

def compare_per_run(df, index_col):
    subset = df[df["dataset"] == "ClimEx"].copy()

    per_run = (
        subset
        .groupby(["run", "version"], as_index=False)[index_col]
        .mean()
    )

    wide = per_run.pivot(index="run", columns="version", values=index_col).reset_index()
    wide["index"] = index_col
    wide["corrected_minus_original"] = wide["monthly_bias_corrected"] - wide["original"]
    wide["abs_change"] = wide["corrected_minus_original"].abs()

    return wide[["index", "run", "original", "monthly_bias_corrected",
                 "corrected_minus_original", "abs_change"]]

def summarize_diagnostic(wide):
    original = wide["original"]
    corrected = wide["monthly_bias_corrected"]
    change = wide["corrected_minus_original"]

    return {
        "index": wide["index"].iloc[0],
        "original_mean": original.mean(),
        "corrected_mean": corrected.mean(),
        "mean_change": change.mean(),
        "median_change": change.median(),
        "min_change": change.min(),
        "max_change": change.max(),
        "std_change": change.std(),
        "runs_increased": int((change > 0).sum()),
        "runs_decreased": int((change < 0).sum()),
        "runs_unchanged": int((change == 0).sum()),
        "original_min": original.min(),
        "original_median": original.median(),
        "original_max": original.max(),
        "corrected_min": corrected.min(),
        "corrected_median": corrected.median(),
        "corrected_max": corrected.max(),
    }

print("Loading yearly index tables...")
precip = pd.read_csv(PRECIP_ALL)
temp = pd.read_csv(TEMP_ALL)

all_run_rows = []
summary_rows = []

for index_col, source in PROBLEM_INDICES:
    source_df = precip if source == "precipitation" else temp

    wide = compare_per_run(source_df, index_col)
    all_run_rows.append(wide)
    summary_rows.append(summarize_diagnostic(wide))

run_table = pd.concat(all_run_rows, ignore_index=True)
summary = pd.DataFrame(summary_rows)

run_table.to_csv(OUT_RUN, index=False)
summary.to_csv(OUT_SUMMARY, index=False)

print("Analyzing CDD 1-mm threshold crossings...")
daily = pd.read_csv(DAILY_CLIMEX, usecols=["time", "run", "version", "pr"])
daily["time"] = pd.to_datetime(daily["time"])
daily["year"] = daily["time"].dt.year

original = daily[daily["version"] == "original"].copy()
corrected = daily[daily["version"] == "monthly_bias_corrected"].copy()

merged = original.merge(
    corrected,
    on=["time", "run", "year"],
    suffixes=("_original", "_corrected")
)

merged["wet_to_dry"] = (merged["pr_original"] >= 1.0) & (merged["pr_corrected"] < 1.0)
merged["dry_to_wet"] = (merged["pr_original"] < 1.0) & (merged["pr_corrected"] >= 1.0)

cross = (
    merged
    .groupby(["run", "year"], as_index=False)
    .agg(
        wet_to_dry_days=("wet_to_dry", "sum"),
        dry_to_wet_days=("dry_to_wet", "sum"),
        mean_pr_original=("pr_original", "mean"),
        mean_pr_corrected=("pr_corrected", "mean"),
    )
)

cdd = precip[
    (precip["dataset"] == "ClimEx") &
    (precip["version"].isin(["original", "monthly_bias_corrected"]))
][["run", "version", "year", "CDD_days"]]

cdd_wide = cdd.pivot(index=["run", "year"], columns="version", values="CDD_days").reset_index()
cdd_wide["CDD_change"] = cdd_wide["monthly_bias_corrected"] - cdd_wide["original"]

cross = cross.merge(cdd_wide, on=["run", "year"], how="left")
cross.to_csv(OUT_CDD_CROSS, index=False)

print("\nDone.")
print("Saved:")
print(OUT_RUN)
print(OUT_SUMMARY)
print(OUT_CDD_CROSS)

print("\nDiagnostic summary:")
print(summary.round(3).to_string(index=False))

print("\nLargest changes per index:")
for index in run_table["index"].unique():
    s = run_table[run_table["index"] == index].copy()
    s = s.sort_values("abs_change", ascending=False).head(8)
    print("\n", index)
    print(s.round(3).to_string(index=False))
