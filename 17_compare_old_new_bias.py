#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

OLD_DIR = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx/4_reference_data/new_bias_ralf")
NEW_BASE = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

OLD_SUMMARY = OLD_DIR / "bias_review_ensemble_summary.csv"
NEW_VALIDATION = NEW_BASE / "6_bias_analysis" / "validation_summary_1981_2010.csv"

NEW_MONTHLY_DIR = NEW_BASE / "6_bias_analysis" / "monthly_climatology"

OUT_DIR = NEW_BASE / "6_bias_analysis" / "bias_old_vs_new_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_YEARLY = OUT_DIR / "old_vs_new_bias_yearly_comparison.csv"
OUT_MONTHLY = OUT_DIR / "old_vs_new_bias_monthly_comparison.csv"

old = pd.read_csv(OLD_SUMMARY)
new_val = pd.read_csv(NEW_VALIDATION)

rows_yearly = []

# Temperature yearly
old_temp = old[(old["variable"] == "temperature") & (old["scale"] == "yearly")].iloc[0]
new_temp = new_val[new_val["variable"] == "Temperature"].iloc[0]

rows_yearly.append({
    "variable": "Temperature",
    "unit": "degC",
    "old_bias": old_temp["ensemble_mean_bias"],
    "new_bias": new_temp["bias"],
    "change_new_minus_old": new_temp["bias"] - old_temp["ensemble_mean_bias"],
    "old_abs_bias": abs(old_temp["ensemble_mean_bias"]),
    "new_abs_bias": abs(new_temp["bias"]),
    "abs_bias_change": abs(new_temp["bias"]) - abs(old_temp["ensemble_mean_bias"]),
    "abs_bias_reduction_percent": (abs(old_temp["ensemble_mean_bias"]) - abs(new_temp["bias"])) / abs(old_temp["ensemble_mean_bias"]) * 100,
    "assessment": "better" if abs(new_temp["bias"]) < abs(old_temp["ensemble_mean_bias"]) else "worse",
})

# Precipitation yearly
old_pr = old[(old["variable"] == "precipitation") & (old["scale"] == "yearly")].iloc[0]
new_pr = new_val[new_val["variable"] == "Precipitation"].iloc[0]

rows_yearly.append({
    "variable": "Precipitation",
    "unit": "mm/year",
    "old_bias": old_pr["ensemble_mean_bias"],
    "new_bias": new_pr["bias"],
    "change_new_minus_old": new_pr["bias"] - old_pr["ensemble_mean_bias"],
    "old_abs_bias": abs(old_pr["ensemble_mean_bias"]),
    "new_abs_bias": abs(new_pr["bias"]),
    "abs_bias_change": abs(new_pr["bias"]) - abs(old_pr["ensemble_mean_bias"]),
    "abs_bias_reduction_percent": (abs(old_pr["ensemble_mean_bias"]) - abs(new_pr["bias"])) / abs(old_pr["ensemble_mean_bias"]) * 100,
    "assessment": "better" if abs(new_pr["bias"]) < abs(old_pr["ensemble_mean_bias"]) else "worse",
})

# Precipitation relative yearly
rows_yearly.append({
    "variable": "Precipitation",
    "unit": "%",
    "old_bias": old_pr["ensemble_mean_relative_bias_percent"],
    "new_bias": new_pr["bias_percent"],
    "change_new_minus_old": new_pr["bias_percent"] - old_pr["ensemble_mean_relative_bias_percent"],
    "old_abs_bias": abs(old_pr["ensemble_mean_relative_bias_percent"]),
    "new_abs_bias": abs(new_pr["bias_percent"]),
    "abs_bias_change": abs(new_pr["bias_percent"]) - abs(old_pr["ensemble_mean_relative_bias_percent"]),
    "abs_bias_reduction_percent": (abs(old_pr["ensemble_mean_relative_bias_percent"]) - abs(new_pr["bias_percent"])) / abs(old_pr["ensemble_mean_relative_bias_percent"]) * 100,
    "assessment": "better" if abs(new_pr["bias_percent"]) < abs(old_pr["ensemble_mean_relative_bias_percent"]) else "worse",
})

yearly = pd.DataFrame(rows_yearly)
yearly.to_csv(OUT_YEARLY, index=False)

# Monthly comparison
rows_monthly = []

mapping = [
    ("temperature", "tas", "Temperature", "degC"),
    ("precipitation", "pr", "Precipitation", "mm/month"),
]

for old_var, new_var, label, unit in mapping:
    new_monthly_file = NEW_MONTHLY_DIR / f"monthly_climatology_summary_{new_var}_1981_2010.csv"
    new_monthly = pd.read_csv(new_monthly_file)

    old_monthly = old[(old["variable"] == old_var) & (old["scale"] == "monthly")].copy()

    for _, old_row in old_monthly.iterrows():
        month = int(float(old_row["month"]))
        new_row = new_monthly[new_monthly["month"] == month].iloc[0]

        old_bias = old_row["ensemble_mean_bias"]
        new_bias = new_row["bias_ensemble_mean"]

        rows_monthly.append({
            "variable": label,
            "month": month,
            "unit": unit,
            "old_bias": old_bias,
            "new_bias": new_bias,
            "change_new_minus_old": new_bias - old_bias,
            "old_abs_bias": abs(old_bias),
            "new_abs_bias": abs(new_bias),
            "abs_bias_change": abs(new_bias) - abs(old_bias),
            "abs_bias_reduction_percent": (abs(old_bias) - abs(new_bias)) / abs(old_bias) * 100 if old_bias != 0 else np.nan,
            "assessment": "better" if abs(new_bias) < abs(old_bias) else "worse",
        })

monthly = pd.DataFrame(rows_monthly)
monthly.to_csv(OUT_MONTHLY, index=False)

print("Done.")
print("\nYearly comparison:")
print(yearly.to_string(index=False))

print("\nSaved:")
print(OUT_YEARLY)
print(OUT_MONTHLY)
