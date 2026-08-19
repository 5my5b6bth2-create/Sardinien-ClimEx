#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
BIAS_DIR = PROJECT / "6_bias_analysis"

OUT_CSV = BIAS_DIR / "bias_summary_table_1981_2010.csv"

rows = []

for variable in ["tas", "pr"]:
    for timescale in ["monthly", "yearly"]:

        f = BIAS_DIR / f"bias_climex_vs_eobs_{variable}_{timescale}_1981_2010.csv"
        df = pd.read_csv(f)

        for run, group in df.groupby("run"):

            if variable == "tas":
                rows.append({
                    "variable": variable,
                    "timescale": timescale,
                    "run": run,
                    "metric": "mean_bias",
                    "value": group["bias_degC"].mean(),
                    "unit": "degC",
                })

            elif variable == "pr":
                unit_abs = "mm/month" if timescale == "monthly" else "mm/year"

                rows.append({
                    "variable": variable,
                    "timescale": timescale,
                    "run": run,
                    "metric": "mean_absolute_bias",
                    "value": group["bias_mm"].mean(),
                    "unit": unit_abs,
                })

                rows.append({
                    "variable": variable,
                    "timescale": timescale,
                    "run": run,
                    "metric": "mean_relative_bias",
                    "value": group["bias_percent"].mean(),
                    "unit": "%",
                })

summary = pd.DataFrame(rows)
summary.to_csv(OUT_CSV, index=False)

print("Done.")
print(f"Saved: {OUT_CSV}")

print("\nEnsemble mean summary:")
print(
    summary[summary["run"] == "ensemble_mean"]
    .sort_values(["variable", "timescale", "metric"])
    .to_string(index=False)
)
