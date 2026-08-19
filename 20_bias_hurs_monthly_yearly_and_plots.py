#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

EOBS_DIR = PROJECT / "4_reference_data" / "EOBS_humidity_area_mean"
CLIMEX_DIR = PROJECT / "4_reference_data" / "ClimEx_humidity_area_mean"

OUT_DIR = PROJECT / "6_bias_analysis" / "hurs_bias"
PLOT_DIR = PROJECT / "5_plots" / "bias_analysis"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ============================================================
# Monthly climatology bias
# ============================================================

eobs_m = pd.read_csv(EOBS_DIR / "eobs_sardinia_area_mean_hu_monthly_1981_2010.csv")
climex_m = pd.read_csv(CLIMEX_DIR / "climex_sardinia_area_mean_hurs_monthly_1981_2010.csv")

eobs_m["time"] = pd.to_datetime(eobs_m["time"])
climex_m["time"] = pd.to_datetime(climex_m["time"])

eobs_m["month"] = eobs_m["time"].dt.month
climex_m["month"] = climex_m["time"].dt.month

eobs_clim = (
    eobs_m
    .groupby("month", as_index=False)
    .agg(eobs_hu=("hu", "mean"))
)

member_clim = (
    climex_m[climex_m["run"] != "ensemble_mean"]
    .groupby(["run", "month"], as_index=False)
    .agg(climex_hurs=("hurs", "mean"))
)

member_clim = member_clim.merge(eobs_clim, on="month", how="inner")
member_clim["bias_hurs_percentage_points"] = member_clim["climex_hurs"] - member_clim["eobs_hu"]

summary = (
    member_clim
    .groupby("month", as_index=False)
    .agg(
        eobs_hu=("eobs_hu", "mean"),
        climex_ensemble_mean=("climex_hurs", "mean"),
        climex_min=("climex_hurs", "min"),
        climex_max=("climex_hurs", "max"),
        bias_ensemble_mean=("bias_hurs_percentage_points", "mean"),
        bias_min=("bias_hurs_percentage_points", "min"),
        bias_max=("bias_hurs_percentage_points", "max"),
    )
)

summary["month_label"] = summary["month"].apply(lambda m: MONTH_LABELS[m - 1])

member_out = OUT_DIR / "hurs_monthly_climatology_members_1981_2010.csv"
summary_out = OUT_DIR / "hurs_monthly_climatology_summary_1981_2010.csv"

member_clim.to_csv(member_out, index=False)
summary.to_csv(summary_out, index=False)

# Plot: EOBS vs ClimEx
fig, ax = plt.subplots(figsize=(9, 5))
x = summary["month"]

ax.fill_between(
    x,
    summary["climex_min"],
    summary["climex_max"],
    alpha=0.25,
    hatch="///",
    label="ClimEx ensemble range"
)
ax.plot(x, summary["eobs_hu"], marker="o", label="E-OBS HU")
ax.plot(x, summary["climex_ensemble_mean"], marker="o", label="ClimEx hurs ensemble mean")

ax.set_title("Monthly relative humidity climatology Sardinia (1981–2010)")
ax.set_xlabel("Month")
ax.set_ylabel("Relative humidity (%)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(MONTH_LABELS)
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plot1 = PLOT_DIR / "monthly_climatology_eobs_climex_hurs_1981_2010.png"
plt.savefig(plot1, dpi=300)
plt.close()

# Plot: Bias
fig, ax = plt.subplots(figsize=(9, 5))

ax.fill_between(
    x,
    summary["bias_min"],
    summary["bias_max"],
    alpha=0.25,
    hatch="///",
    label="ClimEx bias range"
)
ax.plot(x, summary["bias_ensemble_mean"], marker="o", label="ClimEx ensemble mean bias")
ax.axhline(0, linewidth=1)

ax.set_title("Monthly relative humidity bias: ClimEx - E-OBS (1981–2010)")
ax.set_xlabel("Month")
ax.set_ylabel("Relative humidity bias (percentage points)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(MONTH_LABELS)
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plot2 = PLOT_DIR / "monthly_bias_climex_minus_eobs_hurs_1981_2010.png"
plt.savefig(plot2, dpi=300)
plt.close()

# ============================================================
# Yearly bias
# ============================================================

eobs_y = pd.read_csv(EOBS_DIR / "eobs_sardinia_area_mean_hu_yearly_1981_2010.csv")
climex_y = pd.read_csv(CLIMEX_DIR / "climex_sardinia_area_mean_hurs_yearly_1981_2010.csv")

eobs_y["time"] = pd.to_datetime(eobs_y["time"])
climex_y["time"] = pd.to_datetime(climex_y["time"])

eobs_y["year"] = eobs_y["time"].dt.year
climex_y["year"] = climex_y["time"].dt.year

eobs_year = eobs_y[["year", "hu"]].rename(columns={"hu": "eobs_hu"})
climex_year = climex_y[climex_y["run"] != "ensemble_mean"][["run", "year", "hurs"]].rename(columns={"hurs": "climex_hurs"})

yearly = climex_year.merge(eobs_year, on="year", how="inner")
yearly["bias_hurs_percentage_points"] = yearly["climex_hurs"] - yearly["eobs_hu"]

yearly_summary = (
    yearly
    .groupby("run", as_index=False)
    .agg(
        eobs_mean=("eobs_hu", "mean"),
        climex_mean=("climex_hurs", "mean"),
        bias_mean=("bias_hurs_percentage_points", "mean"),
    )
)

ensemble_row = {
    "run": "ensemble_mean",
    "eobs_mean": yearly_summary["eobs_mean"].mean(),
    "climex_mean": yearly_summary["climex_mean"].mean(),
    "bias_mean": yearly_summary["bias_mean"].mean(),
}

yearly_summary = pd.concat([yearly_summary, pd.DataFrame([ensemble_row])], ignore_index=True)

yearly_out = OUT_DIR / "hurs_yearly_bias_summary_1981_2010.csv"
yearly_full_out = OUT_DIR / "hurs_yearly_bias_all_runs_1981_2010.csv"

yearly.to_csv(yearly_full_out, index=False)
yearly_summary.to_csv(yearly_out, index=False)

print("Done.")
print("Saved:")
print(member_out)
print(summary_out)
print(yearly_full_out)
print(yearly_out)
print(plot1)
print(plot2)

print("\nEnsemble yearly hurs bias:")
print(yearly_summary[yearly_summary["run"] == "ensemble_mean"].to_string(index=False))
