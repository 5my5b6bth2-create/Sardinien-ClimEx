#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

BIAS_DIR = PROJECT / "6_bias_analysis"
PLOT_DIR = PROJECT / "5_plots" / "bias_analysis"
OUT_DIR = BIAS_DIR / "monthly_climatology"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def process(variable):
    in_csv = BIAS_DIR / f"bias_climex_vs_eobs_{variable}_monthly_1981_2010.csv"
    df = pd.read_csv(in_csv)

    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month

    if variable == "tas":
        bias_col = "bias_degC"
        unit = "°C"
        ylabel = "Temperature (°C)"
        bias_ylabel = "Temperature bias (°C)"
        title_main = "Monthly temperature climatology Sardinia (1981–2010)"
        title_bias = "Monthly temperature bias ClimEx - E-OBS (1981–2010)"
    else:
        bias_col = "bias_mm"
        unit = "mm/month"
        ylabel = "Precipitation (mm/month)"
        bias_ylabel = "Precipitation bias (mm/month)"
        title_main = "Monthly precipitation climatology Sardinia (1981–2010)"
        title_bias = "Monthly precipitation bias ClimEx - E-OBS (1981–2010)"

    # Member climatology: mean over all years for each calendar month and run
    member_clim = (
        df[df["run"] != "ensemble_mean"]
        .groupby(["run", "month"], as_index=False)
        .agg(
            climex=("climex", "mean"),
            eobs=("eobs", "mean"),
            bias=(bias_col, "mean")
        )
    )

    # Ensemble summary per calendar month
    summary = (
        member_clim
        .groupby("month", as_index=False)
        .agg(
            eobs=("eobs", "mean"),
            climex_ensemble_mean=("climex", "mean"),
            climex_min=("climex", "min"),
            climex_max=("climex", "max"),
            bias_ensemble_mean=("bias", "mean"),
            bias_min=("bias", "min"),
            bias_max=("bias", "max")
        )
    )

    summary["month_label"] = summary["month"].apply(lambda m: MONTH_LABELS[m - 1])

    out_member = OUT_DIR / f"monthly_climatology_members_{variable}_1981_2010.csv"
    out_summary = OUT_DIR / f"monthly_climatology_summary_{variable}_1981_2010.csv"

    member_clim.to_csv(out_member, index=False)
    summary.to_csv(out_summary, index=False)

    # Plot 1: EOBS vs ClimEx Ensemble Mean with ensemble range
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

    ax.plot(x, summary["eobs"], marker="o", label="E-OBS")
    ax.plot(x, summary["climex_ensemble_mean"], marker="o", label="ClimEx ensemble mean")

    ax.set_title(title_main)
    ax.set_xlabel("Month")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_plot_main = PLOT_DIR / f"monthly_climatology_eobs_climex_{variable}_1981_2010.png"
    plt.savefig(out_plot_main, dpi=300)
    plt.close()

    # Plot 2: Bias with ensemble range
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

    ax.set_title(title_bias)
    ax.set_xlabel("Month")
    ax.set_ylabel(bias_ylabel)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_plot_bias = PLOT_DIR / f"monthly_bias_climex_minus_eobs_{variable}_1981_2010.png"
    plt.savefig(out_plot_bias, dpi=300)
    plt.close()

    print(f"Saved: {out_member}")
    print(f"Saved: {out_summary}")
    print(f"Saved: {out_plot_main}")
    print(f"Saved: {out_plot_bias}")

for variable in ["tas", "pr"]:
    process(variable)

print("Done.")
