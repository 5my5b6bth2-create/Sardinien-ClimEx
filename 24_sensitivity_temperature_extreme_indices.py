#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

AGG_BASE = PROJECT / "3_aggregated_data"
EOBS_TXTN = PROJECT / "4_reference_data" / "EOBS_temperature_extremes_area_mean"
BIAS_MONTHLY = PROJECT / "6_bias_analysis" / "monthly_climatology"

OUT_DIR = PROJECT / "6_sensitivity_analysis" / "indices"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ALL = OUT_DIR / "sensitivity_temperature_extreme_indices_all_runs_1981_2010.csv"
OUT_SUMMARY = OUT_DIR / "sensitivity_temperature_extreme_indices_summary_1981_2010.csv"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]
START = "1981-01-01"
END = "2010-12-31"

def area_mean_climex_daily(run, variable):
    folder = AGG_BASE / run / variable / "daily"
    files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])

    if len(files) == 0:
        raise FileNotFoundError(f"No files found for {run}/{variable}")

    arrays = []
    for f in files:
        ds = xr.open_dataset(f)
        arrays.append(ds[variable])
        ds.close()

    da = xr.concat(arrays, dim="time").sortby("time")
    da = da.sel(time=slice(START, END))

    weights = np.cos(np.deg2rad(da["lat"]))
    spatial_dims = [d for d in da.dims if d != "time"]

    mean_da = da.weighted(weights).mean(dim=spatial_dims, skipna=True)

    df = mean_da.to_dataframe(name=variable).reset_index()
    df["time"] = pd.to_datetime(df["time"].astype(str).str.slice(0, 10))

    return df[["time", variable]]

def load_tas_monthly_bias():
    tas = pd.read_csv(BIAS_MONTHLY / "monthly_climatology_summary_tas_1981_2010.csv")
    return dict(zip(tas["month"], tas["bias_ensemble_mean"]))

def load_eobs():
    tx = pd.read_csv(EOBS_TXTN / "eobs_sardinia_area_mean_tx_daily_1981_2010.csv")
    tn = pd.read_csv(EOBS_TXTN / "eobs_sardinia_area_mean_tn_daily_1981_2010.csv")

    tx["time"] = pd.to_datetime(tx["time"])
    tn["time"] = pd.to_datetime(tn["time"])

    df = tx[["time", "tx"]].merge(tn[["time", "tn"]], on="time", how="inner")
    df["dataset"] = "EOBS"
    df["run"] = "reference"
    df["version"] = "reference"

    return df

def load_climex_original_corrected():
    tas_bias = load_tas_monthly_bias()
    rows = []

    for run in tqdm(RUNS, desc="Preparing ClimEx tasmax/tasmin"):
        tx = area_mean_climex_daily(run, "tasmax").rename(columns={"tasmax": "tx"})
        tn = area_mean_climex_daily(run, "tasmin").rename(columns={"tasmin": "tn"})

        df = tx.merge(tn, on="time", how="inner")
        df["month"] = df["time"].dt.month

        original = df.copy()
        original["dataset"] = "ClimEx"
        original["run"] = run
        original["version"] = "original"

        corrected = df.copy()
        corrected["tx"] = corrected["tx"] - corrected["month"].map(tas_bias)
        corrected["tn"] = corrected["tn"] - corrected["month"].map(tas_bias)
        corrected["dataset"] = "ClimEx"
        corrected["run"] = run
        corrected["version"] = "monthly_bias_corrected"

        rows.append(original)
        rows.append(corrected)

    return pd.concat(rows, ignore_index=True)

def calculate_yearly_indices(df):
    rows = []

    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year

    for (dataset, run, version, year), g in df.groupby(["dataset", "run", "version", "year"]):
        rows.append({
            "dataset": dataset,
            "run": run,
            "version": version,
            "year": year,

            "TX25_days": (g["tx"] > 25).sum(),
            "TX30_days": (g["tx"] > 30).sum(),
            "TX95_degC": g["tx"].quantile(0.95),
            "TX99_degC": g["tx"].quantile(0.99),

            "TN20_days": (g["tn"] > 20).sum(),
            "TN95_degC": g["tn"].quantile(0.95),
            "TN99_degC": g["tn"].quantile(0.99),
        })

    return pd.DataFrame(rows)

print("Loading E-OBS tx/tn...")
eobs = load_eobs()

print("Loading ClimEx tx/tn original and corrected...")
climex = load_climex_original_corrected()

print("Calculating temperature extreme indices...")
all_data = pd.concat([eobs, climex], ignore_index=True)
indices = calculate_yearly_indices(all_data)
indices.to_csv(OUT_ALL, index=False)

index_cols = [
    "TX25_days",
    "TX30_days",
    "TX95_degC",
    "TX99_degC",
    "TN20_days",
    "TN95_degC",
    "TN99_degC",
]

summary_rows = []

for index in index_cols:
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
