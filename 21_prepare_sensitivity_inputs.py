#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

AGG_BASE = PROJECT / "3_aggregated_data"
EOBS_AREA = PROJECT / "4_reference_data" / "EOBS_area_mean"
EOBS_HURS = PROJECT / "4_reference_data" / "EOBS_humidity_area_mean"

BIAS_DIR = PROJECT / "6_bias_analysis" / "monthly_climatology"
HURS_BIAS_DIR = PROJECT / "6_bias_analysis" / "hurs_bias"

OUT_DIR = PROJECT / "6_sensitivity_analysis" / "daily_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

START = "1981-01-01"
END = "2010-12-31"

def area_mean_climex_daily(run, variable):
    folder = AGG_BASE / run / variable / "daily"
    files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])

    if len(files) == 0:
        raise FileNotFoundError(
            f"No files found for run={run}, variable={variable}"
        )

    arrays = []
    for f in files:
        ds = xr.open_dataset(f)
        da = ds[variable]
        arrays.append(da)
        ds.close()

    da = xr.concat(arrays, dim="time").sortby("time")
    da = da.sel(time=slice(START, END))

    weights = np.cos(np.deg2rad(da["lat"]))
    spatial_dims = [d for d in da.dims if d != "time"]

    mean_da = da.weighted(weights).mean(dim=spatial_dims, skipna=True)
    df = mean_da.to_dataframe(name=variable).reset_index()
    df["time"] = pd.to_datetime(df["time"].astype(str).str.slice(0, 10))

    return df[["time", variable]]

def load_monthly_corrections():
    tas = pd.read_csv(BIAS_DIR / "monthly_climatology_summary_tas_1981_2010.csv")
    pr = pd.read_csv(BIAS_DIR / "monthly_climatology_summary_pr_1981_2010.csv")
    hurs = pd.read_csv(HURS_BIAS_DIR / "hurs_monthly_climatology_summary_1981_2010.csv")

    tas_corr = dict(zip(tas["month"], tas["bias_ensemble_mean"]))
    pr_factor = dict(zip(pr["month"], pr["eobs"] / pr["climex_ensemble_mean"]))
    hurs_corr = dict(zip(hurs["month"], hurs["bias_ensemble_mean"]))

    return tas_corr, pr_factor, hurs_corr

def prepare_eobs():
    eobs = pd.read_csv(EOBS_AREA / "eobs_sardinia_area_mean_daily_1981_2010_no_leap.csv")
    hu = pd.read_csv(EOBS_HURS / "eobs_sardinia_area_mean_hu_daily_1981_2010.csv")

    eobs["time"] = pd.to_datetime(eobs["time"])
    hu["time"] = pd.to_datetime(hu["time"])

    eobs = eobs[(eobs["time"] >= START) & (eobs["time"] <= END)]
    hu = hu[(hu["time"] >= START) & (hu["time"] <= END)]

    # Unterstützt alte und neue Spaltennamen
    if "tg" in eobs.columns:
        temp_col = "tg"
    else:
        temp_col = "tg_C"

    if "rr" in eobs.columns:
        pr_col = "rr"
    else:
        pr_col = "rr_mm"

    out = eobs[["time", temp_col, pr_col]].rename(columns={
        temp_col: "tas",
        pr_col: "pr",
    })

    out = out.merge(hu[["time", "hu"]], on="time", how="inner")
    out = out.rename(columns={"hu": "hurs"})
    out["dataset"] = "EOBS"
    out["run"] = "reference"
    out["version"] = "reference"

    out.to_csv(OUT_DIR / "sensitivity_daily_eobs_reference_1981_2010.csv", index=False)

def prepare_climex():
    tas_corr, pr_factor, hurs_corr = load_monthly_corrections()

    rows = []

    for run in tqdm(RUNS, desc="Preparing ClimEx daily sensitivity inputs"):
        tas = area_mean_climex_daily(run, "tas")
        pr = area_mean_climex_daily(run, "pr")
        try:
            hurs = area_mean_climex_daily(run, "hurs")
            df = tas.merge(pr, on="time").merge(hurs, on="time")
            has_hurs = True

        except FileNotFoundError:
            print(f"Warning: hurs missing for {run}")
            df = tas.merge(pr, on="time")
            df["hurs"] = np.nan
            has_hurs = False

        df["month"] = df["time"].dt.month

        original = df.copy()
        original["dataset"] = "ClimEx"
        original["run"] = run
        original["version"] = "original"

        corrected = df.copy()
        corrected["tas"] = corrected["tas"] - corrected["month"].map(tas_corr)
        corrected["pr"] = corrected["pr"] * corrected["month"].map(pr_factor)
        corrected["pr"] = corrected["pr"].clip(lower=0)

        # hurs correction is additive in percentage points.
        # Bias = ClimEx - EOBS, therefore corrected = original - bias.
        if has_hurs:
            corrected["hurs"] = corrected["hurs"] - corrected["month"].map(hurs_corr)
            corrected["hurs"] = corrected["hurs"].clip(lower=0, upper=100)
        else:
            corrected["hurs"] = np.nan

        corrected["dataset"] = "ClimEx"
        corrected["run"] = run
        corrected["version"] = "monthly_bias_corrected"

        rows.append(original)
        rows.append(corrected)

    full = pd.concat(rows, ignore_index=True)
    full = full[["time", "dataset", "run", "version", "tas", "pr", "hurs"]]

    full.to_csv(OUT_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv", index=False)

prepare_eobs()
prepare_climex()

print("Done.")
print("Saved:")
print(OUT_DIR / "sensitivity_daily_eobs_reference_1981_2010.csv")
print(OUT_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv")
