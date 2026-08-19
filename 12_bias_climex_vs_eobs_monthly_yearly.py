#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

EOBS_DIR = PROJECT / "4_reference_data" / "EOBS_area_mean"
CLIMEX_DIR = PROJECT / "4_reference_data" / "ClimEx_area_mean"
OUT_DIR = PROJECT / "6_bias_analysis"

OUT_DIR.mkdir(parents=True, exist_ok=True)

RELATIVE_BIAS_MIN_EOBS_MM = 1.0

def add_time_key(df, timescale):
    df["time"] = df["time"].astype(str)
    df["year"] = df["time"].str.slice(0, 4).astype(int)

    if timescale == "monthly":
        df["month"] = df["time"].str.slice(5, 7).astype(int)
        df["key"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)
    else:
        df["key"] = df["year"].astype(str)

    return df

def load_climex(variable, timescale):
    f = CLIMEX_DIR / f"climex_sardinia_area_mean_{variable}_{timescale}_1981_2010.nc"
    ds = xr.open_dataset(f)
    df = ds.to_dataframe().reset_index()
    ds.close()
    return add_time_key(df, timescale)

def load_eobs(timescale):
    f = EOBS_DIR / f"eobs_sardinia_area_mean_{timescale}_1981_2010_no_leap.nc"
    ds = xr.open_dataset(f)
    df = ds.to_dataframe().reset_index()
    ds.close()
    return add_time_key(df, timescale)

def process(variable, timescale):
    climex = load_climex(variable, timescale)
    eobs = load_eobs(timescale)

    if variable == "tas":
        obs_col = "tg"
        merged = climex.merge(eobs[["key", obs_col]], on="key", how="inner")
        merged = merged.rename(columns={variable: "climex", obs_col: "eobs"})
        merged["bias_degC"] = merged["climex"] - merged["eobs"]

    elif variable == "pr":
        obs_col = "rr"
        merged = climex.merge(eobs[["key", obs_col]], on="key", how="inner")
        merged = merged.rename(columns={variable: "climex", obs_col: "eobs"})

        merged["bias_mm"] = merged["climex"] - merged["eobs"]

        merged["bias_percent"] = np.where(
            merged["eobs"] > RELATIVE_BIAS_MIN_EOBS_MM,
            (merged["bias_mm"] / merged["eobs"]) * 100,
            np.nan
        )

    else:
        raise ValueError(variable)

    out_csv = OUT_DIR / f"bias_climex_vs_eobs_{variable}_{timescale}_1981_2010.csv"
    merged.to_csv(out_csv, index=False)

    print(f"{variable} {timescale}: {len(merged)} rows")
    print(f"Saved: {out_csv}")

for variable in ["tas", "pr"]:
    for timescale in ["monthly", "yearly"]:
        process(variable, timescale)

print("Done.")
