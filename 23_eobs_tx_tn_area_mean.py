#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import math
import pandas as pd
import xarray as xr

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_DIR = PROJECT / "4_reference_data" / "EOBS_temperature_extremes"
MASK_FILE = PROJECT / "4_reference_data" / "EOBS_landmask" / "eobs_sardinia_landmask_025deg.nc"
OUT_DIR = PROJECT / "4_reference_data" / "EOBS_temperature_extremes_area_mean"

OUT_DIR.mkdir(parents=True, exist_ok=True)

START = "1981-01-01"
END = "2010-12-31"

VARIABLES = {
    "tx": [
        IN_DIR / "tx_ens_mean_0.25deg_reg_1980-1994_v33.0e.nc",
        IN_DIR / "tx_ens_mean_0.25deg_reg_1995-2010_v33.0e.nc",
    ],
    "tn": [
        IN_DIR / "tn_ens_mean_0.25deg_reg_1980-1994_v33.0e.nc",
        IN_DIR / "tn_ens_mean_0.25deg_reg_1995-2010_v33.0e.nc",
    ],
}

mask_ds = xr.open_dataset(MASK_FILE)

if "eobs_sardinia_landmask" in mask_ds.data_vars:
    mask = mask_ds["eobs_sardinia_landmask"] == 1
else:
    mask = list(mask_ds.data_vars.values())[0] == 1

for variable, files in VARIABLES.items():
    print(f"\nProcessing {variable}...")

    datasets = [xr.open_dataset(f) for f in files]
    ds = xr.concat(datasets, dim="time").sortby("time")
    ds = ds.sel(time=slice(START, END))

    if variable in ds.data_vars:
        da = ds[variable]
    else:
        da = ds[list(ds.data_vars)[0]]

    mask_aligned, da = xr.align(mask, da, join="inner")

    weights = xr.DataArray(
        [math.cos(math.radians(lat)) for lat in da["latitude"].values],
        coords={"latitude": da["latitude"]},
        dims=["latitude"]
    )

    da_masked = da.where(mask_aligned)
    area_mean = da_masked.weighted(weights).mean(
        dim=("latitude", "longitude"),
        skipna=True
    )

    out_ds = area_mean.to_dataset(name=variable)
    out_ds[variable].attrs["units"] = "degC"
    out_ds.attrs["note"] = f"E-OBS daily {variable} area mean for Sardinia, landmask-based."

    out_nc = OUT_DIR / f"eobs_sardinia_area_mean_{variable}_daily_1981_2010.nc"
    out_csv = OUT_DIR / f"eobs_sardinia_area_mean_{variable}_daily_1981_2010.csv"

    out_ds.to_netcdf(out_nc)
    out_ds.to_dataframe().reset_index().to_csv(out_csv, index=False)

    for d in datasets:
        d.close()

    print(f"Saved: {out_nc}")
    print(f"Saved: {out_csv}")

mask_ds.close()

print("\nDone.")
print(f"Output folder: {OUT_DIR}")
