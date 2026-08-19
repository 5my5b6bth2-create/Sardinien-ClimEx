#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import xarray as xr

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_DIR = PROJECT / "4_reference_data" / "EOBS_humidity_daily"
MASK_FILE = PROJECT / "4_reference_data" / "EOBS_landmask" / "eobs_sardinia_landmask_025deg.nc"
OUT_DIR = PROJECT / "4_reference_data" / "EOBS_humidity_area_mean"

OUT_DIR.mkdir(parents=True, exist_ok=True)

START = "1981-01-01"
END = "2010-12-31"

files = [
    IN_DIR / "hu_ens_mean_0.25deg_reg_1980-1994_v33.0e.nc",
    IN_DIR / "hu_ens_mean_0.25deg_reg_1995-2010_v33.0e.nc",
]

print("Opening E-OBS humidity files...")
datasets = [xr.open_dataset(f) for f in files]
ds = xr.concat(datasets, dim="time").sortby("time")

print(ds)

# Variable name is usually 'hu'. If not, take the first data variable.
if "hu" in ds.data_vars:
    var = "hu"
else:
    var = list(ds.data_vars)[0]

print(f"Using variable: {var}")

ds = ds.sel(time=slice(START, END))

print("Opening Sardinia E-OBS landmask...")
mask_ds = xr.open_dataset(MASK_FILE)

if "eobs_sardinia_landmask" in mask_ds.data_vars:
    mask = mask_ds["eobs_sardinia_landmask"] == 1
else:
    mask = list(mask_ds.data_vars.values())[0] == 1

# Align mask and humidity grid
mask, hu = xr.align(mask, ds[var], join="inner")

# Area weights by latitude
weights = xr.DataArray(
    data=pd.Series(hu["latitude"].values).apply(lambda x: __import__("math").cos(__import__("math").radians(x))).values,
    coords={"latitude": hu["latitude"]},
    dims=["latitude"]
)

print("Computing Sardinia area mean daily humidity...")
hu_masked = hu.where(mask)
hu_daily = hu_masked.weighted(weights).mean(dim=("latitude", "longitude"), skipna=True)

daily_ds = hu_daily.to_dataset(name="hu")
daily_ds["hu"].attrs["units"] = "%"
daily_ds.attrs["note"] = "E-OBS daily mean relative humidity area mean for Sardinia, landmask-based."

print("Computing monthly and yearly means...")
monthly_ds = daily_ds.resample(time="MS").mean(skipna=True)
yearly_ds = daily_ds.resample(time="YS").mean(skipna=True)

# Save NetCDF
daily_nc = OUT_DIR / "eobs_sardinia_area_mean_hu_daily_1981_2010.nc"
monthly_nc = OUT_DIR / "eobs_sardinia_area_mean_hu_monthly_1981_2010.nc"
yearly_nc = OUT_DIR / "eobs_sardinia_area_mean_hu_yearly_1981_2010.nc"

daily_ds.to_netcdf(daily_nc)
monthly_ds.to_netcdf(monthly_nc)
yearly_ds.to_netcdf(yearly_nc)

# Save CSV
daily_csv = OUT_DIR / "eobs_sardinia_area_mean_hu_daily_1981_2010.csv"
monthly_csv = OUT_DIR / "eobs_sardinia_area_mean_hu_monthly_1981_2010.csv"
yearly_csv = OUT_DIR / "eobs_sardinia_area_mean_hu_yearly_1981_2010.csv"

daily_ds.to_dataframe().reset_index().to_csv(daily_csv, index=False)
monthly_ds.to_dataframe().reset_index().to_csv(monthly_csv, index=False)
yearly_ds.to_dataframe().reset_index().to_csv(yearly_csv, index=False)

for d in datasets:
    d.close()
mask_ds.close()

print("\nDone.")
print("Saved:")
print(daily_csv)
print(monthly_csv)
print(yearly_csv)
