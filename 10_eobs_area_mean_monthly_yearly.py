#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

EOBS_DIR = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx/4_reference_data/EOBS_daily")
MASK_FILE = PROJECT / "4_reference_data" / "EOBS_landmask" / "eobs_sardinia_landmask_025deg.nc"

OUT_DIR = PROJECT / "4_reference_data" / "EOBS_area_mean"
LOG_FILE = PROJECT / "8_logs" / "10_eobs_area_mean_monthly_yearly_log.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

EOBS_FILES = {
    "tg": [
        EOBS_DIR / "eobs_tg_0.25deg_1980_1994_v32.0e.nc",
        EOBS_DIR / "eobs_tg_0.25deg_1995_2010_v32.0e.nc",
    ],
    "rr": [
        EOBS_DIR / "eobs_rr_0.25deg_1980_1994_v32.0e.nc",
        EOBS_DIR / "eobs_rr_0.25deg_1995_2010_v32.0e.nc",
    ],
}

def remove_leap_days(ds):
    return ds.sel(time=~((ds["time"].dt.month == 2) & (ds["time"].dt.day == 29)))

def open_and_merge(files, varname):
    datasets = []
    for f in files:
        ds = xr.open_dataset(f)
        if varname not in ds.data_vars:
            raise ValueError(f"{varname} not found in {f}. Available: {list(ds.data_vars)}")
        datasets.append(ds[[varname]])

    ds = xr.concat(datasets, dim="time").sortby("time")
    ds = ds.sel(time=slice("1981-01-01", "2010-12-31"))
    ds = remove_leap_days(ds)
    return ds

def area_mean_sardinia(da, mask):
    lat_name = "latitude" if "latitude" in da.coords else "lat"
    lon_name = "longitude" if "longitude" in da.coords else "lon"

    weights = np.cos(np.deg2rad(da[lat_name]))
    masked = da.where(mask)

    return masked.weighted(weights).mean(dim=(lat_name, lon_name), skipna=True)

mask_ds = xr.open_dataset(MASK_FILE)
mask = mask_ds["eobs_sardinia_landmask"] == 1

daily_vars = {}

with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("E-OBS AREA MEAN MONTHLY YEARLY LOG\n")
    log.write("=" * 60 + "\n\n")
    log.write(f"Mask file: {MASK_FILE}\n")
    log.write(f"Retained E-OBS pixels: {int(mask.sum().values)}\n\n")

    for varname, files in EOBS_FILES.items():
        log.write(f"Processing {varname}\n")
        for f in files:
            log.write(f"  input: {f}\n")

        ds = open_and_merge(files, varname)
        da = ds[varname]

        da_mean = area_mean_sardinia(da, mask)
        da_mean.name = varname

        if varname == "tg":
            da_mean.attrs["units"] = "degC"
            da_mean.attrs["description"] = "E-OBS Sardinia area mean daily mean temperature"
        elif varname == "rr":
            da_mean.attrs["units"] = "mm/day"
            da_mean.attrs["description"] = "E-OBS Sardinia area mean daily precipitation sum"

        daily_vars[varname] = da_mean

        log.write(f"  time start: {str(da_mean.time.values[0])}\n")
        log.write(f"  time end:   {str(da_mean.time.values[-1])}\n")
        log.write(f"  timesteps:  {da_mean.sizes['time']}\n\n")

daily_ds = xr.Dataset(daily_vars)

monthly_ds = xr.Dataset()
monthly_ds["tg"] = daily_ds["tg"].resample(time="MS").mean(skipna=True)
monthly_ds["rr"] = daily_ds["rr"].resample(time="MS").sum(skipna=True)

yearly_ds = xr.Dataset()
yearly_ds["tg"] = daily_ds["tg"].resample(time="YS").mean(skipna=True)
yearly_ds["rr"] = daily_ds["rr"].resample(time="YS").sum(skipna=True)

daily_ds.attrs["note"] = "E-OBS Sardinia area mean, leap days removed, 1981-2010"
monthly_ds.attrs["note"] = "E-OBS Sardinia area mean monthly values, leap days removed, 1981-2010"
yearly_ds.attrs["note"] = "E-OBS Sardinia area mean yearly values, leap days removed, 1981-2010"

daily_nc = OUT_DIR / "eobs_sardinia_area_mean_daily_1981_2010_no_leap.nc"
monthly_nc = OUT_DIR / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.nc"
yearly_nc = OUT_DIR / "eobs_sardinia_area_mean_yearly_1981_2010_no_leap.nc"

daily_csv = OUT_DIR / "eobs_sardinia_area_mean_daily_1981_2010_no_leap.csv"
monthly_csv = OUT_DIR / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.csv"
yearly_csv = OUT_DIR / "eobs_sardinia_area_mean_yearly_1981_2010_no_leap.csv"

daily_ds.to_netcdf(daily_nc)
monthly_ds.to_netcdf(monthly_nc)
yearly_ds.to_netcdf(yearly_nc)

daily_ds.to_dataframe().to_csv(daily_csv)
monthly_ds.to_dataframe().to_csv(monthly_csv)
yearly_ds.to_dataframe().to_csv(yearly_csv)

with open(LOG_FILE, "a", encoding="utf-8") as log:
    log.write("Outputs:\n")
    log.write(f"  {daily_nc}\n")
    log.write(f"  {monthly_nc}\n")
    log.write(f"  {yearly_nc}\n")
    log.write(f"  {daily_csv}\n")
    log.write(f"  {monthly_csv}\n")
    log.write(f"  {yearly_csv}\n")

print("Done.")
print(f"Saved daily:   {daily_nc}")
print(f"Saved monthly: {monthly_nc}")
print(f"Saved yearly:  {yearly_nc}")
print(f"Saved log:     {LOG_FILE}")

mask_ds.close()
