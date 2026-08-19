#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 11:38:46 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import re
import traceback
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_BASE = PROJECT / "2_landmasked_data"
OUT_BASE = PROJECT / "3_corrected_data"
LOG_FILE = PROJECT / "8_logs" / "27_apply_monthly_bias_correction_from_landmasked_log.txt"

BIAS_TAS = PROJECT / "6_bias_analysis" / "monthly_climatology" / "monthly_climatology_summary_tas_1981_2010.csv"
BIAS_PR = PROJECT / "6_bias_analysis" / "monthly_climatology" / "monthly_climatology_summary_pr_1981_2010.csv"
BIAS_HURS = PROJECT / "6_bias_analysis" / "hurs_bias" / "hurs_monthly_climatology_summary_1981_2010.csv"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]
BASE_VARIABLES = ["tas", "pr", "hurs"]

SKIP_EXISTING = True

OUT_BASE.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def load_biases():
    tas_df = pd.read_csv(BIAS_TAS)
    pr_df = pd.read_csv(BIAS_PR)
    hurs_df = pd.read_csv(BIAS_HURS)

    tas_bias = dict(zip(tas_df["month"], tas_df["bias_ensemble_mean"]))
    pr_factor = dict(zip(pr_df["month"], pr_df["eobs"] / pr_df["climex_ensemble_mean"]))
    hurs_bias = dict(zip(hurs_df["month"], hurs_df["bias_ensemble_mean"]))

    return tas_bias, pr_factor, hurs_bias


TAS_BIAS, PR_FACTOR, HURS_BIAS = load_biases()


def parse_year_month(path):
    match = re.search(r"_(\d{6})\.nc$", path.name)
    if match:
        ym = match.group(1)
        return int(ym[:4]), int(ym[4:6])

    match = re.search(r"(\d{6})", path.name)
    if match:
        ym = match.group(1)
        return int(ym[:4]), int(ym[4:6])

    return None, None


def get_dataarray(ds, variable):
    if variable in ds.data_vars:
        return ds[variable]

    candidates = [v for v in ds.data_vars if v != "rotated_pole"]
    if not candidates:
        raise ValueError("No usable data variable found.")

    return ds[candidates[0]]


def preprocess_units(da, variable):
    out = da

    if variable == "tas":
        mean_value = float(out.mean(skipna=True).values)
        if mean_value > 100:
            out = out - 273.15
            out.attrs.update(da.attrs)
            out.attrs["units"] = "degC"
            out.attrs["unit_conversion"] = "Kelvin converted to degree Celsius"

    elif variable == "pr":
        units = str(out.attrs.get("units", "")).lower()
        mean_value = float(out.mean(skipna=True).values)

        if ("s-1" in units) or ("kg m-2 s-1" in units) or (mean_value < 0.05):
            out = out * 3600.0
            out.attrs.update(da.attrs)
            out.attrs["units"] = "mm h-1"
            out.attrs["unit_conversion"] = "precipitation flux multiplied by 3600"

    elif variable == "hurs":
        out.attrs.update(da.attrs)
        out.attrs["units"] = "%"

    return out


def correction_by_month(da, mapping):
    months = da["time"].dt.month
    values = [mapping[int(m)] for m in months.values]

    return xr.DataArray(
        values,
        coords={"time": da["time"]},
        dims=["time"],
    )


def apply_bias_correction(da, variable):
    if variable == "tas":
        corrected = da - correction_by_month(da, TAS_BIAS)
        note = "monthly additive correction: corrected = original - monthly tas bias"

    elif variable == "pr":
        corrected = da * correction_by_month(da, PR_FACTOR)
        corrected = corrected.clip(min=0)
        note = "monthly multiplicative correction: corrected = original * monthly pr factor"

    elif variable == "hurs":
        corrected = da - correction_by_month(da, HURS_BIAS)
        corrected = corrected.clip(min=0, max=100)
        note = "monthly additive correction: corrected = original - monthly hurs bias, clipped to 0-100"

    else:
        raise ValueError(f"No correction defined for {variable}")

    corrected.attrs.update(da.attrs)
    corrected.attrs["bias_correction"] = note
    corrected.attrs["bias_correction_reference"] = "E-OBS"
    corrected.attrs["bias_correction_period"] = "1981-2010"

    return corrected


def save_da(da, run, variable, timescale, year, suffix="corrected", month=None):
    if month is None:
        filename = f"{variable}_{run}_{year}_{timescale}_{suffix}.nc"
    else:
        filename = f"{variable}_{run}_{year}{month:02d}_{timescale}_{suffix}.nc"

    out_file = OUT_BASE / run / variable / timescale / filename

    if SKIP_EXISTING and out_file.exists():
        return

    out_file.parent.mkdir(parents=True, exist_ok=True)

    ds_out = da.to_dataset(name=variable)
    ds_out.attrs["source"] = "ClimEx landmasked data"
    ds_out.attrs["processing"] = (
        "Monthly bias correction applied to landmasked subdaily data. "
        "Daily, monthly and yearly values derived from corrected data."
    )
    ds_out.attrs["bias_correction_reference"] = "E-OBS"
    ds_out.attrs["bias_correction_period"] = "1981-2010"

    ds_out.to_netcdf(out_file)


def aggregate_corrected_year(da, variable):
    if variable == "pr":
        mask = da.isel(time=0).notnull()
        daily = da.resample(time="1D").sum(skipna=True).where(mask)
        monthly = daily.resample(time="MS").sum(skipna=True).where(mask)
        yearly = daily.resample(time="YS").sum(skipna=True).where(mask)

    else:
        daily = da.resample(time="1D").mean(skipna=True)
        monthly = daily.resample(time="MS").mean(skipna=True)
        yearly = daily.resample(time="YS").mean(skipna=True)

    for item in [daily, monthly, yearly]:
        item.attrs.update(da.attrs)

    return daily, monthly, yearly


def derive_daily_min_max(da, run, base_variable, year):
    if base_variable == "tas":
        derived = {
            "tasmin": da.resample(time="1D").min(skipna=True),
            "tasmax": da.resample(time="1D").max(skipna=True),
        }

    elif base_variable == "hurs":
        derived = {
            "hursmin": da.resample(time="1D").min(skipna=True).clip(min=0, max=100),
            "hursmax": da.resample(time="1D").max(skipna=True).clip(min=0, max=100),
        }

    else:
        return

    for new_var, daily_da in derived.items():
        monthly_da = daily_da.resample(time="MS").mean(skipna=True)
        yearly_da = daily_da.resample(time="YS").mean(skipna=True)

        for item in [daily_da, monthly_da, yearly_da]:
            item.attrs.update(da.attrs)
            item.attrs["derived_from"] = base_variable
            item.attrs["derived_after_bias_correction"] = "true"

        save_da(daily_da, run, new_var, "daily", year)
        save_da(monthly_da, run, new_var, "monthly", year)
        save_da(yearly_da, run, new_var, "yearly", year)


def process_year(run, variable, year, files):
    arrays = []

    for file in files:
        ds = xr.open_dataset(file, drop_variables=["time_bnds"], use_cftime=True)
        da = get_dataarray(ds, variable)
        da = da.load()
        ds.close()
        arrays.append(da)

    da_year = xr.concat(arrays, dim="time").sortby("time")
    da_year = preprocess_units(da_year, variable)
    corrected = apply_bias_correction(da_year, variable)

    for month in range(1, 13):
        part = corrected.where(corrected["time"].dt.month == month, drop=True)
        if part.sizes.get("time", 0) > 0:
            save_da(part, run, variable, "hourly" if variable == "pr" else "3hourly", year, month=month)

    daily, monthly, yearly = aggregate_corrected_year(corrected, variable)

    save_da(daily, run, variable, "daily", year)
    save_da(monthly, run, variable, "monthly", year)
    save_da(yearly, run, variable, "yearly", year)

    derive_daily_min_max(corrected, run, variable, year)


with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("MONTHLY BIAS CORRECTION FROM LANDMASKED DATA\n")
    log.write("=" * 80 + "\n\n")

    for run in RUNS:
        for variable in BASE_VARIABLES:
            folder = IN_BASE / run / variable

            if not folder.exists():
                msg = f"SKIP missing folder: {run}/{variable}"
                print(msg)
                log.write(msg + "\n")
                continue

            files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])

            if not files:
                msg = f"SKIP no files: {run}/{variable}"
                print(msg)
                log.write(msg + "\n")
                continue

            year_groups = {}

            for file in files:
                year, month = parse_year_month(file)
                if year is None:
                    log.write(f"SKIP no year/month parsed: {file}\n")
                    continue
                year_groups.setdefault(year, []).append(file)

            for year, year_files in tqdm(sorted(year_groups.items()), desc=f"{run}/{variable}"):
                try:
                    process_year(run, variable, year, sorted(year_files))
                except Exception:
                    log.write(f"\nFAILED: {run}/{variable}/{year}\n")
                    log.write(traceback.format_exc())
                    log.write("\n")

print("\nDone.")
print("Corrected data saved in:")
print(OUT_BASE)
print("\nLog:")
print(LOG_FILE)