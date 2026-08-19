#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 10:57:17 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

IN_BASE = PROJECT / "3_aggregated_data"
OUT_BASE = PROJECT / "3_corrected_data"
LOG_FILE = PROJECT / "8_logs" / "27_apply_monthly_bias_correction_log.txt"

BIAS_TAS = PROJECT / "6_bias_analysis/monthly_climatology/monthly_climatology_summary_tas_1981_2010.csv"
BIAS_PR = PROJECT / "6_bias_analysis/monthly_climatology/monthly_climatology_summary_pr_1981_2010.csv"
BIAS_HURS = PROJECT / "6_bias_analysis/hurs_bias/hurs_monthly_climatology_summary_1981_2010.csv"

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


def find_finest_timescale(run, variable):
    for timescale in ["hourly", "daily"]:
        folder = IN_BASE / run / variable / timescale
        if folder.exists():
            files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])
            if files:
                return timescale, files
    return None, []


def year_from_filename(path):
    for part in path.stem.split("_"):
        if part.isdigit() and len(part) == 4:
            return int(part)
    return None


def get_dataarray(ds, variable):
    if variable in ds.data_vars:
        return ds[variable]

    candidates = [v for v in ds.data_vars if v != "rotated_pole"]
    if not candidates:
        raise ValueError("No usable data variable found.")
    return ds[candidates[0]]


def correction_by_month(da, mapping):
    months = da["time"].dt.month
    values = [mapping[int(m)] for m in months.values]

    return xr.DataArray(
        values,
        coords={"time": da["time"]},
        dims=["time"],
    )


def apply_correction(da, variable):
    if variable == "tas":
        corrected = da - correction_by_month(da, TAS_BIAS)
        correction_note = "monthly additive correction: corrected = original - tas monthly bias"

    elif variable == "pr":
        corrected = da * correction_by_month(da, PR_FACTOR)
        corrected = corrected.clip(min=0)
        correction_note = "monthly multiplicative correction: corrected = original * pr monthly factor"

    elif variable == "hurs":
        corrected = da - correction_by_month(da, HURS_BIAS)
        corrected = corrected.clip(min=0, max=100)
        correction_note = "monthly additive correction: corrected = original - hurs monthly bias, clipped to 0-100"

    else:
        raise ValueError(f"No correction defined for {variable}")

    corrected.attrs.update(da.attrs)
    corrected.attrs["bias_correction"] = correction_note
    corrected.attrs["bias_correction_reference"] = "E-OBS"
    corrected.attrs["bias_correction_period"] = "1981-2010"

    return corrected


def save_da(da, run, variable, timescale, year):
    out_file = OUT_BASE / run / variable / timescale / f"{variable}_{run}_{year}_{timescale}_corrected.nc"

    if SKIP_EXISTING and out_file.exists():
        return

    out_file.parent.mkdir(parents=True, exist_ok=True)

    ds_out = da.to_dataset(name=variable)
    ds_out.attrs["source"] = "ClimEx"
    ds_out.attrs["processing"] = (
        "Bias correction was applied to the finest available temporal resolution. "
        "Daily, monthly and yearly values were derived from corrected data."
    )
    ds_out.attrs["bias_correction_reference"] = "E-OBS"
    ds_out.attrs["bias_correction_period"] = "1981-2010"

    ds_out.to_netcdf(out_file)


def aggregate_corrected(da, variable):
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


def derive_daily_min_max(da, run, variable, source_timescale, year):
    if source_timescale == "daily":
        return

    if variable == "tas":
        derived = {
            "tasmin": da.resample(time="1D").min(skipna=True),
            "tasmax": da.resample(time="1D").max(skipna=True),
        }

    elif variable == "hurs":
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
            item.attrs["derived_from"] = variable
            item.attrs["derived_after_bias_correction"] = "true"

        save_da(daily_da, run, new_var, "daily", year)
        save_da(monthly_da, run, new_var, "monthly", year)
        save_da(yearly_da, run, new_var, "yearly", year)


with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("MONTHLY BIAS CORRECTION LOG\n")
    log.write("=" * 80 + "\n\n")

    for run in RUNS:
        for variable in BASE_VARIABLES:
            source_timescale, files = find_finest_timescale(run, variable)

            if not files:
                msg = f"SKIP missing source: {run}/{variable}"
                print(msg)
                log.write(msg + "\n")
                continue

            log.write(f"\n{run}/{variable}: source timescale = {source_timescale}\n")

            for file in tqdm(files, desc=f"{run}/{variable}/{source_timescale}"):
                year = year_from_filename(file)

                if year is None:
                    log.write(f"SKIP no year found: {file}\n")
                    continue

                try:
                    ds = xr.open_dataset(file)
                    da = get_dataarray(ds, variable)

                    corrected = apply_correction(da, variable)

                    save_da(corrected, run, variable, source_timescale, year)

                    daily, monthly, yearly = aggregate_corrected(corrected, variable)

                    save_da(daily, run, variable, "daily", year)
                    save_da(monthly, run, variable, "monthly", year)
                    save_da(yearly, run, variable, "yearly", year)

                    derive_daily_min_max(corrected, run, variable, source_timescale, year)

                    ds.close()

                except Exception:
                    log.write(f"\nFAILED: {run}/{variable}/{year}\n")
                    log.write(traceback.format_exc())
                    log.write("\n")

print("\nDone.")
print("Corrected data saved in:")
print(OUT_BASE)
print("\nLog:")
print(LOG_FILE)