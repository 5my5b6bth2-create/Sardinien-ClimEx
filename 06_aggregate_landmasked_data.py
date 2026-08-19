#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 17:14:18 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
import re
import traceback
import xarray as xr
from tqdm import tqdm

# ============================================================
# Paths
# ============================================================

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

INPUT_BASE = PROJECT / "2_landmasked_data"
OUTPUT_BASE = PROJECT / "3_aggregated_data"
LOG_FILE = PROJECT / "8_logs" / "06_aggregate_landmasked_data_log.txt"

OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

ALL_RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)] + ["ERA_driven_run"]
ALL_VARIABLES = ["pr", "tas", "tasmax", "tasmin", "hurs"]

# ============================================================
# Helper functions
# ============================================================

def parse_year_month(path):
    match = re.search(r"_(\d{6})\.nc$", path.name)
    if match is None:
        return None, None
    ym = match.group(1)
    return int(ym[:4]), int(ym[4:6])


def open_nc(path):
    # Open without decoding first, because some files contain malformed
    # time_bnds units with extra quotation marks.
    ds = xr.open_dataset(path, decode_times=False)

    # time_bnds is not needed for the temporal aggregation and can block
    # proper time decoding.
    if "time_bnds" in ds:
        ds = ds.drop_vars("time_bnds")

    # Remove accidental quotation marks around time units if present.
    if "time" in ds.coords and "units" in ds["time"].attrs:
        units = ds["time"].attrs["units"]
        units = units.replace('"', "").strip()
        ds["time"].attrs["units"] = units

    # Decode CF time after cleaning.
    try:
        time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        ds = xr.decode_cf(ds, decode_times=time_coder)
    except Exception:
        ds = xr.decode_cf(ds, use_cftime=True)

    return ds


def get_main_variable(ds, expected):
    if expected in ds.data_vars:
        return expected

    data_vars = [v for v in ds.data_vars if v != "rotated_pole"]
    if len(data_vars) == 0:
        raise ValueError("No data variable found.")

    return data_vars[0]


def convert_units(da, variable):
    attrs = dict(da.attrs)

    if variable == "pr":
        # ClimEx pr usually: kg m-2 s-1 = mm/s.
        # Convert to mm/h before daily/monthly/yearly sums.
        da = da * 3600.0
        da.attrs = attrs
        da.attrs["units"] = "mm h-1"
        da.attrs["conversion"] = "original precipitation flux multiplied by 3600"

    elif variable in ["tas", "tasmax", "tasmin"]:
        mean_value = float(da.mean(skipna=True).values)
        if mean_value > 100:
            da = da - 273.15
            da.attrs = attrs
            da.attrs["units"] = "degC"
            da.attrs["conversion"] = "Kelvin converted to Celsius"

    return da


def aggregate_dataarray(da, variable):
    if variable == "pr":
        # Sum precipitation, then reapply the original landmask.
        # This prevents NaN-only ocean pixels from becoming 0 after sum(skipna=True).
        pr_mask = da.isel(time=0).notnull()

        daily = da.resample(time="1D").sum(skipna=True).where(pr_mask)
        monthly = daily.resample(time="MS").sum(skipna=True).where(pr_mask)
        yearly = daily.resample(time="YS").sum(skipna=True).where(pr_mask)

    elif variable in ["tas", "tasmax", "tasmin", "hurs"]:
        daily = da.resample(time="1D").mean(skipna=True)
        monthly = daily.resample(time="MS").mean(skipna=True)
        yearly = daily.resample(time="YS").mean(skipna=True)

    else:
        raise ValueError(f"Unknown variable: {variable}")

    return daily, monthly, yearly


def aggregate_hurs_minmax(da):
    # Daily min/max from 3-hourly hurs.
    # Monthly/yearly values are means of daily minima/maxima.
    daily_min = da.resample(time="1D").min(skipna=True)
    daily_max = da.resample(time="1D").max(skipna=True)

    monthly_min = daily_min.resample(time="MS").mean(skipna=True)
    monthly_max = daily_max.resample(time="MS").mean(skipna=True)

    yearly_min = daily_min.resample(time="YS").mean(skipna=True)
    yearly_max = daily_max.resample(time="YS").mean(skipna=True)

    return daily_min, monthly_min, yearly_min, daily_max, monthly_max, yearly_max


def save_output(da, run, variable_out, timescale, year):
    out_dir = OUTPUT_BASE / run / variable_out / timescale
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"{variable_out}_{run}_{year}_{timescale}.nc"

    if out_file.exists():
        return out_file, "SKIPPED"
    
    da = da.copy()

    if variable_out == "pr":
        if timescale == "daily":
            da.attrs["units"] = "mm/day"
        elif timescale == "monthly":
            da.attrs["units"] = "mm/month"
        elif timescale == "yearly":
            da.attrs["units"] = "mm/year"

    elif variable_out in ["tas", "tasmax", "tasmin"]:
        da.attrs["units"] = "degC"

    elif variable_out in ["hurs", "hursmin", "hursmax"]:
        da.attrs["units"] = "%"

    ds_out = da.to_dataset(name=variable_out)
    ds_out.attrs["aggregation_note"] = "Temporal aggregation only; Sardinia grid pixels preserved."
    ds_out.attrs["source_data"] = "landmasked ClimEx data"
    ds_out.to_netcdf(out_file)

    return out_file, "OK"


# ============================================================
# Main
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", default=["all"])
parser.add_argument("--variables", nargs="+", default=["all"])
parser.add_argument("--years", nargs="+", default=["all"])
args = parser.parse_args()

runs = ALL_RUNS if args.runs == ["all"] else args.runs
variables = ALL_VARIABLES if args.variables == ["all"] else args.variables
years_filter = None if args.years == ["all"] else set(int(y) for y in args.years)

tasks = []

for run in runs:
    for variable in variables:
        in_dir = INPUT_BASE / run / variable

        if not in_dir.exists():
            continue

        files = sorted([f for f in in_dir.glob("*.nc") if not f.name.startswith("._")])

        by_year = {}
        for f in files:
            year, month = parse_year_month(f)
            if year is None:
                continue
            if years_filter is not None and year not in years_filter:
                continue
            by_year.setdefault(year, []).append(f)

        for year, year_files in sorted(by_year.items()):
            tasks.append((run, variable, year, sorted(year_files)))

print(f"Tasks found: {len(tasks)}")

success = 0
skipped = 0
failed = 0

with open(LOG_FILE, "a", encoding="utf-8") as log:
    log.write("\n06 AGGREGATION RUN\n")
    log.write("=" * 60 + "\n")
    log.write(f"Runs: {runs}\n")
    log.write(f"Variables: {variables}\n")
    log.write(f"Years: {args.years}\n")
    log.write(f"Tasks found: {len(tasks)}\n\n")

    for run, variable, year, files in tqdm(tasks, desc="Aggregating"):

        try:
            data_arrays = []

            for f in files:
                ds = open_nc(f)
                main_var = get_main_variable(ds, variable)
                da = ds[main_var]
                da = convert_units(da, variable)
                data_arrays.append(da)
                ds.close()

            da_year = xr.concat(data_arrays, dim="time").sortby("time")

            daily, monthly, yearly = aggregate_dataarray(da_year, variable)

            outputs = []
            outputs.append(save_output(daily, run, variable, "daily", year))
            outputs.append(save_output(monthly, run, variable, "monthly", year))
            outputs.append(save_output(yearly, run, variable, "yearly", year))

            if variable == "hurs":
                dmin, mmin, ymin, dmax, mmax, ymax = aggregate_hurs_minmax(da_year)

                outputs.append(save_output(dmin, run, "hursmin", "daily", year))
                outputs.append(save_output(mmin, run, "hursmin", "monthly", year))
                outputs.append(save_output(ymin, run, "hursmin", "yearly", year))

                outputs.append(save_output(dmax, run, "hursmax", "daily", year))
                outputs.append(save_output(mmax, run, "hursmax", "monthly", year))
                outputs.append(save_output(ymax, run, "hursmax", "yearly", year))

            ok_count = sum(1 for _, status in outputs if status == "OK")
            skip_count = sum(1 for _, status in outputs if status == "SKIPPED")

            success += ok_count
            skipped += skip_count

            log.write(f"OK {run}/{variable}/{year}: created {ok_count}, skipped {skip_count}\n")

        except Exception:
            failed += 1
            log.write(f"\nFAILED {run}/{variable}/{year}\n")
            log.write(traceback.format_exc())
            log.write("\n")

print("\nDone.")
print(f"Created outputs: {success}")
print(f"Skipped existing outputs: {skipped}")
print(f"Failed tasks: {failed}")
print("\nLog file:")
print(LOG_FILE)
print("\nOutput folder:")
print(OUTPUT_BASE)