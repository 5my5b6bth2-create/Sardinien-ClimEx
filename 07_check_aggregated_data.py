#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 12:11:37 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import xarray as xr
import numpy as np
from tqdm import tqdm
import traceback

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

AGG_BASE = PROJECT / "3_aggregated_data"
MASK_FILE = PROJECT / "1_landmask" / "sardinia_landmask_climex_grid.nc"

OUT_TABLE = PROJECT / "7_tables" / "07_aggregated_data_check_summary.csv"
OUT_LOG = PROJECT / "8_logs" / "07_aggregated_data_check_log.txt"

OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
OUT_LOG.parent.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)] + ["ERA_driven_run"]

VARIABLES = ["pr", "tas", "tasmax", "tasmin", "hurs", "hursmin", "hursmax"]
TIMESCALES = ["daily", "monthly", "yearly"]

mask_ds = xr.open_dataset(MASK_FILE)
mask = mask_ds["sardinia_landmask"] == 1
expected_pixels = int(mask.sum().values)

rows = []

def expected_years_for_run(run):
    if run == "ERA_driven_run":
        return range(1979, 2019)  # grobe Erwartung, falls ERAINT bis 2018 vorhanden ist
    return range(1955, 2100)

def plausible_range(variable):
    if variable == "pr":
        return 0, 5000
    if variable in ["tas", "tasmax", "tasmin"]:
        return -50, 60
    if variable in ["hurs", "hursmin", "hursmax"]:
        return 0, 105
    return -np.inf, np.inf

with open(OUT_LOG, "w", encoding="utf-8") as log:
    log.write("AGGREGATED DATA CHECK LOG\n")
    log.write("=" * 60 + "\n\n")
    log.write(f"Aggregated data folder: {AGG_BASE}\n")
    log.write(f"Expected Sardinia pixels: {expected_pixels}\n\n")

    for run in RUNS:
        for variable in VARIABLES:
            for timescale in TIMESCALES:
                folder = AGG_BASE / run / variable / timescale

                if not folder.exists():
                    rows.append({
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "file_count": 0,
                        "expected_year_count": 0 if (run == "kbz" and variable in ["hurs", "hursmin", "hursmax"]) else len(list(expected_years_for_run(run))),
                        "missing_count": None,
                        "sample_check_ok": False,
                        "status": "FOLDER_MISSING",
                        "message": str(folder),
                    })
                    log.write(f"{run}/{variable}/{timescale}: FOLDER_MISSING\n")
                    continue

                files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])
                years_expected = list(expected_years_for_run(run))

                # Sonderfall: kbz/hurs fehlt bekannt vollständig
                if run == "kbz" and variable in ["hurs", "hursmin", "hursmax"]:
                    expected_count = 0
                else:
                    expected_count = len(years_expected)

                file_years = []
                for f in files:
                    parts = f.stem.split("_")
                    found = None
                    for p in parts:
                        if p.isdigit() and len(p) == 4:
                            found = int(p)
                            break
                    if found is not None:
                        file_years.append(found)

                missing_years = sorted(set(years_expected) - set(file_years)) if expected_count > 0 else []

                sample_ok = True
                messages = []

                sample_files = []
                if files:
                    sample_files = [files[0], files[len(files)//2], files[-1]]
                    sample_files = list(dict.fromkeys(sample_files))

                for f in sample_files:
                    try:
                        ds = xr.open_dataset(f, decode_times=False)
                        data_var = variable if variable in ds.data_vars else [v for v in ds.data_vars if v != "rotated_pole"][0]
                        da = ds[data_var]

                        test_da = da
                        if "time" in test_da.dims:
                            test_da = test_da.isel(time=0)

                        inside_count = int(test_da.where(mask).count().values)
                        outside_count = int(test_da.where(~mask).count().values)

                        vmin = float(test_da.min(skipna=True).values)
                        vmax = float(test_da.max(skipna=True).values)

                        low, high = plausible_range(variable)

                        if inside_count == 0:
                            sample_ok = False
                            messages.append(f"{f.name}: no valid values inside mask")

                        if outside_count != 0:
                            sample_ok = False
                            messages.append(f"{f.name}: {outside_count} valid values outside mask")

                        if vmin < low or vmax > high:
                            sample_ok = False
                            messages.append(f"{f.name}: implausible range {vmin:.3f} to {vmax:.3f}")

                        ds.close()

                    except Exception:
                        sample_ok = False
                        messages.append(f"{f.name}: read/check failed")
                        log.write(traceback.format_exc())
                        log.write("\n")

                status = "OK"
                if len(files) != expected_count:
                    status = "FILE_COUNT_PROBLEM"
                if len(missing_years) > 0:
                    status = "MISSING_YEARS"
                if not sample_ok:
                    status = "SAMPLE_CHECK_PROBLEM"

                rows.append({
                    "run": run,
                    "variable": variable,
                    "timescale": timescale,
                    "file_count": len(files),
                    "expected_year_count": expected_count,
                    "missing_count": len(missing_years),
                    "sample_check_ok": sample_ok,
                    "status": status,
                    "message": " | ".join(messages),
                    "missing_years": ",".join(map(str, missing_years[:20])),
                })

                log.write(f"{run}/{variable}/{timescale}: {status}\n")
                log.write(f"  files: {len(files)} / expected: {expected_count}\n")
                if missing_years:
                    log.write(f"  missing years first 20: {missing_years[:20]}\n")
                if messages:
                    for msg in messages:
                        log.write(f"  {msg}\n")
                log.write("\n")

mask_ds.close()

summary = pd.DataFrame(rows)
summary.to_csv(OUT_TABLE, index=False)

print("\nSaved summary:")
print(OUT_TABLE)

print("\nSaved log:")
print(OUT_LOG)

problems = summary[summary["status"] != "OK"]

print("\nProblem rows:")
if len(problems) == 0:
    print("No problems found.")
else:
    print(problems[["run", "variable", "timescale", "file_count", "expected_year_count", "missing_count", "status", "message"]].to_string(index=False))