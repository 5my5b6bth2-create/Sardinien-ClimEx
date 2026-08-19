#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 19:09:14 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
import traceback

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

DATA_BASE = PROJECT / "3_corrected_data"
OUT_DIR = PROJECT / "7_tables"
LOG_DIR = PROJECT / "8_logs"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "29_corrected_dataset_inventory.csv"
OUT_TXT = OUT_DIR / "29_corrected_dataset_inventory_summary.txt"
LOG_FILE = LOG_DIR / "29_corrected_dataset_inventory_log.txt"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLES = [
    "tas", "tasmin", "tasmax",
    "pr",
    "hurs", "hursmin", "hursmax",
]

TIMESCALES = ["hourly", "3hourly", "daily", "monthly", "yearly"]


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def list_nc_files(folder):
    if not folder.exists():
        return []
    return sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])


def get_dataarray(ds, variable):
    if variable in ds.data_vars:
        return ds[variable]

    candidates = [v for v in ds.data_vars if v != "rotated_pole"]
    if not candidates:
        raise ValueError("No usable data variable found.")

    return ds[candidates[0]]


def read_sample_stats(files, variable):
    sample_files = [files[0], files[len(files) // 2], files[-1]]
    sample_files = list(dict.fromkeys(sample_files))

    mins, maxs, means = [], [], []
    first_time = None
    last_time = None
    units = ""

    for f in sample_files:
        ds = xr.open_dataset(f)
        da = get_dataarray(ds, variable)

        mins.append(float(da.min(skipna=True).values))
        maxs.append(float(da.max(skipna=True).values))
        means.append(float(da.mean(skipna=True).values))

        units = da.attrs.get("units", units)

        time_values = da["time"].values
        t0 = str(time_values[0])[:19]
        t1 = str(time_values[-1])[:19]

        if first_time is None or t0 < first_time:
            first_time = t0
        if last_time is None or t1 > last_time:
            last_time = t1

        ds.close()

    return {
        "sample_min": np.nanmin(mins),
        "sample_max": np.nanmax(maxs),
        "sample_mean": np.nanmean(means),
        "sample_first_time": first_time,
        "sample_last_time": last_time,
        "units": units,
    }


# ---------------------------------------------------------
# Build inventory table
# ---------------------------------------------------------

rows = []

with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("CORRECTED DATASET INVENTORY LOG\n")
    log.write("=" * 80 + "\n\n")

    for run in tqdm(RUNS, desc="Scanning corrected dataset"):
        for variable in VARIABLES:
            for timescale in TIMESCALES:
                folder = DATA_BASE / run / variable / timescale
                files = list_nc_files(folder)

                if len(files) == 0:
                    continue

                try:
                    total_size_mb = sum(f.stat().st_size for f in files) / 1024 / 1024
                    stats = read_sample_stats(files, variable)

                    rows.append({
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "folder": str(folder),
                        "file_count": len(files),
                        "total_size_mb": round(total_size_mb, 2),
                        "first_file": files[0].name,
                        "last_file": files[-1].name,
                        "sample_first_time": stats["sample_first_time"],
                        "sample_last_time": stats["sample_last_time"],
                        "units": stats["units"],
                        "sample_min": stats["sample_min"],
                        "sample_mean": stats["sample_mean"],
                        "sample_max": stats["sample_max"],
                    })

                except Exception:
                    log.write(f"\nFAILED: {run}/{variable}/{timescale}\n")
                    log.write(traceback.format_exc())
                    log.write("\n")


inventory = pd.DataFrame(rows)
inventory.to_csv(OUT_CSV, index=False)


# ---------------------------------------------------------
# Create compact text summary
# ---------------------------------------------------------

with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write("Corrected ClimEx Dataset Inventory\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Project folder:\n{PROJECT}\n\n")
    f.write(f"Corrected data folder:\n{DATA_BASE}\n\n")

    f.write("Available runs:\n")
    f.write(", ".join(sorted(inventory["run"].unique())) + "\n\n")

    f.write("Variables and timescales:\n")
    overview = (
        inventory
        .groupby(["variable", "timescale"], as_index=False)
        .agg(
            n_runs=("run", "nunique"),
            total_files=("file_count", "sum"),
            total_size_mb=("total_size_mb", "sum"),
            min_value=("sample_min", "min"),
            mean_value=("sample_mean", "mean"),
            max_value=("sample_max", "max"),
        )
        .sort_values(["variable", "timescale"])
    )

    f.write(overview.round(3).to_string(index=False))
    f.write("\n\n")

    f.write("Notes:\n")
    f.write("- tas, pr and hurs were bias-corrected using monthly E-OBS based correction values.\n")
    f.write("- tasmin/tasmax and hursmin/hursmax were derived from corrected subdaily tas/hurs data.\n")
    f.write("- pr is available as hourly, tas and hurs as 3hourly.\n")
    f.write("- daily, monthly and yearly data were derived from the corrected high-resolution data.\n")


print("\nSaved:")
print(OUT_CSV)
print(OUT_TXT)
print(LOG_FILE)

print("\nOverview:")
print(
    inventory
    .groupby(["variable", "timescale"], as_index=False)
    .agg(n_runs=("run", "nunique"), total_files=("file_count", "sum"))
    .sort_values(["variable", "timescale"])
    .to_string(index=False)
)