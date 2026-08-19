#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

AGG_BASE = PROJECT / "3_aggregated_data"
OUT_DIR = PROJECT / "4_reference_data" / "ClimEx_area_mean"
LOG_FILE = PROJECT / "8_logs" / "11_climex_area_mean_monthly_yearly_all_runs_log.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]
VARIABLES = ["tas", "pr"]
TIMESCALES = ["monthly", "yearly"]

def area_mean(da):
    if "lat" not in da.coords:
        raise ValueError("No lat coordinate found for weighting.")

    weights = np.cos(np.deg2rad(da["lat"]))
    spatial_dims = [d for d in da.dims if d not in ["time"]]

    return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

def open_run_variable(run, variable, timescale):
    folder = AGG_BASE / run / variable / timescale
    files = sorted(folder.glob("*.nc"))

    if len(files) == 0:
        raise FileNotFoundError(f"No files found: {folder}")

    datasets = []
    for f in files:
        ds = xr.open_dataset(f)
        da = ds[variable]
        datasets.append(da)

    da_all = xr.concat(datasets, dim="time").sortby("time")
    return da_all

with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("CLIMEX AREA MEAN MONTHLY YEARLY ALL RUNS\n")
    log.write("=" * 60 + "\n\n")

    for variable in VARIABLES:
        for timescale in TIMESCALES:
            run_series = []

            for run in tqdm(RUNS, desc=f"{variable} {timescale}"):
                try:
                    da = open_run_variable(run, variable, timescale)
                    mean_da = area_mean(da)
                    mean_da = mean_da.sel(time=slice("1981-01-01", "2010-12-31"))
                    mean_da = mean_da.expand_dims(run=[run])
                    run_series.append(mean_da)

                    log.write(f"OK {run}/{variable}/{timescale}\n")

                except Exception as e:
                    log.write(f"FAILED {run}/{variable}/{timescale}: {e}\n")

            combined = xr.concat(run_series, dim="run")
            combined.name = variable

            ens_mean = combined.mean(dim="run", skipna=True)
            ens_mean.name = f"{variable}_ensemble_mean"

            out_ds = xr.Dataset({
                variable: combined,
                f"{variable}_ensemble_mean": ens_mean,
            })

            out_ds.attrs["note"] = "ClimEx Sardinia area mean, cosine-latitude weighted, reference period 1981-2010."
            out_ds.attrs["runs"] = ",".join(RUNS)

            out_nc = OUT_DIR / f"climex_sardinia_area_mean_{variable}_{timescale}_1981_2010.nc"
            out_csv = OUT_DIR / f"climex_sardinia_area_mean_{variable}_{timescale}_1981_2010.csv"

            out_ds.to_netcdf(out_nc)
            out_ds.to_dataframe().to_csv(out_csv)

            log.write(f"\nSaved {out_nc}\n")
            log.write(f"Saved {out_csv}\n\n")

            print(f"Saved: {out_nc}")
            print(f"Saved: {out_csv}")

print("Done.")
print(f"Output folder: {OUT_DIR}")
print(f"Log file: {LOG_FILE}")
