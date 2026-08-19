#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import xarray as xr
import numpy as np
from tqdm import tqdm

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

AGG_BASE = PROJECT / "3_aggregated_data"
OUT_DIR = PROJECT / "4_reference_data" / "ClimEx_humidity_area_mean"
LOG_FILE = PROJECT / "8_logs" / "19_climex_hurs_area_mean_monthly_yearly_log.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLE = "hurs"
TIMESCALES = ["daily", "monthly", "yearly"]

def area_mean(da):
    weights = np.cos(np.deg2rad(da["lat"]))
    spatial_dims = [d for d in da.dims if d != "time"]
    return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

def open_run_timescale(run, timescale):
    folder = AGG_BASE / run / VARIABLE / timescale
    files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])

    if len(files) == 0:
        raise FileNotFoundError(f"No files found: {folder}")

    arrays = []
    for f in files:
        ds = xr.open_dataset(f)
        da = ds[VARIABLE]
        arrays.append(da)
        ds.close()

    da_all = xr.concat(arrays, dim="time").sortby("time")
    da_all = da_all.sel(time=slice("1981-01-01", "2010-12-31"))

    return da_all

with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("CLIMEX HURS AREA MEAN LOG\n")
    log.write("=" * 60 + "\n\n")

    for timescale in TIMESCALES:
        run_series = []

        for run in tqdm(RUNS, desc=f"hurs {timescale}"):
            try:
                da = open_run_timescale(run, timescale)
                mean_da = area_mean(da)
                mean_da = mean_da.expand_dims(run=[run])
                run_series.append(mean_da)

                log.write(f"OK {run}/{timescale}\n")

            except Exception as e:
                log.write(f"FAILED {run}/{timescale}: {e}\n")

        combined = xr.concat(run_series, dim="run")
        combined.name = "hurs"

        ens_mean = combined.mean(dim="run", skipna=True)
        ens_mean.name = "hurs_ensemble_mean"

        out_ds = xr.Dataset({
            "hurs": combined,
            "hurs_ensemble_mean": ens_mean,
        })

        out_ds.attrs["note"] = "ClimEx Sardinia hurs area mean, cosine-latitude weighted, reference period 1981-2010."

        out_nc = OUT_DIR / f"climex_sardinia_area_mean_hurs_{timescale}_1981_2010.nc"
        out_csv = OUT_DIR / f"climex_sardinia_area_mean_hurs_{timescale}_1981_2010.csv"

        out_ds.to_netcdf(out_nc)
        out_ds.to_dataframe().to_csv(out_csv)

        print(f"Saved: {out_nc}")
        print(f"Saved: {out_csv}")

print("Done.")
print(f"Output folder: {OUT_DIR}")
print(f"Log file: {LOG_FILE}")
