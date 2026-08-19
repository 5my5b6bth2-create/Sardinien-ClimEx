#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:40:00 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

# ---------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

DATA_BASE = PROJECT / "3_corrected_data"

# CSV tables produced by this script
TABLE_DIR = PROJECT / "7_tables" / "30_basic_period_changes"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

OUT_BY_RUN = TABLE_DIR / "30_basic_period_changes_by_run.csv"
OUT_ENSEMBLE = TABLE_DIR / "30_basic_period_changes_ensemble_summary.csv"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLES = {
    "tas": {"unit": "degC", "change_unit": "degC"},
    "pr": {"unit": "mm/year", "change_unit": "mm/year"},
    "hurs": {"unit": "%", "change_unit": "percentage_points"},
}

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}

REFERENCE_PERIOD = "reference_1981_2010"


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def open_yearly_files(run, variable):
    folder = DATA_BASE / run / variable / "yearly"
    files = sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])

    if not files:
        raise FileNotFoundError(folder)

    arrays = []

    for f in files:
        ds = xr.open_dataset(f)
        da = ds[variable] if variable in ds.data_vars else ds[list(ds.data_vars)[0]]
        arrays.append(da.load())
        ds.close()

    return xr.concat(arrays, dim="time").sortby("time")


def area_mean(da):
    spatial_dims = [d for d in da.dims if d != "time"]

    if "lat" in da.coords:
        weights = np.cos(np.deg2rad(da["lat"]))
        return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

    return da.mean(dim=spatial_dims, skipna=True)


def get_years(da):
    return pd.to_datetime(da["time"].astype(str)).year


# ---------------------------------------------------------
# Calculate period means per run
# ---------------------------------------------------------

rows = []

for variable in VARIABLES:
    for run in tqdm(RUNS, desc=f"Processing {variable}"):
        try:
            da = open_yearly_files(run, variable)
            am = area_mean(da)
            years = get_years(am)

            df = pd.DataFrame({
                "year": years,
                "value": am.values,
            })

            for period_name, (start_year, end_year) in PERIODS.items():
                subset = df[(df["year"] >= start_year) & (df["year"] <= end_year)]

                if len(subset) == 0:
                    value = np.nan
                    n_years = 0
                else:
                    value = subset["value"].mean()
                    n_years = len(subset)

                rows.append({
                    "run": run,
                    "variable": variable,
                    "unit": VARIABLES[variable]["unit"],
                    "period": period_name,
                    "start_year": start_year,
                    "end_year": end_year,
                    "n_years": n_years,
                    "value": value,
                })

        except Exception as e:
            rows.append({
                "run": run,
                "variable": variable,
                "unit": VARIABLES[variable]["unit"],
                "period": "ERROR",
                "start_year": np.nan,
                "end_year": np.nan,
                "n_years": 0,
                "value": np.nan,
                "error": str(e),
            })


by_run = pd.DataFrame(rows)

# ---------------------------------------------------------
# Add changes relative to reference period
# ---------------------------------------------------------

reference = (
    by_run[by_run["period"] == REFERENCE_PERIOD]
    [["run", "variable", "value"]]
    .rename(columns={"value": "reference_value"})
)

by_run = by_run.merge(reference, on=["run", "variable"], how="left")

by_run["delta_absolute"] = by_run["value"] - by_run["reference_value"]

by_run["delta_percent"] = np.where(
    by_run["variable"].isin(["pr"]),
    (by_run["delta_absolute"] / by_run["reference_value"]) * 100,
    np.nan
)

by_run.to_csv(OUT_BY_RUN, index=False)


# ---------------------------------------------------------
# Ensemble summary
# ---------------------------------------------------------

summary = (
    by_run[by_run["period"] != "ERROR"]
    .groupby(["variable", "unit", "period", "start_year", "end_year"], as_index=False)
    .agg(
        n_runs=("value", "count"),
        ensemble_mean=("value", "mean"),
        ensemble_median=("value", "median"),
        ensemble_min=("value", "min"),
        ensemble_max=("value", "max"),
        reference_mean=("reference_value", "mean"),
        delta_mean=("delta_absolute", "mean"),
        delta_median=("delta_absolute", "median"),
        delta_min=("delta_absolute", "min"),
        delta_max=("delta_absolute", "max"),
        delta_percent_mean=("delta_percent", "mean"),
    )
)

summary.to_csv(OUT_ENSEMBLE, index=False)

print("\nSaved:")
print(OUT_BY_RUN)
print(OUT_ENSEMBLE)

print("\nEnsemble summary:")
print(summary.round(3).to_string(index=False))