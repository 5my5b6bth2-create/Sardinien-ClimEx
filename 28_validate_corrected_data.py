#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
28_validate_corrected_data.py

Quality control for the bias-corrected ClimEx dataset.

The script validates:
1. Folder and file structure in 3_corrected_data
2. Plausible value ranges for tas, pr, hurs and derived variables
3. Remaining monthly climatological bias against E-OBS for tas, pr and hurs
4. Basic consistency of derived daily min/max variables
5. Known missing hurs data for kbz is documented, not treated as unexpected

Outputs:
- 7_tables/28_corrected_data_validation_summary.csv
- 7_tables/28_monthly_bias_after_correction_<variable>.csv
- 8_logs/28_corrected_data_validation_log.txt
"""

from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


# ---------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

CORR_BASE = PROJECT / "3_corrected_data"

EOBS_AREA = PROJECT / "4_reference_data" / "EOBS_area_mean"
EOBS_HURS = PROJECT / "4_reference_data" / "EOBS_humidity_area_mean"

OUT_DIR = PROJECT / "7_tables"
LOG_DIR = PROJECT / "8_logs"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

OUT_TABLE = OUT_DIR / "28_corrected_data_validation_summary.csv"
OUT_MONTHLY_COMBINED = OUT_DIR / "28_monthly_bias_after_correction_all_variables.csv"
OUT_LOG = LOG_DIR / "28_corrected_data_validation_log.txt"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

REFERENCE_START = "1981-01-01"
REFERENCE_END = "2010-12-31"

EXPECTED_STRUCTURE = {
    "tas": ["3hourly", "daily", "monthly", "yearly"],
    "pr": ["hourly", "daily", "monthly", "yearly"],
    "hurs": ["3hourly", "daily", "monthly", "yearly"],
    "tasmin": ["daily", "monthly", "yearly"],
    "tasmax": ["daily", "monthly", "yearly"],
    "hursmin": ["daily", "monthly", "yearly"],
    "hursmax": ["daily", "monthly", "yearly"],
}

# kbz/hurs is a known data gap from the source data.
KNOWN_MISSING = {
    ("kbz", "hurs"),
    ("kbz", "hursmin"),
    ("kbz", "hursmax"),
}


# ---------------------------------------------------------
# Small helpers
# ---------------------------------------------------------

def list_nc_files(folder):
    """Return sorted NetCDF files while ignoring macOS metadata files."""
    if not folder.exists():
        return []
    return sorted([f for f in folder.glob("*.nc") if not f.name.startswith("._")])


def get_dataarray(ds, variable):
    """Select the expected data variable, or fall back to the first usable data variable."""
    if variable in ds.data_vars:
        return ds[variable]

    candidates = [v for v in ds.data_vars if v != "rotated_pole"]
    if not candidates:
        raise ValueError("No usable data variable found.")

    return ds[candidates[0]]


def open_sample_dataarray(file, variable):
    """Open one NetCDF file and return the loaded DataArray."""
    ds = xr.open_dataset(file)
    da = get_dataarray(ds, variable).load()
    ds.close()
    return da


def open_all_files(run, variable, timescale):
    """Open all files for one run/variable/timescale and concatenate over time."""
    folder = CORR_BASE / run / variable / timescale
    files = list_nc_files(folder)

    if len(files) == 0:
        raise FileNotFoundError(folder)

    arrays = []

    for f in files:
        da = open_sample_dataarray(f, variable)
        arrays.append(da)

    return xr.concat(arrays, dim="time").sortby("time")


def area_mean(da):
    """Calculate spatial area mean using cosine-latitude weights where possible."""
    spatial_dims = [d for d in da.dims if d != "time"]

    if len(spatial_dims) == 0:
        return da

    if "lat" in da.coords:
        weights = np.cos(np.deg2rad(da["lat"]))
        return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

    return da.mean(dim=spatial_dims, skipna=True)


def safe_float(value):
    """Convert a scalar xarray/numpy value to float, handling all-NaN cases."""
    try:
        return float(value)
    except Exception:
        return np.nan


# ---------------------------------------------------------
# Plausibility checks
# ---------------------------------------------------------

def check_value_range(da, variable):
    """Check variable-specific plausible ranges."""
    vmin = safe_float(da.min(skipna=True).values)
    vmax = safe_float(da.max(skipna=True).values)

    if np.isnan(vmin) or np.isnan(vmax):
        return False, vmin, vmax, "all values are NaN or unreadable"

    if variable == "pr":
        ok = vmin >= -1e-8
        msg = "pr should be non-negative"

    elif variable in ["hurs", "hursmin", "hursmax"]:
        ok = (vmin >= -1e-8) and (vmax <= 100.000001)
        msg = "hurs should be within 0-100 percent"

    elif variable in ["tas", "tasmin", "tasmax"]:
        ok = (vmin > -80.0) and (vmax < 80.0)
        msg = "temperature should be within plausible Celsius range"

    else:
        ok = True
        msg = ""

    return ok, vmin, vmax, msg


def check_folder_and_ranges(rows, log):
    """Check expected folders, file counts and value ranges using sample files."""
    for run in tqdm(RUNS, desc="Checking folder structure and ranges"):
        for variable, timescales in EXPECTED_STRUCTURE.items():
            for timescale in timescales:
                folder = CORR_BASE / run / variable / timescale
                files = list_nc_files(folder)

                expected_missing = (run, variable) in KNOWN_MISSING

                if not folder.exists():
                    rows.append({
                        "check_type": "file_structure",
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "status": "KNOWN_MISSING" if expected_missing else "MISSING_FOLDER",
                        "file_count": 0,
                        "min": np.nan,
                        "max": np.nan,
                        "message": str(folder),
                    })
                    continue

                if len(files) == 0:
                    rows.append({
                        "check_type": "file_structure",
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "status": "KNOWN_MISSING" if expected_missing else "NO_FILES",
                        "file_count": 0,
                        "min": np.nan,
                        "max": np.nan,
                        "message": str(folder),
                    })
                    continue

                # Use first, middle and last file to keep validation fast.
                sample_files = [files[0], files[len(files) // 2], files[-1]]
                sample_files = list(dict.fromkeys(sample_files))

                mins = []
                maxs = []
                all_ok = True
                messages = []

                try:
                    for f in sample_files:
                        da = open_sample_dataarray(f, variable)
                        ok, vmin, vmax, msg = check_value_range(da, variable)

                        mins.append(vmin)
                        maxs.append(vmax)
                        all_ok = all_ok and ok

                        if not ok:
                            messages.append(f"{f.name}: {msg}; min={vmin}, max={vmax}")

                    rows.append({
                        "check_type": "range_check",
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "status": "OK" if all_ok else "RANGE_PROBLEM",
                        "file_count": len(files),
                        "min": np.nanmin(mins),
                        "max": np.nanmax(maxs),
                        "message": " | ".join(messages),
                    })

                except Exception:
                    rows.append({
                        "check_type": "range_check",
                        "run": run,
                        "variable": variable,
                        "timescale": timescale,
                        "status": "READ_FAILED",
                        "file_count": len(files),
                        "min": np.nan,
                        "max": np.nan,
                        "message": "see log",
                    })

                    log.write(f"\nFAILED range check: {run}/{variable}/{timescale}\n")
                    log.write(traceback.format_exc())
                    log.write("\n")


# ---------------------------------------------------------
# Monthly bias validation against E-OBS
# ---------------------------------------------------------

def monthly_climatology_from_corrected(variable):
    """Calculate corrected ClimEx monthly climatology for 1981-2010."""
    rows = []

    for run in RUNS:
        if (run, variable) in KNOWN_MISSING:
            continue

        try:
            da = open_all_files(run, variable, "monthly")
            da = da.sel(time=slice(REFERENCE_START, REFERENCE_END))

            am = area_mean(da)
            df = am.to_dataframe(name=variable).reset_index()

            df["time"] = pd.to_datetime(df["time"].astype(str).str.slice(0, 10))
            df["month"] = df["time"].dt.month
            df["run"] = run

            rows.append(df[["run", "time", "month", variable]])

        except Exception:
            continue

    if not rows:
        return None

    full = pd.concat(rows, ignore_index=True)

    clim = (
        full
        .groupby("month", as_index=False)[variable]
        .mean()
        .rename(columns={variable: "corrected_climex"})
    )

    return clim


def load_eobs_monthly(variable):
    """Load E-OBS monthly climatology for tas, pr or hurs."""
    if variable == "tas":
        f = EOBS_AREA / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.csv"
        value_column = "tg"

    elif variable == "pr":
        f = EOBS_AREA / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.csv"
        value_column = "rr"

    elif variable == "hurs":
        f = EOBS_HURS / "eobs_sardinia_area_mean_hu_monthly_1981_2010.csv"
        value_column = "hu"

    else:
        return None

    df = pd.read_csv(f)
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month

    clim = (
        df
        .groupby("month", as_index=False)[value_column]
        .mean()
        .rename(columns={value_column: "eobs"})
    )

    return clim


def check_monthly_bias(rows, log):
    """Compare corrected monthly climatology with E-OBS monthly climatology."""
    all_monthly = []

    for variable in ["tas", "pr", "hurs"]:
        try:
            corrected = monthly_climatology_from_corrected(variable)
            eobs = load_eobs_monthly(variable)

            if corrected is None or eobs is None:
                rows.append({
                    "check_type": "monthly_bias_after_correction",
                    "run": "ensemble_mean",
                    "variable": variable,
                    "timescale": "monthly",
                    "status": "FAILED",
                    "file_count": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "message": "could not calculate corrected or E-OBS climatology",
                })
                continue

            merged = corrected.merge(eobs, on="month", how="inner")
            merged["variable"] = variable
            merged["bias_after"] = merged["corrected_climex"] - merged["eobs"]

            tolerance = 1e-2 if variable == "pr" else 1e-3

            max_abs_bias = float(merged["bias_after"].abs().max())
            mean_abs_bias = float(merged["bias_after"].abs().mean())

            rows.append({
                "check_type": "monthly_bias_after_correction",
                "run": "ensemble_mean",
                "variable": variable,
                "timescale": "monthly",
                "status": "OK" if max_abs_bias <= tolerance else "CHECK_VALUES",
                "file_count": np.nan,
                "min": float(merged["bias_after"].min()),
                "max": float(merged["bias_after"].max()),
                "message": f"mean_abs_bias={mean_abs_bias:.8f}, max_abs_bias={max_abs_bias:.8f}",
            })

            merged.to_csv(OUT_DIR / f"28_monthly_bias_after_correction_{variable}.csv", index=False)
            all_monthly.append(merged)

        except Exception:
            rows.append({
                "check_type": "monthly_bias_after_correction",
                "run": "ensemble_mean",
                "variable": variable,
                "timescale": "monthly",
                "status": "FAILED",
                "file_count": np.nan,
                "min": np.nan,
                "max": np.nan,
                "message": "see log",
            })

            log.write(f"\nFAILED monthly bias check for {variable}\n")
            log.write(traceback.format_exc())
            log.write("\n")

    if all_monthly:
        pd.concat(all_monthly, ignore_index=True).to_csv(OUT_MONTHLY_COMBINED, index=False)


# ---------------------------------------------------------
# Consistency checks for derived min/max variables
# ---------------------------------------------------------

def check_minmax_consistency(rows, log):
    """Check whether daily min/max variables have a plausible relationship."""
    checks = [
        ("tas", "tasmin", "tasmax"),
        ("hurs", "hursmin", "hursmax"),
    ]

    for base_var, min_var, max_var in checks:
        for run in tqdm(RUNS, desc=f"Checking {base_var} min/max consistency"):
            if (run, min_var) in KNOWN_MISSING or (run, max_var) in KNOWN_MISSING:
                rows.append({
                    "check_type": "minmax_consistency",
                    "run": run,
                    "variable": base_var,
                    "timescale": "daily",
                    "status": "KNOWN_MISSING",
                    "file_count": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "message": f"{min_var}/{max_var} missing by known source-data gap",
                })
                continue

            try:
                base = open_all_files(run, base_var, "daily")
                vmin = open_all_files(run, min_var, "daily")
                vmax = open_all_files(run, max_var, "daily")

                base, vmin, vmax = xr.align(base, vmin, vmax, join="inner")

                lower_violation = bool(((vmin - base) > 1e-6).fillna(False).any().values)
                upper_violation = bool(((base - vmax) > 1e-6).fillna(False).any().values)
                minmax_violation = bool(((vmin - vmax) > 1e-6).fillna(False).any().values)

                ok = not (lower_violation or upper_violation or minmax_violation)

                rows.append({
                    "check_type": "minmax_consistency",
                    "run": run,
                    "variable": base_var,
                    "timescale": "daily",
                    "status": "OK" if ok else "MINMAX_PROBLEM",
                    "file_count": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "message": (
                        f"{min_var}<=daily_mean<={max_var}; "
                        f"lower_violation={lower_violation}, "
                        f"upper_violation={upper_violation}, "
                        f"minmax_violation={minmax_violation}"
                    ),
                })

            except Exception:
                rows.append({
                    "check_type": "minmax_consistency",
                    "run": run,
                    "variable": base_var,
                    "timescale": "daily",
                    "status": "FAILED",
                    "file_count": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "message": "see log",
                })

                log.write(f"\nFAILED min/max consistency: {run}/{base_var}\n")
                log.write(traceback.format_exc())
                log.write("\n")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    rows = []

    with open(OUT_LOG, "w", encoding="utf-8") as log:
        log.write("CORRECTED DATA VALIDATION LOG\n")
        log.write("=" * 80 + "\n\n")

        check_folder_and_ranges(rows, log)
        check_monthly_bias(rows, log)
        check_minmax_consistency(rows, log)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_TABLE, index=False)

    print("\nSaved validation summary:")
    print(OUT_TABLE)

    print("\nSaved monthly bias overview:")
    print(OUT_MONTHLY_COMBINED)

    print("\nSaved log:")
    print(OUT_LOG)

    problems = summary[~summary["status"].isin(["OK", "KNOWN_MISSING"])]

    print("\nProblems:")
    if len(problems) == 0:
        print("No unexpected problems found.")
    else:
        cols = ["check_type", "run", "variable", "timescale", "status", "message"]
        print(problems[cols].to_string(index=False))


if __name__ == "__main__":
    main()
