#!/usr/bin/env python3
"""Script 40: Rx1day for ClimEx Sardinia ensemble."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
TABLE_DIR = ROOT / "7_tables" / "40_rx1day"
FIGURE_DIR = ROOT / "6_figures" / "40_rx1day"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz"]
VARIABLE = "pr"
TIMESCALE = "daily"
START_YEAR = 1955
END_YEAR = 2099
ROLLING_WINDOW = 10

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}

PERIOD_LABELS = {
    "reference_1981_2010": "1981–2010\nReference",
    "near_2011_2039": "2011–2039\nNear Future",
    "mid_2040_2069": "2040–2069\nMid Future",
    "far_2070_2099": "2070–2099\nFar Future",
}


def find_year_file(run: str, year: int) -> Path | None:
    folder = DATA_ROOT / run / VARIABLE / TIMESCALE
    candidates = [
        folder / f"{year}.nc",
        folder / f"{VARIABLE}_{year}.nc",
        folder / f"{run}_{VARIABLE}_{TIMESCALE}_{year}.nc",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    return matches[0] if len(matches) == 1 else None


def identify_precip_variable(ds: xr.Dataset) -> str:
    for name in ["pr", "precipitation", "precip", "rr"]:
        if name in ds.data_vars:
            return name
    candidates = [
        name for name, da in ds.data_vars.items()
        if "time" in da.dims and np.issubdtype(da.dtype, np.number)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Precipitation variable is ambiguous: {list(ds.data_vars)}")


def convert_to_mm_per_day(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    normalized = units.replace(" ", "").replace("**", "^")
    if (
        "kgm-2s-1" in normalized
        or "kgm^-2s^-1" in normalized
        or "mms-1" in normalized
        or "mm/s" in normalized
    ):
        da = da * 86400.0
        da.attrs["units"] = "mm/day"
    elif units in {"m", "m/day", "m d-1", "m day-1"}:
        da = da * 1000.0
        da.attrs["units"] = "mm/day"
    return da


def get_spatial_dims(da: xr.DataArray) -> list[str]:
    return [dim for dim in da.dims if dim != "time"]


def latitude_weights(da: xr.DataArray, spatial_dims: Iterable[str]) -> xr.DataArray | None:
    spatial_dims = list(spatial_dims)
    for name in ["lat", "latitude", "nav_lat"]:
        if name not in da.coords:
            continue
        lat = da.coords[name]
        if not set(lat.dims).issubset(set(spatial_dims)):
            continue
        weights = np.cos(np.deg2rad(lat))
        return weights.where(np.isfinite(weights) & (weights > 0))
    return None


def sardinia_area_mean(da: xr.DataArray) -> float:
    spatial_dims = get_spatial_dims(da)
    if not spatial_dims:
        return float(da.values)
    weights = latitude_weights(da, spatial_dims)
    if weights is not None:
        result = da.weighted(weights).mean(dim=spatial_dims, skipna=True)
    else:
        result = da.mean(dim=spatial_dims, skipna=True)
    return float(result.values)


def calculate_rx1day_for_file(path: Path, expected_year: int) -> float:
    with xr.open_dataset(path, decode_times=True, use_cftime=True) as ds:
        var_name = identify_precip_variable(ds)
        pr = convert_to_mm_per_day(ds[var_name]).astype("float64")
        if "time" not in pr.dims:
            raise ValueError("No time dimension found.")
        if pr.sizes["time"] < 360:
            raise ValueError(f"Too few daily values: {pr.sizes['time']}")
        pr = pr.where(pr >= 0, 0)
        annual_gridcell_max = pr.max(dim="time", skipna=True)
        if int(np.isfinite(annual_gridcell_max.values).sum()) == 0:
            raise ValueError("No valid grid cells after annual maximum.")
        value = sardinia_area_mean(annual_gridcell_max)
        if not np.isfinite(value) or value < 0 or value > 1000:
            raise ValueError(f"Implausible Rx1day value: {value}")
        return value


def ensemble_summary(group: pd.Series) -> pd.Series:
    values = group.dropna()
    return pd.Series({
        "ensemble_mean_mm": values.mean(),
        "ensemble_median_mm": values.median(),
        "ensemble_min_mm": values.min(),
        "ensemble_max_mm": values.max(),
        "ensemble_p10_mm": values.quantile(0.10),
        "ensemble_p90_mm": values.quantile(0.90),
        "ensemble_std_mm": values.std(ddof=1),
        "n_runs": values.count(),
    })


annual_records = []
error_records = []

print("=" * 78)
print("SCRIPT 40: Rx1day")
print("Annual maximum 1-day precipitation over Sardinia")
print("=" * 78)

for run in RUNS:
    valid_years = 0
    print(f"\nProcessing {run} ...")
    for year in range(START_YEAR, END_YEAR + 1):
        path = find_year_file(run, year)
        if path is None:
            error_records.append({"run": run, "year": year, "stage": "file_search", "error": "Daily precipitation file not found"})
            continue
        try:
            value = calculate_rx1day_for_file(path, year)
            annual_records.append({"run": run, "year": year, "rx1day_mm": value, "source_file": str(path)})
            valid_years += 1
        except Exception as exc:
            error_records.append({"run": run, "year": year, "stage": "rx1day_calculation", "error": f"{type(exc).__name__}: {exc}"})
    print(f"  Valid years: {valid_years}")

annual_df = pd.DataFrame(annual_records)
errors_df = pd.DataFrame(error_records, columns=["run", "year", "stage", "error"])
errors_path = TABLE_DIR / "40_processing_errors.csv"
errors_df.to_csv(errors_path, index=False)

if annual_df.empty:
    raise RuntimeError(f"No Rx1day values calculated. Check {errors_path}")

annual_df = annual_df.sort_values(["run", "year"]).reset_index(drop=True)
annual_df.to_csv(TABLE_DIR / "40_rx1day_annual_by_run.csv", index=False)

annual_ensemble_df = annual_df.groupby("year")["rx1day_mm"].apply(ensemble_summary).unstack().reset_index()
annual_ensemble_df.to_csv(TABLE_DIR / "40_rx1day_annual_ensemble_summary.csv", index=False)

period_records = []
for run, run_df in annual_df.groupby("run"):
    ref_mask = (run_df["year"] >= 1981) & (run_df["year"] <= 2010)
    reference_mean = run_df.loc[ref_mask, "rx1day_mm"].mean()
    for period_name, (start_year, end_year) in PERIODS.items():
        values = run_df.loc[(run_df["year"] >= start_year) & (run_df["year"] <= end_year), "rx1day_mm"]
        period_mean = values.mean()
        absolute_change = period_mean - reference_mean
        relative_change = absolute_change / reference_mean * 100 if np.isfinite(reference_mean) and reference_mean != 0 else np.nan
        period_records.append({
            "run": run,
            "period": period_name,
            "start_year": start_year,
            "end_year": end_year,
            "period_mean_rx1day_mm": period_mean,
            "reference_mean_rx1day_mm": reference_mean,
            "absolute_change_mm": absolute_change,
            "relative_change_percent": relative_change,
            "n_years": values.notna().sum(),
        })

period_by_run_df = pd.DataFrame(period_records)
period_by_run_df.to_csv(TABLE_DIR / "40_rx1day_period_by_run.csv", index=False)

period_summary_records = []
for period_name in PERIODS:
    period_df = period_by_run_df[period_by_run_df["period"] == period_name]
    period_summary_records.append({
        "period": period_name,
        "start_year": int(period_df["start_year"].iloc[0]),
        "end_year": int(period_df["end_year"].iloc[0]),
        "ensemble_mean_rx1day_mm": period_df["period_mean_rx1day_mm"].mean(),
        "ensemble_median_rx1day_mm": period_df["period_mean_rx1day_mm"].median(),
        "ensemble_min_rx1day_mm": period_df["period_mean_rx1day_mm"].min(),
        "ensemble_max_rx1day_mm": period_df["period_mean_rx1day_mm"].max(),
        "ensemble_p10_rx1day_mm": period_df["period_mean_rx1day_mm"].quantile(0.10),
        "ensemble_p90_rx1day_mm": period_df["period_mean_rx1day_mm"].quantile(0.90),
        "ensemble_std_rx1day_mm": period_df["period_mean_rx1day_mm"].std(ddof=1),
        "ensemble_mean_absolute_change_mm": period_df["absolute_change_mm"].mean(),
        "ensemble_median_absolute_change_mm": period_df["absolute_change_mm"].median(),
        "ensemble_mean_relative_change_percent": period_df["relative_change_percent"].mean(),
        "ensemble_median_relative_change_percent": period_df["relative_change_percent"].median(),
        "n_runs": period_df["period_mean_rx1day_mm"].notna().sum(),
    })

period_ensemble_df = pd.DataFrame(period_summary_records)
period_ensemble_df.to_csv(TABLE_DIR / "40_rx1day_period_ensemble_summary.csv", index=False)

# Annual plot
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.fill_between(annual_ensemble_df["year"], annual_ensemble_df["ensemble_min_mm"], annual_ensemble_df["ensemble_max_mm"], alpha=0.18, label="Ensemble range")
ax.fill_between(annual_ensemble_df["year"], annual_ensemble_df["ensemble_p10_mm"], annual_ensemble_df["ensemble_p90_mm"], alpha=0.28, label="10th–90th percentile")
ax.plot(annual_ensemble_df["year"], annual_ensemble_df["ensemble_mean_mm"], linewidth=1.5, label="Ensemble mean")
ax.plot(annual_ensemble_df["year"], annual_ensemble_df["ensemble_median_mm"], linewidth=1.2, linestyle="--", label="Ensemble median")
ax.axvline(2005.5, linewidth=1, linestyle=":", alpha=0.7)
ax.set_title("Annual maximum 1-day precipitation (Rx1day)")
ax.set_xlabel("Year")
ax.set_ylabel("Rx1day (mm/day)")
ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "40_rx1day_annual.png", dpi=300)
plt.close(fig)

# Rolling plot
rolling_df = annual_ensemble_df.copy()
for column in ["ensemble_mean_mm", "ensemble_median_mm", "ensemble_min_mm", "ensemble_max_mm", "ensemble_p10_mm", "ensemble_p90_mm"]:
    rolling_df[column] = rolling_df[column].rolling(window=ROLLING_WINDOW, center=True, min_periods=ROLLING_WINDOW).mean()

fig, ax = plt.subplots(figsize=(12, 6.5))
ax.fill_between(rolling_df["year"], rolling_df["ensemble_min_mm"], rolling_df["ensemble_max_mm"], alpha=0.18, label="Ensemble range")
ax.fill_between(rolling_df["year"], rolling_df["ensemble_p10_mm"], rolling_df["ensemble_p90_mm"], alpha=0.28, label="10th–90th percentile")
ax.plot(rolling_df["year"], rolling_df["ensemble_mean_mm"], linewidth=2, label="Ensemble mean")
ax.plot(rolling_df["year"], rolling_df["ensemble_median_mm"], linewidth=1.5, linestyle="--", label="Ensemble median")
ax.axvline(2005.5, linewidth=1, linestyle=":", alpha=0.7)
ax.set_title(f"Rx1day – {ROLLING_WINDOW}-year rolling mean")
ax.set_xlabel("Year")
ax.set_ylabel("Rx1day (mm/day)")
ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "40_rx1day_rolling_10yr.png", dpi=300)
plt.close(fig)

# Period boxplots
boxplot_data = []
boxplot_labels = []
for period_name in PERIODS:
    values = period_by_run_df.loc[period_by_run_df["period"] == period_name, "period_mean_rx1day_mm"].dropna()
    boxplot_data.append(values.to_numpy())
    boxplot_labels.append(PERIOD_LABELS[period_name])

fig, ax = plt.subplots(figsize=(10, 6.5))
ax.boxplot(boxplot_data, tick_labels=boxplot_labels, showmeans=True)
ax.set_title("Rx1day distribution across ensemble members")
ax.set_ylabel("Mean annual Rx1day (mm/day)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "40_rx1day_period_boxplots.png", dpi=300)
plt.close(fig)

# Relative change plot
change_df = period_ensemble_df[period_ensemble_df["period"] != "reference_1981_2010"].copy()
change_labels = [PERIOD_LABELS[name] for name in change_df["period"]]
fig, ax = plt.subplots(figsize=(9.5, 6.5))
bars = ax.bar(change_labels, change_df["ensemble_mean_relative_change_percent"])
ax.axhline(0, linewidth=1)
ax.set_title("Change in Rx1day relative to 1981–2010")
ax.set_ylabel("Relative change (%)")
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, change_df["ensemble_mean_relative_change_percent"]):
    va = "bottom" if value >= 0 else "top"
    offset = 0.25 if value >= 0 else -0.25
    ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.1f}%", ha="center", va=va, fontsize=10)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "40_rx1day_period_change.png", dpi=300)
plt.close(fig)

print("\n" + "=" * 78)
print("RX1DAY PERIOD SUMMARY")
print("=" * 78)
print(period_ensemble_df[["period", "ensemble_mean_rx1day_mm", "ensemble_mean_absolute_change_mm", "ensemble_mean_relative_change_percent", "n_runs"]].to_string(index=False, formatters={"ensemble_mean_rx1day_mm": "{:.3f}".format, "ensemble_mean_absolute_change_mm": "{:+.3f}".format, "ensemble_mean_relative_change_percent": "{:+.2f}".format}))

expected_year_count = END_YEAR - START_YEAR + 1
complete_runs = annual_df.groupby("run")["year"].nunique().eq(expected_year_count).sum()
print("\nValidation:")
print(f"  Annual records: {len(annual_df)}")
print(f"  Runs with at least one valid year: {annual_df['run'].nunique()}")
print(f"  Fully complete runs: {complete_runs}")
print(f"  Processing errors / missing files: {len(errors_df)}")

print("\nCreated tables:")
for path in sorted(TABLE_DIR.glob("40_*.csv")):
    print(f"  {path}")
print("\nCreated figures:")
for path in sorted(FIGURE_DIR.glob("40_*.png")):
    print(f"  {path}")
print("\nScript 40 completed.")
