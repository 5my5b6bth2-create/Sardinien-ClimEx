#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyse precipitation percentiles and future exceedances of reference thresholds.

Method
------
1. For every ensemble run and grid cell, calculate wet-day precipitation
   percentiles P95, P98 and P99 for each analysis period. A wet day is defined
   as daily precipitation >= 1 mm.
2. Use the grid-cell-specific percentile thresholds from the reference period
   1981–2010 as fixed thresholds for the same ensemble run.
3. Count, for every year from 1955 to 2099, how many days exceed the reference
   P95, P98 and P99 thresholds. Counts are calculated per grid cell and then
   spatially averaged over Sardinia.
4. Summarise changes across the four final analysis periods.

The reference threshold is calculated separately for every run and grid cell.
This preserves the spatial precipitation climatology and avoids mixing
different ensemble members when defining an extreme event.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_BASE = PROJECT / "3_corrected_data"

TABLE_DIR = PROJECT / "7_tables" / "39_precipitation_percentiles"
FIGURE_DIR = PROJECT / "6_figures" / "39_precipitation_percentiles"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_THRESHOLDS_BY_RUN = (
    TABLE_DIR / "39_reference_percentile_thresholds_by_run.csv"
)
OUT_PERIOD_PERCENTILES_BY_RUN = (
    TABLE_DIR / "39_period_percentiles_by_run.csv"
)
OUT_PERIOD_PERCENTILES_ENSEMBLE = (
    TABLE_DIR / "39_period_percentiles_ensemble_summary.csv"
)
OUT_ANNUAL_EXCEEDANCE_BY_RUN = (
    TABLE_DIR / "39_reference_threshold_exceedance_annual_by_run.csv"
)
OUT_ANNUAL_EXCEEDANCE_ENSEMBLE = (
    TABLE_DIR / "39_reference_threshold_exceedance_annual_ensemble_summary.csv"
)
OUT_PERIOD_EXCEEDANCE_BY_RUN = (
    TABLE_DIR / "39_reference_threshold_exceedance_period_by_run.csv"
)
OUT_PERIOD_EXCEEDANCE_ENSEMBLE = (
    TABLE_DIR / "39_reference_threshold_exceedance_period_ensemble_summary.csv"
)
OUT_ERRORS = TABLE_DIR / "39_processing_errors.csv"


# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLE = "pr"
WET_DAY_THRESHOLD_MM = 1.0
PERCENTILES = {
    "P95": 95,
    "P98": 98,
    "P99": 99,
}

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}

PERIOD_LABELS = {
    "reference_1981_2010": "1981–2010 Reference",
    "near_2011_2039": "2011–2039 Near Future",
    "mid_2040_2069": "2040–2069 Mid Future",
    "far_2070_2099": "2070–2099 Far Future",
}

PERIOD_ORDER = list(PERIODS)
ROLLING_WINDOW = 10

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def open_daily_file(file_path):
    """Open one daily precipitation file and load its data."""
    with xr.open_dataset(file_path) as ds:
        if VARIABLE in ds.data_vars:
            da = ds[VARIABLE]
        elif len(ds.data_vars) == 1:
            da = ds[next(iter(ds.data_vars))]
        else:
            raise KeyError(
                f"Variable '{VARIABLE}' not found in {file_path.name}. "
                f"Available variables: {list(ds.data_vars)}"
            )

        da = da.load()

    if "time" not in da.dims:
        raise ValueError(f"No time dimension in {file_path.name}")

    years = np.unique(da["time"].dt.year.values.astype(int))
    if len(years) != 1:
        raise ValueError(
            f"Expected one calendar year in {file_path.name}, "
            f"found {years.tolist()}"
        )

    return da, int(years[0])


def create_valid_mask_and_weights(da):
    """
    Create a valid Sardinia grid mask and latitude-based area weights.

    The returned arrays are flattened over all spatial dimensions.
    """
    spatial_dims = [dim for dim in da.dims if dim != "time"]
    if not spatial_dims:
        raise ValueError("No spatial dimensions found.")

    valid_grid = np.isfinite(da.values).any(axis=0)
    valid_flat = valid_grid.reshape(-1)

    if not valid_flat.any():
        raise ValueError("No valid Sardinia grid cells found.")

    if "lat" in da.coords:
        lat = da["lat"]

        if set(lat.dims) == set(spatial_dims):
            lat_values = lat.transpose(*spatial_dims).values
        elif lat.ndim == 1 and lat.dims[0] in spatial_dims:
            template = da.isel(time=0, drop=True)
            lat_values = xr.broadcast(lat, template)[0].transpose(
                *spatial_dims
            ).values
        else:
            template = da.isel(time=0, drop=True)
            lat_values = xr.broadcast(lat, template)[0].transpose(
                *spatial_dims
            ).values

        weights_flat = np.cos(np.deg2rad(lat_values)).reshape(-1)
    else:
        weights_flat = np.ones(valid_flat.size, dtype=float)

    weights_valid = weights_flat[valid_flat].astype(float)

    if not np.all(np.isfinite(weights_valid)):
        raise ValueError("Non-finite spatial weights found.")

    if np.isclose(weights_valid.sum(), 0.0):
        raise ValueError("Spatial weights sum to zero.")

    return spatial_dims, valid_flat, weights_valid


def flatten_valid_data(da, spatial_dims, valid_flat):
    """Return daily precipitation as time × valid-grid-cell array."""
    ordered = da.transpose("time", *spatial_dims)
    values = ordered.values.reshape(ordered.sizes["time"], -1)

    if values.shape[1] != valid_flat.size:
        raise ValueError(
            "Spatial grid differs from the grid used to define the mask."
        )

    return values[:, valid_flat].astype(np.float32, copy=False)


def weighted_spatial_mean(values, weights):
    """Calculate a weighted spatial mean while ignoring missing values."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights)

    if not valid.any():
        return np.nan

    return float(np.average(values[valid], weights=weights[valid]))


def calculate_grid_percentiles(period_data):
    """
    Calculate wet-day percentiles at every valid grid cell.

    Dry days below 1 mm are excluded before calculating percentiles.
    """
    wet_data = np.where(
        period_data >= WET_DAY_THRESHOLD_MM,
        period_data,
        np.nan,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            label: np.nanpercentile(wet_data, percentile, axis=0)
            for label, percentile in PERCENTILES.items()
        }


def period_for_year(year):
    """Return the final analysis period containing a year."""
    for period_name, (start_year, end_year) in PERIODS.items():
        if start_year <= year <= end_year:
            return period_name
    return None


def period_tick_labels():
    """Create compact two-line labels for figures."""
    labels = []
    for period_name in PERIOD_ORDER:
        label = PERIOD_LABELS[period_name]
        label = (
            label
            .replace(" Reference", "\nReference")
            .replace(" Near Future", "\nNear Future")
            .replace(" Mid Future", "\nMid Future")
            .replace(" Far Future", "\nFar Future")
        )
        labels.append(label)
    return labels


def add_period_lines(ax):
    """Add boundaries of the four final analysis periods."""
    for year in [1981, 2011, 2040, 2070, 2100]:
        ax.axvline(
            year,
            color="0.75",
            linewidth=0.8,
            linestyle=":",
            zorder=0,
        )


# ---------------------------------------------------------
# Main calculation
# ---------------------------------------------------------

threshold_rows = []
period_percentile_rows = []
annual_exceedance_rows = []
errors = []

for run in tqdm(RUNS, desc="Processing precipitation percentiles"):
    daily_dir = DATA_BASE / run / VARIABLE / "daily"

    if not daily_dir.exists():
        message = f"Missing daily folder: {daily_dir}"
        errors.append({"run": run, "file": "", "error": message})
        print(f"Skipped {run}: {message}")
        continue

    files = sorted(
        file_path
        for file_path in daily_dir.glob("*.nc")
        if not file_path.name.startswith("._")
    )

    if not files:
        message = f"No daily NetCDF files found in: {daily_dir}"
        errors.append({"run": run, "file": "", "error": message})
        print(f"Skipped {run}: {message}")
        continue

    try:
        first_da, first_year = open_daily_file(files[0])
        spatial_dims, valid_flat, weights = create_valid_mask_and_weights(
            first_da
        )

        yearly_data = {}
        yearly_files = {}

        first_values = flatten_valid_data(
            first_da,
            spatial_dims,
            valid_flat,
        )
        yearly_data[first_year] = first_values
        yearly_files[first_year] = files[0].name

        for file_path in files[1:]:
            try:
                da, year = open_daily_file(file_path)

                if year in yearly_data:
                    raise ValueError(
                        f"Duplicate daily file for year {year}: "
                        f"{yearly_files[year]} and {file_path.name}"
                    )

                yearly_data[year] = flatten_valid_data(
                    da,
                    spatial_dims,
                    valid_flat,
                )
                yearly_files[year] = file_path.name

            except Exception as error:
                errors.append({
                    "run": run,
                    "file": file_path.name,
                    "error": str(error),
                })
                print(f"Failed {run}/{file_path.name}: {error}")

        reference_start, reference_end = PERIODS[
            "reference_1981_2010"
        ]
        missing_reference_years = [
            year
            for year in range(reference_start, reference_end + 1)
            if year not in yearly_data
        ]

        if missing_reference_years:
            raise ValueError(
                "Reference period is incomplete. Missing years: "
                + ", ".join(map(str, missing_reference_years))
            )

        reference_data = np.concatenate(
            [
                yearly_data[year]
                for year in range(reference_start, reference_end + 1)
            ],
            axis=0,
        )
        reference_thresholds = calculate_grid_percentiles(reference_data)

        for percentile_label, threshold_grid in reference_thresholds.items():
            threshold_rows.append({
                "run": run,
                "percentile": percentile_label,
                "percentile_value": PERCENTILES[percentile_label],
                "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
                "reference_period": "reference_1981_2010",
                "reference_start_year": reference_start,
                "reference_end_year": reference_end,
                "area_mean_threshold_mm_day": weighted_spatial_mean(
                    threshold_grid,
                    weights,
                ),
                "area_min_threshold_mm_day": float(
                    np.nanmin(threshold_grid)
                ),
                "area_max_threshold_mm_day": float(
                    np.nanmax(threshold_grid)
                ),
                "n_valid_grid_cells": int(
                    np.isfinite(threshold_grid).sum()
                ),
            })

        for period_name, (start_year, end_year) in PERIODS.items():
            expected_years = list(range(start_year, end_year + 1))
            missing_years = [
                year for year in expected_years
                if year not in yearly_data
            ]

            if missing_years:
                raise ValueError(
                    f"Period '{period_name}' is incomplete. Missing years: "
                    + ", ".join(map(str, missing_years))
                )

            period_data = np.concatenate(
                [yearly_data[year] for year in expected_years],
                axis=0,
            )
            period_thresholds = calculate_grid_percentiles(period_data)

            for percentile_label, threshold_grid in period_thresholds.items():
                period_percentile_rows.append({
                    "run": run,
                    "period": period_name,
                    "period_label": PERIOD_LABELS[period_name],
                    "start_year": start_year,
                    "end_year": end_year,
                    "percentile": percentile_label,
                    "percentile_value": PERCENTILES[percentile_label],
                    "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
                    "area_mean_percentile_mm_day": weighted_spatial_mean(
                        threshold_grid,
                        weights,
                    ),
                    "area_min_percentile_mm_day": float(
                        np.nanmin(threshold_grid)
                    ),
                    "area_max_percentile_mm_day": float(
                        np.nanmax(threshold_grid)
                    ),
                    "n_valid_grid_cells": int(
                        np.isfinite(threshold_grid).sum()
                    ),
                })

        for year in sorted(yearly_data):
            values = yearly_data[year]

            for percentile_label, threshold_grid in (
                reference_thresholds.items()
            ):
                # Exceedance is strictly greater than the percentile threshold.
                annual_count_grid = (
                    values > threshold_grid[np.newaxis, :]
                ).sum(axis=0)

                annual_exceedance_rows.append({
                    "run": run,
                    "year": year,
                    "period": period_for_year(year),
                    "percentile": percentile_label,
                    "reference_percentile_value": (
                        PERCENTILES[percentile_label]
                    ),
                    "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
                    "reference_threshold_area_mean_mm_day": (
                        weighted_spatial_mean(threshold_grid, weights)
                    ),
                    "exceedance_days_area_mean": weighted_spatial_mean(
                        annual_count_grid,
                        weights,
                    ),
                    "unit": "days/year",
                })

        del yearly_data
        del reference_data

    except Exception as error:
        errors.append({
            "run": run,
            "file": "",
            "error": str(error),
        })
        print(f"Skipped {run}: {error}")


# ---------------------------------------------------------
# Validate and save raw result tables
# ---------------------------------------------------------

thresholds_by_run = pd.DataFrame(threshold_rows)
period_percentiles_by_run = pd.DataFrame(period_percentile_rows)
annual_exceedance_by_run = pd.DataFrame(annual_exceedance_rows)
errors_df = pd.DataFrame(
    errors,
    columns=["run", "file", "error"],
)

if thresholds_by_run.empty:
    raise RuntimeError("No reference percentile thresholds were calculated.")

if period_percentiles_by_run.empty:
    raise RuntimeError("No period-specific percentiles were calculated.")

if annual_exceedance_by_run.empty:
    raise RuntimeError("No reference-threshold exceedances were calculated.")

threshold_duplicates = thresholds_by_run.duplicated(
    subset=["run", "percentile"],
    keep=False,
)
if threshold_duplicates.any():
    raise ValueError(
        "Duplicate run-percentile reference thresholds found."
    )

period_percentile_duplicates = period_percentiles_by_run.duplicated(
    subset=["run", "period", "percentile"],
    keep=False,
)
if period_percentile_duplicates.any():
    raise ValueError(
        "Duplicate run-period-percentile rows found."
    )

annual_duplicates = annual_exceedance_by_run.duplicated(
    subset=["run", "year", "percentile"],
    keep=False,
)
if annual_duplicates.any():
    raise ValueError(
        "Duplicate run-year-percentile exceedance rows found."
    )

thresholds_by_run = thresholds_by_run.sort_values(
    ["percentile", "run"]
).reset_index(drop=True)

period_percentiles_by_run = period_percentiles_by_run.sort_values(
    ["percentile", "period", "run"]
).reset_index(drop=True)

annual_exceedance_by_run = annual_exceedance_by_run.sort_values(
    ["percentile", "run", "year"]
).reset_index(drop=True)

thresholds_by_run.to_csv(OUT_THRESHOLDS_BY_RUN, index=False)
period_percentiles_by_run.to_csv(
    OUT_PERIOD_PERCENTILES_BY_RUN,
    index=False,
)
annual_exceedance_by_run.to_csv(
    OUT_ANNUAL_EXCEEDANCE_BY_RUN,
    index=False,
)
errors_df.to_csv(OUT_ERRORS, index=False)


# ---------------------------------------------------------
# Period-specific percentile ensemble summary
# ---------------------------------------------------------

period_percentiles_ensemble = (
    period_percentiles_by_run
    .groupby(
        [
            "period",
            "period_label",
            "start_year",
            "end_year",
            "percentile",
            "percentile_value",
        ],
        as_index=False,
    )
    .agg(
        n_runs=("run", "count"),
        ensemble_mean_mm_day=("area_mean_percentile_mm_day", "mean"),
        ensemble_median_mm_day=("area_mean_percentile_mm_day", "median"),
        ensemble_min_mm_day=("area_mean_percentile_mm_day", "min"),
        ensemble_max_mm_day=("area_mean_percentile_mm_day", "max"),
        q25_mm_day=(
            "area_mean_percentile_mm_day",
            lambda values: np.nanpercentile(values, 25),
        ),
        q75_mm_day=(
            "area_mean_percentile_mm_day",
            lambda values: np.nanpercentile(values, 75),
        ),
        std_mm_day=("area_mean_percentile_mm_day", "std"),
    )
)

reference_percentile_means = (
    period_percentiles_ensemble.loc[
        period_percentiles_ensemble["period"]
        == "reference_1981_2010",
        ["percentile", "ensemble_mean_mm_day"],
    ]
    .set_index("percentile")["ensemble_mean_mm_day"]
)

period_percentiles_ensemble["delta_to_reference_mm_day"] = (
    period_percentiles_ensemble.apply(
        lambda row: (
            row["ensemble_mean_mm_day"]
            - reference_percentile_means.loc[row["percentile"]]
        ),
        axis=1,
    )
)

period_percentiles_ensemble["delta_percent_to_reference"] = (
    period_percentiles_ensemble.apply(
        lambda row: (
            row["delta_to_reference_mm_day"]
            / reference_percentile_means.loc[row["percentile"]]
            * 100
        ),
        axis=1,
    )
)

period_percentiles_ensemble.to_csv(
    OUT_PERIOD_PERCENTILES_ENSEMBLE,
    index=False,
)


# ---------------------------------------------------------
# Annual exceedance ensemble summary
# ---------------------------------------------------------

annual_exceedance_ensemble = (
    annual_exceedance_by_run
    .groupby(["year", "percentile"], as_index=False)
    .agg(
        n_runs=("run", "count"),
        ensemble_mean_days=("exceedance_days_area_mean", "mean"),
        ensemble_median_days=("exceedance_days_area_mean", "median"),
        ensemble_min_days=("exceedance_days_area_mean", "min"),
        ensemble_max_days=("exceedance_days_area_mean", "max"),
        q05_days=(
            "exceedance_days_area_mean",
            lambda values: np.nanpercentile(values, 5),
        ),
        q25_days=(
            "exceedance_days_area_mean",
            lambda values: np.nanpercentile(values, 25),
        ),
        q75_days=(
            "exceedance_days_area_mean",
            lambda values: np.nanpercentile(values, 75),
        ),
        q95_days=(
            "exceedance_days_area_mean",
            lambda values: np.nanpercentile(values, 95),
        ),
        std_days=("exceedance_days_area_mean", "std"),
    )
)

annual_exceedance_ensemble.to_csv(
    OUT_ANNUAL_EXCEEDANCE_ENSEMBLE,
    index=False,
)


# ---------------------------------------------------------
# Period exceedance summaries
# ---------------------------------------------------------

period_exceedance_by_run = (
    annual_exceedance_by_run.dropna(subset=["period"])
    .groupby(["run", "period", "percentile"], as_index=False)
    .agg(
        mean_exceedance_days_per_year=(
            "exceedance_days_area_mean",
            "mean",
        ),
        median_exceedance_days_per_year=(
            "exceedance_days_area_mean",
            "median",
        ),
        min_exceedance_days_per_year=(
            "exceedance_days_area_mean",
            "min",
        ),
        max_exceedance_days_per_year=(
            "exceedance_days_area_mean",
            "max",
        ),
        std_exceedance_days_per_year=(
            "exceedance_days_area_mean",
            "std",
        ),
        n_years=("year", "nunique"),
    )
)

period_exceedance_by_run["period_label"] = (
    period_exceedance_by_run["period"].map(PERIOD_LABELS)
)
period_exceedance_by_run["start_year"] = (
    period_exceedance_by_run["period"].map(
        lambda period: PERIODS[period][0]
    )
)
period_exceedance_by_run["end_year"] = (
    period_exceedance_by_run["period"].map(
        lambda period: PERIODS[period][1]
    )
)

for row in period_exceedance_by_run.itertuples():
    expected_years = PERIODS[row.period][1] - PERIODS[row.period][0] + 1
    if row.n_years != expected_years:
        raise ValueError(
            f"Incomplete period for {row.run}, {row.period}, "
            f"{row.percentile}: {row.n_years}/{expected_years} years"
        )

period_exceedance_by_run.to_csv(
    OUT_PERIOD_EXCEEDANCE_BY_RUN,
    index=False,
)

period_exceedance_ensemble = (
    period_exceedance_by_run
    .groupby(
        [
            "period",
            "period_label",
            "start_year",
            "end_year",
            "percentile",
        ],
        as_index=False,
    )
    .agg(
        n_runs=("run", "count"),
        ensemble_mean_days_per_year=(
            "mean_exceedance_days_per_year",
            "mean",
        ),
        ensemble_median_days_per_year=(
            "mean_exceedance_days_per_year",
            "median",
        ),
        ensemble_min_days_per_year=(
            "mean_exceedance_days_per_year",
            "min",
        ),
        ensemble_max_days_per_year=(
            "mean_exceedance_days_per_year",
            "max",
        ),
        q25_days_per_year=(
            "mean_exceedance_days_per_year",
            lambda values: np.nanpercentile(values, 25),
        ),
        q75_days_per_year=(
            "mean_exceedance_days_per_year",
            lambda values: np.nanpercentile(values, 75),
        ),
        std_days_per_year=(
            "mean_exceedance_days_per_year",
            "std",
        ),
    )
)

reference_exceedance_means = (
    period_exceedance_ensemble.loc[
        period_exceedance_ensemble["period"]
        == "reference_1981_2010",
        ["percentile", "ensemble_mean_days_per_year"],
    ]
    .set_index("percentile")["ensemble_mean_days_per_year"]
)

period_exceedance_ensemble["delta_to_reference_days_per_year"] = (
    period_exceedance_ensemble.apply(
        lambda row: (
            row["ensemble_mean_days_per_year"]
            - reference_exceedance_means.loc[row["percentile"]]
        ),
        axis=1,
    )
)

period_exceedance_ensemble["delta_percent_to_reference"] = (
    period_exceedance_ensemble.apply(
        lambda row: (
            row["delta_to_reference_days_per_year"]
            / reference_exceedance_means.loc[row["percentile"]]
            * 100
        ),
        axis=1,
    )
)

period_exceedance_ensemble.to_csv(
    OUT_PERIOD_EXCEEDANCE_ENSEMBLE,
    index=False,
)


# ---------------------------------------------------------
# Figure 1: Period-specific percentile intensity
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 7))

for percentile_label in PERCENTILES:
    subset = period_percentiles_ensemble[
        period_percentiles_ensemble["percentile"] == percentile_label
    ].set_index("period").reindex(PERIOD_ORDER)

    ax.plot(
        period_tick_labels(),
        subset["ensemble_mean_mm_day"],
        marker="o",
        linewidth=2.4,
        label=percentile_label,
    )

ax.set_title(
    "Wet-day precipitation percentiles across analysis periods"
)
ax.set_ylabel("Precipitation percentile (mm/day)")
ax.set_xlabel("Period")
ax.grid(alpha=0.25)
ax.legend(title="Percentile")
fig.tight_layout()
fig.savefig(
    FIGURE_DIR / "39_period_percentile_intensity.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ---------------------------------------------------------
# Figure 2: Percentile intensity boxplots
# ---------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

for ax, percentile_label in zip(axes, PERCENTILES):
    data = []
    for period_name in PERIOD_ORDER:
        values = period_percentiles_by_run.loc[
            (
                period_percentiles_by_run["period"] == period_name
            )
            & (
                period_percentiles_by_run["percentile"]
                == percentile_label
            ),
            "area_mean_percentile_mm_day",
        ].dropna()
        data.append(values.values)

    ax.boxplot(
        data,
        tick_labels=period_tick_labels(),
        showmeans=True,
    )
    ax.set_title(percentile_label)
    ax.set_ylabel("Precipitation percentile (mm/day)")
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Ensemble spread of wet-day precipitation percentiles",
    fontsize=18,
)
fig.tight_layout()
fig.savefig(
    FIGURE_DIR / "39_period_percentile_boxplots.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ---------------------------------------------------------
# Figures 3–5: Annual exceedances of reference thresholds
# ---------------------------------------------------------

for percentile_label in PERCENTILES:
    annual_subset = annual_exceedance_by_run[
        annual_exceedance_by_run["percentile"] == percentile_label
    ]
    ensemble_subset = annual_exceedance_ensemble[
        annual_exceedance_ensemble["percentile"] == percentile_label
    ].sort_values("year")

    fig, ax = plt.subplots(figsize=(14, 7))

    for _, run_data in annual_subset.groupby("run"):
        ax.plot(
            run_data["year"],
            run_data["exceedance_days_area_mean"],
            color="0.70",
            linewidth=0.7,
            alpha=0.45,
        )

    ax.fill_between(
        ensemble_subset["year"],
        ensemble_subset["q05_days"],
        ensemble_subset["q95_days"],
        alpha=0.18,
        label="5–95 % ensemble range",
    )
    ax.plot(
        ensemble_subset["year"],
        ensemble_subset["ensemble_mean_days"],
        linewidth=2.5,
        label="Ensemble mean",
    )
    ax.plot(
        ensemble_subset["year"],
        ensemble_subset["ensemble_median_days"],
        color="black",
        linestyle="--",
        linewidth=1.7,
        label="Ensemble median",
    )

    add_period_lines(ax)
    ax.set_title(
        f"Days exceeding the 1981–2010 {percentile_label} threshold"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Exceedance days (days/year)")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR
        / f"39_reference_{percentile_label.lower()}_exceedance_annual.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    rolling = (
        annual_subset
        .sort_values(["run", "year"])
        .copy()
    )
    rolling["rolling_value"] = (
        rolling
        .groupby("run")["exceedance_days_area_mean"]
        .transform(
            lambda values: values.rolling(
                ROLLING_WINDOW,
                center=True,
                min_periods=ROLLING_WINDOW,
            ).mean()
        )
    )

    rolling_ensemble = (
        rolling.dropna(subset=["rolling_value"])
        .groupby("year", as_index=False)
        .agg(
            ensemble_mean=("rolling_value", "mean"),
            ensemble_median=("rolling_value", "median"),
            q05=("rolling_value", lambda x: np.nanpercentile(x, 5)),
            q95=("rolling_value", lambda x: np.nanpercentile(x, 95)),
        )
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    for _, run_data in rolling.groupby("run"):
        ax.plot(
            run_data["year"],
            run_data["rolling_value"],
            color="0.70",
            linewidth=0.8,
            alpha=0.5,
        )

    ax.fill_between(
        rolling_ensemble["year"],
        rolling_ensemble["q05"],
        rolling_ensemble["q95"],
        alpha=0.18,
        label="5–95 % ensemble range",
    )
    ax.plot(
        rolling_ensemble["year"],
        rolling_ensemble["ensemble_mean"],
        linewidth=2.6,
        label=f"Ensemble mean ({ROLLING_WINDOW}-year rolling)",
    )
    ax.plot(
        rolling_ensemble["year"],
        rolling_ensemble["ensemble_median"],
        color="black",
        linestyle="--",
        linewidth=1.7,
        label=f"Ensemble median ({ROLLING_WINDOW}-year rolling)",
    )

    add_period_lines(ax)
    ax.set_title(
        f"Days exceeding the 1981–2010 {percentile_label} threshold\n"
        f"{ROLLING_WINDOW}-year rolling mean"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Exceedance days (days/year)")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR
        / (
            f"39_reference_{percentile_label.lower()}"
            "_exceedance_rolling_10yr.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ---------------------------------------------------------
# Figure 6: Period exceedance comparison
# ---------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

for ax, percentile_label in zip(axes, PERCENTILES):
    data = []
    for period_name in PERIOD_ORDER:
        values = period_exceedance_by_run.loc[
            (
                period_exceedance_by_run["period"] == period_name
            )
            & (
                period_exceedance_by_run["percentile"]
                == percentile_label
            ),
            "mean_exceedance_days_per_year",
        ].dropna()
        data.append(values.values)

    ax.boxplot(
        data,
        tick_labels=period_tick_labels(),
        showmeans=True,
    )
    ax.set_title(
        f"Reference {percentile_label} threshold"
    )
    ax.set_ylabel("Exceedance days (days/year)")
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Future frequency of events extreme under the 1981–2010 climate",
    fontsize=18,
)
fig.tight_layout()
fig.savefig(
    FIGURE_DIR / "39_reference_threshold_exceedance_boxplots.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# ---------------------------------------------------------
# Console output
# ---------------------------------------------------------

print("\nSaved tables:")
print(OUT_THRESHOLDS_BY_RUN)
print(OUT_PERIOD_PERCENTILES_BY_RUN)
print(OUT_PERIOD_PERCENTILES_ENSEMBLE)
print(OUT_ANNUAL_EXCEEDANCE_BY_RUN)
print(OUT_ANNUAL_EXCEEDANCE_ENSEMBLE)
print(OUT_PERIOD_EXCEEDANCE_BY_RUN)
print(OUT_PERIOD_EXCEEDANCE_ENSEMBLE)
print(OUT_ERRORS)

print("\nFigures saved in:")
print(FIGURE_DIR)

print("\nTables saved in:")
print(TABLE_DIR)

if errors_df.empty:
    print("\nNo processing errors.")
else:
    print("\nProcessing errors:")
    print(errors_df.to_string(index=False))

print("\nPeriod-specific percentile intensity:")
print(
    period_percentiles_ensemble[
        [
            "period_label",
            "percentile",
            "n_runs",
            "ensemble_mean_mm_day",
            "delta_to_reference_mm_day",
            "delta_percent_to_reference",
        ]
    ]
    .sort_values(["percentile", "start_year"])
    .round(3)
    .to_string(index=False)
)

print("\nFrequency above fixed 1981–2010 percentile thresholds:")
print(
    period_exceedance_ensemble[
        [
            "period_label",
            "percentile",
            "n_runs",
            "ensemble_mean_days_per_year",
            "delta_to_reference_days_per_year",
            "delta_percent_to_reference",
        ]
    ]
    .sort_values(["percentile", "start_year"])
    .round(3)
    .to_string(index=False)
)
