#!/usr/bin/env python3
"""
Script 43: CDD for the ClimEx Sardinia ensemble.

Index definition
----------------
CDD (Consecutive Dry Days) is the annual maximum number of consecutive
calendar days with daily precipitation below 1.0 mm/day.

Calculation order
-----------------
1. Open daily precipitation for one year.
2. Convert precipitation to mm/day and restrict the data to the expected year.
3. At every grid cell, classify dry days as precipitation < 1.0 mm/day.
4. Determine the longest consecutive dry-day sequence within that calendar year.
5. Calculate the area-weighted mean of the grid-cell annual CDD values over
   Sardinia.

The resulting value is therefore an area-averaged local annual CDD. The
consecutive-day calculation is performed independently within each calendar
year; sequences are not continued across year boundaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework import (
    AnalysisConfig,
    ProjectConfig,
    area_mean,
    finalize_standard_index,
    precipitation_to_mm_per_day,
    process_annual_index,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=43,
    slug="cdd",
    index_name="Consecutive Dry Days (CDD)",
    variable="pr",
    timescale="daily",
    value_column="cdd_days",
    value_label="CDD",
    unit="days",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=365.0,
)

PREFERRED_VARIABLE_NAMES = (
    "pr",
    "precipitation",
    "precip",
    "rr",
)

DRY_DAY_THRESHOLD_MM = 1.0
MIN_DAYS_CURRENT_YEAR = 360


def longest_true_run_1d(values: np.ndarray) -> float:
    """
    Return the longest consecutive run of True values in a one-dimensional array.

    Missing values are treated as breaks in a sequence. The function returns
    NaN only when the input contains no finite/usable observations.
    """
    values = np.asarray(values)

    if values.size == 0:
        return np.nan

    values = np.where(pd.isna(values), False, values).astype(bool)

    if not values.any():
        return 0.0

    padded = np.concatenate(([False], values, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return float(np.max(ends - starts))


def calculate_cdd_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Calculate one annual, Sardinia-mean CDD value."""
    precipitation = precipitation_to_mm_per_day(
        ds[variable_name].astype("float64")
    )

    if "time" not in precipitation.dims:
        raise ValueError("Input precipitation variable has no time dimension.")

    precipitation = precipitation.sel(
        time=precipitation["time"].dt.year == expected_year
    )

    n_days = precipitation.sizes.get("time", 0)
    if n_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Too few daily values for {expected_year}: {n_days}"
        )

    # Negative precipitation values are physically implausible and are set to zero.
    precipitation = precipitation.where(precipitation >= 0, 0)

    # Preserve missing values so they break rather than extend dry-day sequences.
    dry_day_mask = xr.where(
        precipitation.notnull(),
        precipitation < DRY_DAY_THRESHOLD_MM,
        np.nan,
    )

    gridcell_cdd = xr.apply_ufunc(
        longest_true_run_1d,
        dry_day_mask,
        input_core_dims=[["time"]],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    valid_grid_cells = int(np.isfinite(gridcell_cdd.values).sum())
    if valid_grid_cells == 0:
        raise ValueError("No valid grid-cell CDD values were calculated.")

    sardinia_mean = area_mean(gridcell_cdd)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )
    return value


def print_period_summary(period_ensemble_df: pd.DataFrame) -> None:
    """Print the most important period values after all outputs are complete."""
    columns = [
        "period",
        "ensemble_mean",
        "ensemble_mean_absolute_change",
        "ensemble_mean_relative_change_percent",
        "n_runs",
    ]

    print("\n" + "=" * 78)
    print("CDD PERIOD SUMMARY")
    print("=" * 78)
    print(
        period_ensemble_df[columns].to_string(
            index=False,
            formatters={
                "ensemble_mean": "{:.2f}".format,
                "ensemble_mean_absolute_change": "{:+.2f}".format,
                "ensemble_mean_relative_change_percent": "{:+.2f}".format,
            },
        )
    )


def main() -> None:
    annual_df, errors_df = process_annual_index(
        project=PROJECT,
        analysis=ANALYSIS,
        calculator=calculate_cdd_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            "The table above reports simulated CDD period means and their changes relative to 1981-2010.",
            "CDD measures the longest annual dry spell and should be interpreted together with wet-day frequency, PRCPTOT and precipitation-intensity indices.",
            "The final scientific interpretation should consider the period changes, interannual variability and ensemble spread.",
        ],
        interpretation=(
            "An increase in CDD indicates longer annual dry spells and therefore "
            "greater potential for seasonal water stress and drought impacts. "
            "A decrease indicates shorter maximum dry spells. CDD does not by "
            "itself describe annual precipitation totals or drought severity."
        ),
        methodological_note=(
            "A dry day was defined as daily precipitation below 1.0 mm/day. "
            "For each calendar year and Sardinian grid cell, the longest sequence "
            "of consecutive dry days was calculated. Sequences were not continued "
            "across calendar-year boundaries. The reported annual value is the "
            "latitude-weighted spatial mean of the grid-cell CDD values."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nScript 43 completed successfully.")


if __name__ == "__main__":
    main()
