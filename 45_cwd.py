#!/usr/bin/env python3
"""
Script 45: CWD for the ClimEx Sardinia ensemble.

Index definition
----------------
CWD (Consecutive Wet Days) is the annual maximum number of consecutive
calendar days with daily precipitation greater than or equal to 1.0 mm/day.

Calculation order
-----------------
1. Open daily precipitation for one year.
2. Convert precipitation to mm/day and restrict the data to the expected year.
3. At every grid cell, classify wet days as precipitation >= 1.0 mm/day.
4. Determine the longest consecutive wet-day sequence within that calendar year.
5. Calculate the area-weighted mean of the grid-cell annual CWD values over
   Sardinia.

The resulting value is therefore an area-averaged local annual CWD. The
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
    script_number=45,
    slug="cwd",
    index_name="Consecutive Wet Days (CWD)",
    variable="pr",
    timescale="daily",
    value_column="cwd_days",
    value_label="CWD",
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

WET_DAY_THRESHOLD_MM = 1.0
MIN_DAYS_CURRENT_YEAR = 360


def longest_true_run_1d(values: np.ndarray) -> float:
    """
    Return the longest consecutive run of True values in a one-dimensional array.

    Missing values are treated as breaks in a sequence. NaN is returned only
    when the complete input series is missing.
    """
    values = np.asarray(values)

    if values.size == 0:
        return np.nan

    usable = ~pd.isna(values)

    if not usable.any():
        return np.nan

    boolean_values = np.where(usable, values, False).astype(bool)

    if not boolean_values.any():
        return 0.0

    padded = np.concatenate(([False], boolean_values, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return float(np.max(ends - starts))


def calculate_cwd_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Calculate one annual, Sardinia-mean CWD value."""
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
    # Existing missing values remain missing.
    precipitation = precipitation.where(
        precipitation.isnull() | (precipitation >= 0.0),
        0.0,
    )

    # ETCCDI wet-day definition: daily precipitation >= 1.0 mm/day.
    # Missing values remain NaN so that they interrupt a sequence.
    wet_day_mask = xr.where(
        precipitation.notnull(),
        precipitation >= WET_DAY_THRESHOLD_MM,
        np.nan,
    )

    gridcell_cwd = xr.apply_ufunc(
        longest_true_run_1d,
        wet_day_mask,
        input_core_dims=[["time"]],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    valid_grid_cells = int(np.isfinite(gridcell_cwd.values).sum())
    if valid_grid_cells == 0:
        raise ValueError("No valid grid-cell CWD values were calculated.")

    sardinia_mean = area_mean(gridcell_cwd)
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
    print("CWD PERIOD SUMMARY")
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
        calculator=calculate_cwd_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            "The table above reports simulated CWD period means and their changes relative to 1981-2010.",
            "CWD measures the longest annual sequence of wet days and complements CDD, precipitation totals and precipitation-intensity indices.",
            "The final scientific interpretation should consider period changes, interannual variability and ensemble spread.",
        ],
        interpretation=(
            "An increase in CWD indicates longer uninterrupted periods with at "
            "least 1.0 mm/day of precipitation. A decrease indicates shorter "
            "maximum wet spells. CWD does not describe the total precipitation "
            "amount or the intensity of individual precipitation events."
        ),
        methodological_note=(
            "A wet day was defined as daily precipitation greater than or equal "
            "to 1.0 mm/day. For each calendar year and Sardinian grid cell, the "
            "longest sequence of consecutive wet days was calculated. Sequences "
            "were not continued across calendar-year boundaries. The reported "
            "annual value is the latitude-weighted spatial mean of the grid-cell "
            "CWD values."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nScript 45 completed successfully.")


if __name__ == "__main__":
    main()
