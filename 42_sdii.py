#!/usr/bin/env python3
"""
Script 42: SDII for the ClimEx Sardinia ensemble.

Index definition
----------------
SDII (Simple Daily Intensity Index) is the annual precipitation total on wet
calendar days divided by the number of wet days. A wet day is defined as a day
with precipitation greater than or equal to 1.0 mm/day.

Calculation order
-----------------
1. Open daily precipitation for one year.
2. Convert precipitation to mm/day and restrict the data to the expected year.
3. At every grid cell, identify wet days (precipitation >= 1.0 mm/day).
4. Divide the annual wet-day precipitation total by the number of wet days.
5. Calculate the area-weighted mean of the grid-cell SDII values over Sardinia.

The resulting value is therefore an area-averaged local annual SDII.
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
    script_number=42,
    slug="sdii",
    index_name="Simple Daily Intensity Index (SDII)",
    variable="pr",
    timescale="daily",
    value_column="sdii_mm_per_wet_day",
    value_label="SDII",
    unit="mm/wet day",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=500.0,
)

PREFERRED_VARIABLE_NAMES = (
    "pr",
    "precipitation",
    "precip",
    "rr",
)

WET_DAY_THRESHOLD_MM = 1.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_sdii_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Calculate one annual, Sardinia-mean SDII value."""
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

    precipitation = precipitation.where(precipitation >= 0, 0)
    wet_day_mask = precipitation >= WET_DAY_THRESHOLD_MM

    wet_day_total = precipitation.where(wet_day_mask).sum(
        dim="time",
        skipna=True,
    )
    wet_day_count = wet_day_mask.sum(dim="time")

    gridcell_sdii = xr.where(
        wet_day_count > 0,
        wet_day_total / wet_day_count,
        np.nan,
    )

    valid_grid_cells = int(np.isfinite(gridcell_sdii.values).sum())
    if valid_grid_cells == 0:
        raise ValueError("No grid cells contain at least one wet day.")

    sardinia_mean = area_mean(gridcell_sdii)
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
    print("SDII PERIOD SUMMARY")
    print("=" * 78)
    print(
        period_ensemble_df[columns].to_string(
            index=False,
            formatters={
                "ensemble_mean": "{:.3f}".format,
                "ensemble_mean_absolute_change": "{:+.3f}".format,
                "ensemble_mean_relative_change_percent": "{:+.2f}".format,
            },
        )
    )


def main() -> None:
    annual_df, errors_df = process_annual_index(
        project=PROJECT,
        analysis=ANALYSIS,
        calculator=calculate_sdii_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            "The table above reports the simulated SDII period means and their changes relative to 1981-2010.",
            "SDII measures mean precipitation intensity on wet days and should be interpreted together with changes in wet-day frequency and annual precipitation totals.",
            "The final scientific interpretation should be based on the validated period changes, interannual variability and ensemble spread.",
        ],
        interpretation=(
            "An increase in SDII indicates that precipitation falling on wet "
            "days becomes more intense on average. A decrease indicates lower "
            "mean wet-day intensity. SDII alone does not show whether wet days "
            "become more or less frequent."
        ),
        methodological_note=(
            "A wet day was defined as daily precipitation greater than or equal "
            "to 1.0 mm/day. SDII was calculated independently at each Sardinian "
            "grid cell as annual wet-day precipitation divided by wet-day count. "
            "The annual index reported here is the latitude-weighted spatial mean "
            "of those grid-cell SDII values."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nScript 42 completed successfully.")


if __name__ == "__main__":
    main()
