#!/usr/bin/env python3
"""
Script 41: Rx5day for the ClimEx Sardinia ensemble.

Index definition
----------------
Rx5day is the annual maximum precipitation accumulated over five consecutive
calendar days.

Calculation order
-----------------
1. Open daily precipitation for the current year.
2. Add the final four days of the previous year when available, so five-day
   windows ending during the current year can cross the year boundary.
3. Calculate rolling five-day precipitation sums at every grid cell.
4. Select rolling-window end dates belonging to the current year.
5. Determine the annual maximum five-day sum at every grid cell.
6. Calculate the area-weighted mean of these local annual maxima over Sardinia.

The resulting value is therefore an area-averaged local annual Rx5day, not the
single largest five-day total found anywhere on Sardinia.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework import (
    AnalysisConfig,
    ProjectConfig,
    area_mean,
    finalize_standard_index,
    find_year_file,
    identify_data_variable,
    open_dataset_cftime,
    precipitation_to_mm_per_day,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=41,
    slug="rx5day",
    index_name="Annual maximum 5-day precipitation (Rx5day)",
    variable="pr",
    timescale="daily",
    value_column="rx5day_mm",
    value_label="Rx5day",
    unit="mm/5 days",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=2500.0,
)

PREFERRED_VARIABLE_NAMES = (
    "pr",
    "precipitation",
    "precip",
    "rr",
)

ROLLING_DAYS = 5
PREVIOUS_DAYS_NEEDED = ROLLING_DAYS - 1
MIN_DAYS_CURRENT_YEAR = 360


def read_daily_precipitation(path: Path) -> xr.DataArray:
    """Read one annual file and return loaded daily precipitation in mm/day."""
    with open_dataset_cftime(path) as ds:
        variable_name = identify_data_variable(
            ds,
            preferred_names=PREFERRED_VARIABLE_NAMES,
        )
        precipitation = precipitation_to_mm_per_day(
            ds[variable_name].astype("float64")
        )

        if "time" not in precipitation.dims:
            raise ValueError("Input precipitation variable has no time dimension.")

        precipitation = precipitation.load()

    precipitation = precipitation.where(precipitation >= 0, 0)
    return precipitation


def remove_duplicate_times(data: xr.DataArray) -> xr.DataArray:
    """Sort by time and retain the first occurrence of duplicate timestamps."""
    data = data.sortby("time")
    time_index = data.get_index("time")
    keep = ~time_index.duplicated(keep="first")
    return data.isel(time=np.flatnonzero(keep))


def calculate_rx5day_for_year(
    current_path: Path,
    expected_year: int,
    previous_path: Path | None,
) -> float:
    """Calculate one annual, Sardinia-mean Rx5day value."""
    current = read_daily_precipitation(current_path)

    current_year_mask = current["time"].dt.year == expected_year
    current = current.sel(time=current_year_mask)

    if current.sizes.get("time", 0) < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Too few daily values for {expected_year}: "
            f"{current.sizes.get('time', 0)}"
        )

    pieces: list[xr.DataArray] = []

    if previous_path is not None:
        previous = read_daily_precipitation(previous_path)
        previous_year_mask = previous["time"].dt.year == expected_year - 1
        previous = previous.sel(time=previous_year_mask)

        if previous.sizes.get("time", 0) >= PREVIOUS_DAYS_NEEDED:
            pieces.append(previous.isel(time=slice(-PREVIOUS_DAYS_NEEDED, None)))

    pieces.append(current)

    combined = xr.concat(
        pieces,
        dim="time",
        coords="minimal",
        compat="override",
        join="exact",
    )
    combined = remove_duplicate_times(combined)

    rolling_five_day_sum = combined.rolling(
        time=ROLLING_DAYS,
        min_periods=ROLLING_DAYS,
    ).sum()

    endpoint_in_current_year = (
        rolling_five_day_sum["time"].dt.year == expected_year
    )
    rolling_current_year = rolling_five_day_sum.sel(
        time=endpoint_in_current_year
    )

    if rolling_current_year.sizes.get("time", 0) == 0:
        raise ValueError(
            f"No valid five-day windows ending in {expected_year}."
        )

    annual_gridcell_maximum = rolling_current_year.max(
        dim="time",
        skipna=True,
    )

    valid_grid_cells = int(
        np.isfinite(annual_gridcell_maximum.values).sum()
    )
    if valid_grid_cells == 0:
        raise ValueError(
            "No valid grid cells after calculating the annual Rx5day maximum."
        )

    sardinia_mean = area_mean(annual_gridcell_maximum)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )
    return value


def process_all_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate Rx5day for every ensemble run and year."""
    annual_records: list[dict] = []
    error_records: list[dict] = []

    print("=" * 78)
    print("SCRIPT 41: Rx5day")
    print("Annual maximum 5-day precipitation over Sardinia")
    print("=" * 78)

    for run in ANALYSIS.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")

        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            current_path = find_year_file(
                PROJECT,
                ANALYSIS,
                run,
                year,
            )

            if current_path is None:
                error_records.append({
                    "run": run,
                    "year": year,
                    "stage": "file_search",
                    "error": "Current-year daily precipitation file not found",
                })
                continue

            previous_path = None
            if year > ANALYSIS.start_year:
                previous_path = find_year_file(
                    PROJECT,
                    ANALYSIS,
                    run,
                    year - 1,
                )

            try:
                value = calculate_rx5day_for_year(
                    current_path=current_path,
                    expected_year=year,
                    previous_path=previous_path,
                )

                annual_records.append({
                    "run": run,
                    "year": year,
                    ANALYSIS.value_column: value,
                    "source_file": str(current_path),
                    "previous_year_file": (
                        str(previous_path) if previous_path is not None else ""
                    ),
                    "used_previous_year_days": previous_path is not None,
                })
                valid_years += 1

            except Exception as exc:
                error_records.append({
                    "run": run,
                    "year": year,
                    "stage": "rx5day_calculation",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        print(f"  Valid years: {valid_years}")

    annual_df = pd.DataFrame(annual_records)
    errors_df = pd.DataFrame(
        error_records,
        columns=["run", "year", "stage", "error"],
    )

    if annual_df.empty:
        error_output_dir = PROJECT.tables_root / ANALYSIS.folder_name
        error_output_dir.mkdir(parents=True, exist_ok=True)
        error_output_path = (
            error_output_dir
            / f"{ANALYSIS.prefix}_processing_errors.csv"
        )
        errors_df.to_csv(error_output_path, index=False)

        first_errors = errors_df.head(5)["error"].tolist()
        error_preview = " | ".join(first_errors)

        raise RuntimeError(
            "No Rx5day values were calculated. "
            f"Processing errors were written to: {error_output_path}. "
            f"First errors: {error_preview}"
        )

    annual_df = annual_df.sort_values(["run", "year"]).reset_index(drop=True)
    return annual_df, errors_df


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
    print("RX5DAY PERIOD SUMMARY")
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
    annual_df, errors_df = process_all_runs()

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            "The table above reports the simulated period means and their changes relative to 1981-2010.",
            "The direction, magnitude and ensemble spread of the Rx5day signal should be interpreted after the generated tables and figures have been validated.",
            "Rx5day complements Rx1day by describing persistent multi-day heavy-precipitation episodes rather than isolated one-day maxima.",
        ],
        interpretation=(
            "Rx5day represents the strongest five-consecutive-day precipitation "
            "accumulation in each year. The final interpretation should be based "
            "on the validated period changes, interannual variability and ensemble "
            "spread produced by this script."
        ),
        methodological_note=(
            "Five-day precipitation sums were calculated at each Sardinian grid "
            "cell before selecting the annual maximum. The final annual value is "
            "the area-weighted mean of these local grid-cell maxima. Rolling "
            "windows ending in the current year may include up to four days from "
            "the previous year. The result is not the single largest five-day "
            "event anywhere on Sardinia."
        ),
    )

    print_period_summary(results["period_ensemble"])

    print("\nScript 41 completed successfully.")
    print(
        "After validation, the neutral key-findings text can be replaced with "
        "the numerical scientific interpretation."
    )


if __name__ == "__main__":
    main()
