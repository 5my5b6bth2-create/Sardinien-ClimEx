#!/usr/bin/env python3
"""
index_script_template.py

Copy this file for a new index and change only:
- ANALYSIS configuration,
- calculate_one_year(),
- preferred variable names,
- central findings / interpretation after the first validated run.

Example filename:
    41_rx5day.py
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from climate_index_framework import (
    AnalysisConfig,
    ProjectConfig,
    area_mean,
    finalize_standard_index,
    precipitation_to_mm_per_day,
    process_annual_index,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=99,
    slug="replace_with_index_slug",
    index_name="Replace with index name",
    variable="pr",
    timescale="daily",
    value_column="index_value",
    value_label="Index value",
    unit="mm/day",
    plausible_min=0.0,
    plausible_max=None,
)


def calculate_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """
    Replace this function with the index-specific calculation.

    Required output:
        one finite scalar value for one run and one year.

    Spatial order should normally be:
        1. calculate the annual index at every grid cell,
        2. area-average the annual grid-cell index over Sardinia.
    """
    data = precipitation_to_mm_per_day(
        ds[variable_name].astype("float64")
    )

    if "time" not in data.dims:
        raise ValueError("Input variable has no time dimension.")

    if data.sizes["time"] < 360:
        raise ValueError(
            f"Too few daily values for {expected_year}: "
            f"{data.sizes['time']}"
        )

    data = data.where(data >= 0, 0)

    # EXAMPLE ONLY:
    annual_gridcell_index = data.max(dim="time", skipna=True)

    value = area_mean(annual_gridcell_index)

    return float(value.values)


annual_df, errors_df = process_annual_index(
    PROJECT,
    ANALYSIS,
    calculator=calculate_one_year,
    preferred_variable_names=("pr", "precipitation", "precip", "rr"),
)


results = finalize_standard_index(
    PROJECT,
    ANALYSIS,
    annual_df,
    errors_df,
    central_findings=[
        "Replace after validation with the first central finding.",
        "Replace after validation with the second central finding.",
    ],
    interpretation=(
        "Replace after validation with a concise scientific interpretation."
    ),
    methodological_note=(
        "Describe exactly how the index was calculated in space and time."
    ),
)

print("\nScript completed.")
