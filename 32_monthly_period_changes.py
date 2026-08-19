#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 18:34:40 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calculate and plot monthly climate means and changes for defined periods.

Outputs:
- Monthly values per ensemble run
- Ensemble summaries
- Monthly climatology plots
- Monthly change plots relative to 1981–2010
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT = Path(
    "/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0"
)

DATA_BASE = PROJECT / "3_corrected_data"

TABLE_DIR = (
    PROJECT
    / "7_tables"
    / "32_monthly_period_changes"
)

FIGURE_DIR = (
    PROJECT
    / "6_figures"
    / "32_monthly_period_changes"
)

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_BY_RUN = (
    TABLE_DIR
    / "32_monthly_period_changes_by_run.csv"
)

OUT_SUMMARY = (
    TABLE_DIR
    / "32_monthly_period_changes_ensemble_summary.csv"
)

OUT_PRESENTATION = (
    TABLE_DIR
    / "32_monthly_period_changes_presentation_table.csv"
)


# ---------------------------------------------------------
# Runs, variables and periods
# ---------------------------------------------------------

RUNS = [
    f"kb{chr(i)}"
    for i in range(ord("a"), ord("z") + 1)
]

VARIABLES = {
    "tas": {
        "unit": "°C",
        "ylabel": "Temperature (°C)",
        "title": "Monthly mean temperature",
        "outfile": "monthly_tas_period_changes.png",
    },
    "pr": {
        "unit": "mm/month",
        "ylabel": "Precipitation (mm/month)",
        "title": "Monthly precipitation",
        "outfile": "monthly_pr_period_changes.png",
    },
    "hurs": {
        "unit": "%",
        "ylabel": "Relative humidity (%)",
        "title": "Monthly mean relative humidity",
        "outfile": "monthly_hurs_period_changes.png",
    },
}

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}

PERIOD_ORDER = list(PERIODS.keys())

FUTURE_PERIODS = [
    "near_2011_2039",
    "mid_2040_2069",
    "far_2070_2099",
]

PERIOD_LABELS = {
    "reference_1981_2010": "1981–2010 Reference",
    "near_2011_2039": "2011–2039 Near Future",
    "mid_2040_2069": "2040–2069 Mid Future",
    "far_2070_2099": "2070–2099 Far Future",
}

MONTH_LABELS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

REFERENCE_PERIOD = "reference_1981_2010"


# ---------------------------------------------------------
# Plot settings
# ---------------------------------------------------------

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

def open_monthly_files(run, variable):
    """
    Open all corrected monthly files for one run and variable.
    """

    folder = DATA_BASE / run / variable / "monthly"

    files = sorted(
        file
        for file in folder.glob("*.nc")
        if not file.name.startswith("._")
    )

    if not files:
        raise FileNotFoundError(
            f"No monthly NetCDF files found in:\n{folder}"
        )

    arrays = []

    for file in files:
        with xr.open_dataset(file) as ds:
            if variable in ds.data_vars:
                da = ds[variable]
            else:
                first_variable = list(ds.data_vars)[0]
                da = ds[first_variable]

            arrays.append(da.load())

    combined = xr.concat(arrays, dim="time")

    return combined.sortby("time")


def area_mean(da):
    """
    Calculate the spatial mean.

    Latitude weighting is applied when a latitude coordinate
    is available.
    """

    spatial_dims = [
        dim
        for dim in da.dims
        if dim != "time"
    ]

    if "lat" in da.coords:
        weights = np.cos(np.deg2rad(da["lat"]))

        return da.weighted(weights).mean(
            dim=spatial_dims,
            skipna=True,
        )

    return da.mean(
        dim=spatial_dims,
        skipna=True,
    )


def time_to_year_month(time_values):
    """
    Convert time coordinates to arrays of years and months.
    """

    time_strings = (
        pd.Series(time_values.astype(str))
        .str.slice(0, 10)
    )

    datetimes = pd.to_datetime(time_strings)

    return (
        datetimes.dt.year.values,
        datetimes.dt.month.values,
    )


# ---------------------------------------------------------
# Calculate monthly period means per run
# ---------------------------------------------------------

rows = []

for variable in VARIABLES:

    for run in tqdm(
        RUNS,
        desc=f"Processing {variable}",
    ):

        try:
            da = open_monthly_files(
                run=run,
                variable=variable,
            )

            spatial_mean = area_mean(da)

            years, months = time_to_year_month(
                spatial_mean["time"].values
            )

            time_series = pd.DataFrame({
                "year": years,
                "month": months,
                "value": spatial_mean.values,
            })

            for period_name, (
                start_year,
                end_year,
            ) in PERIODS.items():

                period_df = time_series[
                    (
                        time_series["year"]
                        >= start_year
                    )
                    & (
                        time_series["year"]
                        <= end_year
                    )
                ]

                for month in range(1, 13):

                    month_df = period_df[
                        period_df["month"] == month
                    ]

                    if len(month_df) > 0:
                        monthly_mean = (
                            month_df["value"].mean()
                        )
                    else:
                        monthly_mean = np.nan

                    rows.append({
                        "run": run,
                        "variable": variable,
                        "unit": VARIABLES[
                            variable
                        ]["unit"],
                        "period": period_name,
                        "start_year": start_year,
                        "end_year": end_year,
                        "month": month,
                        "month_label": (
                            MONTH_LABELS[month - 1]
                        ),
                        "n_values": len(month_df),
                        "value": monthly_mean,
                        "error": "",
                    })

        except Exception as error:

            rows.append({
                "run": run,
                "variable": variable,
                "unit": VARIABLES[
                    variable
                ]["unit"],
                "period": "ERROR",
                "start_year": np.nan,
                "end_year": np.nan,
                "month": np.nan,
                "month_label": "",
                "n_values": 0,
                "value": np.nan,
                "error": str(error),
            })


by_run = pd.DataFrame(rows)


# ---------------------------------------------------------
# Report failed runs
# ---------------------------------------------------------

error_rows = by_run[
    by_run["period"] == "ERROR"
].copy()

if not error_rows.empty:

    print("\nRuns with errors:")

    print(
        error_rows[
            [
                "run",
                "variable",
                "error",
            ]
        ].to_string(index=False)
    )


# ---------------------------------------------------------
# Add monthly changes relative to reference
# ---------------------------------------------------------

reference = (
    by_run[
        by_run["period"] == REFERENCE_PERIOD
    ][
        [
            "run",
            "variable",
            "month",
            "value",
        ]
    ]
    .rename(
        columns={
            "value": "reference_value"
        }
    )
)

by_run = by_run.merge(
    reference,
    on=[
        "run",
        "variable",
        "month",
    ],
    how="left",
)

by_run["delta_absolute"] = (
    by_run["value"]
    - by_run["reference_value"]
)

by_run["delta_percent"] = np.where(
    by_run["variable"] == "pr",
    (
        by_run["delta_absolute"]
        / by_run["reference_value"]
    )
    * 100,
    np.nan,
)

by_run.to_csv(
    OUT_BY_RUN,
    index=False,
)


# ---------------------------------------------------------
# Ensemble summary
# ---------------------------------------------------------

summary = (
    by_run[
        by_run["period"] != "ERROR"
    ]
    .groupby(
        [
            "variable",
            "unit",
            "period",
            "start_year",
            "end_year",
            "month",
            "month_label",
        ],
        as_index=False,
    )
    .agg(
        n_runs=("value", "count"),
        ensemble_mean=("value", "mean"),
        ensemble_median=("value", "median"),
        ensemble_min=("value", "min"),
        ensemble_max=("value", "max"),
        reference_mean=(
            "reference_value",
            "mean",
        ),
        delta_mean=(
            "delta_absolute",
            "mean",
        ),
        delta_median=(
            "delta_absolute",
            "median",
        ),
        delta_min=(
            "delta_absolute",
            "min",
        ),
        delta_max=(
            "delta_absolute",
            "max",
        ),
        delta_percent_mean=(
            "delta_percent",
            "mean",
        ),
        delta_percent_median=(
            "delta_percent",
            "median",
        ),
        delta_percent_min=(
            "delta_percent",
            "min",
        ),
        delta_percent_max=(
            "delta_percent",
            "max",
        ),
    )
)

period_order_map = {
    period: index
    for index, period in enumerate(
        PERIOD_ORDER
    )
}

summary["period_order"] = (
    summary["period"].map(
        period_order_map
    )
)

summary = summary.sort_values(
    [
        "variable",
        "period_order",
        "month",
    ]
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# ---------------------------------------------------------
# Validate completeness
# ---------------------------------------------------------

expected_combinations = {
    (
        variable,
        period,
        month,
    )
    for variable in VARIABLES
    for period in PERIOD_ORDER
    for month in range(1, 13)
}

available_combinations = set(
    zip(
        summary["variable"],
        summary["period"],
        summary["month"],
    )
)

missing_combinations = sorted(
    expected_combinations
    - available_combinations
)

if missing_combinations:

    missing_text = "\n".join(
        (
            f"  - {variable}, "
            f"{period}, month {month}"
        )
        for (
            variable,
            period,
            month,
        ) in missing_combinations
    )

    raise ValueError(
        "The ensemble summary is incomplete.\n"
        "Missing combinations:\n"
        f"{missing_text}"
    )


# ---------------------------------------------------------
# Plot monthly climatologies per period
# ---------------------------------------------------------

for variable, settings in VARIABLES.items():

    sub = summary[
        summary["variable"] == variable
    ].copy()

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    for period in PERIOD_ORDER:

        period_data = sub[
            sub["period"] == period
        ].sort_values("month")

        ax.plot(
            period_data["month"],
            period_data["ensemble_mean"],
            marker="o",
            linewidth=2.2,
            label=PERIOD_LABELS[period],
        )

    ax.set_title(
        settings["title"],
        pad=14,
    )

    ax.set_ylabel(
        settings["ylabel"]
    )

    ax.set_xticks(
        range(1, 13)
    )

    ax.set_xticklabels(
        MONTH_LABELS
    )

    ax.grid(
        True,
        axis="y",
        alpha=0.25,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=True,
        ncol=1,
    )

    fig.tight_layout()

    png_path = (
        FIGURE_DIR
        / settings["outfile"]
    )

    pdf_path = png_path.with_suffix(
        ".pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
    )

    fig.savefig(
        pdf_path
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot monthly changes relative to reference
# ---------------------------------------------------------

for variable, settings in VARIABLES.items():

    sub = summary[
        (
            summary["variable"]
            == variable
        )
        & (
            summary["period"]
            != REFERENCE_PERIOD
        )
    ].copy()

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    for period in FUTURE_PERIODS:

        period_data = sub[
            sub["period"] == period
        ].sort_values("month")

        if variable == "pr":

            y_values = period_data[
                "delta_percent_mean"
            ]

            ylabel = (
                "Change relative to "
                "1981–2010 (%)"
            )

        elif variable == "hurs":

            y_values = period_data[
                "delta_mean"
            ]

            ylabel = (
                "Change relative to "
                "1981–2010 "
                "(percentage points)"
            )

        else:

            y_values = period_data[
                "delta_mean"
            ]

            ylabel = (
                "Change relative to "
                "1981–2010 (°C)"
            )

        ax.plot(
            period_data["month"],
            y_values,
            marker="o",
            linewidth=2.2,
            label=PERIOD_LABELS[period],
        )

    ax.axhline(
        0,
        linewidth=1,
        color="0.6",
        alpha=0.8,
    )

    ax.set_title(
        (
            f"{settings['title']} change "
            "relative to 1981–2010"
        ),
        pad=14,
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xticks(
        range(1, 13)
    )

    ax.set_xticklabels(
        MONTH_LABELS
    )

    ax.grid(
        True,
        axis="y",
        alpha=0.25,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=True,
        ncol=1,
    )

    fig.tight_layout()

    output_name = (
        settings["outfile"]
        .replace(
            ".png",
            "_delta.png",
        )
    )

    png_path = (
        FIGURE_DIR
        / output_name
    )

    pdf_path = png_path.with_suffix(
        ".pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
    )

    fig.savefig(
        pdf_path
    )

    plt.close(fig)


# ---------------------------------------------------------
# Save rounded presentation table
# ---------------------------------------------------------

presentation = summary.copy()

presentation = presentation.round(2)

presentation.to_csv(
    OUT_PRESENTATION,
    index=False,
)


# ---------------------------------------------------------
# Final status
# ---------------------------------------------------------

print("\nSaved tables:")

print(OUT_BY_RUN)
print(OUT_SUMMARY)
print(OUT_PRESENTATION)

print("\nSaved figures in:")

print(FIGURE_DIR)