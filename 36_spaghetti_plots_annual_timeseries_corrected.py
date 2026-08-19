#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create annual ensemble time-series tables and spaghetti plots for Sardinia.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_BASE = PROJECT / "3_corrected_data"
TABLE_DIR = PROJECT / "7_tables" / "36_spaghetti_plots_annual_timeseries"
FIGURE_DIR = PROJECT / "6_figures" / "36_spaghetti_plots_annual_timeseries"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_TIMESERIES = TABLE_DIR / "36_annual_area_mean_timeseries_by_run.csv"
OUT_ENSEMBLE = TABLE_DIR / "36_annual_area_mean_ensemble_summary.csv"
OUT_ERRORS = TABLE_DIR / "36_processing_errors.csv"

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLES = {
    "tas": {
        "title": "Mean annual temperature",
        "ylabel": "Temperature (°C)",
        "color": "#D55E00",
    },
    "pr": {
        "title": "Annual precipitation",
        "ylabel": "Precipitation (mm/year)",
        "color": "#0072B2",
    },
    "hurs": {
        "title": "Mean relative humidity",
        "ylabel": "Relative humidity (%)",
        "color": "#009E73",
    },
}

ROLLING_WINDOW = 10

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}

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

def open_yearly_files(run, variable):
    folder = DATA_BASE / run / variable / "yearly"

    if not folder.exists():
        raise FileNotFoundError(f"Yearly folder not found: {folder}")

    files = sorted(
        f for f in folder.glob("*.nc")
        if not f.name.startswith("._")
    )

    if not files:
        raise FileNotFoundError(f"No yearly NetCDF files found in: {folder}")

    arrays = []

    for file_path in files:
        with xr.open_dataset(file_path) as ds:
            if variable in ds.data_vars:
                da = ds[variable]
            elif len(ds.data_vars) == 1:
                da = ds[next(iter(ds.data_vars))]
            else:
                raise KeyError(
                    f"Variable '{variable}' not found in {file_path.name}. "
                    f"Available variables: {list(ds.data_vars)}"
                )

            arrays.append(da.load())

    combined = xr.concat(arrays, dim="time").sortby("time")

    if combined.sizes.get("time", 0) == 0:
        raise ValueError(f"No time steps found for {run}/{variable}")

    return combined


def area_mean(da):
    spatial_dims = [d for d in da.dims if d != "time"]

    if "lat" in da.coords:
        weights = np.cos(np.deg2rad(da["lat"]))
        return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

    return da.mean(dim=spatial_dims, skipna=True)


def extract_years(time_values):
    years = []

    for value in time_values:
        if hasattr(value, "year"):
            years.append(int(value.year))
        else:
            years.append(int(str(value)[:4]))

    return np.asarray(years, dtype=int)


def add_period_lines(ax):
    boundaries = [1981, 2011, 2040, 2070, 2100]

    for year in boundaries:
        ax.axvline(
            year,
            color="0.72",
            linewidth=0.9,
            linestyle=":",
            zorder=0,
        )


# ---------------------------------------------------------
# Build annual area-mean time series
# ---------------------------------------------------------

rows = []
errors = []

for variable in VARIABLES:
    for run in tqdm(RUNS, desc=f"Reading {variable}"):
        try:
            da = open_yearly_files(run, variable)
            am = area_mean(da)
            years = extract_years(am["time"].values)

            for year, value in zip(years, am.values):
                rows.append({
                    "run": run,
                    "variable": variable,
                    "year": int(year),
                    "value": float(value),
                })

        except Exception as error:
            errors.append({
                "run": run,
                "variable": variable,
                "error": str(error),
            })
            print(f"Skipped {run}/{variable}: {error}")

ts = pd.DataFrame(rows)

if ts.empty:
    raise RuntimeError("No annual time-series values could be created.")

duplicate_mask = ts.duplicated(
    subset=["run", "variable", "year"],
    keep=False,
)
if duplicate_mask.any():
    duplicates = ts.loc[
        duplicate_mask,
        ["run", "variable", "year"],
    ].sort_values(["variable", "run", "year"])

    raise ValueError(
        "Duplicate run-variable-year combinations found:\n"
        + duplicates.to_string(index=False)
    )

ts = ts.sort_values(["variable", "run", "year"]).reset_index(drop=True)
ts.to_csv(OUT_TIMESERIES, index=False)

errors_df = pd.DataFrame(
    errors,
    columns=["run", "variable", "error"],
)
errors_df.to_csv(OUT_ERRORS, index=False)


# ---------------------------------------------------------
# Ensemble summary per year
# ---------------------------------------------------------

ensemble = (
    ts
    .groupby(["variable", "year"], as_index=False)
    .agg(
        n_runs=("value", "count"),
        ensemble_mean=("value", "mean"),
        ensemble_median=("value", "median"),
        ensemble_min=("value", "min"),
        ensemble_max=("value", "max"),
        q05=("value", lambda x: np.nanpercentile(x, 5)),
        q25=("value", lambda x: np.nanpercentile(x, 25)),
        q75=("value", lambda x: np.nanpercentile(x, 75)),
        q95=("value", lambda x: np.nanpercentile(x, 95)),
        std=("value", "std"),
    )
)

ensemble.to_csv(OUT_ENSEMBLE, index=False)


# ---------------------------------------------------------
# Raw annual spaghetti plots
# ---------------------------------------------------------

for variable, settings in VARIABLES.items():
    sub = ts[ts["variable"] == variable].copy()
    ens = ensemble[ensemble["variable"] == variable].copy()

    fig, ax = plt.subplots(figsize=(11, 6))

    for run, run_df in sub.groupby("run"):
        run_df = run_df.sort_values("year")
        ax.plot(
            run_df["year"],
            run_df["value"],
            color="0.65",
            linewidth=0.8,
            alpha=0.45,
        )

    ax.fill_between(
        ens["year"].values,
        ens["q05"].values,
        ens["q95"].values,
        color=settings["color"],
        alpha=0.15,
        label="5–95 % ensemble range",
    )

    ax.plot(
        ens["year"],
        ens["ensemble_mean"],
        color=settings["color"],
        linewidth=2.8,
        label="Ensemble mean",
    )

    ax.plot(
        ens["year"],
        ens["ensemble_median"],
        color="black",
        linewidth=1.6,
        linestyle="--",
        label="Ensemble median",
    )

    add_period_lines(ax)

    ax.set_title(f"{settings['title']} across ensemble members", pad=14)
    ax.set_xlabel("Year")
    ax.set_ylabel(settings["ylabel"])
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"36_{variable}_spaghetti_annual.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"36_{variable}_spaghetti_annual.pdf")
    plt.close(fig)


# ---------------------------------------------------------
# Smoothed spaghetti plots
# ---------------------------------------------------------

for variable, settings in VARIABLES.items():
    sub = ts[ts["variable"] == variable].copy()
    ens = ensemble[ensemble["variable"] == variable].sort_values("year").copy()

    fig, ax = plt.subplots(figsize=(11, 6))

    for run, run_df in sub.groupby("run"):
        run_df = run_df.sort_values("year").copy()
        run_df["rolling"] = run_df["value"].rolling(
            window=ROLLING_WINDOW,
            center=True,
            min_periods=5,
        ).mean()

        ax.plot(
            run_df["year"],
            run_df["rolling"],
            color="0.65",
            linewidth=0.9,
            alpha=0.45,
        )

    for col in ["ensemble_mean", "ensemble_median", "q05", "q95"]:
        ens[f"{col}_rolling"] = ens[col].rolling(
            window=ROLLING_WINDOW,
            center=True,
            min_periods=5,
        ).mean()

    ax.fill_between(
        ens["year"].values,
        ens["q05_rolling"].values,
        ens["q95_rolling"].values,
        color=settings["color"],
        alpha=0.15,
        label="5–95 % ensemble range",
    )

    ax.plot(
        ens["year"],
        ens["ensemble_mean_rolling"],
        color=settings["color"],
        linewidth=3,
        label=f"Ensemble mean ({ROLLING_WINDOW}-year rolling)",
    )

    ax.plot(
        ens["year"],
        ens["ensemble_median_rolling"],
        color="black",
        linewidth=1.6,
        linestyle="--",
        label=f"Ensemble median ({ROLLING_WINDOW}-year rolling)",
    )

    add_period_lines(ax)

    ax.set_title(
        f"{settings['title']} across ensemble members\n{ROLLING_WINDOW}-year rolling mean",
        pad=14,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(settings["ylabel"])
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"36_{variable}_spaghetti_rolling_{ROLLING_WINDOW}yr.png", dpi=300)
    fig.savefig(FIGURE_DIR / f"36_{variable}_spaghetti_rolling_{ROLLING_WINDOW}yr.pdf")
    plt.close(fig)


print("\nSaved tables:")
print(OUT_TIMESERIES)
print(OUT_ENSEMBLE)
print(OUT_ERRORS)

print("\nFigures saved in:")
print(FIGURE_DIR)

print("\nTables saved in:")
print(TABLE_DIR)

print("\nAvailable variables and run counts:")
print(ts.groupby("variable")["run"].nunique().to_string())

if errors_df.empty:
    print("\nNo processing errors.")
else:
    print("\nRuns with processing errors:")
    print(errors_df.to_string(index=False))