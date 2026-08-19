#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calculate the ETCCDI R10mm index for Sardinia from daily precipitation data.

R10mm is defined as the number of days with daily precipitation
greater than or equal to 10 mm. Results are calculated per grid cell
and then spatially averaged over Sardinia.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_BASE = PROJECT / "3_corrected_data"

TABLE_DIR = PROJECT / "7_tables" / "37_heavy_precipitation_days_R10mm"
FIGURE_DIR = PROJECT / "6_figures" / "37_heavy_precipitation_days_R10mm"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

OUT_ANNUAL_BY_RUN = TABLE_DIR / "37_R10mm_annual_by_run.csv"
OUT_ANNUAL_ENSEMBLE = TABLE_DIR / "37_R10mm_annual_ensemble_summary.csv"
OUT_PERIOD_BY_RUN = TABLE_DIR / "37_R10mm_period_by_run.csv"
OUT_PERIOD_ENSEMBLE = TABLE_DIR / "37_R10mm_period_ensemble_summary.csv"
OUT_MONTHLY_BY_RUN = TABLE_DIR / "37_R10mm_monthly_by_run_period.csv"
OUT_MONTHLY_ENSEMBLE = TABLE_DIR / "37_R10mm_monthly_ensemble_summary.csv"
OUT_ERRORS = TABLE_DIR / "37_R10mm_processing_errors.csv"

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

RUNS = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]

VARIABLE = "pr"
THRESHOLD_MM = 10.0
INDEX_NAME = "R10mm"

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

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ROLLING_WINDOW = 10

COLOR = "#0072B2"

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

def area_mean(da):
    spatial_dims = [d for d in da.dims if d != "time"]

    if "lat" in da.coords:
        weights = np.cos(np.deg2rad(da["lat"]))
        return da.weighted(weights).mean(dim=spatial_dims, skipna=True)

    return da.mean(dim=spatial_dims, skipna=True)


def get_year_from_da(da):
    if "time" not in da.coords or da.sizes.get("time", 0) == 0:
        raise ValueError("Daily file has no valid time coordinate.")

    years = np.unique(da["time"].dt.year.values.astype(int))

    if len(years) != 1:
        raise ValueError(
            f"Expected one calendar year per file, found years: {years.tolist()}"
        )

    return int(years[0])


def open_daily_file(file_path):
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

    return da


# ---------------------------------------------------------
# Calculate annual and monthly R10mm
# ---------------------------------------------------------

annual_rows = []
monthly_rows = []
errors = []

for run in tqdm(RUNS, desc="Processing R10mm"):
    daily_dir = DATA_BASE / run / VARIABLE / "daily"

    if not daily_dir.exists():
        message = f"Missing daily folder: {daily_dir}"
        errors.append({"run": run, "file": "", "error": message})
        print(f"Skipped {run}: {message}")
        continue

    files = sorted([f for f in daily_dir.glob("*.nc") if not f.name.startswith("._")])

    if not files:
        message = f"No daily NetCDF files found in: {daily_dir}"
        errors.append({"run": run, "file": "", "error": message})
        print(f"Skipped {run}: {message}")
        continue

    for file in files:
        try:
            da = open_daily_file(file)
            year = get_year_from_da(da)

            # ETCCDI R10mm: days with precipitation >= 10 mm/day.
            heavy = da >= THRESHOLD_MM

            # Annual number of heavy precipitation days, area-mean over Sardinia
            annual_count_grid = heavy.sum(dim="time")
            annual_count_area = area_mean(annual_count_grid)

            annual_rows.append({
                "run": run,
                "year": year,
                "index": INDEX_NAME,
                "threshold_mm_day": THRESHOLD_MM,
                "value": float(annual_count_area.values),
                "unit": "days/year",
            })

            # Monthly number of heavy precipitation days, area-mean over Sardinia
            monthly_count_grid = heavy.groupby("time.month").sum(dim="time")

            for month in monthly_count_grid["month"].values:
                month_da = monthly_count_grid.sel(month=month)
                month_area = area_mean(month_da)

                monthly_rows.append({
                    "run": run,
                    "year": year,
                    "month": int(month),
                    "month_label": MONTH_LABELS[int(month) - 1],
                    "index": INDEX_NAME,
                    "threshold_mm_day": THRESHOLD_MM,
                    "value": float(month_area.values),
                    "unit": "days/month",
                })

        except Exception as error:
            errors.append({
                "run": run,
                "file": file.name,
                "error": str(error),
            })
            print(f"Failed {run}/{file.name}: {error}")

annual = pd.DataFrame(annual_rows)
monthly = pd.DataFrame(monthly_rows)

if annual.empty or monthly.empty:
    raise RuntimeError("No valid R10mm results could be calculated.")

annual = annual.sort_values(["run", "year"]).reset_index(drop=True)
monthly = monthly.sort_values(["run", "year", "month"]).reset_index(drop=True)

annual_duplicates = annual.duplicated(
    subset=["run", "year"],
    keep=False,
)
if annual_duplicates.any():
    duplicate_rows = annual.loc[
        annual_duplicates,
        ["run", "year"],
    ].sort_values(["run", "year"])

    raise ValueError(
        "Duplicate annual run-year combinations found:\n"
        + duplicate_rows.to_string(index=False)
    )

monthly_duplicates = monthly.duplicated(
    subset=["run", "year", "month"],
    keep=False,
)
if monthly_duplicates.any():
    duplicate_rows = monthly.loc[
        monthly_duplicates,
        ["run", "year", "month"],
    ].sort_values(["run", "year", "month"])

    raise ValueError(
        "Duplicate monthly run-year-month combinations found:\n"
        + duplicate_rows.to_string(index=False)
    )

errors_df = pd.DataFrame(
    errors,
    columns=["run", "file", "error"],
)

annual.to_csv(OUT_ANNUAL_BY_RUN, index=False)
monthly.to_csv(OUT_MONTHLY_BY_RUN, index=False)
errors_df.to_csv(OUT_ERRORS, index=False)

# ---------------------------------------------------------
# Ensemble annual summary
# ---------------------------------------------------------

annual_ensemble = (
    annual
    .groupby("year", as_index=False)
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

annual_ensemble.to_csv(OUT_ANNUAL_ENSEMBLE, index=False)

# ---------------------------------------------------------
# Period means by run and ensemble
# ---------------------------------------------------------

period_rows = []

for period_name, (start_year, end_year) in PERIODS.items():
    sub = annual[(annual["year"] >= start_year) & (annual["year"] <= end_year)].copy()

    expected_years = end_year - start_year + 1

    by_run = (
        sub
        .groupby("run", as_index=False)
        .agg(
            mean_R10mm_days_per_year=("value", "mean"),
            median_R10mm_days_per_year=("value", "median"),
            min_R10mm_days_per_year=("value", "min"),
            max_R10mm_days_per_year=("value", "max"),
            std_R10mm_days_per_year=("value", "std"),
            n_years=("year", "nunique"),
        )
    )

    incomplete_runs = by_run.loc[
        by_run["n_years"] != expected_years,
        ["run", "n_years"],
    ]

    if not incomplete_runs.empty:
        details = ", ".join(
            f"{row.run}: {int(row.n_years)}/{expected_years} years"
            for row in incomplete_runs.itertuples()
        )
        raise ValueError(
            f"Incomplete data in period '{period_name}': {details}"
        )

    for _, row in by_run.iterrows():
        period_rows.append({
            "run": row["run"],
            "period": period_name,
            "period_label": PERIOD_LABELS[period_name],
            "start_year": start_year,
            "end_year": end_year,
            "mean_R10mm_days_per_year": row["mean_R10mm_days_per_year"],
            "median_R10mm_days_per_year": row["median_R10mm_days_per_year"],
            "min_R10mm_days_per_year": row["min_R10mm_days_per_year"],
            "max_R10mm_days_per_year": row["max_R10mm_days_per_year"],
            "std_R10mm_days_per_year": row["std_R10mm_days_per_year"],
            "n_years": int(row["n_years"]),
            "expected_years": expected_years,
        })

period_by_run = pd.DataFrame(period_rows)
period_by_run.to_csv(OUT_PERIOD_BY_RUN, index=False)

period_ensemble = (
    period_by_run
    .groupby(["period", "period_label", "start_year", "end_year"], as_index=False)
    .agg(
        n_runs=("run", "count"),
        ensemble_mean=("mean_R10mm_days_per_year", "mean"),
        ensemble_median=("mean_R10mm_days_per_year", "median"),
        ensemble_min=("mean_R10mm_days_per_year", "min"),
        ensemble_max=("mean_R10mm_days_per_year", "max"),
        q25=("mean_R10mm_days_per_year", lambda x: np.nanpercentile(x, 25)),
        q75=("mean_R10mm_days_per_year", lambda x: np.nanpercentile(x, 75)),
        std=("mean_R10mm_days_per_year", "std"),
    )
)

reference_mean = float(
    period_ensemble.loc[
        period_ensemble["period"] == "reference_1981_2010",
        "ensemble_mean"
    ].iloc[0]
)

period_ensemble["delta_to_reference"] = period_ensemble["ensemble_mean"] - reference_mean
if np.isclose(reference_mean, 0.0):
    period_ensemble["delta_percent_to_reference"] = np.nan
else:
    period_ensemble["delta_percent_to_reference"] = (
        period_ensemble["delta_to_reference"] / reference_mean
    ) * 100

period_ensemble.to_csv(OUT_PERIOD_ENSEMBLE, index=False)

# ---------------------------------------------------------
# Monthly seasonality by period
# ---------------------------------------------------------

monthly_period_rows = []

for period_name, (start_year, end_year) in PERIODS.items():
    sub = monthly[(monthly["year"] >= start_year) & (monthly["year"] <= end_year)].copy()

    by_run_month = (
        sub
        .groupby(["run", "month", "month_label"], as_index=False)
        .agg(mean_R10mm_days_per_month=("value", "mean"))
    )

    by_run_month["period"] = period_name
    by_run_month["period_label"] = PERIOD_LABELS[period_name]
    by_run_month["start_year"] = start_year
    by_run_month["end_year"] = end_year

    monthly_period_rows.append(by_run_month)

monthly_by_run_period = pd.concat(monthly_period_rows, ignore_index=True)

monthly_ensemble = (
    monthly_by_run_period
    .groupby(["period", "period_label", "start_year", "end_year", "month", "month_label"], as_index=False)
    .agg(
        n_runs=("run", "count"),
        ensemble_mean=("mean_R10mm_days_per_month", "mean"),
        ensemble_median=("mean_R10mm_days_per_month", "median"),
        ensemble_min=("mean_R10mm_days_per_month", "min"),
        ensemble_max=("mean_R10mm_days_per_month", "max"),
        q25=("mean_R10mm_days_per_month", lambda x: np.nanpercentile(x, 25)),
        q75=("mean_R10mm_days_per_month", lambda x: np.nanpercentile(x, 75)),
        std=("mean_R10mm_days_per_month", "std"),
    )
)

monthly_ensemble.to_csv(OUT_MONTHLY_ENSEMBLE, index=False)

# ---------------------------------------------------------
# Plot annual spaghetti plot
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for run, run_df in annual.groupby("run"):
    run_df = run_df.sort_values("year")
    ax.plot(
        run_df["year"],
        run_df["value"],
        color="0.65",
        linewidth=0.8,
        alpha=0.45,
    )

ax.fill_between(
    annual_ensemble["year"].values,
    annual_ensemble["q05"].values,
    annual_ensemble["q95"].values,
    color=COLOR,
    alpha=0.15,
    label="5–95 % ensemble range",
)

ax.plot(
    annual_ensemble["year"],
    annual_ensemble["ensemble_mean"],
    color=COLOR,
    linewidth=2.8,
    label="Ensemble mean",
)

ax.plot(
    annual_ensemble["year"],
    annual_ensemble["ensemble_median"],
    color="black",
    linewidth=1.6,
    linestyle="--",
    label="Ensemble median",
)

for year in [1981, 2011, 2040, 2070, 2100]:
    ax.axvline(year, color="0.75", linewidth=0.8, linestyle=":")

ax.set_title("Heavy precipitation days ≥10 mm/day across ensemble members", pad=14)
ax.set_xlabel("Year")
ax.set_ylabel("R10mm (days/year)")
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True)

fig.tight_layout()
fig.savefig(FIGURE_DIR / "37_R10mm_spaghetti_annual.png", dpi=300)
fig.savefig(FIGURE_DIR / "37_R10mm_spaghetti_annual.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Plot rolling spaghetti plot
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for run, run_df in annual.groupby("run"):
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

rolling_ens = annual_ensemble.sort_values("year").copy()

for col in ["ensemble_mean", "ensemble_median", "q05", "q95"]:
    rolling_ens[f"{col}_rolling"] = rolling_ens[col].rolling(
        window=ROLLING_WINDOW,
        center=True,
        min_periods=5,
    ).mean()

ax.fill_between(
    rolling_ens["year"].values,
    rolling_ens["q05_rolling"].values,
    rolling_ens["q95_rolling"].values,
    color=COLOR,
    alpha=0.15,
    label="5–95 % ensemble range",
)

ax.plot(
    rolling_ens["year"],
    rolling_ens["ensemble_mean_rolling"],
    color=COLOR,
    linewidth=3,
    label=f"Ensemble mean ({ROLLING_WINDOW}-year rolling)",
)

ax.plot(
    rolling_ens["year"],
    rolling_ens["ensemble_median_rolling"],
    color="black",
    linewidth=1.6,
    linestyle="--",
    label=f"Ensemble median ({ROLLING_WINDOW}-year rolling)",
)

for year in [1981, 2011, 2040, 2070, 2100]:
    ax.axvline(year, color="0.75", linewidth=0.8, linestyle=":")

ax.set_title(
    f"Heavy precipitation days ≥10 mm/day\n{ROLLING_WINDOW}-year rolling mean",
    pad=14,
)
ax.set_xlabel("Year")
ax.set_ylabel("R10mm (days/year)")
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True)

fig.tight_layout()
fig.savefig(FIGURE_DIR / f"37_R10mm_spaghetti_rolling_{ROLLING_WINDOW}yr.png", dpi=300)
fig.savefig(FIGURE_DIR / f"37_R10mm_spaghetti_rolling_{ROLLING_WINDOW}yr.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Plot period boxplot
# ---------------------------------------------------------

period_order = list(PERIODS.keys())
box_data = [
    period_by_run.loc[period_by_run["period"] == p, "mean_R10mm_days_per_year"].dropna().values
    for p in period_order
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.boxplot(
    box_data,
    tick_labels=[
        PERIOD_LABELS[p]
        .replace(" Reference", "\nReference")
        .replace(" Near Future", "\nNear Future")
        .replace(" Mid Future", "\nMid Future")
        .replace(" Far Future", "\nFar Future")
        for p in period_order
    ],
    showmeans=True,
)

ax.set_title("Ensemble spread of heavy precipitation days (≥10 mm/day)", pad=14)
ax.set_ylabel("R10mm (days/year)")
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(FIGURE_DIR / "37_R10mm_period_boxplot.png", dpi=300)
fig.savefig(FIGURE_DIR / "37_R10mm_period_boxplot.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Plot monthly occurrence by period
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for period_name in period_order:
    sub = monthly_ensemble[monthly_ensemble["period"] == period_name].sort_values("month")

    ax.plot(
        sub["month"],
        sub["ensemble_mean"],
        marker="o",
        linewidth=2.4,
        label=PERIOD_LABELS[period_name],
    )

ax.set_title("Seasonality of heavy precipitation days ≥10 mm/day", pad=14)
ax.set_xlabel("Month")
ax.set_ylabel("R10mm (days/month)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(MONTH_LABELS)
ax.grid(True, axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True)

fig.tight_layout()
fig.savefig(FIGURE_DIR / "37_R10mm_monthly_seasonality_by_period.png", dpi=300)
fig.savefig(FIGURE_DIR / "37_R10mm_monthly_seasonality_by_period.pdf")
plt.close(fig)

# ---------------------------------------------------------
# Print summary
# ---------------------------------------------------------

print("\nSaved tables:")
print(OUT_ANNUAL_BY_RUN)
print(OUT_ANNUAL_ENSEMBLE)
print(OUT_PERIOD_BY_RUN)
print(OUT_PERIOD_ENSEMBLE)
print(OUT_MONTHLY_BY_RUN)
print(OUT_MONTHLY_ENSEMBLE)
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

print("\nPeriod ensemble summary:")
print(
    period_ensemble[[
        "period_label",
        "n_runs",
        "ensemble_mean",
        "ensemble_median",
        "ensemble_min",
        "ensemble_max",
        "delta_to_reference",
        "delta_percent_to_reference",
    ]]
    .round(3)
    .to_string(index=False)
)