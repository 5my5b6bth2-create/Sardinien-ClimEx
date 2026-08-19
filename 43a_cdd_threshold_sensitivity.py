#!/usr/bin/env python3
"""
Supplementary Script 43a: CDD threshold sensitivity analysis.

Purpose
-------
This script complements Script 43 by recalculating Consecutive Dry Days (CDD)
with two stricter dry-day definitions:

1. CDD_0p5:
   daily precipitation < 0.5 mm/day

2. CDD_0p0:
   daily precipitation exactly equal to 0.0 mm/day

Important distinction
---------------------
For the zero-precipitation variant, the condition must be <= 0.0 mm/day after
small negative precipitation values have been set to zero. Using < 0.0 would
identify no dry days at all.

Calculation order
-----------------
1. Open one annual daily precipitation file.
2. Convert precipitation to mm/day.
3. Calculate the longest annual dry spell independently at every grid cell
   for both thresholds.
4. Calculate the latitude-weighted Sardinia mean of the grid-cell CDD values.
5. Summarize annual ensemble statistics and the four analysis periods.
6. Produce comparison tables and figures.

Sequences are not continued across calendar-year boundaries.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework import (
    AnalysisConfig,
    ProjectConfig,
    area_mean,
    build_annual_ensemble_summary,
    build_period_by_run,
    build_period_ensemble_summary,
    find_year_file,
    identify_data_variable,
    open_dataset_cftime,
    precipitation_to_mm_per_day,
    validate_scalar,
)


PROJECT = ProjectConfig()

BASE_ANALYSIS = AnalysisConfig(
    script_number=43,
    slug="cdd_threshold_sensitivity",
    index_name="CDD threshold sensitivity",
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

MIN_DAYS_CURRENT_YEAR = 360

THRESHOLDS = {
    "cdd_0p5": {
        "label": "CDD < 0.5 mm/day",
        "value_column": "cdd_0p5_days",
        "comparison": "less_than",
        "threshold": 0.5,
    },
    "cdd_0p0": {
        "label": "CDD = 0.0 mm/day",
        "value_column": "cdd_0p0_days",
        "comparison": "equal_zero",
        "threshold": 0.0,
    },
}

OUTPUT_FOLDER = "43a_cdd_threshold_sensitivity"
TABLE_DIR = PROJECT.tables_root / OUTPUT_FOLDER
FIGURE_DIR = PROJECT.figures_root / OUTPUT_FOLDER

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def longest_true_run_1d(values: np.ndarray) -> float:
    """Return the longest consecutive run of True values."""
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


def calculate_gridcell_cdd(
    precipitation: xr.DataArray,
    threshold_key: str,
) -> xr.DataArray:
    """Calculate grid-cell CDD for one selected dry-day definition."""
    config = THRESHOLDS[threshold_key]

    if config["comparison"] == "less_than":
        dry_day_condition = precipitation < config["threshold"]
    elif config["comparison"] == "equal_zero":
        dry_day_condition = precipitation <= 0.0
    else:
        raise ValueError(
            f"Unknown threshold comparison: {config['comparison']}"
        )

    dry_day_mask = xr.where(
        precipitation.notnull(),
        dry_day_condition,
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

    if int(np.isfinite(gridcell_cdd.values).sum()) == 0:
        raise ValueError(
            f"No valid grid-cell values calculated for {threshold_key}."
        )

    return gridcell_cdd


def calculate_both_thresholds_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> dict[str, float]:
    """Calculate Sardinia-mean CDD for both thresholds in one file read."""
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

    # Physically implausible negative values are treated as zero precipitation.
    precipitation = precipitation.where(
        precipitation.isnull() | (precipitation >= 0.0),
        0.0,
    )

    results: dict[str, float] = {}

    for threshold_key, config in THRESHOLDS.items():
        gridcell_cdd = calculate_gridcell_cdd(
            precipitation,
            threshold_key,
        )

        sardinia_mean = area_mean(gridcell_cdd)
        value = float(sardinia_mean.values)

        validate_scalar(
            value,
            minimum=BASE_ANALYSIS.plausible_min,
            maximum=BASE_ANALYSIS.plausible_max,
        )

        results[config["value_column"]] = value

    return results


def process_all_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process all runs and years, loading every annual file only once."""
    records: list[dict] = []
    errors: list[dict] = []

    for run in BASE_ANALYSIS.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")

        for year in range(
            BASE_ANALYSIS.start_year,
            BASE_ANALYSIS.end_year + 1,
        ):
            path = find_year_file(
                PROJECT,
                BASE_ANALYSIS,
                run,
                year,
            )

            if path is None:
                errors.append({
                    "run": run,
                    "year": year,
                    "stage": "file_search",
                    "error": "Input file not found",
                })
                continue

            try:
                with open_dataset_cftime(path) as ds:
                    variable_name = identify_data_variable(
                        ds,
                        preferred_names=PREFERRED_VARIABLE_NAMES,
                    )
                    values = calculate_both_thresholds_one_year(
                        ds,
                        variable_name,
                        year,
                    )

                records.append({
                    "run": run,
                    "year": year,
                    **values,
                })
                valid_years += 1

            except Exception as exc:
                errors.append({
                    "run": run,
                    "year": year,
                    "stage": "calculation",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        print(f"  Valid years: {valid_years}")

    annual_df = pd.DataFrame(records)
    errors_df = pd.DataFrame(
        errors,
        columns=["run", "year", "stage", "error"],
    )

    errors_df.to_csv(
        TABLE_DIR / "43a_processing_errors.csv",
        index=False,
    )

    if annual_df.empty:
        raise RuntimeError(
            "No CDD sensitivity values were calculated. "
            f"Errors were written to {TABLE_DIR / '43a_processing_errors.csv'}"
        )

    annual_df = annual_df.sort_values(["run", "year"]).reset_index(drop=True)
    return annual_df, errors_df


def analysis_for_threshold(
    threshold_key: str,
) -> AnalysisConfig:
    """Create a framework-compatible analysis configuration."""
    config = THRESHOLDS[threshold_key]

    return AnalysisConfig(
        script_number=43,
        slug=threshold_key,
        index_name=config["label"],
        variable="pr",
        timescale="daily",
        value_column=config["value_column"],
        value_label=config["label"],
        unit="days",
        start_year=BASE_ANALYSIS.start_year,
        end_year=BASE_ANALYSIS.end_year,
        rolling_window=BASE_ANALYSIS.rolling_window,
        plausible_min=BASE_ANALYSIS.plausible_min,
        plausible_max=BASE_ANALYSIS.plausible_max,
        periods=BASE_ANALYSIS.periods,
        period_labels=BASE_ANALYSIS.period_labels,
    )


def build_all_summaries(
    annual_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build long-format annual and period summaries for both thresholds."""
    annual_ensemble_parts: list[pd.DataFrame] = []
    period_by_run_parts: list[pd.DataFrame] = []
    period_ensemble_parts: list[pd.DataFrame] = []

    for threshold_key, config in THRESHOLDS.items():
        analysis = analysis_for_threshold(threshold_key)

        annual_ensemble = build_annual_ensemble_summary(
            annual_df,
            value_column=config["value_column"],
        )
        annual_ensemble.insert(0, "threshold_key", threshold_key)
        annual_ensemble.insert(1, "threshold_label", config["label"])
        annual_ensemble_parts.append(annual_ensemble)

        period_by_run = build_period_by_run(
            annual_df[["run", "year", config["value_column"]]].copy(),
            analysis,
        )
        period_by_run.insert(0, "threshold_key", threshold_key)
        period_by_run.insert(1, "threshold_label", config["label"])
        period_by_run = period_by_run.rename(columns={
            f"period_mean_{config['value_column']}": "period_mean_cdd_days",
            f"reference_mean_{config['value_column']}": "reference_mean_cdd_days",
        })
        period_by_run_parts.append(period_by_run)

        # build_period_ensemble_summary expects the original value-column names.
        period_for_framework = build_period_by_run(
            annual_df[["run", "year", config["value_column"]]].copy(),
            analysis,
        )
        period_ensemble = build_period_ensemble_summary(
            period_for_framework,
            analysis,
        )
        period_ensemble.insert(0, "threshold_key", threshold_key)
        period_ensemble.insert(1, "threshold_label", config["label"])
        period_ensemble_parts.append(period_ensemble)

    return (
        pd.concat(annual_ensemble_parts, ignore_index=True),
        pd.concat(period_by_run_parts, ignore_index=True),
        pd.concat(period_ensemble_parts, ignore_index=True),
    )


def save_tables(
    annual_df: pd.DataFrame,
    annual_ensemble_df: pd.DataFrame,
    period_by_run_df: pd.DataFrame,
    period_ensemble_df: pd.DataFrame,
    errors_df: pd.DataFrame,
) -> dict[str, Path]:
    """Save all sensitivity-analysis tables."""
    paths = {
        "annual_by_run": TABLE_DIR / "43a_cdd_thresholds_annual_by_run.csv",
        "annual_ensemble": TABLE_DIR / "43a_cdd_thresholds_annual_ensemble_summary.csv",
        "period_by_run": TABLE_DIR / "43a_cdd_thresholds_period_by_run.csv",
        "period_ensemble": TABLE_DIR / "43a_cdd_thresholds_period_ensemble_summary.csv",
        "processing_errors": TABLE_DIR / "43a_processing_errors.csv",
    }

    annual_df.to_csv(paths["annual_by_run"], index=False)
    annual_ensemble_df.to_csv(paths["annual_ensemble"], index=False)
    period_by_run_df.to_csv(paths["period_by_run"], index=False)
    period_ensemble_df.to_csv(paths["period_ensemble"], index=False)
    errors_df.to_csv(paths["processing_errors"], index=False)

    return paths


def plot_annual_comparison(
    annual_ensemble_df: pd.DataFrame,
) -> Path:
    """Plot annual ensemble means for both threshold definitions."""
    output_path = FIGURE_DIR / "43a_cdd_thresholds_annual_comparison.png"

    fig, ax = plt.subplots(figsize=(12, 6.5))

    for threshold_key, config in THRESHOLDS.items():
        data = annual_ensemble_df.loc[
            annual_ensemble_df["threshold_key"] == threshold_key
        ].sort_values("year")

        ax.plot(
            data["year"],
            data["ensemble_mean"],
            linewidth=1.7,
            label=config["label"],
        )

    ax.axvline(2005.5, linewidth=1, linestyle=":", alpha=0.75)
    ax.set_title("CDD sensitivity to the dry-day threshold")
    ax.set_xlabel("Year")
    ax.set_ylabel("CDD (days)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_rolling_comparison(
    annual_ensemble_df: pd.DataFrame,
) -> Path:
    """Plot 10-year rolling ensemble means for both thresholds."""
    output_path = FIGURE_DIR / "43a_cdd_thresholds_rolling_10yr.png"

    fig, ax = plt.subplots(figsize=(12, 6.5))

    for threshold_key, config in THRESHOLDS.items():
        data = annual_ensemble_df.loc[
            annual_ensemble_df["threshold_key"] == threshold_key
        ].sort_values("year").copy()

        data["rolling_mean"] = data["ensemble_mean"].rolling(
            BASE_ANALYSIS.rolling_window,
            center=True,
            min_periods=BASE_ANALYSIS.rolling_window,
        ).mean()

        ax.plot(
            data["year"],
            data["rolling_mean"],
            linewidth=2.0,
            label=config["label"],
        )

    ax.axvline(2005.5, linewidth=1, linestyle=":", alpha=0.75)
    ax.set_title("CDD threshold sensitivity – 10-year rolling mean")
    ax.set_xlabel("Year")
    ax.set_ylabel("CDD (days)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_period_means(
    period_ensemble_df: pd.DataFrame,
) -> Path:
    """Plot period means for the two thresholds."""
    output_path = FIGURE_DIR / "43a_cdd_thresholds_period_means.png"

    period_order = list(BASE_ANALYSIS.periods)
    labels = [
        BASE_ANALYSIS.period_labels[name].replace("\n", " ")
        for name in period_order
    ]

    x = np.arange(len(period_order))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for index, (threshold_key, config) in enumerate(THRESHOLDS.items()):
        data = (
            period_ensemble_df.loc[
                period_ensemble_df["threshold_key"] == threshold_key
            ]
            .set_index("period")
            .reindex(period_order)
        )

        offset = (index - 0.5) * width
        bars = ax.bar(
            x + offset,
            data["ensemble_mean"],
            width,
            label=config["label"],
        )

        for bar, value in zip(bars, data["ensemble_mean"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x, labels)
    ax.set_title("CDD period means for stricter dry-day definitions")
    ax.set_ylabel("CDD (days)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_relative_changes(
    period_ensemble_df: pd.DataFrame,
) -> Path:
    """Plot future relative changes for both thresholds."""
    output_path = FIGURE_DIR / "43a_cdd_thresholds_relative_changes.png"

    reference_name = next(iter(BASE_ANALYSIS.periods))
    future_periods = [
        name for name in BASE_ANALYSIS.periods
        if name != reference_name
    ]
    labels = [
        BASE_ANALYSIS.period_labels[name].replace("\n", " ")
        for name in future_periods
    ]

    x = np.arange(len(future_periods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    for index, (threshold_key, config) in enumerate(THRESHOLDS.items()):
        data = (
            period_ensemble_df.loc[
                period_ensemble_df["threshold_key"] == threshold_key
            ]
            .set_index("period")
            .reindex(future_periods)
        )

        values = data["ensemble_mean_relative_change_percent"].to_numpy()
        offset = (index - 0.5) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=config["label"],
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:+.1f}%",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9,
            )

    ax.axhline(0, linewidth=1)
    ax.set_xticks(x, labels)
    ax.set_title("CDD changes relative to 1981-2010")
    ax.set_ylabel("Relative change (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def print_period_summary(
    period_ensemble_df: pd.DataFrame,
) -> None:
    """Print compact period summaries for both definitions."""
    print("\n" + "=" * 90)
    print("CDD THRESHOLD SENSITIVITY PERIOD SUMMARY")
    print("=" * 90)

    columns = [
        "threshold_label",
        "period",
        "ensemble_mean",
        "ensemble_mean_absolute_change",
        "ensemble_mean_relative_change_percent",
        "n_runs",
    ]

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
    print("=" * 90)
    print("SUPPLEMENTARY SCRIPT 43a: CDD THRESHOLD SENSITIVITY")
    print("Dry-day definitions: <0.5 mm/day and exactly 0.0 mm/day")
    print("=" * 90)

    annual_df, errors_df = process_all_runs()

    (
        annual_ensemble_df,
        period_by_run_df,
        period_ensemble_df,
    ) = build_all_summaries(annual_df)

    table_paths = save_tables(
        annual_df,
        annual_ensemble_df,
        period_by_run_df,
        period_ensemble_df,
        errors_df,
    )

    figure_paths = [
        plot_annual_comparison(annual_ensemble_df),
        plot_rolling_comparison(annual_ensemble_df),
        plot_period_means(period_ensemble_df),
        plot_relative_changes(period_ensemble_df),
    ]

    expected_records = (
        len(BASE_ANALYSIS.runs)
        * (BASE_ANALYSIS.end_year - BASE_ANALYSIS.start_year + 1)
    )

    print("\nValidation:")
    print(f"  annual_records: {len(annual_df)}")
    print(f"  expected_annual_records: {expected_records}")
    print(f"  runs_with_data: {annual_df['run'].nunique()}")
    print(f"  processing_errors: {len(errors_df)}")

    print("\nCreated tables:")
    for path in table_paths.values():
        print(f"  {path}")

    print("\nCreated figures:")
    for path in figure_paths:
        print(f"  {path}")

    print_period_summary(period_ensemble_df)
    print("\nSupplementary Script 43a completed successfully.")


if __name__ == "__main__":
    main()
