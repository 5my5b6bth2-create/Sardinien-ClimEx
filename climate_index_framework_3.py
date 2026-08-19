#!/usr/bin/env python3
"""
climate_index_framework.py
Framework version 1.2

Reusable framework for climate-index scripts in the Sardinia ClimEx project.

The module deliberately separates:
1. project configuration,
2. file discovery and NetCDF reading,
3. spatial aggregation,
4. ensemble and period statistics,
5. standard plots,
6. validation,
7. key-findings PDF creation.

It is flexible enough for:
- precipitation indices: R10mm, R20mm, Rx1day, Rx5day, SDII, CDD, CWD,
  R95pTOT, R99pTOT, PRCPTOT, wet-day counts,
- temperature indices: TXx, TNn, hot days, tropical nights, GDD,
- drought and compound-event summaries once their annual index values exist.

Index-specific scripts only need to define how one year of input data is
converted into one annual scalar value per run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
import warnings
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


# ---------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectConfig:
    root: Path = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
    data_root_name: str = "3_aggregated_data"
    scripts_dir_name: str = "0_scripts"
    figures_dir_name: str = "6_figures"
    tables_dir_name: str = "7_tables"

    @property
    def data_root(self) -> Path:
        return self.root / self.data_root_name

    @property
    def figures_root(self) -> Path:
        return self.root / self.figures_dir_name

    @property
    def tables_root(self) -> Path:
        return self.root / self.tables_dir_name


@dataclass(frozen=True)
class AnalysisConfig:
    script_number: int
    slug: str
    index_name: str
    variable: str
    timescale: str
    value_column: str
    value_label: str
    unit: str
    start_year: int = 1955
    end_year: int = 2099
    runs: tuple[str, ...] = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
    rolling_window: int = 10
    plausible_min: float | None = None
    plausible_max: float | None = None
    periods: Mapping[str, tuple[int, int]] = field(default_factory=lambda: {
        "reference_1981_2010": (1981, 2010),
        "near_2011_2039": (2011, 2039),
        "mid_2040_2069": (2040, 2069),
        "far_2070_2099": (2070, 2099),
    })
    period_labels: Mapping[str, str] = field(default_factory=lambda: {
        "reference_1981_2010": "1981-2010\nReference",
        "near_2011_2039": "2011-2039\nNear Future",
        "mid_2040_2069": "2040-2069\nMid Future",
        "far_2070_2099": "2070-2099\nFar Future",
    })

    @property
    def prefix(self) -> str:
        return f"{self.script_number:02d}"

    @property
    def folder_name(self) -> str:
        return f"{self.prefix}_{self.slug}"


@dataclass(frozen=True)
class OutputPaths:
    table_dir: Path
    figure_dir: Path

    @classmethod
    def create(cls, project: ProjectConfig, analysis: AnalysisConfig) -> "OutputPaths":
        table_dir = project.tables_root / analysis.folder_name
        figure_dir = project.figures_root / analysis.folder_name
        table_dir.mkdir(parents=True, exist_ok=True)
        figure_dir.mkdir(parents=True, exist_ok=True)
        return cls(table_dir=table_dir, figure_dir=figure_dir)


# ---------------------------------------------------------------------
# File discovery and NetCDF reading
# ---------------------------------------------------------------------

def find_year_file(
    project: ProjectConfig,
    analysis: AnalysisConfig,
    run: str,
    year: int,
    extra_patterns: Sequence[str] = (),
) -> Path | None:
    folder = project.data_root / run / analysis.variable / analysis.timescale

    candidates = [
        folder / f"{year}.nc",
        folder / f"{analysis.variable}_{year}.nc",
        folder / f"{run}_{analysis.variable}_{analysis.timescale}_{year}.nc",
    ]

    candidates.extend(folder / pattern.format(
        run=run,
        variable=analysis.variable,
        timescale=analysis.timescale,
        year=year,
    ) for pattern in extra_patterns)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    return matches[0] if len(matches) == 1 else None


def open_dataset_cftime(path: Path) -> xr.Dataset:
    """Open a NetCDF file with the current xarray cftime interface."""
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    return xr.open_dataset(path, decode_times=time_coder)


def identify_data_variable(
    ds: xr.Dataset,
    preferred_names: Sequence[str],
    required_dim: str = "time",
) -> str:
    for name in preferred_names:
        if name in ds.data_vars:
            return name

    candidates = [
        name
        for name, da in ds.data_vars.items()
        if required_dim in da.dims and np.issubdtype(da.dtype, np.number)
    ]

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        "Data variable could not be identified uniquely. "
        f"Available variables: {list(ds.data_vars)}"
    )


# ---------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------

def precipitation_to_mm_per_day(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    normalized = units.replace(" ", "").replace("**", "^")

    flux_units = {
        "kgm-2s-1", "kgm^-2s^-1", "mms-1", "mm/s",
    }
    metre_per_day_units = {"m", "m/day", "m d-1", "m day-1"}

    if normalized in flux_units or any(token in normalized for token in flux_units):
        da = da * 86400.0
    elif units in metre_per_day_units:
        da = da * 1000.0

    da.attrs["units"] = "mm/day"
    return da


def kelvin_to_celsius_if_needed(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    if units in {"k", "kelvin"}:
        da = da - 273.15
        da.attrs["units"] = "degC"
    return da


# ---------------------------------------------------------------------
# Spatial operations
# ---------------------------------------------------------------------

def spatial_dims(da: xr.DataArray, excluded_dims: Iterable[str] = ("time",)) -> list[str]:
    excluded = set(excluded_dims)
    return [dim for dim in da.dims if dim not in excluded]


def latitude_weights(
    da: xr.DataArray,
    dims: Sequence[str],
    coordinate_names: Sequence[str] = ("lat", "latitude", "nav_lat"),
) -> xr.DataArray | None:
    for name in coordinate_names:
        if name not in da.coords:
            continue
        lat = da.coords[name]
        if not set(lat.dims).issubset(set(dims)):
            continue
        weights = np.cos(np.deg2rad(lat))
        return weights.where(np.isfinite(weights) & (weights > 0))
    return None


def area_mean(
    da: xr.DataArray,
    excluded_dims: Iterable[str] = ("time",),
    weighted: bool = True,
) -> xr.DataArray:
    dims = spatial_dims(da, excluded_dims=excluded_dims)

    if not dims:
        return da

    weights = latitude_weights(da, dims) if weighted else None

    if weights is not None:
        return da.weighted(weights).mean(dim=dims, skipna=True)

    return da.mean(dim=dims, skipna=True)


# ---------------------------------------------------------------------
# Generic annual processing
# ---------------------------------------------------------------------

AnnualCalculator = Callable[[xr.Dataset, str, int], float]


def process_annual_index(
    project: ProjectConfig,
    analysis: AnalysisConfig,
    calculator: AnnualCalculator,
    preferred_variable_names: Sequence[str],
    extra_file_patterns: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run an index-specific annual calculator for all runs and years.

    The calculator receives:
        calculator(dataset, variable_name, expected_year) -> float
    """
    annual_records: list[dict] = []
    error_records: list[dict] = []

    print("=" * 78)
    print(f"SCRIPT {analysis.prefix}: {analysis.index_name}")
    print("=" * 78)

    for run in analysis.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")

        for year in range(analysis.start_year, analysis.end_year + 1):
            path = find_year_file(
                project,
                analysis,
                run,
                year,
                extra_patterns=extra_file_patterns,
            )

            if path is None:
                error_records.append({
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
                        preferred_names=preferred_variable_names,
                    )
                    value = float(calculator(ds, variable_name, year))

                validate_scalar(
                    value,
                    minimum=analysis.plausible_min,
                    maximum=analysis.plausible_max,
                )

                annual_records.append({
                    "run": run,
                    "year": year,
                    analysis.value_column: value,
                    "source_file": str(path),
                })
                valid_years += 1

            except Exception as exc:
                error_records.append({
                    "run": run,
                    "year": year,
                    "stage": "index_calculation",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        print(f"  Valid years: {valid_years}")

    annual_df = pd.DataFrame(annual_records)
    errors_df = pd.DataFrame(
        error_records,
        columns=["run", "year", "stage", "error"],
    )

    if annual_df.empty:
        raise RuntimeError("No annual index values were calculated.")

    return (
        annual_df.sort_values(["run", "year"]).reset_index(drop=True),
        errors_df,
    )


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def validate_scalar(
    value: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if not np.isfinite(value):
        raise ValueError("Calculated value is not finite.")
    if minimum is not None and value < minimum:
        raise ValueError(f"Value {value} is below plausible minimum {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Value {value} is above plausible maximum {maximum}.")


def ensemble_summary(values: pd.Series, unit_suffix: str = "") -> pd.Series:
    values = values.dropna()
    suffix = f"_{unit_suffix}" if unit_suffix else ""

    return pd.Series({
        f"ensemble_mean{suffix}": values.mean(),
        f"ensemble_median{suffix}": values.median(),
        f"ensemble_min{suffix}": values.min(),
        f"ensemble_max{suffix}": values.max(),
        f"ensemble_p10{suffix}": values.quantile(0.10),
        f"ensemble_p90{suffix}": values.quantile(0.90),
        f"ensemble_std{suffix}": values.std(ddof=1),
        "n_runs": values.count(),
    })


def build_annual_ensemble_summary(
    annual_df: pd.DataFrame,
    value_column: str,
    unit_suffix: str = "",
) -> pd.DataFrame:
    return (
        annual_df.groupby("year")[value_column]
        .apply(lambda values: ensemble_summary(values, unit_suffix=unit_suffix))
        .unstack()
        .reset_index()
    )



def uses_absolute_temperature_change(analysis: AnalysisConfig) -> bool:
    """
    Gibt True zurück, wenn Änderungen als Temperaturdifferenz statt als
    relative Prozentänderung dargestellt werden sollen.

    Relative Änderungen von Temperaturen in Grad Celsius sind nicht
    sinnvoll, da der Nullpunkt der Celsius-Skala willkürlich ist und
    Referenzwerte nahe oder unter 0 °C zu irreführenden Prozentwerten führen.
    """
    normalized_unit = analysis.unit.strip().lower().replace(" ", "")
    return normalized_unit in {"°c", "degc", "degreecelsius", "degreescelsius"}


def build_period_by_run(
    annual_df: pd.DataFrame,
    analysis: AnalysisConfig,
) -> pd.DataFrame:
    records: list[dict] = []
    reference_name = next(iter(analysis.periods))
    ref_start, ref_end = analysis.periods[reference_name]

    for run, run_df in annual_df.groupby("run"):
        reference_values = run_df.loc[
            run_df["year"].between(ref_start, ref_end),
            analysis.value_column,
        ]
        reference_mean = reference_values.mean()

        for period_name, (start_year, end_year) in analysis.periods.items():
            values = run_df.loc[
                run_df["year"].between(start_year, end_year),
                analysis.value_column,
            ]
            period_mean = values.mean()
            absolute_change = period_mean - reference_mean
            if uses_absolute_temperature_change(analysis):
                relative_change = np.nan
            else:
                relative_change = (
                    absolute_change / reference_mean * 100.0
                    if np.isfinite(reference_mean) and reference_mean != 0
                    else np.nan
                )

            records.append({
                "run": run,
                "period": period_name,
                "start_year": start_year,
                "end_year": end_year,
                f"period_mean_{analysis.value_column}": period_mean,
                f"reference_mean_{analysis.value_column}": reference_mean,
                "absolute_change": absolute_change,
                "relative_change_percent": relative_change,
                "n_years": values.notna().sum(),
            })

    return pd.DataFrame(records)


def build_period_ensemble_summary(
    period_by_run_df: pd.DataFrame,
    analysis: AnalysisConfig,
) -> pd.DataFrame:
    period_value_column = f"period_mean_{analysis.value_column}"
    records: list[dict] = []

    for period_name in analysis.periods:
        group = period_by_run_df.loc[period_by_run_df["period"] == period_name]
        values = group[period_value_column]

        records.append({
            "period": period_name,
            "start_year": int(group["start_year"].iloc[0]),
            "end_year": int(group["end_year"].iloc[0]),
            "ensemble_mean": values.mean(),
            "ensemble_median": values.median(),
            "ensemble_min": values.min(),
            "ensemble_max": values.max(),
            "ensemble_p10": values.quantile(0.10),
            "ensemble_p90": values.quantile(0.90),
            "ensemble_std": values.std(ddof=1),
            "ensemble_mean_absolute_change": group["absolute_change"].mean(),
            "ensemble_median_absolute_change": group["absolute_change"].median(),
            "ensemble_mean_relative_change_percent": group[
                "relative_change_percent"
            ].mean(),
            "ensemble_median_relative_change_percent": group[
                "relative_change_percent"
            ].median(),
            "n_runs": values.notna().sum(),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# Tables and validation
# ---------------------------------------------------------------------

def save_standard_tables(
    outputs: OutputPaths,
    analysis: AnalysisConfig,
    annual_df: pd.DataFrame,
    annual_ensemble_df: pd.DataFrame,
    period_by_run_df: pd.DataFrame,
    period_ensemble_df: pd.DataFrame,
    errors_df: pd.DataFrame,
) -> dict[str, Path]:
    prefix = analysis.prefix
    paths = {
        "annual_by_run": outputs.table_dir / f"{prefix}_{analysis.slug}_annual_by_run.csv",
        "annual_ensemble": outputs.table_dir / f"{prefix}_{analysis.slug}_annual_ensemble_summary.csv",
        "period_by_run": outputs.table_dir / f"{prefix}_{analysis.slug}_period_by_run.csv",
        "period_ensemble": outputs.table_dir / f"{prefix}_{analysis.slug}_period_ensemble_summary.csv",
        "processing_errors": outputs.table_dir / f"{prefix}_processing_errors.csv",
    }

    annual_df.to_csv(paths["annual_by_run"], index=False)
    annual_ensemble_df.to_csv(paths["annual_ensemble"], index=False)
    period_by_run_df.to_csv(paths["period_by_run"], index=False)
    period_ensemble_df.to_csv(paths["period_ensemble"], index=False)
    errors_df.to_csv(paths["processing_errors"], index=False)
    return paths


def validation_report(
    annual_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    analysis: AnalysisConfig,
) -> dict[str, int]:
    expected_years = analysis.end_year - analysis.start_year + 1
    years_per_run = annual_df.groupby("run")["year"].nunique()

    report = {
        "annual_records": len(annual_df),
        "runs_with_data": annual_df["run"].nunique(),
        "complete_runs": int(years_per_run.eq(expected_years).sum()),
        "processing_errors": len(errors_df),
    }

    print("\nValidation:")
    for key, value in report.items():
        print(f"  {key}: {value}")

    return report


# ---------------------------------------------------------------------
# Standard plotting functions
# ---------------------------------------------------------------------

def plot_annual_timeseries(
    annual_ensemble_df: pd.DataFrame,
    output_path: Path,
    title: str,
    ylabel: str,
    scenario_transition_year: float = 2005.5,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.5))

    ax.fill_between(
        annual_ensemble_df["year"],
        annual_ensemble_df["ensemble_min"],
        annual_ensemble_df["ensemble_max"],
        alpha=0.18,
        label="Ensemble range",
    )
    ax.fill_between(
        annual_ensemble_df["year"],
        annual_ensemble_df["ensemble_p10"],
        annual_ensemble_df["ensemble_p90"],
        alpha=0.28,
        label="10th-90th percentile",
    )
    ax.plot(
        annual_ensemble_df["year"],
        annual_ensemble_df["ensemble_mean"],
        linewidth=1.6,
        label="Ensemble mean",
    )
    ax.plot(
        annual_ensemble_df["year"],
        annual_ensemble_df["ensemble_median"],
        linewidth=1.3,
        linestyle="--",
        label="Ensemble median",
    )

    ax.axvline(
        scenario_transition_year,
        linewidth=1,
        linestyle=":",
        alpha=0.75,
    )
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_rolling_timeseries(
    annual_ensemble_df: pd.DataFrame,
    output_path: Path,
    title: str,
    ylabel: str,
    rolling_window: int,
    scenario_transition_year: float = 2005.5,
) -> None:
    rolling = annual_ensemble_df.copy()
    columns = [
        "ensemble_mean", "ensemble_median", "ensemble_min",
        "ensemble_max", "ensemble_p10", "ensemble_p90",
    ]

    for column in columns:
        rolling[column] = rolling[column].rolling(
            rolling_window,
            center=True,
            min_periods=rolling_window,
        ).mean()

    plot_annual_timeseries(
        rolling,
        output_path=output_path,
        title=title,
        ylabel=ylabel,
        scenario_transition_year=scenario_transition_year,
    )


def plot_period_boxplots(
    period_by_run_df: pd.DataFrame,
    analysis: AnalysisConfig,
    output_path: Path,
    title: str,
) -> None:
    value_column = f"period_mean_{analysis.value_column}"
    data = []
    labels = []

    for period_name in analysis.periods:
        data.append(
            period_by_run_df.loc[
                period_by_run_df["period"] == period_name,
                value_column,
            ].dropna().to_numpy()
        )
        labels.append(analysis.period_labels[period_name])

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_title(title)
    ax.set_ylabel(f"{analysis.value_label} ({analysis.unit})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_period_changes(
    period_ensemble_df: pd.DataFrame,
    analysis: AnalysisConfig,
    output_path: Path,
    title: str,
) -> None:
    reference_name = next(iter(analysis.periods))
    data = period_ensemble_df.loc[
        period_ensemble_df["period"] != reference_name
    ].copy()

    labels = [analysis.period_labels[name] for name in data["period"]]

    if uses_absolute_temperature_change(analysis):
        values = data["ensemble_mean_absolute_change"].to_numpy()
        ylabel = f"Absolute Änderung ({analysis.unit})"
        annotation_format = lambda value: f"{value:+.2f} {analysis.unit}"
    else:
        values = data["ensemble_mean_relative_change_percent"].to_numpy()
        ylabel = "Relative Änderung (%)"
        annotation_format = lambda value: f"{value:+.1f}%"

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    bars = ax.bar(labels, values)
    ax.axhline(0, linewidth=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    finite_values = values[np.isfinite(values)]
    y_range = max(np.ptp(finite_values), 1) if finite_values.size else 1
    offset = y_range * 0.04

    for bar, value in zip(bars, values):
        if not np.isfinite(value):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (offset if value >= 0 else -offset),
            annotation_format(value),
            ha="center",
            va="bottom" if value >= 0 else "top",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def create_standard_plots(
    outputs: OutputPaths,
    analysis: AnalysisConfig,
    annual_ensemble_df: pd.DataFrame,
    period_by_run_df: pd.DataFrame,
    period_ensemble_df: pd.DataFrame,
) -> dict[str, Path]:
    prefix = analysis.prefix

    paths = {
        "annual": outputs.figure_dir / f"{prefix}_{analysis.slug}_annual.png",
        "rolling": outputs.figure_dir / f"{prefix}_{analysis.slug}_rolling_{analysis.rolling_window}yr.png",
        "boxplots": outputs.figure_dir / f"{prefix}_{analysis.slug}_period_boxplots.png",
        "changes": outputs.figure_dir / f"{prefix}_{analysis.slug}_period_change.png",
    }

    plot_annual_timeseries(
        annual_ensemble_df,
        paths["annual"],
        title=analysis.index_name,
        ylabel=f"{analysis.value_label} ({analysis.unit})",
    )
    plot_rolling_timeseries(
        annual_ensemble_df,
        paths["rolling"],
        title=f"{analysis.index_name} - {analysis.rolling_window}-year rolling mean",
        ylabel=f"{analysis.value_label} ({analysis.unit})",
        rolling_window=analysis.rolling_window,
    )
    plot_period_boxplots(
        period_by_run_df,
        analysis,
        paths["boxplots"],
        title=f"{analysis.index_name} distribution across ensemble members",
    )
    plot_period_changes(
        period_ensemble_df,
        analysis,
        paths["changes"],
        title=f"Change in {analysis.index_name} relative to 1981-2010",
    )

    return paths


# ---------------------------------------------------------------------
# Key-findings PDF
# ---------------------------------------------------------------------

def create_key_findings_pdf(
    output_path: Path,
    analysis: AnalysisConfig,
    period_ensemble_df: pd.DataFrame,
    central_findings: Sequence[str],
    interpretation: str,
    methodological_note: str,
) -> None:
    """
    Erstellt eine einseitige deutschsprachige PDF-Zusammenfassung.

    Die Inhalte der indexspezifischen Skripte werden unverändert übernommen.
    Dadurch können die zentralen Ergebnisse, die Interpretation und die
    methodische Einordnung direkt auf Deutsch formuliert werden.
    """
    reference_name = next(iter(analysis.periods))
    reference = period_ensemble_df.loc[
        period_ensemble_df["period"] == reference_name
    ].iloc[0]

    future = period_ensemble_df.loc[
        period_ensemble_df["period"] != reference_name
    ]

    german_period_labels = {
        "reference_1981_2010": "1981-2010 - Referenzperiode",
        "near_2011_2039": "2011-2039 - Nahe Zukunft",
        "mid_2040_2069": "2040-2069 - Mittlere Zukunft",
        "far_2070_2099": "2070-2099 - Ferne Zukunft",
    }

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")

    fig.text(
        0.08, 0.94,
        f"Zentrale Ergebnisse - Skript {analysis.prefix}",
        fontsize=20, fontweight="bold", va="top",
    )
    fig.text(
        0.08, 0.90,
        analysis.index_name,
        fontsize=15, va="top",
    )

    fig.text(
        0.08, 0.84,
        f"Referenzmittel (1981-2010): "
        f"{reference['ensemble_mean']:.2f} {analysis.unit}",
        fontsize=13, fontweight="bold", va="top",
    )

    y = 0.78
    fig.text(
        0.08, y,
        "Veränderungen gegenüber der Referenzperiode",
        fontsize=15, fontweight="bold", va="top",
    )
    y -= 0.045

    for _, row in future.iterrows():
        label = german_period_labels.get(
            row["period"],
            analysis.period_labels[row["period"]].replace("\n", " - "),
        )
        if uses_absolute_temperature_change(analysis):
            change_text = (
                f"{row['ensemble_mean_absolute_change']:+.2f} "
                f"{analysis.unit}"
            )
        else:
            change_text = (
                f"{row['ensemble_mean_relative_change_percent']:+.1f} %"
            )

        fig.text(
            0.10, y,
            f"{label}: {row['ensemble_mean']:.2f} {analysis.unit} "
            f"({change_text})",
            fontsize=12, va="top",
        )
        y -= 0.038

    y -= 0.02
    fig.text(
        0.08, y,
        "Zentrale Ergebnisse",
        fontsize=15, fontweight="bold", va="top",
    )
    y -= 0.04

    for finding in central_findings:
        wrapped = "\n".join(
            textwrap.wrap(f"- {finding}", width=85)
        )
        fig.text(
            0.10, y,
            wrapped,
            fontsize=11.2,
            va="top",
            linespacing=1.35,
        )
        y -= 0.033 * max(1, len(wrapped.splitlines())) + 0.012

    fig.text(
        0.08, y,
        "Klimatologische Interpretation",
        fontsize=15, fontweight="bold", va="top",
    )
    y -= 0.04
    wrapped_interpretation = "\n".join(
        textwrap.wrap(interpretation, width=92)
    )
    fig.text(
        0.10, y,
        wrapped_interpretation,
        fontsize=11.2,
        va="top",
        linespacing=1.4,
    )
    y -= 0.034 * len(wrapped_interpretation.splitlines()) + 0.025

    fig.text(
        0.08, y,
        "Methodischer Hinweis",
        fontsize=15, fontweight="bold", va="top",
    )
    y -= 0.04
    wrapped_note = "\n".join(
        textwrap.wrap(methodological_note, width=92)
    )
    fig.text(
        0.10, y,
        wrapped_note,
        fontsize=10.5,
        va="top",
        linespacing=1.4,
    )

    fig.text(
        0.08, 0.04,
        f"Ensemblemitglieder: {len(analysis.runs)} | Zeitraum: "
        f"{analysis.start_year}-{analysis.end_year}",
        fontsize=9,
    )

    plt.axis("off")
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Full standard workflow after annual values have been calculated
# ---------------------------------------------------------------------

def finalize_standard_index(
    project: ProjectConfig,
    analysis: AnalysisConfig,
    annual_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    central_findings: Sequence[str],
    interpretation: str,
    methodological_note: str,
) -> dict[str, object]:
    outputs = OutputPaths.create(project, analysis)

    annual_ensemble_df = build_annual_ensemble_summary(
        annual_df,
        value_column=analysis.value_column,
    )

    period_by_run_df = build_period_by_run(annual_df, analysis)
    period_ensemble_df = build_period_ensemble_summary(
        period_by_run_df,
        analysis,
    )

    table_paths = save_standard_tables(
        outputs,
        analysis,
        annual_df,
        annual_ensemble_df,
        period_by_run_df,
        period_ensemble_df,
        errors_df,
    )

    figure_paths = create_standard_plots(
        outputs,
        analysis,
        annual_ensemble_df,
        period_by_run_df,
        period_ensemble_df,
    )

    pdf_path = outputs.figure_dir / (
        f"{analysis.prefix}_Key_findings_{analysis.slug}.pdf"
    )
    create_key_findings_pdf(
        pdf_path,
        analysis,
        period_ensemble_df,
        central_findings=central_findings,
        interpretation=interpretation,
        methodological_note=methodological_note,
    )

    validation = validation_report(annual_df, errors_df, analysis)

    print("\nCreated tables:")
    for path in table_paths.values():
        print(f"  {path}")

    print("\nCreated figures:")
    for path in figure_paths.values():
        print(f"  {path}")

    print(f"\nCreated key-findings PDF:\n  {pdf_path}")

    return {
        "outputs": outputs,
        "annual_ensemble": annual_ensemble_df,
        "period_by_run": period_by_run_df,
        "period_ensemble": period_ensemble_df,
        "table_paths": table_paths,
        "figure_paths": figure_paths,
        "pdf_path": pdf_path,
        "validation": validation,
    }
