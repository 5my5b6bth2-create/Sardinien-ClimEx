#!/usr/bin/env python3
"""
Skript 49: R99pTOT für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
R99pTOT ist die jährliche Niederschlagssumme an extrem nassen Tagen.
Ein extrem nasser Tag ist ein Tag, dessen Niederschlag oberhalb des
99. Perzentils der Niederschläge an nassen Tagen der Referenzperiode
1981-2010 liegt.

Die Perzentilschwelle wird:
- für jedes Ensemblemitglied separat,
- für jede Sardinien-Gitterzelle separat,
- ausschließlich aus nassen Tagen mit mindestens 1,0 mm/Tag
berechnet.

Anschließend wird für jedes Jahr die Niederschlagssumme aller Tage oberhalb
dieser festen Referenzschwelle bestimmt und flächengewichtet über Sardinien
gemittelt.

Hinweis
-------
Die Schwelle bleibt nach ihrer Berechnung aus 1981-2010 für alle Jahre
1955-2099 unverändert. Dadurch sind historische und zukünftige Werte direkt
vergleichbar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_2 import (
    AnalysisConfig,
    OutputPaths,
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
    script_number=49,
    slug="r99ptot",
    index_name="Niederschlagssumme extrem nasser Tage (R99pTOT)",
    variable="pr",
    timescale="daily",
    value_column="r99ptot_mm",
    value_label="R99pTOT",
    unit="mm/Jahr",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=5000.0,
)

PREFERRED_VARIABLE_NAMES = (
    "pr",
    "precipitation",
    "precip",
    "rr",
)

REFERENCE_START_YEAR = 1981
REFERENCE_END_YEAR = 2010
WET_DAY_THRESHOLD_MM = 1.0
PERCENTILE = 99.0
MIN_DAYS_CURRENT_YEAR = 360


def prepare_precipitation(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> xr.DataArray:
    """Konvertiert und validiert täglichen Niederschlag eines Jahres."""
    precipitation = precipitation_to_mm_per_day(
        ds[variable_name].astype("float64")
    )

    if "time" not in precipitation.dims:
        raise ValueError(
            "Die Niederschlagsvariable besitzt keine Zeitdimension."
        )

    precipitation = precipitation.sel(
        time=precipitation["time"].dt.year == expected_year
    )

    n_days = precipitation.sizes.get("time", 0)
    if n_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Zu wenige Tageswerte für {expected_year}: {n_days}"
        )

    # Negative Niederschlagswerte werden auf null gesetzt.
    # Fehlende Werte bleiben fehlend.
    precipitation = precipitation.where(
        precipitation.isnull() | (precipitation >= 0.0),
        0.0,
    )

    return precipitation


def calculate_reference_threshold(
    run: str,
) -> tuple[xr.DataArray, dict]:
    """
    Berechnet die gitterzellspezifische 99.-Perzentil-Schwelle für einen Run.

    Berücksichtigt werden nur nasse Tage mit mindestens 1,0 mm/Tag aus
    der Referenzperiode 1981-2010.
    """
    reference_arrays: list[np.ndarray] = []
    spatial_dims: tuple[str, ...] | None = None
    spatial_shape: tuple[int, ...] | None = None
    spatial_coords: dict[str, xr.DataArray] | None = None
    valid_cell_indices: np.ndarray | None = None

    for year in range(REFERENCE_START_YEAR, REFERENCE_END_YEAR + 1):
        path = find_year_file(PROJECT, ANALYSIS, run, year)
        if path is None:
            raise FileNotFoundError(
                f"Referenzdatei für {run}, {year} wurde nicht gefunden."
            )

        with open_dataset_cftime(path) as ds:
            variable_name = identify_data_variable(
                ds,
                preferred_names=PREFERRED_VARIABLE_NAMES,
            )
            precipitation = prepare_precipitation(
                ds,
                variable_name,
                year,
            ).load()

        current_spatial_dims = tuple(
            dim for dim in precipitation.dims if dim != "time"
        )
        if not current_spatial_dims:
            raise ValueError("Keine räumlichen Dimensionen gefunden.")

        if spatial_dims is None:
            spatial_dims = current_spatial_dims
            spatial_shape = tuple(
                precipitation.sizes[dim] for dim in spatial_dims
            )
            spatial_coords = {
                dim: precipitation.coords[dim].copy()
                for dim in spatial_dims
                if dim in precipitation.coords
            }

            stacked = precipitation.stack(cell=spatial_dims)
            valid_cell_indices = np.flatnonzero(
                np.isfinite(stacked.values).any(axis=0)
            )

            if valid_cell_indices.size == 0:
                raise ValueError(
                    f"Keine gültigen Sardinien-Gitterzellen für {run} gefunden."
                )

        elif current_spatial_dims != spatial_dims:
            raise ValueError(
                f"Räumliche Dimensionen ändern sich in {run}, {year}: "
                f"{current_spatial_dims} statt {spatial_dims}"
            )

        stacked = precipitation.stack(cell=spatial_dims)
        values = stacked.isel(cell=valid_cell_indices).values

        # Nur nasse Tage gehen in die Perzentilberechnung ein.
        wet_values = np.where(
            values >= WET_DAY_THRESHOLD_MM,
            values,
            np.nan,
        )
        reference_arrays.append(wet_values)

    reference_values = np.concatenate(reference_arrays, axis=0)

    with np.errstate(all="ignore"):
        threshold_valid = np.nanpercentile(
            reference_values,
            PERCENTILE,
            axis=0,
        )

    wet_day_counts = np.sum(np.isfinite(reference_values), axis=0)
    threshold_valid = np.where(wet_day_counts > 0, threshold_valid, np.nan)

    if not np.isfinite(threshold_valid).any():
        raise ValueError(
            f"Für {run} konnten keine gültigen Perzentilschwellen berechnet werden."
        )

    full_threshold = np.full(
        int(np.prod(spatial_shape)),
        np.nan,
        dtype="float64",
    )
    full_threshold[valid_cell_indices] = threshold_valid

    threshold_da = xr.DataArray(
        full_threshold.reshape(spatial_shape),
        dims=spatial_dims,
        coords=spatial_coords,
        name="r99p_threshold",
        attrs={
            "long_name": (
                "99th percentile of wet-day precipitation "
                "during 1981-2010"
            ),
            "units": "mm/day",
            "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
            "percentile": PERCENTILE,
            "reference_period": (
                f"{REFERENCE_START_YEAR}-{REFERENCE_END_YEAR}"
            ),
        },
    )

    summary = {
        "run": run,
        "reference_start_year": REFERENCE_START_YEAR,
        "reference_end_year": REFERENCE_END_YEAR,
        "percentile": PERCENTILE,
        "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
        "valid_grid_cells": int(np.isfinite(threshold_valid).sum()),
        "threshold_mean_mm_day": float(np.nanmean(threshold_valid)),
        "threshold_median_mm_day": float(np.nanmedian(threshold_valid)),
        "threshold_min_mm_day": float(np.nanmin(threshold_valid)),
        "threshold_max_mm_day": float(np.nanmax(threshold_valid)),
    }

    return threshold_da, summary


def calculate_r99ptot_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
    threshold: xr.DataArray,
) -> float:
    """Berechnet den jährlichen flächengewichteten R99pTOT-Wert."""
    precipitation = prepare_precipitation(
        ds,
        variable_name,
        expected_year,
    )

    # ETCCDI-konform werden nur Werte strikt oberhalb des 99. Perzentils
    # als extrem nasse Tage berücksichtigt.
    extremely_wet_precipitation = precipitation.where(
        precipitation > threshold
    )

    gridcell_r99ptot = extremely_wet_precipitation.sum(
        dim="time",
        skipna=True,
        min_count=1,
    )

    valid_grid_cells = int(
        np.isfinite(gridcell_r99ptot.values).sum()
    )
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen R99pTOT-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_r99ptot)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )

    return value


def process_r99ptot() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Berechnet zunächst pro Run die Referenzschwelle und danach alle Jahreswerte.
    """
    annual_records: list[dict] = []
    error_records: list[dict] = []
    threshold_records: list[dict] = []

    print("=" * 78)
    print(f"SCRIPT {ANALYSIS.prefix}: {ANALYSIS.index_name}")
    print("=" * 78)

    for run in ANALYSIS.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")
        print(
            "  Berechne gitterzellspezifische 99.-Perzentil-Schwelle "
            f"aus {REFERENCE_START_YEAR}-{REFERENCE_END_YEAR} ..."
        )

        try:
            threshold, threshold_summary = calculate_reference_threshold(run)
            threshold_records.append(threshold_summary)
            print(
                "  Mittlere Referenzschwelle: "
                f"{threshold_summary['threshold_mean_mm_day']:.2f} mm/Tag"
            )
        except Exception as exc:
            error_records.append({
                "run": run,
                "year": "",
                "stage": "reference_threshold",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  Schwellenberechnung fehlgeschlagen: {exc}")
            continue

        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            path = find_year_file(PROJECT, ANALYSIS, run, year)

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
                        preferred_names=PREFERRED_VARIABLE_NAMES,
                    )
                    value = calculate_r99ptot_one_year(
                        ds,
                        variable_name,
                        year,
                        threshold,
                    )

                annual_records.append({
                    "run": run,
                    "year": year,
                    ANALYSIS.value_column: value,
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
    threshold_df = pd.DataFrame(threshold_records)

    if annual_df.empty:
        raise RuntimeError("Keine jährlichen R99pTOT-Werte wurden berechnet.")

    annual_df = annual_df.sort_values(
        ["run", "year"]
    ).reset_index(drop=True)

    return annual_df, errors_df, threshold_df


def print_period_summary(period_ensemble_df: pd.DataFrame) -> None:
    """Gibt die wichtigsten Periodenergebnisse im Terminal aus."""
    columns = [
        "period",
        "ensemble_mean",
        "ensemble_mean_absolute_change",
        "ensemble_mean_relative_change_percent",
        "n_runs",
    ]

    print("\n" + "=" * 78)
    print("R99pTOT PERIODENÜBERSICHT")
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
    annual_df, errors_df, threshold_df = process_r99ptot()

    output_paths = OutputPaths.create(PROJECT, ANALYSIS)
    threshold_path = (
        output_paths.table_dir
        / f"{ANALYSIS.prefix}_r99ptot_reference_threshold_summary.csv"
    )
    threshold_df.to_csv(threshold_path, index=False)

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "R99pTOT beschreibt die jährliche Niederschlagssumme an Tagen "
                "oberhalb der gitterzellspezifischen 99.-Perzentil-Schwelle."
            ),
            (
                "Die Schwelle wurde für jedes Ensemblemitglied und jede "
                "Gitterzelle aus den nassen Tagen der Referenzperiode "
                "1981-2010 berechnet."
            ),
            (
                "Eine Zunahme zeigt, dass ein größerer absoluter "
                "Niederschlagsbetrag auf sehr nasse Tage entfällt."
            ),
        ],
        interpretation=(
            "Ein Anstieg von R99pTOT bedeutet, dass die jährliche "
            "Niederschlagssumme aus extrem nassen Tagen zunimmt. Ein Rückgang "
            "bedeutet entsprechend einen geringeren Niederschlagsbeitrag dieser "
            "Tage. Der Index misst eine absolute Niederschlagssumme in mm/Jahr "
            "und nicht den prozentualen Anteil am gesamten Jahresniederschlag."
        ),
        methodological_note=(
            "Als nasse Tage wurden Tage mit mindestens 1,0 mm Niederschlag "
            "definiert. Für jede Gitterzelle und jedes Ensemblemitglied wurde "
            "aus allen nassen Tagen der Referenzperiode 1981-2010 das "
            "99. Perzentil bestimmt. Für jedes Jahr wurde anschließend der "
            "Niederschlag an Tagen strikt oberhalb dieser festen Schwelle "
            "summiert und flächengewichtet über Sardinien gemittelt."
        ),
    )

    print(f"\nZusätzliche Schwellentabelle:\n  {threshold_path}")
    print_period_summary(results["period_ensemble"])
    print("\nSkript 49 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
