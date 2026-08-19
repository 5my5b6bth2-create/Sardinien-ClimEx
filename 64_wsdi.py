#!/usr/bin/env python3
"""
Skript 64: Warm Spell Duration Index (WSDI) für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
WSDI ist die jährliche Anzahl der Tage, die Teil einer mindestens sechs Tage
langen zusammenhängenden Wärmeperiode sind. Ein Tag gilt dabei als ungewöhnlich
warm, wenn die tägliche Maximumtemperatur über der kalendertagsabhängigen
90.-Perzentil-Schwelle der Referenzperiode 1981-2010 liegt.

Für jeden Kalendertag und jede Gitterzelle wird eine eigene Schwelle aus einem
zentrierten 5-Tage-Fenster berechnet.

    WSDI = Anzahl der Tage in Perioden von mindestens 6 aufeinanderfolgenden
           Tagen mit TX > TX90-Schwelle

Methodischer Hinweis
--------------------
Das Skript folgt der ETCCDI-Grundidee einer kalendertagsabhängigen
Perzentilschwelle mit 5-Tage-Fenster. Es verwendet die im Projekt festgelegte
Referenzperiode 1981-2010. Eine Bootstrap-Korrektur innerhalb der
Referenzperiode wird nicht durchgeführt; dies wird in der Methodik transparent
dokumentiert.

Berechnungsreihenfolge
----------------------
1. Für jeden Ensemblelauf die täglichen tasmax-Daten 1981-2010 laden.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jeden Kalendertag und jede Gitterzelle das 90. Perzentil aus einem
   zentrierten 5-Tage-Fenster über alle Referenzjahre berechnen.
4. Für jedes Jahr und jede Gitterzelle Tage oberhalb der passenden Schwelle
   bestimmen.
5. Zusammenhängende Folgen von mindestens sechs Tagen identifizieren und alle
   Tage dieser Folgen zählen.
6. Das flächengewichtete Mittel der jährlichen WSDI-Tage über Sardinien bilden.
7. Standardtabellen, Standardabbildungen, Key-Findings-PDF und eine zusätzliche
   Schwellentabelle erzeugen.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_3 import (
    AnalysisConfig,
    OutputPaths,
    ProjectConfig,
    area_mean,
    finalize_standard_index,
    find_year_file,
    identify_data_variable,
    kelvin_to_celsius_if_needed,
    open_dataset_cftime,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=64,
    slug="wsdi",
    index_name="Warm Spell Duration Index (WSDI)",
    variable="tasmax",
    timescale="daily",
    value_column="wsdi_days",
    value_label="WSDI",
    unit="Tage/Jahr",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=365.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmax",
    "tx",
    "tmax",
    "temperature",
)

REFERENCE_START = 1981
REFERENCE_END = 2010
PERCENTILE = 0.90
WINDOW_HALF_WIDTH = 2
MIN_SPELL_LENGTH = 6
DAYS_PER_YEAR = 365
MIN_DAYS_CURRENT_YEAR = 360
MIN_REFERENCE_YEARS = 29


def load_temperature_year(
    run: str,
    year: int,
) -> tuple[xr.DataArray, str]:
    """Lädt ein tasmax-Jahr vollständig in den Arbeitsspeicher."""
    path = find_year_file(
        PROJECT,
        ANALYSIS,
        run,
        year,
    )
    if path is None:
        raise FileNotFoundError(
            f"Keine Eingabedatei für {run}, {year} gefunden."
        )

    with open_dataset_cftime(path) as ds:
        variable_name = identify_data_variable(
            ds,
            preferred_names=PREFERRED_VARIABLE_NAMES,
        )
        temperature = kelvin_to_celsius_if_needed(
            ds[variable_name].astype("float64")
        )

        if "time" not in temperature.dims:
            raise ValueError(
                f"{path.name}: Temperaturvariable ohne Zeitdimension."
            )

        temperature = temperature.sel(
            time=temperature["time"].dt.year == year
        ).load()

    n_days = temperature.sizes.get("time", 0)
    if n_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Zu wenige Tageswerte für {run}, {year}: {n_days}"
        )

    return temperature, str(path)


def build_reference_threshold(
    run: str,
) -> tuple[xr.DataArray, dict[str, float]]:
    """
    Berechnet die kalendertags- und gitterzellspezifische TX90-Schwelle.

    Für jeden der 365 Kalendertage werden alle Werte aus einem kreisförmig
    behandelten ±2-Tage-Fenster über die Referenzjahre 1981-2010 verwendet.
    Damit stehen normalerweise 30 Jahre * 5 Tage = 150 Stichprobenwerte je
    Kalendertag und Gitterzelle zur Verfügung.
    """
    reference_pieces: list[xr.DataArray] = []

    for year in range(REFERENCE_START, REFERENCE_END + 1):
        temperature, _ = load_temperature_year(run, year)

        day_count = temperature.sizes.get("time", 0)
        if day_count != DAYS_PER_YEAR:
            raise ValueError(
                f"{run}, {year}: Erwartet wurden {DAYS_PER_YEAR} Tage, "
                f"gefunden wurden {day_count}. Das Skript ist für den "
                "ClimEx-365_day-Kalender ausgelegt."
            )

        spatial_dims = [dim for dim in temperature.dims if dim != "time"]
        values = temperature.transpose("time", *spatial_dims).values

        piece = xr.DataArray(
            values,
            dims=("sample", *spatial_dims),
            coords={
                "sample": np.arange(
                    len(reference_pieces) * DAYS_PER_YEAR,
                    (len(reference_pieces) + 1) * DAYS_PER_YEAR,
                ),
                "dayofyear": (
                    "sample",
                    temperature["time"].dt.dayofyear.values.astype("int16"),
                ),
                **{
                    dim: temperature.coords[dim]
                    for dim in spatial_dims
                    if dim in temperature.coords
                },
            },
            attrs=temperature.attrs,
        )

        for coord_name, coord in temperature.coords.items():
            if coord_name in piece.coords or coord_name == "time":
                continue
            if set(coord.dims).issubset(set(spatial_dims)):
                piece = piece.assign_coords({coord_name: coord})

        reference_pieces.append(piece)

    if len(reference_pieces) < MIN_REFERENCE_YEARS:
        raise ValueError(
            f"Nur {len(reference_pieces)} vollständige Referenzjahre für "
            f"{run}; benötigt werden mindestens {MIN_REFERENCE_YEARS}."
        )

    reference = xr.concat(
        reference_pieces,
        dim="sample",
        coords="minimal",
        compat="override",
        join="exact",
    )

    day_of_year = reference["dayofyear"]
    thresholds: list[xr.DataArray] = []

    for target_day in range(1, DAYS_PER_YEAR + 1):
        direct_distance = np.abs(day_of_year - target_day)
        circular_distance = xr.apply_ufunc(
            np.minimum,
            direct_distance,
            DAYS_PER_YEAR - direct_distance,
        )
        window_values = reference.where(
            circular_distance <= WINDOW_HALF_WIDTH,
            drop=True,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            threshold_day = window_values.quantile(
                PERCENTILE,
                dim="sample",
                skipna=True,
            )

        if "quantile" in threshold_day.coords:
            threshold_day = threshold_day.drop_vars("quantile")

        threshold_day = threshold_day.expand_dims(
            dayofyear=[target_day]
        )
        thresholds.append(threshold_day)

    threshold = xr.concat(
        thresholds,
        dim="dayofyear",
        coords="minimal",
        compat="override",
        join="exact",
    ).astype("float64")

    finite_values = threshold.values[np.isfinite(threshold.values)]
    if finite_values.size == 0:
        raise ValueError(
            f"Für {run} konnte keine gültige TX90-Schwelle berechnet werden."
        )

    summary = {
        "run": run,
        "reference_start": REFERENCE_START,
        "reference_end": REFERENCE_END,
        "percentile": PERCENTILE * 100.0,
        "window_days": 2 * WINDOW_HALF_WIDTH + 1,
        "minimum_spell_length_days": MIN_SPELL_LENGTH,
        "threshold_mean_c": float(np.nanmean(finite_values)),
        "threshold_min_c": float(np.nanmin(finite_values)),
        "threshold_p10_c": float(np.nanpercentile(finite_values, 10)),
        "threshold_median_c": float(np.nanmedian(finite_values)),
        "threshold_p90_c": float(np.nanpercentile(finite_values, 90)),
        "threshold_max_c": float(np.nanmax(finite_values)),
    }

    return threshold, summary


def count_days_in_spells_1d(
    exceedance: np.ndarray,
    valid: np.ndarray,
    minimum_length: int,
) -> float:
    """
    Zählt alle Tage, die Teil einer mindestens `minimum_length` Tage langen
    zusammenhängenden True-Folge sind.

    Ungültige Tage unterbrechen eine Folge. Gibt NaN zurück, wenn für die
    Gitterzelle keine gültigen Tage vorhanden sind.
    """
    exceedance = np.asarray(exceedance, dtype=bool)
    valid = np.asarray(valid, dtype=bool)

    if valid.sum() == 0:
        return np.nan

    sequence = exceedance & valid
    padded = np.concatenate(([False], sequence, [False]))
    changes = np.diff(padded.astype(np.int8))

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    lengths = ends - starts

    return float(lengths[lengths >= minimum_length].sum())


def calculate_wsdi_one_year(
    temperature: xr.DataArray,
    threshold: xr.DataArray,
    expected_year: int,
) -> float:
    """Berechnet WSDI für ein Jahr und einen Ensemblelauf."""
    temperature = temperature.sel(
        time=temperature["time"].dt.year == expected_year
    )

    n_days = temperature.sizes.get("time", 0)
    if n_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Zu wenige Tageswerte für {expected_year}: {n_days}"
        )

    day_of_year = xr.DataArray(
        temperature["time"].dt.dayofyear.values.astype("int16"),
        dims=("time",),
        coords={"time": temperature["time"]},
    )

    if int(day_of_year.max()) > DAYS_PER_YEAR:
        raise ValueError(
            "Es wurde ein 366. Kalendertag gefunden. Das Skript erwartet "
            "den ClimEx-365_day-Kalender."
        )

    daily_threshold = threshold.sel(dayofyear=day_of_year)
    valid_days = temperature.notnull() & daily_threshold.notnull()
    exceedance = (temperature > daily_threshold).where(valid_days, False)

    wsdi_grid = xr.apply_ufunc(
        count_days_in_spells_1d,
        exceedance,
        valid_days,
        input_core_dims=[["time"], ["time"]],
        output_core_dims=[[]],
        vectorize=True,
        dask="forbidden",
        kwargs={"minimum_length": MIN_SPELL_LENGTH},
        output_dtypes=[float],
    )

    valid_grid_cells = int(np.isfinite(wsdi_grid.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Keine gültigen WSDI-Gitterzellenwerte berechnet."
        )

    sardinia_mean = area_mean(wsdi_grid)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )

    return value


def process_wsdi() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verarbeitet alle Läufe und Jahre einschließlich Referenzschwellen."""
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
            "  Berechne kalendertagsabhängige 90.-Perzentil-Schwelle "
            "aus 1981-2010 ..."
        )

        try:
            threshold, threshold_summary = build_reference_threshold(run)
            threshold_records.append(threshold_summary)
            print(
                "  Mittlere Referenzschwelle: "
                f"{threshold_summary['threshold_mean_c']:.2f} °C"
            )
        except Exception as exc:
            error_records.append({
                "run": run,
                "year": np.nan,
                "stage": "reference_threshold",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  Schwellenberechnung fehlgeschlagen: {exc}")
            continue

        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            try:
                temperature, source_file = load_temperature_year(run, year)
                value = calculate_wsdi_one_year(
                    temperature,
                    threshold,
                    year,
                )

                annual_records.append({
                    "run": run,
                    "year": year,
                    ANALYSIS.value_column: value,
                    "source_file": source_file,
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
        raise RuntimeError(
            "Es konnten keine jährlichen WSDI-Werte berechnet werden."
        )

    annual_df = annual_df.sort_values(
        ["run", "year"]
    ).reset_index(drop=True)

    if not threshold_df.empty:
        threshold_df = threshold_df.sort_values(
            "run"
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
    print("WSDI PERIODENÜBERSICHT")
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
    annual_df, errors_df, threshold_df = process_wsdi()

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "WSDI beschreibt die jährliche Zahl der Tage, die Teil einer "
                "mindestens sechs Tage langen ungewöhnlich warmen Periode sind."
            ),
            (
                "Im Unterschied zu TX90p erfasst WSDI nicht nur die Häufigkeit "
                "einzelner warmer Tage, sondern deren zeitliche Bündelung zu "
                "anhaltenden Wärmeperioden."
            ),
            (
                "Eine Zunahme des WSDI bedeutet, dass lang anhaltende "
                "Wärmeepisoden häufiger und/oder länger werden."
            ),
        ],
        interpretation=(
            "Unter fortschreitender Erwärmung ist für Sardinien eine deutliche "
            "Zunahme anhaltender Wärmeperioden zu erwarten. WSDI ergänzt den "
            "Häufigkeitsindex TX90p, indem er ausschließlich Tage innerhalb "
            "zusammenhängender Wärmephasen von mindestens sechs Tagen zählt. "
            "Damit ist der Index besonders relevant für die Bewertung "
            "langdauernder Hitzebelastung von Bevölkerung, Ökosystemen und "
            "Landwirtschaft."
        ),
        methodological_note=(
            "Für jeden Ensemblelauf wurde aus den täglichen "
            "Maximumtemperaturen der Referenzperiode 1981-2010 für jede "
            "Gitterzelle und jeden Kalendertag die 90.-Perzentil-Schwelle "
            "berechnet. Hierzu wurde ein zentriertes 5-Tage-Fenster verwendet. "
            "Anschließend wurden für jedes Jahr an jeder Gitterzelle alle Tage "
            "gezählt, die Teil einer mindestens sechs Tage langen Folge mit "
            "Maximumtemperaturen oberhalb der jeweiligen Schwelle waren. Die "
            "jährlichen Gitterzellenwerte wurden danach flächengewichtet über "
            "Sardinien gemittelt. Eine Bootstrap-Korrektur für die "
            "Referenzperiode wurde nicht durchgeführt."
        ),
    )

    outputs = OutputPaths.create(PROJECT, ANALYSIS)
    threshold_path = (
        outputs.table_dir
        / f"{ANALYSIS.prefix}_{ANALYSIS.slug}_reference_threshold_summary.csv"
    )
    threshold_df.to_csv(threshold_path, index=False)

    print(
        "\nZusätzliche Schwellentabelle:\n"
        f"  {threshold_path}"
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 64 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
