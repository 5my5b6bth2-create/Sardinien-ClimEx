#!/usr/bin/env python3
"""
Skript 55: DTR für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
DTR (Diurnal Temperature Range) ist die mittlere tägliche Temperaturspanne
eines Kalenderjahres:

    DTR = tasmax - tasmin

Für jeden Kalendertag wird also die Differenz zwischen täglicher
Maximumtemperatur und täglicher Minimumtemperatur berechnet. Anschließend
wird daraus für jede Gitterzelle das Jahresmittel bestimmt und danach das
flächengewichtete Mittel über Sardinien gebildet.

Interpretation
--------------
- Steigende DTR-Werte bedeuten, dass sich Tageshöchst- und
  Tagesminimumtemperaturen stärker voneinander entfernen.
- Sinkende DTR-Werte bedeuten, dass sich insbesondere die Nächte relativ
  stärker erwärmen als die Tage oder dass die tägliche Temperaturspanne
  generell kleiner wird.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_3 import (
    AnalysisConfig,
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
    script_number=55,
    slug="dtr",
    index_name="Mittlere tägliche Temperaturspanne (DTR)",
    variable="tasmax",
    timescale="daily",
    value_column="dtr_degC",
    value_label="DTR",
    unit="°C",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=35.0,
)

TASMAX_ANALYSIS = AnalysisConfig(
    script_number=55,
    slug="dtr",
    index_name="DTR tasmax input",
    variable="tasmax",
    timescale="daily",
    value_column="unused",
    value_label="unused",
    unit="°C",
)

TASMIN_ANALYSIS = AnalysisConfig(
    script_number=55,
    slug="dtr",
    index_name="DTR tasmin input",
    variable="tasmin",
    timescale="daily",
    value_column="unused",
    value_label="unused",
    unit="°C",
)

TASMAX_NAMES = (
    "tasmax",
    "tx",
    "tmax",
    "temperature",
)

TASMIN_NAMES = (
    "tasmin",
    "tn",
    "tmin",
    "temperature",
)

MIN_DAYS_CURRENT_YEAR = 360


def prepare_temperature(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> xr.DataArray:
    """Konvertiert eine Temperaturvariable nach °C und prüft das Jahr."""
    temperature = kelvin_to_celsius_if_needed(
        ds[variable_name].astype("float64")
    )

    if "time" not in temperature.dims:
        raise ValueError(
            "Die Temperaturvariable besitzt keine Zeitdimension."
        )

    temperature = temperature.sel(
        time=temperature["time"].dt.year == expected_year
    )

    n_days = temperature.sizes.get("time", 0)
    if n_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Zu wenige Tageswerte für {expected_year}: {n_days}"
        )

    return temperature


def calculate_dtr_one_year(
    tasmax_ds: xr.Dataset,
    tasmax_name: str,
    tasmin_ds: xr.Dataset,
    tasmin_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten DTR-Wert."""
    tasmax = prepare_temperature(
        tasmax_ds,
        tasmax_name,
        expected_year,
    )
    tasmin = prepare_temperature(
        tasmin_ds,
        tasmin_name,
        expected_year,
    )

    # Beide Zeitreihen exakt auf gemeinsame Tage und Gitterkoordinaten
    # ausrichten. Dadurch werden nur vollständig passende Tagespaare genutzt.
    tasmax, tasmin = xr.align(
        tasmax,
        tasmin,
        join="inner",
    )

    n_common_days = tasmax.sizes.get("time", 0)
    if n_common_days < MIN_DAYS_CURRENT_YEAR:
        raise ValueError(
            f"Zu wenige gemeinsame Tageswerte für {expected_year}: "
            f"{n_common_days}"
        )

    # Tägliche Temperaturspanne.
    daily_dtr = tasmax - tasmin

    # Negative Werte wären physikalisch unplausibel und deuten auf
    # inkonsistente Eingabedaten hin.
    finite_values = daily_dtr.values[np.isfinite(daily_dtr.values)]
    if finite_values.size == 0:
        raise ValueError(
            "Keine gültigen täglichen DTR-Werte vorhanden."
        )

    minimum_daily_dtr = float(np.nanmin(finite_values))
    if minimum_daily_dtr < -0.01:
        raise ValueError(
            "Negative tägliche Temperaturspanne gefunden: "
            f"{minimum_daily_dtr:.3f} °C"
        )

    # Kleine numerische Rundungsabweichungen knapp unter null werden
    # auf null gesetzt.
    daily_dtr = daily_dtr.where(
        daily_dtr >= 0.0,
        0.0,
    )

    gridcell_dtr = daily_dtr.mean(
        dim="time",
        skipna=True,
    ).astype("float64")

    valid_grid_cells = int(
        np.isfinite(gridcell_dtr.values).sum()
    )
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen DTR-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_dtr)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )

    return value


def process_dtr() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verarbeitet tasmax und tasmin für alle Runs und Jahre."""
    annual_records: list[dict] = []
    error_records: list[dict] = []

    print("=" * 78)
    print(f"SCRIPT {ANALYSIS.prefix}: {ANALYSIS.index_name}")
    print("=" * 78)

    for run in ANALYSIS.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")

        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            tasmax_path = find_year_file(
                PROJECT,
                TASMAX_ANALYSIS,
                run,
                year,
            )
            tasmin_path = find_year_file(
                PROJECT,
                TASMIN_ANALYSIS,
                run,
                year,
            )

            missing_files: list[str] = []
            if tasmax_path is None:
                missing_files.append("tasmax")
            if tasmin_path is None:
                missing_files.append("tasmin")

            if missing_files:
                error_records.append({
                    "run": run,
                    "year": year,
                    "stage": "file_search",
                    "error": (
                        "Input file not found: "
                        + ", ".join(missing_files)
                    ),
                })
                continue

            try:
                with open_dataset_cftime(tasmax_path) as tasmax_ds, \
                     open_dataset_cftime(tasmin_path) as tasmin_ds:

                    tasmax_name = identify_data_variable(
                        tasmax_ds,
                        preferred_names=TASMAX_NAMES,
                    )
                    tasmin_name = identify_data_variable(
                        tasmin_ds,
                        preferred_names=TASMIN_NAMES,
                    )

                    value = calculate_dtr_one_year(
                        tasmax_ds,
                        tasmax_name,
                        tasmin_ds,
                        tasmin_name,
                        year,
                    )

                annual_records.append({
                    "run": run,
                    "year": year,
                    ANALYSIS.value_column: value,
                    "tasmax_source_file": str(tasmax_path),
                    "tasmin_source_file": str(tasmin_path),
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
        raise RuntimeError(
            "Keine jährlichen DTR-Werte wurden berechnet."
        )

    annual_df = annual_df.sort_values(
        ["run", "year"]
    ).reset_index(drop=True)

    return annual_df, errors_df


def print_period_summary(
    period_ensemble_df: pd.DataFrame,
) -> None:
    """Gibt die wichtigsten Periodenergebnisse im Terminal aus."""
    columns = [
        "period",
        "ensemble_mean",
        "ensemble_mean_absolute_change",
        "n_runs",
    ]

    print("\n" + "=" * 78)
    print("DTR PERIODENÜBERSICHT")
    print("=" * 78)
    print(
        period_ensemble_df[columns].to_string(
            index=False,
            formatters={
                "ensemble_mean": "{:.2f}".format,
                "ensemble_mean_absolute_change": "{:+.2f}".format,
            },
        )
    )


def main() -> None:
    annual_df, errors_df = process_dtr()

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "DTR beschreibt die mittlere tägliche Differenz zwischen "
                "Maximum- und Minimumtemperatur eines Jahres."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, ob sich "
                "Tages- und Nachttemperaturen unterschiedlich stark "
                "entwickeln."
            ),
            (
                "DTR ergänzt die vier jährlichen Extremtemperaturindizes "
                "TXx, TNn, TXn und TNx durch eine Kenngröße der alltäglichen "
                "Temperaturspanne."
            ),
        ],
        interpretation=(
            "Eine Zunahme von DTR bedeutet, dass die tägliche Differenz "
            "zwischen Maximum- und Minimumtemperatur größer wird. Eine "
            "Abnahme bedeutet eine kleinere tägliche Temperaturspanne und "
            "kann darauf hinweisen, dass sich die Minimumtemperaturen "
            "stärker erhöhen als die Maximumtemperaturen."
        ),
        methodological_note=(
            "Für jeden Kalendertag und jede ClimEx-Gitterzelle wurde die "
            "Differenz aus täglicher Maximum- und Minimumtemperatur "
            "berechnet. Aus diesen täglichen Differenzen wurde zunächst "
            "das Jahresmittel jeder Gitterzelle und anschließend das "
            "flächengewichtete Sardinien-Mittel gebildet. tasmax und tasmin "
            "wurden vor der Differenzbildung exakt nach Zeit und "
            "Gitterkoordinaten ausgerichtet. Änderungen werden als absolute "
            "Differenzen in Grad Celsius dargestellt."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 55 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
