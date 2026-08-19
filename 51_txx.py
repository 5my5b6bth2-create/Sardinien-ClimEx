#!/usr/bin/env python3
"""
Skript 51: TXx für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
TXx ist der höchste Wert der täglichen Maximumtemperatur innerhalb eines
Kalenderjahres.

Berechnungsreihenfolge
----------------------
1. Tägliche Maximumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle den höchsten Tageswert des Jahres bestimmen.
4. Das flächengewichtete Mittel dieser jährlichen Gitterzellenmaxima über
   Sardinien berechnen.

Das Ergebnis beschreibt die mittlere jährliche Ausprägung des heißesten
Tages auf Sardinien in Grad Celsius.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_2 import (
    AnalysisConfig,
    ProjectConfig,
    area_mean,
    finalize_standard_index,
    kelvin_to_celsius_if_needed,
    process_annual_index,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=51,
    slug="txx",
    index_name="Höchste tägliche Maximumtemperatur (TXx)",
    variable="tasmax",
    timescale="daily",
    value_column="txx_degC",
    value_label="TXx",
    unit="°C",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=-20.0,
    plausible_max=60.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmax",
    "tx",
    "tmax",
    "temperature",
)

MIN_DAYS_CURRENT_YEAR = 360


def calculate_txx_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten TXx-Wert."""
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

    # Für jede Gitterzelle wird die höchste tägliche Maximumtemperatur
    # des Kalenderjahres bestimmt.
    gridcell_txx = temperature.max(
        dim="time",
        skipna=True,
    ).astype("float64")

    valid_grid_cells = int(np.isfinite(gridcell_txx.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen TXx-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_txx)
    value = float(sardinia_mean.values)

    validate_scalar(
        value,
        minimum=ANALYSIS.plausible_min,
        maximum=ANALYSIS.plausible_max,
    )

    return value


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
    print("TXx PERIODENÜBERSICHT")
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
    annual_df, errors_df = process_annual_index(
        project=PROJECT,
        analysis=ANALYSIS,
        calculator=calculate_txx_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "TXx beschreibt die höchste tägliche Maximumtemperatur "
                "eines Jahres."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie sich "
                "die Intensität des jeweils heißesten Tages auf Sardinien "
                "im Klimawandel verändert."
            ),
            (
                "TXx ergänzt Schwellenwert- und Dauerindizes wie Sommertage, "
                "Tropennächte und WSDI, da ausschließlich das jährliche "
                "Temperaturmaximum betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von TXx bedeutet, dass der jeweils heißeste Tag "
            "eines Jahres höhere Maximumtemperaturen erreicht. Ein Rückgang "
            "weist entsprechend auf niedrigere jährliche Extremwerte hin. "
            "Der Index beschreibt weder die Häufigkeit noch die Dauer von "
            "Hitzeperioden."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurde das "
            "Maximum der täglichen Maximumtemperatur bestimmt. Anschließend "
            "wurde das flächengewichtete Mittel dieser jährlichen "
            "Gitterzellenmaxima über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 51 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
