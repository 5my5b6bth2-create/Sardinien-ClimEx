#!/usr/bin/env python3
"""
Skript 53: TXn für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
TXn ist der niedrigste Wert der täglichen Maximumtemperatur innerhalb eines
Kalenderjahres.

Berechnungsreihenfolge
----------------------
1. Tägliche Maximumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle den niedrigsten Tageswert des Jahres bestimmen.
4. Das flächengewichtete Mittel dieser jährlichen Gitterzellenminima über
   Sardinien berechnen.

Das Ergebnis beschreibt die mittlere jährliche Ausprägung des kältesten
Tages auf Sardinien, gemessen anhand seiner Tageshöchsttemperatur.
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
    kelvin_to_celsius_if_needed,
    process_annual_index,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=53,
    slug="txn",
    index_name="Niedrigste tägliche Maximumtemperatur (TXn)",
    variable="tasmax",
    timescale="daily",
    value_column="txn_degC",
    value_label="TXn",
    unit="°C",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=-30.0,
    plausible_max=45.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmax",
    "tx",
    "tmax",
    "temperature",
)

MIN_DAYS_CURRENT_YEAR = 360


def calculate_txn_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten TXn-Wert."""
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

    # Für jede Gitterzelle wird die niedrigste tägliche Maximumtemperatur
    # des Kalenderjahres bestimmt.
    gridcell_txn = temperature.min(
        dim="time",
        skipna=True,
    ).astype("float64")

    valid_grid_cells = int(np.isfinite(gridcell_txn.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen TXn-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_txn)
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
        "n_runs",
    ]

    print("\n" + "=" * 78)
    print("TXn PERIODENÜBERSICHT")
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
    annual_df, errors_df = process_annual_index(
        project=PROJECT,
        analysis=ANALYSIS,
        calculator=calculate_txn_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "TXn beschreibt die niedrigste tägliche Maximumtemperatur "
                "eines Jahres."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie sich "
                "die Tageshöchsttemperatur des jeweils kältesten Tages auf "
                "Sardinien verändert."
            ),
            (
                "TXn ergänzt TNn, weil nicht die kälteste Nachttemperatur, "
                "sondern die niedrigste Tageshöchsttemperatur betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von TXn bedeutet, dass selbst der kälteste Tag "
            "eines Jahres tagsüber höhere Maximumtemperaturen erreicht. "
            "Ein Rückgang weist auf niedrigere Tageshöchsttemperaturen des "
            "kältesten Tages hin. Der Index beschreibt weder die Häufigkeit "
            "noch die Dauer kalter Perioden."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurde das "
            "Minimum der täglichen Maximumtemperatur bestimmt. Anschließend "
            "wurde das flächengewichtete Mittel dieser jährlichen "
            "Gitterzellenminima über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet. Temperaturänderungen werden als absolute "
            "Differenzen in Grad Celsius dargestellt."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 53 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
