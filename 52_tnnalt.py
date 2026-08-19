#!/usr/bin/env python3
"""
Skript 52: TNn für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
TNn ist der niedrigste Wert der täglichen Minimumtemperatur innerhalb eines
Kalenderjahres.

Berechnungsreihenfolge
----------------------
1. Tägliche Minimumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle den niedrigsten Tageswert des Jahres bestimmen.
4. Das flächengewichtete Mittel dieser jährlichen Gitterzellenminima über
   Sardinien berechnen.

Das Ergebnis beschreibt die mittlere jährliche Ausprägung der kältesten
Nacht auf Sardinien in Grad Celsius.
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
    script_number=52,
    slug="tnn",
    index_name="Niedrigste tägliche Minimumtemperatur (TNn)",
    variable="tasmin",
    timescale="daily",
    value_column="tnn_degC",
    value_label="TNn",
    unit="°C",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=-40.0,
    plausible_max=40.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmin",
    "tn",
    "tmin",
    "temperature",
)

MIN_DAYS_CURRENT_YEAR = 360


def calculate_tnn_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten TNn-Wert."""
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

    # Für jede Gitterzelle wird die niedrigste tägliche Minimumtemperatur
    # des Kalenderjahres bestimmt.
    gridcell_tnn = temperature.min(
        dim="time",
        skipna=True,
    ).astype("float64")

    valid_grid_cells = int(np.isfinite(gridcell_tnn.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen TNn-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_tnn)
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
    print("TNn PERIODENÜBERSICHT")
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
        calculator=calculate_tnn_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "TNn beschreibt die niedrigste tägliche Minimumtemperatur "
                "eines Jahres."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie sich "
                "die Intensität der jeweils kältesten Nacht auf Sardinien "
                "im Klimawandel verändert."
            ),
            (
                "TNn ergänzt Frosttage, Eistage und andere Kälteindizes, "
                "da ausschließlich das jährliche Temperaturminimum "
                "betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von TNn bedeutet, dass die jeweils kälteste Nacht "
            "eines Jahres weniger kalt ausfällt. Ein Rückgang weist dagegen "
            "auf niedrigere jährliche Minimumtemperaturen hin. Der Index "
            "beschreibt weder die Häufigkeit noch die Dauer kalter Perioden."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurde das "
            "Minimum der täglichen Minimumtemperatur bestimmt. Anschließend "
            "wurde das flächengewichtete Mittel dieser jährlichen "
            "Gitterzellenminima über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 52 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
