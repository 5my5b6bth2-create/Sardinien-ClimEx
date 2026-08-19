#!/usr/bin/env python3
"""
Skript 54: TNx für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
TNx ist der höchste Wert der täglichen Minimumtemperatur innerhalb eines
Kalenderjahres.

Berechnungsreihenfolge
----------------------
1. Tägliche Minimumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle den höchsten Tageswert des Jahres bestimmen.
4. Das flächengewichtete Mittel dieser jährlichen Gitterzellenmaxima über
   Sardinien berechnen.

Das Ergebnis beschreibt die mittlere jährliche Ausprägung der wärmsten Nacht
auf Sardinien in Grad Celsius.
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
    script_number=54,
    slug="tnx",
    index_name="Höchste tägliche Minimumtemperatur (TNx)",
    variable="tasmin",
    timescale="daily",
    value_column="tnx_degC",
    value_label="TNx",
    unit="°C",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=-10.0,
    plausible_max=45.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmin",
    "tn",
    "tmin",
    "temperature",
)

MIN_DAYS_CURRENT_YEAR = 360


def calculate_tnx_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten TNx-Wert."""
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

    # Für jede Gitterzelle wird die höchste tägliche Minimumtemperatur
    # des Kalenderjahres bestimmt.
    gridcell_tnx = temperature.max(
        dim="time",
        skipna=True,
    ).astype("float64")

    valid_grid_cells = int(np.isfinite(gridcell_tnx.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen TNx-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_tnx)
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
    print("TNx PERIODENÜBERSICHT")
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
        calculator=calculate_tnx_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "TNx beschreibt die höchste tägliche Minimumtemperatur "
                "eines Jahres."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie sich "
                "die Temperatur der jeweils wärmsten Nacht auf Sardinien "
                "im Klimawandel verändert."
            ),
            (
                "TNx ergänzt TXx, TNn und TXn, da hier speziell das jährliche "
                "Maximum der nächtlichen Minimumtemperatur betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von TNx bedeutet, dass die jeweils wärmste Nacht "
            "eines Jahres höhere Minimumtemperaturen erreicht. Der Index ist "
            "damit ein Maß für die Intensität besonders warmer Nächte. Er "
            "beschreibt jedoch weder deren Häufigkeit noch die Dauer von "
            "Hitzeperioden."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurde das "
            "Maximum der täglichen Minimumtemperatur bestimmt. Anschließend "
            "wurde das flächengewichtete Mittel dieser jährlichen "
            "Gitterzellenmaxima über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet. Temperaturänderungen werden als absolute "
            "Differenzen in Grad Celsius dargestellt."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 54 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
