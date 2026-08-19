#!/usr/bin/env python3
"""
Skript 56: Sommertage (SU25) für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
SU25 ist die jährliche Anzahl der Tage, an denen die tägliche
Maximumtemperatur 25 °C überschreitet:

    SU25 = Anzahl der Tage mit tasmax > 25 °C

Berechnungsreihenfolge
----------------------
1. Tägliche Maximumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle die Tage mit tasmax > 25 °C zählen.
4. Das flächengewichtete Mittel der jährlichen Anzahl über Sardinien bilden.

Das Ergebnis beschreibt, an wie vielen Tagen pro Jahr die
25-°C-Schwelle im räumlichen Mittel über Sardinien überschritten wird.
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
    script_number=56,
    slug="su25",
    index_name="Sommertage mit Maximumtemperatur über 25 °C (SU25)",
    variable="tasmax",
    timescale="daily",
    value_column="su25_days_per_year",
    value_label="SU25",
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

THRESHOLD_C = 25.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_su25_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet die jährliche flächengewichtete Zahl der Sommertage."""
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

    # ETCCDI-Definition: Sommertag bei täglicher Maximumtemperatur > 25 °C.
    valid_days = temperature.notnull()
    summer_days = (temperature > THRESHOLD_C).where(valid_days)

    # Anzahl der Sommertage je Gitterzelle.
    gridcell_su25 = summer_days.sum(
        dim="time",
        skipna=True,
    ).astype("float64")

    # Gitterzellen ohne einen einzigen gültigen Tageswert bleiben NaN.
    valid_day_count = valid_days.sum(dim="time")
    gridcell_su25 = gridcell_su25.where(valid_day_count > 0)

    valid_grid_cells = int(np.isfinite(gridcell_su25.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen SU25-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_su25)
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
    print("SU25 PERIODENÜBERSICHT")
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
        calculator=calculate_su25_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "SU25 beschreibt die jährliche Anzahl der Tage mit einer "
                "Maximumtemperatur über 25 °C."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie stark "
                "sich die Häufigkeit sommerlich warmer Tage auf Sardinien "
                "im Klimawandel verändert."
            ),
            (
                "SU25 ergänzt die jährlichen Extremtemperaturindizes, da "
                "nicht nur ein einzelner Extremtag, sondern die Häufigkeit "
                "warmer Tage betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von SU25 bedeutet, dass die 25-°C-Schwelle an "
            "mehr Tagen pro Jahr überschritten wird. Dadurch verlängert "
            "sich die Zeit des Jahres mit sommerlich warmen "
            "Tageshöchsttemperaturen. Der Index beschreibt jedoch nicht "
            "direkt die Intensität extremer Hitze."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurden alle "
            "Tage mit einer täglichen Maximumtemperatur über 25 °C gezählt. "
            "Anschließend wurde das flächengewichtete Mittel dieser "
            "jährlichen Häufigkeiten über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 56 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
