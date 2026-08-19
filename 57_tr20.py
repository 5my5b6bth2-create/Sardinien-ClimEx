#!/usr/bin/env python3
"""
Skript 57: Tropennächte (TR20) für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
TR20 ist die jährliche Anzahl der Nächte, in denen die tägliche
Minimumtemperatur 20 °C überschreitet:

    TR20 = Anzahl der Nächte mit tasmin > 20 °C

Berechnungsreihenfolge
----------------------
1. Tägliche Minimumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle die Nächte mit tasmin > 20 °C zählen.
4. Das flächengewichtete Mittel der jährlichen Anzahl über Sardinien bilden.

Das Ergebnis beschreibt, in wie vielen Nächten pro Jahr die
20-°C-Schwelle im räumlichen Mittel über Sardinien überschritten wird.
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
    script_number=57,
    slug="tr20",
    index_name="Tropennächte mit Minimumtemperatur über 20 °C (TR20)",
    variable="tasmin",
    timescale="daily",
    value_column="tr20_days_per_year",
    value_label="TR20",
    unit="Tage/Jahr",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=365.0,
)

PREFERRED_VARIABLE_NAMES = (
    "tasmin",
    "tn",
    "tmin",
    "temperature",
)

THRESHOLD_C = 20.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_tr20_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet die jährliche flächengewichtete Zahl der Tropennächte."""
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

    # ETCCDI-Definition: Tropennacht bei täglicher Minimumtemperatur > 20 °C.
    valid_days = temperature.notnull()
    tropical_nights = (temperature > THRESHOLD_C).where(valid_days)

    # Anzahl der Tropennächte je Gitterzelle.
    gridcell_tr20 = tropical_nights.sum(
        dim="time",
        skipna=True,
    ).astype("float64")

    # Gitterzellen ohne einen einzigen gültigen Tageswert bleiben NaN.
    valid_day_count = valid_days.sum(dim="time")
    gridcell_tr20 = gridcell_tr20.where(valid_day_count > 0)

    valid_grid_cells = int(np.isfinite(gridcell_tr20.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen TR20-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_tr20)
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
    print("TR20 PERIODENÜBERSICHT")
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
        calculator=calculate_tr20_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "TR20 beschreibt die jährliche Anzahl der Nächte mit einer "
                "Minimumtemperatur über 20 °C."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie stark "
                "sich die Häufigkeit tropisch warmer Nächte auf Sardinien "
                "im Klimawandel verändert."
            ),
            (
                "TR20 ergänzt die jährlichen Extremtemperaturindizes, da "
                "nicht nur eine einzelne Extremnacht, sondern die Häufigkeit "
                "warmer Nächte betrachtet wird."
            ),
        ],
        interpretation=(
            "Eine Zunahme von TR20 bedeutet, dass die 20-°C-Schwelle in "
            "mehr Nächten pro Jahr überschritten wird. Dadurch nimmt "
            "die nächtliche Wärmebelastung zu und die nächtliche "
            "Abkühlung wird häufiger eingeschränkt. Der Index beschreibt nicht "
            "direkt die Dauer zusammenhängender Hitzeperioden."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurden alle "
            "Nächte mit einer täglichen Minimumtemperatur über 20 °C gezählt. "
            "Anschließend wurde das flächengewichtete Mittel dieser "
            "jährlichen Häufigkeiten über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 57 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
