#!/usr/bin/env python3
"""
Skript 59: Eistage (ID0) für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
ID0 ist die jährliche Anzahl der Tage, an denen die tägliche
Maximumtemperatur unter 0 °C liegt:

    ID0 = Anzahl der Tage mit tasmax < 0 °C

Berechnungsreihenfolge
----------------------
1. Tägliche Maximumtemperatur eines Jahres öffnen.
2. Temperatur bei Bedarf von Kelvin nach Grad Celsius konvertieren.
3. Für jede Gitterzelle die Tage mit tasmax < 0 °C zählen.
4. Das flächengewichtete Mittel der jährlichen Anzahl über Sardinien bilden.

Ein Eistag ist damit strenger definiert als ein Frosttag:
Auch die Tageshöchsttemperatur bleibt unter dem Gefrierpunkt.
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
    script_number=59,
    slug="id0",
    index_name="Eistage mit Maximumtemperatur unter 0 °C (ID0)",
    variable="tasmax",
    timescale="daily",
    value_column="id0_days_per_year",
    value_label="ID0",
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

THRESHOLD_C = 0.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_id0_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet die jährliche flächengewichtete Zahl der Eistage."""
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

    # ETCCDI-Definition: Eistag bei täglicher Maximumtemperatur < 0 °C.
    valid_days = temperature.notnull()
    ice_days = (temperature < THRESHOLD_C).where(valid_days)

    # Anzahl der Eistage je Gitterzelle.
    gridcell_id0 = ice_days.sum(
        dim="time",
        skipna=True,
    ).astype("float64")

    # Gitterzellen ohne einen einzigen gültigen Tageswert bleiben NaN.
    valid_day_count = valid_days.sum(dim="time")
    gridcell_id0 = gridcell_id0.where(valid_day_count > 0)

    valid_grid_cells = int(np.isfinite(gridcell_id0.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen ID0-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_id0)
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
    print("ID0 PERIODENÜBERSICHT")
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
        calculator=calculate_id0_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "ID0 beschreibt die jährliche Anzahl der Tage, an denen "
                "selbst die tägliche Maximumtemperatur unter 0 °C bleibt."
            ),
            (
                "Eistage sind deutlich strengere Kälteereignisse als "
                "Frosttage, da nicht nur die Nacht, sondern der gesamte "
                "Tag unter dem Gefrierpunkt bleibt."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, wie stark "
                "ausgeprägte winterliche Kältebedingungen auf Sardinien "
                "im Klimawandel zurückgehen."
            ),
        ],
        interpretation=(
            "Eine Abnahme von ID0 bedeutet, dass Tage mit durchgehendem "
            "Frost seltener auftreten. Da Sardinien überwiegend ein mildes "
            "Mittelmeerklima besitzt, ist insbesondere in tieferen Lagen "
            "mit sehr wenigen Eistagen zu rechnen. Verbleibende Ereignisse "
            "dürften vor allem mit höheren Gebirgslagen und seltenen "
            "Kaltlufteinbrüchen verbunden sein."
        ),
        methodological_note=(
            "Für jedes Kalenderjahr und jede ClimEx-Gitterzelle wurden alle "
            "Tage gezählt, an denen die tägliche Maximumtemperatur unter "
            "0 °C lag. Anschließend wurde das flächengewichtete Mittel dieser "
            "jährlichen Häufigkeiten über die Sardinien-Maske berechnet. "
            "Temperaturen wurden bei Bedarf von Kelvin in Grad Celsius "
            "umgerechnet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 59 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
