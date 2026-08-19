#!/usr/bin/env python3
"""
Skript 50: PRCPTOT für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
PRCPTOT ist die jährliche Niederschlagssumme an nassen Tagen.

Nach der ETCCDI-Definition gilt ein Tag als nass, wenn der tägliche
Niederschlag mindestens 1,0 mm beträgt.

Berechnungsreihenfolge
----------------------
1. Täglichen Niederschlag eines Jahres öffnen.
2. Niederschlag nach mm/Tag konvertieren und auf das erwartete Jahr begrenzen.
3. Für jede Gitterzelle den Niederschlag aller Tage mit mindestens
   1,0 mm/Tag summieren.
4. Das flächengewichtete Mittel der jährlichen Gitterzellenwerte über
   Sardinien berechnen.

Das Ergebnis beschreibt den mittleren jährlichen Niederschlag aus nassen
Tagen auf Sardinien in mm/Jahr.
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
    precipitation_to_mm_per_day,
    process_annual_index,
    validate_scalar,
)


PROJECT = ProjectConfig()

ANALYSIS = AnalysisConfig(
    script_number=50,
    slug="prcptot",
    index_name="Jährliche Niederschlagssumme an nassen Tagen (PRCPTOT)",
    variable="pr",
    timescale="daily",
    value_column="prcptot_mm",
    value_label="PRCPTOT",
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

WET_DAY_THRESHOLD_MM = 1.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_prcptot_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet den jährlichen flächengewichteten PRCPTOT-Wert."""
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

    # Physikalisch unplausible negative Werte werden auf null gesetzt.
    # Vorhandene fehlende Werte bleiben erhalten.
    precipitation = precipitation.where(
        precipitation.isnull() | (precipitation >= 0.0),
        0.0,
    )

    valid_day_count = precipitation.notnull().sum(dim="time")

    # Nur Niederschlag an nassen Tagen mit mindestens 1,0 mm/Tag wird
    # nach der ETCCDI-Definition in PRCPTOT aufgenommen.
    wet_day_precipitation = precipitation.where(
        precipitation >= WET_DAY_THRESHOLD_MM,
        0.0,
    )

    gridcell_prcptot = wet_day_precipitation.sum(
        dim="time",
        skipna=True,
    ).astype("float64")

    # Gitterzellen ohne einen einzigen gültigen Tageswert bleiben fehlend.
    gridcell_prcptot = gridcell_prcptot.where(valid_day_count > 0)

    valid_grid_cells = int(np.isfinite(gridcell_prcptot.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen PRCPTOT-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_prcptot)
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
    print("PRCPTOT PERIODENÜBERSICHT")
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
        calculator=calculate_prcptot_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "PRCPTOT beschreibt die jährliche Niederschlagssumme aus "
                "allen nassen Tagen mit mindestens 1,0 mm Niederschlag."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, ob die "
                "jährliche Niederschlagsmenge aus messbaren Niederschlagstagen "
                "auf Sardinien künftig zu- oder abnimmt."
            ),
            (
                "PRCPTOT ergänzt die Häufigkeits-, Intensitäts- und "
                "Extremniederschlagsindizes und dient später als Bezugsgröße "
                "für die Anteile von R95pTOT und R99pTOT."
            ),
        ],
        interpretation=(
            "Eine Zunahme von PRCPTOT bedeutet, dass die jährliche "
            "Niederschlagssumme aus nassen Tagen steigt. Ein Rückgang weist "
            "auf eine Abnahme dieser jährlichen Niederschlagsmenge hin. "
            "Der Index beschreibt die Gesamtsumme, nicht die Anzahl der "
            "Niederschlagstage oder die Intensität einzelner Ereignisse."
        ),
        methodological_note=(
            "Ein nasser Tag wurde als Kalendertag mit mindestens 1,0 mm "
            "Niederschlag definiert. Für jedes Jahr und jede "
            "ClimEx-Gitterzelle wurde der Niederschlag aller nassen Tage "
            "summiert. Anschließend wurde das flächengewichtete Mittel über "
            "die Sardinien-Maske berechnet. Negative Niederschlagswerte "
            "wurden auf null gesetzt; fehlende Werte wurden nicht als "
            "Niederschlag gewertet."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 50 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
