#!/usr/bin/env python3
"""
Skript 46: R10mm für das ClimEx-Ensemble Sardinien.

Indexdefinition
---------------
R10mm ist die jährliche Anzahl der Tage mit einem täglichen Niederschlag
von mindestens 10,0 mm.

Berechnungsreihenfolge
----------------------
1. Täglichen Niederschlag eines Jahres öffnen.
2. Niederschlag nach mm/Tag konvertieren und auf das erwartete Jahr begrenzen.
3. Für jede Gitterzelle die Tage mit Niederschlag >= 10,0 mm zählen.
4. Das flächengewichtete Mittel der jährlichen Gitterzellenwerte über
   Sardinien berechnen.

Das Ergebnis ist somit die über Sardinien gemittelte jährliche Häufigkeit
von Tagen mit mindestens 10 mm Niederschlag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework import (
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
    script_number=46,
    slug="r10mm",
    index_name="Tage mit mindestens 10 mm Niederschlag (R10mm)",
    variable="pr",
    timescale="daily",
    value_column="r10mm_days",
    value_label="R10mm",
    unit="Tage/Jahr",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=365.0,
)

PREFERRED_VARIABLE_NAMES = (
    "pr",
    "precipitation",
    "precip",
    "rr",
)

PRECIPITATION_THRESHOLD_MM = 10.0
MIN_DAYS_CURRENT_YEAR = 360


def calculate_r10mm_one_year(
    ds: xr.Dataset,
    variable_name: str,
    expected_year: int,
) -> float:
    """Berechnet einen jährlichen, über Sardinien gemittelten R10mm-Wert."""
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

    # Anzahl der Tage mit mindestens 10 mm Niederschlag je Gitterzelle.
    valid_day_count = precipitation.notnull().sum(dim="time")
    gridcell_r10mm = (
        precipitation >= PRECIPITATION_THRESHOLD_MM
    ).sum(dim="time").astype("float64")

    # Zellen ohne einen einzigen gültigen Tageswert bleiben fehlend.
    gridcell_r10mm = gridcell_r10mm.where(valid_day_count > 0)

    valid_grid_cells = int(np.isfinite(gridcell_r10mm.values).sum())
    if valid_grid_cells == 0:
        raise ValueError(
            "Es konnten keine gültigen R10mm-Gitterzellenwerte berechnet werden."
        )

    sardinia_mean = area_mean(gridcell_r10mm)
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
    print("R10mm PERIODENÜBERSICHT")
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
        calculator=calculate_r10mm_one_year,
        preferred_variable_names=PREFERRED_VARIABLE_NAMES,
    )

    results = finalize_standard_index(
        PROJECT,
        ANALYSIS,
        annual_df,
        errors_df,
        central_findings=[
            (
                "R10mm beschreibt die mittlere jährliche Häufigkeit von Tagen "
                "mit mindestens 10 mm Niederschlag auf Sardinien."
            ),
            (
                "Die Veränderungen gegenüber 1981-2010 zeigen, ob mäßig starke "
                "bis starke Niederschlagstage künftig häufiger oder seltener auftreten."
            ),
            (
                "Die Interpretation sollte gemeinsam mit SDII, Rx1day, Rx5day, "
                "CDD und CWD erfolgen, da R10mm nur die Häufigkeit und nicht die "
                "Intensität oder zeitliche Abfolge der Ereignisse beschreibt."
            ),
        ],
        interpretation=(
            "Eine Zunahme von R10mm bedeutet, dass Tage mit mindestens 10 mm "
            "Niederschlag häufiger auftreten. Ein Rückgang zeigt eine geringere "
            "Häufigkeit solcher Niederschlagstage. Der Index allein erlaubt "
            "keine Aussage darüber, ob die stärksten Einzelereignisse intensiver "
            "werden oder ob sich Trockenperioden verlängern."
        ),
        methodological_note=(
            "Ein R10mm-Tag wurde als Kalendertag mit mindestens 10,0 mm "
            "Niederschlag definiert. Die Anzahl dieser Tage wurde zunächst für "
            "jedes Jahr und jede ClimEx-Gitterzelle separat bestimmt. Danach "
            "wurde das flächengewichtete Mittel über die Sardinien-Maske "
            "berechnet. Negative Niederschlagswerte wurden auf null gesetzt; "
            "fehlende Werte wurden nicht als Niederschlagstage gezählt."
        ),
    )

    print_period_summary(results["period_ensemble"])
    print("\nSkript 46 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
