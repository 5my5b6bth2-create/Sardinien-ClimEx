#!/usr/bin/env python3
"""
Skript 67: Vapor Pressure Deficit (VPD) für Sardinien.

Berechnet VPD aus 3-stündiger Lufttemperatur (tas) und relativer
Luftfeuchtigkeit (hurs) für alle ClimEx-Ensembleläufe 1955-2099.

Formeln:
    es = 0.6108 * exp(17.27 * T / (T + 237.3))
    VPD = es * (1 - RH / 100)

T in °C, RH in %, VPD in kPa.

Ausgaben:
    7_tables/67_vpd/
    6_figures/67_vpd/
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_3 import (
    AnalysisConfig,
    OutputPaths,
    ProjectConfig,
    area_mean,
    identify_data_variable,
    open_dataset_cftime,
)

PROJECT = ProjectConfig()
ANALYSIS = AnalysisConfig(
    script_number=67,
    slug="vpd",
    index_name="Vapor Pressure Deficit",
    variable="hurs",
    timescale="3hourly",
    value_column="vpd_mean_kpa",
    value_label="Mean annual VPD",
    unit="kPa",
    start_year=1955,
    end_year=2099,
    rolling_window=10,
    plausible_min=0.0,
    plausible_max=15.0,
)

OUTPUTS = OutputPaths.create(PROJECT, ANALYSIS)
TABLE_DIR = OUTPUTS.table_dir
FIGURE_DIR = OUTPUTS.figure_dir
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}
PERIOD_LABELS = {
    "reference_1981_2010": "1981-2010\nReference",
    "near_2011_2039": "2011-2039\nNear Future",
    "mid_2040_2069": "2040-2069\nMid Future",
    "far_2070_2099": "2070-2099\nFar Future",
}

PREFERRED_TAS_NAMES = ("tas", "temperature", "air_temperature")
PREFERRED_HURS_NAMES = (
    "hurs",
    "relative_humidity",
    "relative_humidity_percent",
    "rh",
)
TIMESCALE_CANDIDATES = ("3hourly", "3hour", "3hr", "3h")
EXPECTED_STEPS_PER_DAY = 8
MIN_VALID_STEPS_PER_YEAR = 360 * EXPECTED_STEPS_PER_DAY
RH_TOLERANCE_PERCENT = 0.5

METRICS = {
    "vpd_mean_kpa": "Annual mean VPD (kPa)",
    "vpd_p95_kpa": "Annual 95th percentile VPD (kPa)",
    "vpd_max_kpa": "Annual maximum VPD (kPa)",
    "vpd_jja_mean_kpa": "JJA mean VPD (kPa)",
    "vpd_equivalent_days_gt_2kpa": "Equivalent days/year VPD > 2 kPa",
    "vpd_equivalent_days_gt_3kpa": "Equivalent days/year VPD > 3 kPa",
}


def find_variable_month_files(
    run: str,
    variable: str,
    year: int,
) -> list[Path]:
    """
    Findet die zwölf monatlichen 3-Stunden-Dateien in:

        2_landmasked_data/<run>/<variable>/

    Die ClimEx-Dateinamen enden auf YYYYMM.nc, zum Beispiel:
        tas_..._kba_3h_195501.nc
        hurs_..._kba_3h_195501.nc
    """
    folder = PROJECT.root / "2_landmasked_data" / run / variable

    if not folder.exists():
        raise FileNotFoundError(
            f"Ordner nicht gefunden: {folder}"
        )

    pattern = re.compile(rf"{year}(0[1-9]|1[0-2])\.nc$")

    matches = sorted(
        path
        for path in folder.glob("*.nc")
        if pattern.search(path.name)
    )

    if len(matches) != 12:
        found_months = []
        for path in matches:
            match = re.search(r"(\d{4})(\d{2})\.nc$", path.name)
            if match:
                found_months.append(int(match.group(2)))

        raise FileNotFoundError(
            f"{run}/{variable}/{year}: erwartet wurden 12 Monatsdateien, "
            f"gefunden wurden {len(matches)}. Monate: {found_months}. "
            f"Ordner: {folder}"
        )

    months = []
    for path in matches:
        match = re.search(r"(\d{4})(\d{2})\.nc$", path.name)
        if match is None:
            raise ValueError(
                f"Monat aus Dateiname nicht lesbar: {path.name}"
            )
        months.append(int(match.group(2)))

    if months != list(range(1, 13)):
        raise ValueError(
            f"{run}/{variable}/{year}: Monatsreihenfolge unvollständig: "
            f"{months}"
        )

    return matches

def temperature_to_celsius(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    values = np.asarray(da.values).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Temperatur enthält keine endlichen Werte.")
    median = float(np.nanmedian(values[:100000]))
    kelvin_units = {"k", "kelvin", "degrees_k", "degree_k", "degrees kelvin"}
    celsius_units = {
        "c", "°c", "degc", "degree_celsius", "degrees_celsius", "celsius"
    }
    if units in kelvin_units or median > 150:
        result = da - 273.15
    elif units in celsius_units or -100 < median < 100:
        result = da
    else:
        raise ValueError(
            f"Temperatureinheit nicht sicher interpretierbar: "
            f"units='{units}', Median={median:.2f}"
        )
    result.attrs["units"] = "degC"
    return result


def humidity_to_percent(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    values = np.asarray(da.values).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Luftfeuchtigkeit enthält keine endlichen Werte.")
    sample = values[:100000]
    maximum = float(np.nanmax(sample))
    median = float(np.nanmedian(sample))
    fraction_units = {"1", "fraction", "0-1", "unitless"}
    percent_units = {"%", "percent", "percentage", "pct"}
    if units in fraction_units or (maximum <= 1.5 and median <= 1.0):
        result = da * 100.0
    elif units in percent_units or maximum > 1.5:
        result = da
    else:
        raise ValueError(
            f"hurs-Einheit nicht sicher interpretierbar: units='{units}', "
            f"Median={median:.3f}, Maximum={maximum:.3f}"
        )
    result.attrs["units"] = "%"
    return result


def calculate_vpd_kpa(
    temperature_c: xr.DataArray,
    relative_humidity_percent: xr.DataArray,
) -> xr.DataArray:
    es = 0.6108 * np.exp(
        (17.27 * temperature_c) / (temperature_c + 237.3)
    )
    vpd = es * (1.0 - relative_humidity_percent / 100.0)
    vpd = vpd.clip(min=0.0)
    vpd.name = "vpd"
    vpd.attrs["units"] = "kPa"
    vpd.attrs["long_name"] = "Vapor Pressure Deficit"
    return vpd


def process_run_year(run: str, year: int) -> dict:
    """
    Berechnet die jährlichen VPD-Kennwerte aus zwölf monatlichen
    3-Stunden-Dateipaaren für tas und hurs.
    """
    tas_paths = find_variable_month_files(run, "tas", year)
    hurs_paths = find_variable_month_files(run, "hurs", year)

    regional_months: list[xr.DataArray] = []
    rh_min_values: list[float] = []
    rh_max_values: list[float] = []
    source_pairs: list[str] = []

    for month, (tas_path, hurs_path) in enumerate(
        zip(tas_paths, hurs_paths),
        start=1,
    ):
        with open_dataset_cftime(tas_path) as tas_ds, \
             open_dataset_cftime(hurs_path) as hurs_ds:

            tas_name = identify_data_variable(
                tas_ds,
                preferred_names=PREFERRED_TAS_NAMES,
            )
            hurs_name = identify_data_variable(
                hurs_ds,
                preferred_names=PREFERRED_HURS_NAMES,
            )

            tas = tas_ds[tas_name].astype("float64")
            hurs = hurs_ds[hurs_name].astype("float64")

            if "time" not in tas.dims or "time" not in hurs.dims:
                raise ValueError(
                    f"{run}, {year}-{month:02d}: tas oder hurs ohne "
                    "Zeitdimension."
                )

            tas = tas.sel(
                time=(
                    (tas["time"].dt.year == year)
                    & (tas["time"].dt.month == month)
                )
            )
            hurs = hurs.sel(
                time=(
                    (hurs["time"].dt.year == year)
                    & (hurs["time"].dt.month == month)
                )
            )

            tas, hurs = xr.align(
                tas,
                hurs,
                join="inner",
            )

            n_steps = tas.sizes.get("time", 0)
            if n_steps < 28 * EXPECTED_STEPS_PER_DAY:
                raise ValueError(
                    f"{run}, {year}-{month:02d}: zu wenige gemeinsame "
                    f"3-Stunden-Zeitschritte ({n_steps})."
                )

            tas = tas.load()
            hurs = hurs.load()

        temperature_c = temperature_to_celsius(tas)
        humidity_percent = humidity_to_percent(hurs)

        rh_min = float(humidity_percent.min(skipna=True))
        rh_max = float(humidity_percent.max(skipna=True))
        rh_min_values.append(rh_min)
        rh_max_values.append(rh_max)

        if (
            rh_min < -RH_TOLERANCE_PERCENT
            or rh_max > 100 + RH_TOLERANCE_PERCENT
        ):
            warnings.warn(
                f"{run}, {year}-{month:02d}: hurs außerhalb 0-100 % "
                f"(min={rh_min:.2f}, max={rh_max:.2f}); "
                "Werte werden begrenzt."
            )

        humidity_percent = humidity_percent.clip(
            min=0.0,
            max=100.0,
        )

        vpd_grid = calculate_vpd_kpa(
            temperature_c,
            humidity_percent,
        )

        # Erst gitterzellenweise VPD berechnen, danach flächengewichtet
        # über Sardinien mitteln.
        regional_vpd_month = area_mean(vpd_grid).load()
        regional_months.append(regional_vpd_month)

        source_pairs.append(
            f"{tas_path.name} | {hurs_path.name}"
        )

    regional_vpd = xr.concat(
        regional_months,
        dim="time",
    ).sortby("time")

    # Doppelte Zeitstempel würden die Jahresstatistik verfälschen.
    time_values = np.asarray(regional_vpd["time"].values)
    if len(np.unique(time_values)) != len(time_values):
        raise ValueError(
            f"{run}, {year}: doppelte Zeitstempel nach Monatsverkettung."
        )

    values = np.asarray(regional_vpd.values, dtype=float)
    valid = values[np.isfinite(values)]

    if valid.size < MIN_VALID_STEPS_PER_YEAR:
        raise ValueError(
            f"{run}, {year}: nur {valid.size} gültige regionale "
            "VPD-Zeitschritte."
        )

    months = regional_vpd["time"].dt.month.values
    jja_values = values[np.isin(months, [6, 7, 8])]
    jja_values = jja_values[np.isfinite(jja_values)]

    if jja_values.size == 0:
        raise ValueError(
            f"{run}, {year}: keine gültigen JJA-VPD-Werte."
        )

    count_gt_2 = int(np.sum(valid > 2.0))
    count_gt_3 = int(np.sum(valid > 3.0))

    return {
        "run": run,
        "year": year,
        "vpd_mean_kpa": float(np.mean(valid)),
        "vpd_median_kpa": float(np.median(valid)),
        "vpd_p95_kpa": float(np.quantile(valid, 0.95)),
        "vpd_max_kpa": float(np.max(valid)),
        "vpd_jja_mean_kpa": float(np.mean(jja_values)),
        "vpd_steps_gt_2kpa": count_gt_2,
        "vpd_steps_gt_3kpa": count_gt_3,
        "vpd_equivalent_days_gt_2kpa": (
            count_gt_2 / EXPECTED_STEPS_PER_DAY
        ),
        "vpd_equivalent_days_gt_3kpa": (
            count_gt_3 / EXPECTED_STEPS_PER_DAY
        ),
        "n_valid_time_steps": int(valid.size),
        "n_tas_month_files": len(tas_paths),
        "n_hurs_month_files": len(hurs_paths),
        "tas_source_directory": str(tas_paths[0].parent),
        "hurs_source_directory": str(hurs_paths[0].parent),
        "source_file_pairs": " || ".join(source_pairs),
        "rh_min_percent": float(min(rh_min_values)),
        "rh_max_percent": float(max(rh_max_values)),
    }

def process_all_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    errors = []
    print("=" * 78)
    print("SCRIPT 67: VAPOR PRESSURE DEFICIT")
    print("=" * 78)
    for run in ANALYSIS.runs:
        valid_years = 0
        print(f"\nProcessing {run} ...")
        if run == "kbz":
            hurs_folder = PROJECT.root / "2_landmasked_data" / run / "hurs"
            if not hurs_folder.exists():
                print("  Hinweis: kbz wird übersprungen, weil keine hurs-Daten vorliegen.")
                for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
                    errors.append({
                        "run": run,
                        "year": year,
                        "stage": "annual_vpd",
                        "error": "MissingInput: keine hurs-Daten für kbz vorhanden",
                    })
                print("  Valid years: 0")
                continue
        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            try:
                records.append(process_run_year(run, year))
                valid_years += 1
            except Exception as exc:
                errors.append({
                    "run": run,
                    "year": year,
                    "stage": "annual_vpd",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        print(f"  Valid years: {valid_years}")

    annual_df = pd.DataFrame(records)
    errors_df = pd.DataFrame(errors, columns=["run", "year", "stage", "error"])
    if annual_df.empty:
        error_path = TABLE_DIR / "67_vpd_processing_errors.csv"
        errors_df.to_csv(error_path, index=False)

        print("\nErste Verarbeitungsfehler:")
        for message in errors_df["error"].head(10):
            print(f"  {message}")

        raise RuntimeError(
            "Es konnten keine VPD-Jahreswerte berechnet werden. "
            f"Fehlerdetails wurden gespeichert unter: {error_path}"
        )
    annual_df = annual_df.sort_values(["run", "year"]).reset_index(drop=True)
    return annual_df, errors_df


def build_period_by_run(annual_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for period_name, (start_year, end_year) in PERIODS.items():
        subset = annual_df[annual_df["year"].between(start_year, end_year)]
        for run, run_df in subset.groupby("run", sort=True):
            record = {
                "period": period_name,
                "run": run,
                "start_year": start_year,
                "end_year": end_year,
                "n_years": int(run_df["year"].nunique()),
            }
            for metric in METRICS:
                record[metric] = float(run_df[metric].mean())
            records.append(record)
    return pd.DataFrame(records)


def build_period_ensemble_summary(period_by_run_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for period_name in PERIODS:
        group = period_by_run_df[period_by_run_df["period"] == period_name]
        record = {
            "period": period_name,
            "start_year": PERIODS[period_name][0],
            "end_year": PERIODS[period_name][1],
            "n_runs": int(group["run"].nunique()),
        }
        for metric in METRICS:
            values = group[metric].dropna()
            record[f"{metric}_ensemble_mean"] = float(values.mean())
            record[f"{metric}_ensemble_median"] = float(values.median())
            record[f"{metric}_ensemble_p10"] = float(values.quantile(0.10))
            record[f"{metric}_ensemble_p90"] = float(values.quantile(0.90))
        records.append(record)

    summary_df = pd.DataFrame(records)
    reference = summary_df[summary_df["period"] == "reference_1981_2010"].iloc[0]
    for metric in METRICS:
        mean_col = f"{metric}_ensemble_mean"
        ref_value = float(reference[mean_col])
        summary_df[f"{metric}_absolute_change"] = summary_df[mean_col] - ref_value
        if ref_value != 0:
            summary_df[f"{metric}_relative_change_percent"] = (
                summary_df[f"{metric}_absolute_change"] / ref_value * 100.0
            )
        else:
            summary_df[f"{metric}_relative_change_percent"] = np.nan
    return summary_df


def build_ensemble_annual_summary(annual_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for year, group in annual_df.groupby("year", sort=True):
        record = {"year": int(year), "n_runs": int(group["run"].nunique())}
        for metric in METRICS:
            values = group[metric].dropna()
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_median"] = float(values.median())
            record[f"{metric}_p10"] = float(values.quantile(0.10))
            record[f"{metric}_p90"] = float(values.quantile(0.90))
        records.append(record)
    result = pd.DataFrame(records)
    for metric in METRICS:
        for statistic in ("mean", "median", "p10", "p90"):
            column = f"{metric}_{statistic}"
            result[f"{column}_rolling_{ANALYSIS.rolling_window}y"] = (
                result[column]
                .rolling(ANALYSIS.rolling_window, min_periods=ANALYSIS.rolling_window)
                .mean()
            )
    return result


def save_tables(annual_df, ensemble_df, period_by_run_df, period_summary_df, errors_df):
    annual_df.to_csv(TABLE_DIR / "67_vpd_annual_by_run.csv", index=False)
    ensemble_df.to_csv(TABLE_DIR / "67_vpd_annual_ensemble_summary.csv", index=False)
    period_by_run_df.to_csv(TABLE_DIR / "67_vpd_period_by_run.csv", index=False)
    period_summary_df.to_csv(TABLE_DIR / "67_vpd_period_ensemble_summary.csv", index=False)
    errors_df.to_csv(TABLE_DIR / "67_vpd_processing_errors.csv", index=False)


def plot_timeseries(ensemble_df, metric, filename, title, ylabel) -> Path:
    rolling = ANALYSIS.rolling_window
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.fill_between(
        ensemble_df["year"],
        ensemble_df[f"{metric}_p10_rolling_{rolling}y"],
        ensemble_df[f"{metric}_p90_rolling_{rolling}y"],
        alpha=0.25,
        label="10th-90th percentile",
    )
    ax.plot(
        ensemble_df["year"],
        ensemble_df[f"{metric}_mean_rolling_{rolling}y"],
        linewidth=2.2,
        label="Ensemble mean",
    )
    ax.plot(
        ensemble_df["year"],
        ensemble_df[f"{metric}_median_rolling_{rolling}y"],
        linestyle="--",
        linewidth=1.7,
        label="Ensemble median",
    )
    ax.axvline(2005.5, linestyle=":", linewidth=1.2)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_period_boxplots(period_by_run_df: pd.DataFrame) -> Path:
    metrics = [
        "vpd_mean_kpa",
        "vpd_p95_kpa",
        "vpd_jja_mean_kpa",
        "vpd_equivalent_days_gt_2kpa",
        "vpd_equivalent_days_gt_3kpa",
    ]
    titles = [
        "Annual mean VPD",
        "Annual VPD 95th percentile",
        "JJA mean VPD",
        "Equivalent days with VPD > 2 kPa",
        "Equivalent days with VPD > 3 kPa",
    ]
    ylabels = [
        "kPa",
        "kPa",
        "kPa",
        "Equivalent days/year",
        "Equivalent days/year",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    axes = axes.ravel()
    period_order = list(PERIODS)
    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        data = [
            period_by_run_df.loc[
                period_by_run_df["period"] == period, metric
            ].dropna().values
            for period in period_order
        ]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(
            range(1, len(period_order) + 1),
            [PERIOD_LABELS[p] for p in period_order],
        )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    # Das sechste Feld wird nicht benötigt.
    for ax in axes[len(metrics):]:
        ax.axis("off")
    fig.suptitle("VPD period comparison across ClimEx ensemble members", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = FIGURE_DIR / "67_vpd_period_boxplots.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_period_changes(period_summary_df: pd.DataFrame) -> Path:
    future_periods = ["near_2011_2039", "mid_2040_2069", "far_2070_2099"]
    metrics = ["vpd_mean_kpa", "vpd_p95_kpa", "vpd_jja_mean_kpa"]
    labels = ["Annual mean", "P95", "JJA mean"]
    x = np.arange(len(future_periods))
    width = 0.24
    fig, ax = plt.subplots(figsize=(14, 7))
    for offset, metric, label in zip((-width, 0, width), metrics, labels):
        column = f"{metric}_absolute_change"
        values = [
            float(period_summary_df.loc[period_summary_df["period"] == p, column].iloc[0])
            for p in future_periods
        ]
        bars = ax.bar(x + offset, values, width=width, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01,
                f"{value:+.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.axhline(0, linewidth=1)
    ax.set_xticks(x, [PERIOD_LABELS[p] for p in future_periods])
    ax.set_ylabel("Absolute VPD change relative to 1981-2010 (kPa)")
    ax.set_title("Projected change in atmospheric moisture demand")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURE_DIR / "67_vpd_period_changes.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def create_key_findings_pdf(period_summary_df: pd.DataFrame, figure_paths: list[Path]) -> Path:
    pdf_path = FIGURE_DIR / "67_Key_findings_vpd.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.06, 0.93, "Key findings: Vapor Pressure Deficit (VPD)", fontsize=20, weight="bold")
        fig.text(
            0.06, 0.87,
            "Atmosphärischer Trockenstress aus 3-stündiger Temperatur und relativer Luftfeuchtigkeit",
            fontsize=12.5,
        )
        lines = [
            "VPD wurde an jedem gemeinsamen 3-Stunden-Zeitpunkt aus tas und hurs berechnet.",
            "Die Berechnung erfolgte gitterzellenweise vor dem flächengewichteten Sardinien-Mittel.",
            "Höhere VPD-Werte bedeuten einen größeren Verdunstungsbedarf der Atmosphäre.",
            "Die Referenzperiode für Änderungen ist 1981-2010.",
            "2 und 3 kPa werden als transparente Intensitätsschwellen ausgewertet.",
        ]
        y = 0.79
        for line in lines:
            fig.text(0.08, y, f"• {line}", fontsize=10.5)
            y -= 0.05
        fig.text(0.06, 0.50, "Ensemble-Mittel nach Periode", fontsize=14, weight="bold")
        rows = []
        for _, row in period_summary_df.iterrows():
            rows.append([
                PERIOD_LABELS[row["period"]].replace("\n", " "),
                f"{row['vpd_mean_kpa_ensemble_mean']:.3f}",
                f"{row['vpd_p95_kpa_ensemble_mean']:.3f}",
                f"{row['vpd_jja_mean_kpa_ensemble_mean']:.3f}",
                f"{row['vpd_equivalent_days_gt_2kpa_ensemble_mean']:.1f}",
                f"{row['vpd_equivalent_days_gt_3kpa_ensemble_mean']:.1f}",
            ])
        table = plt.table(
            cellText=rows,
            colLabels=[
                "Period",
                "Mean VPD\n(kPa)",
                "P95 VPD\n(kPa)",
                "JJA mean\n(kPa)",
                "Days > 2 kPa\n(eq. days/year)",
                "Days > 3 kPa\n(eq. days/year)",
            ],
            cellLoc="center",
            colLoc="center",
            bbox=[0.03, 0.19, 0.94, 0.25],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        far = period_summary_df[period_summary_df["period"] == "far_2070_2099"].iloc[0]
        fig.text(
            0.06, 0.11,
            "Far-future change versus 1981-2010: "
            f"annual mean VPD {far['vpd_mean_kpa_absolute_change']:+.3f} kPa "
            f"({far['vpd_mean_kpa_relative_change_percent']:+.1f} %); "
            f"JJA mean VPD {far['vpd_jja_mean_kpa_absolute_change']:+.3f} kPa "
            f"({far['vpd_jja_mean_kpa_relative_change_percent']:+.1f} %).",
            fontsize=10,
            wrap=True,
        )
        fig.text(
            0.06, 0.055,
            "Interpretation: Ein positiver Trend zeigt zunehmenden atmosphärischen Feuchtebedarf und damit potenziell stärkeren Verdunstungs- und Vegetationsstress.",
            fontsize=9.5,
            wrap=True,
        )
        plt.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for figure_path in figure_paths:
            image = plt.imread(figure_path)
            fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([0.03, 0.04, 0.94, 0.92])
            ax.imshow(image)
            ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return pdf_path


def validate_results(annual_df: pd.DataFrame, errors_df: pd.DataFrame) -> None:
    expected = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1)
    duplicates = int(annual_df.duplicated(["run", "year"]).sum())
    print("\nValidation:")
    print(f"  annual_records: {len(annual_df)}")
    print(f"  expected_annual_records: {expected}")
    print(f"  runs_with_data: {annual_df['run'].nunique()}")
    print(f"  years_with_data: {annual_df['year'].nunique()}")
    print(f"  duplicate_run_year_records: {duplicates}")
    print(f"  processing_errors: {len(errors_df)}")
    if duplicates:
        raise ValueError("Doppelte run-year-Datensätze gefunden.")
    if (annual_df["vpd_mean_kpa"] < 0).any():
        raise ValueError("Negative VPD-Jahresmittel gefunden.")
    if (annual_df["vpd_max_kpa"] < annual_df["vpd_p95_kpa"]).any():
        raise ValueError("Mindestens ein Maximum liegt unter dem P95.")


def print_period_summary(period_summary_df: pd.DataFrame) -> None:
    columns = [
        "period",
        "vpd_mean_kpa_ensemble_mean",
        "vpd_mean_kpa_absolute_change",
        "vpd_mean_kpa_relative_change_percent",
        "vpd_p95_kpa_ensemble_mean",
        "vpd_jja_mean_kpa_ensemble_mean",
        "vpd_equivalent_days_gt_2kpa_ensemble_mean",
        "vpd_equivalent_days_gt_3kpa_ensemble_mean",
    ]
    print("\n" + "=" * 78)
    print("VPD PERIODENÜBERSICHT")
    print("=" * 78)
    print(period_summary_df[columns].to_string(index=False))


def main() -> None:
    annual_df, errors_df = process_all_data()
    ensemble_df = build_ensemble_annual_summary(annual_df)
    period_by_run_df = build_period_by_run(annual_df)
    period_summary_df = build_period_ensemble_summary(period_by_run_df)

    save_tables(annual_df, ensemble_df, period_by_run_df, period_summary_df, errors_df)

    figure_paths = [
        plot_timeseries(
            ensemble_df,
            "vpd_mean_kpa",
            "67_vpd_annual_mean_timeseries.png",
            "Annual mean Vapor Pressure Deficit – 10-year rolling ensemble statistics",
            "VPD (kPa)",
        ),
        plot_timeseries(
            ensemble_df,
            "vpd_p95_kpa",
            "67_vpd_p95_timeseries.png",
            "Annual 95th percentile VPD – 10-year rolling ensemble statistics",
            "VPD P95 (kPa)",
        ),
        plot_timeseries(
            ensemble_df,
            "vpd_jja_mean_kpa",
            "67_vpd_jja_mean_timeseries.png",
            "JJA mean Vapor Pressure Deficit – 10-year rolling ensemble statistics",
            "JJA VPD (kPa)",
        ),
        plot_timeseries(
            ensemble_df,
            "vpd_equivalent_days_gt_2kpa",
            "67_vpd_days_above_2kpa_timeseries.png",
            "Equivalent days with regional VPD > 2 kPa – 10-year rolling ensemble statistics",
            "Equivalent days/year",
        ),
        plot_timeseries(
            ensemble_df,
            "vpd_equivalent_days_gt_3kpa",
            "67_vpd_days_above_3kpa_timeseries.png",
            "Equivalent days with regional VPD > 3 kPa – 10-year rolling ensemble statistics",
            "Equivalent days/year",
        ),
        plot_period_boxplots(period_by_run_df),
        plot_period_changes(period_summary_df),
    ]

    pdf_path = create_key_findings_pdf(period_summary_df, figure_paths)
    validate_results(annual_df, errors_df)
    print_period_summary(period_summary_df)

    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("67_*.csv")):
        print(f"  {path}")
    print("\nCreated figures:")
    for path in figure_paths:
        print(f"  {path}")
    print("\nCreated key-findings PDF:")
    print(f"  {pdf_path}")
    print("\nSkript 67 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
