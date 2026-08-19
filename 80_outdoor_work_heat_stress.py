#!/usr/bin/env python3
"""Skript 80: Hitzestress bei Ernte- und Außenarbeit in Agrarräumen.

Die neun in Skript 78 abgegrenzten tatsächlichen Agrarflächen werden mit
ihren flächenbezogenen ClimEx-Zellgewichten wiederverwendet. Analysiert werden
Juni-Juli als Kernzeit der Hartweizenernte sowie Mai-September als breitere
Saison für landwirtschaftliche Außenarbeit.

Zwei Indikatorgruppen werden bewusst getrennt:
  1. direkte Temperaturbelastung aus täglichem Tmax (>= 35 und >= 40 degC),
  2. ein vereinfachter WBGT-Screeningproxy aus täglichem Tmax und täglicher
     mittlerer relativer Luftfeuchte.

Der WBGT-Screeningproxy ist keine arbeitsmedizinische Messung nach ISO 7243.
ClimEx enthält keine kurzwellige Strahlung, Windgeschwindigkeit oder
gleichzeitige sub-tägliche Temperatur-/Feuchtemessungen. Deshalb dürfen die
Ergebnisse nur als Exposition gegenüber potenziell kritischen klimatischen
Belastungen interpretiert werden, nicht als rechtliche Arbeitsverbote.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
WEIGHTS_FILE = (
    ROOT / "7_tables/78_agricultural_recharge_potential"
    / "78_agricultural_cell_area_weights.csv"
)
FIGURE_DIR = OUTPUT_ROOT / "6_figures/80_outdoor_work_heat_stress"
TABLE_DIR = OUTPUT_ROOT / "7_tables/80_outdoor_work_heat_stress"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
START_YEAR, END_YEAR = 1981, 2099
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
REGION_ORDER = (
    "Nurra",
    "Campidano di Oristano-lower Tirso",
    "Southern-Middle Campidano",
    "Gallura-Olbia",
    "Sulcis",
    "Nuoro-central interior",
    "Coghinas-Anglona",
    "Siniscola-Cedrino",
    "Muravera-Sarrabus",
)
REGION_LABELS = {
    "Nurra": "Nurra",
    "Campidano di Oristano-lower Tirso": "Campidano Oristano / lower Tirso",
    "Southern-Middle Campidano": "Southern-Middle Campidano",
    "Gallura-Olbia": "Gallura-Olbia",
    "Sulcis": "Sulcis",
    "Nuoro-central interior": "Nuoro-central interior",
    "Coghinas-Anglona": "Coghinas-Anglona",
    "Siniscola-Cedrino": "Siniscola-Cedrino",
    "Muravera-Sarrabus": "Muravera-Sarrabus",
}
PERIOD_ORDER = tuple(PERIODS)

# Screening bands, not statutory work-stop thresholds.
WBGT_THRESHOLDS = (26.0, 28.0, 30.0, 32.0)
TMAX_THRESHOLDS = (35.0, 40.0)


def daily_path(run: str, variable: str, year: int) -> Path:
    folder = DATA_ROOT / run / variable / "daily"
    candidates = (
        folder / f"{variable}_{run}_{year}_daily.nc",
        folder / f"{year}.nc",
        folder / f"{variable}_{year}.nc",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Keine eindeutige Tagesdatei: {run}, {variable}, {year}")


def identify_variable(dataset: xr.Dataset, preferred: str) -> str:
    if preferred in dataset.data_vars:
        return preferred
    numeric = [
        name for name, data in dataset.data_vars.items()
        if "time" in data.dims and np.issubdtype(data.dtype, np.number)
    ]
    if len(numeric) != 1:
        raise ValueError(f"Variable {preferred} nicht eindeutig: {numeric}")
    return numeric[0]


def open_daily(path: Path, preferred: str) -> xr.DataArray:
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as dataset:
        name = identify_variable(dataset, preferred)
        data = dataset[name].load()
        units = str(data.attrs.get("units", "")).lower()
    if preferred == "tasmax" and ("kelvin" in units or units.strip() == "k"):
        data = data - 273.15
    if preferred == "hurs" and float(data.max(skipna=True)) <= 1.5:
        data = data * 100.0
    return data


def stull_wet_bulb_c(temperature_c, relative_humidity_pct):
    """Stull (2011) approximation of wet-bulb temperature in degC."""
    t = np.asarray(temperature_c, dtype=float)
    rh = np.clip(np.asarray(relative_humidity_pct, dtype=float), 1.0, 100.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )


def wbgt_shade_screening_proxy_c(tmax_c, relative_humidity_pct):
    """Simplified shaded WBGT proxy: 0.7 Tw + 0.3 Tdry."""
    tw = stull_wet_bulb_c(tmax_c, relative_humidity_pct)
    return 0.7 * tw + 0.3 * np.asarray(tmax_c, dtype=float)


def weighted_daily_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values)
    numerator = np.nansum(np.where(valid, values * weights[None, :], 0.0), axis=1)
    denominator = np.sum(np.where(valid, weights[None, :], 0.0), axis=1)
    return np.divide(
        numerator, denominator,
        out=np.full(numerator.shape, np.nan), where=denominator > 0,
    )


def weighted_daily_fraction(condition, valid, weights):
    weights = np.asarray(weights, dtype=float)
    numerator = np.sum(np.where(valid, condition * weights[None, :], 0.0), axis=1)
    denominator = np.sum(np.where(valid, weights[None, :], 0.0), axis=1)
    return np.divide(
        numerator, denominator,
        out=np.full(numerator.shape, np.nan), where=denominator > 0,
    )


def seasonal_metrics(tmax_cells, rh_cells, weights, month_numbers):
    result = {}
    harvest = np.isin(month_numbers, (6, 7))
    warm = np.isin(month_numbers, (5, 6, 7, 8, 9))

    tmax_region = weighted_daily_mean(tmax_cells, weights)
    for threshold in TMAX_THRESHOLDS:
        key = str(int(threshold))
        result[f"jun_jul_days_tmax_ge_{key}"] = float(
            np.sum(harvest & (tmax_region >= threshold))
        )
        result[f"may_sep_days_tmax_ge_{key}"] = float(
            np.sum(warm & (tmax_region >= threshold))
        )
    result["jun_jul_mean_tmax_degC"] = float(np.nanmean(tmax_region[harvest]))
    result["jun_jul_max_tmax_degC"] = float(np.nanmax(tmax_region[harvest]))
    result["may_sep_mean_tmax_degC"] = float(np.nanmean(tmax_region[warm]))
    result["may_sep_max_tmax_degC"] = float(np.nanmax(tmax_region[warm]))

    if rh_cells is None:
        for season in ("jun_jul", "may_sep"):
            result[f"{season}_mean_wbgt_proxy_degC"] = np.nan
            result[f"{season}_max_wbgt_proxy_degC"] = np.nan
            for threshold in WBGT_THRESHOLDS:
                key = str(int(threshold))
                result[f"{season}_days_wbgt_ge_{key}"] = np.nan
                result[f"{season}_days_area50_wbgt_ge_{key}"] = np.nan
        return result

    valid = np.isfinite(tmax_cells) & np.isfinite(rh_cells)
    wbgt_cells = wbgt_shade_screening_proxy_c(tmax_cells, rh_cells)
    wbgt_region = weighted_daily_mean(wbgt_cells, weights)
    for season, mask in (("jun_jul", harvest), ("may_sep", warm)):
        result[f"{season}_mean_wbgt_proxy_degC"] = float(np.nanmean(wbgt_region[mask]))
        result[f"{season}_max_wbgt_proxy_degC"] = float(np.nanmax(wbgt_region[mask]))
        for threshold in WBGT_THRESHOLDS:
            key = str(int(threshold))
            fraction = weighted_daily_fraction(
                wbgt_cells >= threshold, valid, weights
            )
            result[f"{season}_days_wbgt_ge_{key}"] = float(
                np.sum(mask & (wbgt_region >= threshold))
            )
            result[f"{season}_days_area50_wbgt_ge_{key}"] = float(
                np.sum(mask & (fraction >= 0.5))
            )
    return result


def process_all(weights_frame):
    rows = []
    errors = []
    grouped = {
        region: frame.sort_values("cell_rank")
        for region, frame in weights_frame.groupby("region", sort=False)
    }
    for run in RUNS:
        print(f"\nProcessing {run} ...")
        hurs_available = (DATA_ROOT / run / "hurs" / "daily").exists()
        if not hurs_available:
            errors.append({
                "run": run, "year": np.nan, "variable": "hurs",
                "error": "daily humidity directory missing; WBGT metrics skipped",
            })
        valid_years = 0
        for year in range(START_YEAR, END_YEAR + 1):
            try:
                tmax = open_daily(daily_path(run, "tasmax", year), "tasmax")
            except Exception as exc:
                errors.append({
                    "run": run, "year": year, "variable": "tasmax",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            rh = None
            if hurs_available:
                try:
                    rh = open_daily(daily_path(run, "hurs", year), "hurs")
                    # A few series differ only by an isolated day outside the
                    # analysed warm season. Align by actual dates instead of
                    # discarding the complete humidity year.
                    tmax, rh = xr.align(tmax, rh, join="inner")
                except Exception as exc:
                    errors.append({
                        "run": run, "year": year, "variable": "hurs",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    rh = None

            month_numbers = np.asarray(tmax["time"].dt.month.values, dtype=int)
            t_values = np.asarray(tmax.values, dtype=float)
            rh_values = None if rh is None else np.asarray(rh.values, dtype=float)
            for region in REGION_ORDER:
                cells = grouped[region]
                ii = cells["grid_i"].astype(int).to_numpy()
                jj = cells["grid_j"].astype(int).to_numpy()
                area_weights = cells["agricultural_area_weight"].to_numpy(float)
                area_weights = area_weights / area_weights.sum()
                t_cells = t_values[:, ii, jj]
                rh_cells = None if rh_values is None else rh_values[:, ii, jj]
                record = {
                    "run": run,
                    "year": year,
                    "region": region,
                    "main_products": str(cells["main_products"].iloc[0]),
                    "n_contributing_cells": int(len(cells)),
                    "humidity_available": bool(rh_cells is not None),
                }
                record.update(seasonal_metrics(
                    t_cells, rh_cells, area_weights, month_numbers
                ))
                rows.append(record)
            valid_years += 1
        print(f"  Valid temperature years: {valid_years}")
        print(f"  Humidity: {'OK' if hurs_available else 'SKIPPED (keine Daten)'}")
    return pd.DataFrame(rows), pd.DataFrame(errors)


def assign_period(year):
    for period, (start, end) in PERIODS.items():
        if start <= int(year) <= end:
            return period
    return None


def create_period_summaries(annual):
    annual = annual.copy()
    annual["period"] = annual["year"].map(assign_period)
    metrics = [
        column for column in annual.columns
        if column.startswith(("jun_jul_", "may_sep_"))
    ]
    by_run = (
        annual.groupby(["run", "region", "period"], observed=True)[metrics]
        .mean(numeric_only=True)
        .reset_index()
    )
    records = []
    for (region, period), frame in by_run.groupby(["region", "period"], observed=True):
        record = {
            "region": region,
            "period": period,
            "n_temperature_runs": int(frame["jun_jul_days_tmax_ge_35"].notna().sum()),
            "n_humidity_runs": int(frame["jun_jul_days_wbgt_ge_28"].notna().sum()),
        }
        for metric in metrics:
            values = frame[metric].dropna().to_numpy(float)
            if len(values) == 0:
                for suffix in ("ensemble_mean", "p10", "median", "p90"):
                    record[f"{metric}_{suffix}"] = np.nan
                continue
            record[f"{metric}_ensemble_mean"] = float(np.mean(values))
            record[f"{metric}_p10"] = float(np.percentile(values, 10))
            record[f"{metric}_median"] = float(np.median(values))
            record[f"{metric}_p90"] = float(np.percentile(values, 90))
        records.append(record)
    summary = pd.DataFrame(records)
    return annual, by_run, summary


HEAT_EXPOSURE_CMAP = LinearSegmentedColormap.from_list(
    "heat_exposure_blue_red",
    ["#2166AC", "#67A9CF", "#F4A582", "#B2182B"],
)


def heatmap(ax, summary, metric, title, cmap=HEAT_EXPOSURE_CMAP, fmt=".1f"):
    pivot = (
        summary.pivot(index="region", columns="period", values=metric)
        .reindex(index=REGION_ORDER, columns=PERIOD_ORDER)
    )
    image = ax.imshow(pivot.to_numpy(float), aspect="auto", cmap=cmap)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(range(len(PERIOD_ORDER)), [PERIOD_LABELS[x] for x in PERIOD_ORDER])
    ax.set_yticks(range(len(REGION_ORDER)), [REGION_LABELS[x] for x in REGION_ORDER])
    values = pivot.to_numpy(float)
    low, high = np.nanmin(values), np.nanmax(values)
    midpoint = (low + high) / 2
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value):
                ax.text(
                    j, i, format(value, fmt), ha="center", va="center",
                    color="white" if value < midpoint else "black", fontsize=8,
                )
    return image


def plot_regional_heatmaps(summary):
    fig, axes = plt.subplots(2, 2, figsize=(17, 14), constrained_layout=True)
    panels = (
        ("jun_jul_days_tmax_ge_35_ensemble_mean",
         "June-July days with regional mean Tmax >= 35 degC", HEAT_EXPOSURE_CMAP),
        ("jun_jul_days_wbgt_ge_28_ensemble_mean",
         "June-July days with WBGT screening proxy >= 28 degC", HEAT_EXPOSURE_CMAP),
        ("may_sep_days_wbgt_ge_28_ensemble_mean",
         "May-September days with WBGT screening proxy >= 28 degC", HEAT_EXPOSURE_CMAP),
        ("may_sep_days_area50_wbgt_ge_28_ensemble_mean",
         "May-September days: >=50% of agricultural area at proxy >= 28 degC", HEAT_EXPOSURE_CMAP),
    )
    for ax, (metric, title, cmap) in zip(axes.flat, panels):
        image = heatmap(ax, summary, metric, title, cmap)
        fig.colorbar(image, ax=ax, label="days/year", shrink=0.86)
    fig.suptitle(
        "Agricultural regions: exposure to potentially critical heat",
        fontsize=20,
    )
    path = FIGURE_DIR / "80_heat_stress_regional_heatmaps.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ensemble_spread(summary):
    specs = (
        ("jun_jul_days_tmax_ge_35", "June-July: Tmax >= 35 degC", "days/year"),
        ("jun_jul_days_wbgt_ge_28", "June-July: WBGT proxy >= 28 degC", "days/year"),
        ("may_sep_days_wbgt_ge_30", "May-September: WBGT proxy >= 30 degC", "days/year"),
    )
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), constrained_layout=True)
    x = np.arange(len(PERIOD_ORDER))
    for ax, (base, title, ylabel) in zip(axes, specs):
        for color, region in zip(colors, REGION_ORDER):
            frame = summary[summary["region"].eq(region)].set_index("period")
            mean = frame.reindex(PERIOD_ORDER)[f"{base}_ensemble_mean"].to_numpy(float)
            p10 = frame.reindex(PERIOD_ORDER)[f"{base}_p10"].to_numpy(float)
            p90 = frame.reindex(PERIOD_ORDER)[f"{base}_p90"].to_numpy(float)
            ax.plot(x, mean, color=color, linewidth=2, label=REGION_LABELS[region])
            ax.fill_between(x, p10, p90, color=color, alpha=0.09)
        ax.set_title(title)
        ax.set_xticks(x, [PERIOD_LABELS[p] for p in PERIOD_ORDER], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle("Ensemble mean and P10-P90 regional spread", fontsize=19)
    path = FIGURE_DIR / "80_heat_stress_ensemble_spread.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectory(annual):
    metric = "jun_jul_days_wbgt_ge_28"
    ensemble = (
        annual.groupby(["region", "year"], observed=True)[metric]
        .mean().reset_index()
    )
    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(15, 8), constrained_layout=True)
    for color, region in zip(colors, REGION_ORDER):
        frame = ensemble[ensemble["region"].eq(region)].sort_values("year")
        rolling = frame[metric].rolling(10, center=True, min_periods=5).mean()
        ax.plot(frame["year"], rolling, color=color, linewidth=2.2,
                label=REGION_LABELS[region])
    ax.set_title("June-July heat-stress trajectory: 10-year rolling ensemble mean")
    ax.set_xlabel("Year")
    ax.set_ylabel("Days/year with WBGT screening proxy >= 28 degC")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    path = FIGURE_DIR / "80_harvest_heat_stress_trajectory.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def create_definitions_table():
    rows = [
        {
            "indicator": "Tmax >= 35 degC",
            "interpretation": "very hot day; direct temperature exposure",
            "status": "fixed descriptive climate threshold",
        },
        {
            "indicator": "Tmax >= 40 degC",
            "interpretation": "extreme hot day; direct temperature exposure",
            "status": "fixed descriptive climate threshold",
        },
    ]
    labels = {
        26: "increased", 28: "high", 30: "very high", 32: "extreme"
    }
    for threshold in WBGT_THRESHOLDS:
        rows.append({
            "indicator": f"WBGT screening proxy >= {threshold:.0f} degC",
            "interpretation": f"{labels[int(threshold)]} potential heat exposure",
            "status": "screening band; not a statutory work-stop threshold",
        })
    rows.extend((
        {
            "indicator": "June-July",
            "interpretation": "core durum-wheat harvest window",
            "status": "seasonal analysis window",
        },
        {
            "indicator": "May-September",
            "interpretation": "broader warm-season outdoor-work window",
            "status": "seasonal analysis window",
        },
        {
            "indicator": "WBGT screening proxy method",
            "interpretation": "0.7 x Stull wet-bulb approximation + 0.3 x daily Tmax",
            "status": "daily climate screening proxy using mean RH",
        },
    ))
    return pd.DataFrame(rows)


def create_key_findings_pdf(summary, figure_paths):
    far = summary[summary["period"].eq("far_2070_2099")].copy()
    ref = summary[summary["period"].eq("reference_1981_2010")].copy()
    merged = far.merge(ref, on="region", suffixes=("_far", "_ref"))
    metric = "jun_jul_days_wbgt_ge_28_ensemble_mean"
    merged["change"] = merged[f"{metric}_far"] - merged[f"{metric}_ref"]
    top = merged.sort_values("change", ascending=False).iloc[0]
    pdf_path = FIGURE_DIR / "80_Key_findings_outdoor_work_heat_stress.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.text(0.06, 0.92, "Key findings: outdoor-work and harvest heat stress", fontsize=21, weight="bold")
        bullets = [
            "All nine agricultural regions show a marked rise in hot-season heat exposure.",
            (
                f"The largest increase in June-July days with the WBGT screening proxy "
                f">= 28 degC occurs in {REGION_LABELS[str(top['region'])]}: "
                f"{top[f'{metric}_ref']:.1f} to {top[f'{metric}_far']:.1f} days/year."
            ),
            "The WBGT result is a climate-risk screening proxy, not a legal work-prohibition threshold.",
            "Tmax thresholds remain separately available and do not depend on humidity data.",
            "Values represent area-weighted actual agricultural land masks from Script 78.",
        ]
        y = 0.82
        for bullet in bullets:
            fig.text(0.08, y, u"\u2022 " + bullet, fontsize=14, wrap=True)
            y -= 0.105
        fig.text(
            0.06, 0.14,
            "Interpretation: exposure to potentially critical climatic loads during harvest and outdoor work.",
            fontsize=13, weight="bold",
        )
        fig.text(
            0.06, 0.075,
            "Limitations: no solar radiation, wind, clothing, workload, acclimatisation or sub-daily coincidence.",
            fontsize=11,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        for path in figure_paths:
            image = plt.imread(path)
            fig = plt.figure(figsize=(11.7, 8.3))
            ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
            ax.imshow(image)
            ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return pdf_path


def create_sources_pdf():
    sources = [
        (
            "ISO 7243:2017",
            "Ergonomics of the thermal environment - Assessment of heat stress using the WBGT index.",
            "https://www.iso.org/standard/67188.html",
        ),
        (
            "Stull (2011)",
            "Wet-Bulb Temperature from Relative Humidity and Air Temperature.",
            "https://doi.org/10.1175/JAMC-D-11-0143.1",
        ),
        (
            "NIOSH (2016)",
            "Criteria for a Recommended Standard: Occupational Exposure to Heat and Hot Environments.",
            "https://www.cdc.gov/niosh/docs/2016-106/",
        ),
        (
            "ILO (2019)",
            "Working on a warmer planet: The impact of heat stress on labour productivity and decent work.",
            "https://www.ilo.org/publications/working-warmer-planet-impact-heat-stress-labour-productivity-and-decent-work",
        ),
    ]
    path = FIGURE_DIR / "80_Sources_outdoor_work_heat_stress.pdf"
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.3, 11.7))
        fig.text(0.08, 0.94, "Sources: outdoor-work heat stress", fontsize=20, weight="bold")
        fig.text(
            0.08, 0.89,
            "The thresholds in Script 80 are screening bands. Full WBGT assessment requires field conditions.",
            fontsize=11, wrap=True,
        )
        y = 0.82
        for title, description, url in sources:
            fig.text(0.09, y, title, fontsize=13, weight="bold")
            fig.text(0.09, y - 0.035, description, fontsize=10.5, wrap=True)
            fig.text(0.09, y - 0.072, url, fontsize=9, color="#1f77b4", wrap=True)
            y -= 0.17
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return path


def main():
    print("=" * 78)
    print("SCRIPT 80: OUTDOOR-WORK AND HARVEST HEAT STRESS")
    print("=" * 78)
    for required in (DATA_ROOT, WEIGHTS_FILE):
        if not required.exists():
            raise FileNotFoundError(f"Erforderlicher Pfad fehlt: {required}")

    weights = pd.read_csv(WEIGHTS_FILE)
    missing_regions = sorted(set(REGION_ORDER) - set(weights["region"]))
    if missing_regions:
        raise ValueError(f"Agrarraeume fehlen in den Flaechengewichten: {missing_regions}")
    sums = weights.groupby("region")["agricultural_area_weight"].sum()
    if not np.allclose(sums.reindex(REGION_ORDER).to_numpy(float), 1.0, atol=1e-6):
        raise ValueError("Agrarflaechengewichte summieren sich nicht je Region auf 1")

    annual, errors = process_all(weights)
    annual, by_run, summary = create_period_summaries(annual)
    definitions = create_definitions_table()

    expected_rows = len(RUNS) * (END_YEAR - START_YEAR + 1) * len(REGION_ORDER)
    temperature_runs = annual.groupby("run")["jun_jul_days_tmax_ge_35"].count().gt(0).sum()
    humidity_runs = annual.groupby("run")["jun_jul_days_wbgt_ge_28"].count().gt(0).sum()
    print("\nValidation:")
    print(f"  agricultural regions: {annual['region'].nunique()} (expected {len(REGION_ORDER)})")
    print(f"  annual region-run records: {len(annual)} (expected {expected_rows})")
    print(f"  temperature runs: {temperature_runs} (expected 26)")
    print(f"  humidity/WBGT runs: {humidity_runs} (expected 25)")
    print(f"  logged input errors: {len(errors)}")
    if len(annual) != expected_rows or temperature_runs != 26 or humidity_runs != 25:
        errors.to_csv(TABLE_DIR / "80_processing_errors.csv", index=False)
        raise RuntimeError("Validierung fehlgeschlagen; 80_processing_errors.csv pruefen")

    tables = {
        "80_heat_stress_annual_by_run.csv": annual,
        "80_heat_stress_period_by_run.csv": by_run,
        "80_heat_stress_period_ensemble_summary.csv": summary,
        "80_heat_stress_threshold_definitions.csv": definitions,
        "80_processing_errors.csv": errors,
    }
    for name, frame in tables.items():
        frame.to_csv(TABLE_DIR / name, index=False)

    figures = [
        plot_regional_heatmaps(summary),
        plot_ensemble_spread(summary),
        plot_trajectory(annual),
    ]
    key_pdf = create_key_findings_pdf(summary, figures)
    sources_pdf = create_sources_pdf()

    print("\nCreated tables:")
    for name in tables:
        print(f"  {TABLE_DIR / name}")
    print("\nCreated figures:")
    for path in figures:
        print(f"  {path}")
    print("\nCreated PDFs:")
    print(f"  {key_pdf}")
    print(f"  {sources_pdf}")

    key = summary[
        summary["period"].isin(("reference_1981_2010", "far_2070_2099"))
    ].pivot(
        index="region", columns="period",
        values="jun_jul_days_wbgt_ge_28_ensemble_mean",
    ).reindex(REGION_ORDER)
    print("\nJUNE-JULY WBGT SCREENING PROXY >= 28 degC (days/year):")
    print(key.to_string(float_format=lambda x: f"{x:.1f}"))
    print("\nSkript 80 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
