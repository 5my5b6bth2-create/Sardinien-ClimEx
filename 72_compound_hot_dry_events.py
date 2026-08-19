#!/usr/bin/env python3
"""Skript 72: Compound Hot-Dry-, Hot-Dry-VPD- und Dry-to-Wet-Ereignisse.

Regionale Analyse fuer Sardinien und 26 Ensemblelaeufe (1955-2099).

Definitionen (Schwellen aus 1981-2010, separat je Lauf und Kalendermonat):
1) Hot + SPI-3: tasmax > monatliches 90. Perzentil und SPI-3 <= -1.
2) Hot + SPEI-3: tasmax > monatliches 90. Perzentil und SPEI-3 <= -1.
3) Hot + hoher VPD + SPEI-3: zusaetzlich VPD > monatliches 90. Perzentil.
4) Dry-to-Wet: SPI-3 <= -1 und Starkniederschlag > monatliches 95. Perzentil;
   zusaetzlich wird eine strengere Variante mit trockener 30-Tage-Vorgeschichte
   (Summe < monatliches 10. Perzentil) ausgewiesen.

VPD wird aus regionalem Tagesmittel der Lufttemperatur und relativer
Luftfeuchtigkeit berechnet. Das Skript beschreibt klimatische Gefaehrdung,
nicht direkt Ertrag, Bodenfeuchte, Erosion oder Abfluss.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr

from climate_index_framework_3 import (
    AnalysisConfig, OutputPaths, ProjectConfig, area_mean, find_year_file,
    identify_data_variable, kelvin_to_celsius_if_needed, open_dataset_cftime,
    precipitation_to_mm_per_day,
)

PROJECT = ProjectConfig()
ANALYSIS = AnalysisConfig(
    script_number=72, slug="compound_hot_dry",
    index_name="Compound Hot-Dry and Dry-to-Wet Events",
    variable="tasmax", timescale="daily", value_column="compound_event",
    value_label="Compound event", unit="days",
    start_year=1955, end_year=2099, rolling_window=10,
)
OUT = OutputPaths.create(PROJECT, ANALYSIS)
TABLE_DIR, FIGURE_DIR = OUT.table_dir, OUT.figure_dir
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
SPI_PATH = ROOT / "7_tables/66_spi/66_spi_monthly_by_run.csv"
SPEI_PATH = ROOT / "7_tables/68_spei/68_spei_monthly_by_run.csv"
REF_START, REF_END = 1981, 2010
HOT_PERCENTILE = 0.90
VPD_PERCENTILE = 0.90
HEAVY_RAIN_PERCENTILE = 0.95
ANTECEDENT_DRY_PERCENTILE = 0.10
ANTECEDENT_DAYS = 30
MIN_EVENT_DAYS = 1

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}
LABELS = {
    "reference_1981_2010": "1981-2010\nReference",
    "near_2011_2039": "2011-2039\nNear Future",
    "mid_2040_2069": "2040-2069\nMid Future",
    "far_2070_2099": "2070-2099\nFar Future",
}
NAMES = {
    "pr": ("pr", "precipitation", "precip", "rain"),
    "tas": ("tas", "temperature", "air_temperature"),
    "tasmax": ("tasmax", "tmax", "maximum_temperature"),
    "hurs": ("hurs", "relative_humidity", "relative_humidity_2m", "rh", "hur"),
}
EVENT_COLUMNS = {
    "hot_spi3": "Hot + SPI-3",
    "hot_spei3": "Hot + SPEI-3",
    "hot_vpd_spei3": "Hot + high VPD + SPEI-3",
}

SOURCES = [
    {
        "citation": "IPCC (2019). SROCC, Chapter 6: Extremes, Abrupt Changes and Managing Risks.",
        "url": "https://www.ipcc.ch/srocc/chapter/chapter-6/",
        "use": "Compound events may be concurrent or sequential and can amplify impacts.",
    },
    {
        "citation": "Zscheischler et al. (2018). Future climate risk from compound events. Nature Climate Change 8, 469-477.",
        "url": "https://doi.org/10.1038/s41558-018-0156-3",
        "use": "Conceptual foundation and classification of compound climate events.",
    },
    {
        "citation": "Bevacqua et al. (2022). Precipitation trends determine future occurrences of compound hot-dry events. Nature Climate Change 12, 350-355.",
        "url": "https://doi.org/10.1038/s41558-022-01309-5",
        "use": "Hot-dry analysis with percentile thresholds and explicit drought timescales.",
    },
    {
        "citation": "WMO & GWP (2016). Handbook of Drought Indicators and Indices, WMO-No. 1173.",
        "url": "https://www.droughtmanagement.info/literature/GWP_Handbook_of_Drought_Indicators_and_Indices_2016.pdf",
        "use": "Interpretation of SPI and SPEI and recommended use of multiple indicators.",
    },
    {
        "citation": "Allen et al. (1998). Crop evapotranspiration - FAO Irrigation and Drainage Paper 56.",
        "url": "https://www.fao.org/4/X0490E/X0490E00.htm",
        "use": "Physical basis for vapour pressure and atmospheric evaporative demand.",
    },
    {
        "citation": "WMO (2009). Guidelines on Analysis of Extremes in a Changing Climate, WCDMP-No. 72.",
        "url": "https://library.wmo.int/idurl/4/48826",
        "use": "Reference-period percentile thresholds for climate extremes.",
    },
]


def variable_config(variable: str) -> AnalysisConfig:
    return AnalysisConfig(
        script_number=72, slug="compound_hot_dry", index_name="Compound input",
        variable=variable, timescale="daily", value_column=variable,
        value_label=variable, unit="", start_year=ANALYSIS.start_year,
        end_year=ANALYSIS.end_year,
    )


def load_daily_variable(run: str, year: int, variable: str) -> xr.DataArray:
    path = find_year_file(PROJECT, variable_config(variable), run, year)
    if path is None:
        raise FileNotFoundError(f"Keine {variable}-Datei fuer {run}, {year}")
    with open_dataset_cftime(path) as ds:
        name = identify_data_variable(ds, NAMES[variable])
        da = ds[name].astype("float64").sel(time=ds[name].time.dt.year == year)
        if variable == "pr":
            da = precipitation_to_mm_per_day(da)
        elif variable in ("tas", "tasmax"):
            da = kelvin_to_celsius_if_needed(da)
        da = area_mean(da).load()
    if da.sizes.get("time", 0) < 360:
        raise ValueError(f"{variable}: nur {da.sizes.get('time', 0)} Tageswerte")
    return da


def relative_humidity_percent(values: np.ndarray) -> np.ndarray:
    rh = np.asarray(values, float)
    # CMIP-style hurs is normally percent; accept a 0-1 fraction defensively.
    if np.nanquantile(rh, 0.95) <= 1.5:
        rh = rh * 100.0
    return np.clip(rh, 0.0, 100.0)


def vapour_pressure_deficit_kpa(tas_c: np.ndarray, rh_percent: np.ndarray) -> np.ndarray:
    es = 0.6108 * np.exp(17.27 * tas_c / (tas_c + 237.3))
    return es * (1.0 - rh_percent / 100.0)


def load_daily_year(run: str, year: int) -> pd.DataFrame:
    pr = load_daily_variable(run, year, "pr")
    tas = load_daily_variable(run, year, "tas")
    tx = load_daily_variable(run, year, "tasmax")
    hurs_path = find_year_file(PROJECT, variable_config("hurs"), run, year)
    rh = load_daily_variable(run, year, "hurs") if hurs_path is not None else None
    if rh is None:
        pr, tas, tx = xr.align(pr, tas, tx, join="inner")
    else:
        pr, tas, tx, rh = xr.align(pr, tas, tx, rh, join="inner")
    if pr.sizes.get("time", 0) < 360:
        raise ValueError("Zu wenige gemeinsame Tageswerte")
    dates = pr.time
    humidity = (relative_humidity_percent(rh.values) if rh is not None
                else np.full(len(pr.time), np.nan))
    frame = pd.DataFrame({
        "run": run,
        "year": dates.dt.year.values.astype(int),
        "month": dates.dt.month.values.astype(int),
        "day": dates.dt.day.values.astype(int),
        "day_index": np.arange(len(dates), dtype=int),
        "precipitation_mm": np.asarray(pr.values, float),
        "tas_c": np.asarray(tas.values, float),
        "tasmax_c": np.asarray(tx.values, float),
        "relative_humidity_percent": humidity,
        "humidity_available": rh is not None,
    })
    frame["vpd_kpa"] = vapour_pressure_deficit_kpa(
        frame.tas_c.to_numpy(), frame.relative_humidity_percent.to_numpy())
    return frame


def collect_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, errors = [], []
    cached_runs: set[str] = set()
    cache_path = TABLE_DIR / "72_compound_daily_by_run.csv"
    raw_columns = [
        "run", "year", "month", "day", "precipitation_mm", "tas_c",
        "tasmax_c", "relative_humidity_percent", "vpd_kpa",
    ]
    if cache_path.exists():
        cached = pd.read_csv(cache_path, usecols=lambda c: c in raw_columns)
        if "humidity_available" not in cached:
            cached["humidity_available"] = cached.relative_humidity_percent.notna()
        counts = cached.groupby("run").year.nunique()
        cached_runs = set(counts[counts.eq(
            ANALYSIS.end_year - ANALYSIS.start_year + 1)].index)
        if cached_runs:
            frames.append(cached[cached.run.isin(cached_runs)].copy())
    print("=" * 78)
    print("SCRIPT 72: COMPOUND HOT-DRY AND DRY-TO-WET EVENTS")
    print("=" * 78)
    for run in ANALYSIS.runs:
        if run in cached_runs:
            print(f"\nProcessing {run} ...\n  Using complete cached daily data")
            continue
        valid = 0
        print(f"\nProcessing {run} ...")
        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            try:
                frames.append(load_daily_year(run, year))
                valid += 1
            except Exception as exc:
                errors.append({"run": run, "year": year, "stage": "daily_inputs",
                               "error": f"{type(exc).__name__}: {exc}"})
        print(f"  Valid years: {valid}")
    if not frames:
        raise RuntimeError("Keine gemeinsamen Tagesdaten geladen")
    daily = pd.concat(frames, ignore_index=True).sort_values(
        ["run", "year", "month", "day"]).reset_index(drop=True)
    return daily, pd.DataFrame(errors, columns=["run", "year", "stage", "error"])


def load_drought_indices() -> pd.DataFrame:
    if not SPI_PATH.exists() or not SPEI_PATH.exists():
        raise FileNotFoundError("SPI- oder SPEI-Monatstabelle fehlt")
    spi = pd.read_csv(SPI_PATH, usecols=["run", "year", "month", "spi_3"])
    spei = pd.read_csv(SPEI_PATH, usecols=["run", "year", "month", "spei_3"])
    result = spi.merge(spei, on=["run", "year", "month"], validate="one_to_one")
    if result.duplicated(["run", "year", "month"]).any():
        raise ValueError("Doppelte Monatsschluessel in SPI/SPEI")
    return result


def add_reference_thresholds(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = daily[daily.year.between(REF_START, REF_END)]
    rows = []
    for (run, month), g in reference.groupby(["run", "month"], sort=True):
        # Antecedent precipitation is calculated continuously within each run.
        rows.append({
            "run": run, "month": int(month),
            "tasmax_p90_c": g.tasmax_c.quantile(HOT_PERCENTILE),
            "vpd_p90_kpa": g.vpd_kpa.quantile(VPD_PERCENTILE),
            "precipitation_p95_mm": g.precipitation_mm.quantile(HEAVY_RAIN_PERCENTILE),
        })
    thresholds = pd.DataFrame(rows)
    data = daily.merge(thresholds, on=["run", "month"], how="left",
                       validate="many_to_one")
    # Exclude the current day from the antecedent 30-day precipitation total.
    data["antecedent_30d_precipitation_mm"] = (
        data.groupby("run", sort=False).precipitation_mm
        .transform(lambda s: s.shift(1).rolling(ANTECEDENT_DAYS,
                                                min_periods=ANTECEDENT_DAYS).sum())
    )
    ref = data[data.year.between(REF_START, REF_END)]
    dry_rows = []
    for (run, month), g in ref.groupby(["run", "month"], sort=True):
        dry_rows.append({
            "run": run, "month": int(month),
            "antecedent_30d_precip_p10_mm":
                g.antecedent_30d_precipitation_mm.quantile(ANTECEDENT_DRY_PERCENTILE),
        })
    dry_thresholds = pd.DataFrame(dry_rows)
    data = data.merge(dry_thresholds, on=["run", "month"], how="left",
                      validate="many_to_one")
    thresholds = thresholds.merge(dry_thresholds, on=["run", "month"],
                                  validate="one_to_one")
    return data, thresholds


def classify_events(daily: pd.DataFrame, drought: pd.DataFrame) -> pd.DataFrame:
    data = daily.merge(drought, on=["run", "year", "month"], how="left",
                       validate="many_to_one")
    if data[["spi_3", "spei_3"]].isna().mean().max() > 0.02:
        raise ValueError("Zu viele Tage ohne zugeordneten SPI-3/SPEI-3")
    data["hot"] = data.tasmax_c > data.tasmax_p90_c
    data["high_vpd"] = np.where(
        data.vpd_kpa.notna(), data.vpd_kpa > data.vpd_p90_kpa, np.nan)
    data["spi3_drought"] = data.spi_3 <= -1
    data["spei3_drought"] = data.spei_3 <= -1
    data["heavy_rain"] = data.precipitation_mm > data.precipitation_p95_mm
    data["antecedent_30d_dry"] = (
        data.antecedent_30d_precipitation_mm < data.antecedent_30d_precip_p10_mm)
    data["hot_spi3"] = data.hot & data.spi3_drought
    data["hot_spei3"] = data.hot & data.spei3_drought
    data["hot_vpd_spei3"] = np.where(
        data.vpd_kpa.notna(),
        data.hot & data.high_vpd.fillna(False).astype(bool) & data.spei3_drought,
        np.nan,
    )
    data["dry_to_wet_spi3"] = data.spi3_drought & data.heavy_rain
    data["dry30_to_wet"] = data.antecedent_30d_dry & data.heavy_rain
    return data


def event_catalogue(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event_col, label in EVENT_COLUMNS.items():
        for run, g in daily.groupby("run", sort=True):
            g = g.sort_values(["year", "month", "day"]).reset_index(drop=True)
            active = g[event_col].fillna(False).to_numpy(bool)
            changes = np.diff(np.r_[False, active, False].astype(np.int8))
            for start, end in zip(np.flatnonzero(changes == 1),
                                  np.flatnonzero(changes == -1)):
                duration = int(end - start)
                if duration < MIN_EVENT_DAYS:
                    continue
                s = g.iloc[start:end]
                rows.append({
                    "event_type": event_col, "event_label": label, "run": run,
                    "start_year": int(s.year.iloc[0]), "start_month": int(s.month.iloc[0]),
                    "start_day": int(s.day.iloc[0]), "end_year": int(s.year.iloc[-1]),
                    "end_month": int(s.month.iloc[-1]), "end_day": int(s.day.iloc[-1]),
                    "duration_days": duration,
                    "maximum_tasmax_c": s.tasmax_c.max(),
                    "mean_tasmax_exceedance_c": (s.tasmax_c - s.tasmax_p90_c).mean(),
                    "maximum_vpd_kpa": s.vpd_kpa.max(),
                    "minimum_spi_3": s.spi_3.min(), "minimum_spei_3": s.spei_3.min(),
                })
    return pd.DataFrame(rows)


def annual_summary(daily: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    event_durations = (events.groupby(["event_type", "run", "start_year"])
                       .duration_days.max().to_dict() if not events.empty else {})
    for (run, year), g in daily.groupby(["run", "year"], sort=True):
        row = {"run": run, "year": int(year), "n_days": len(g)}
        for col in EVENT_COLUMNS:
            values = g[col]
            row[f"{col}_days"] = (int(values.sum())
                                  if values.notna().any() else np.nan)
            row[f"{col}_longest_event_starting_days"] = int(
                event_durations.get((col, run, int(year)), 0))
        row["dry_to_wet_spi3_days"] = int(g.dry_to_wet_spi3.sum())
        row["dry30_to_wet_days"] = int(g.dry30_to_wet.sum())
        row["maximum_dry_to_wet_rain_mm"] = (
            g.loc[g.dry_to_wet_spi3, "precipitation_mm"].max())
        rows.append(row)
    return pd.DataFrame(rows)


def period_tables(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    metrics = [f"{c}_days" for c in EVENT_COLUMNS] + [
        "dry_to_wet_spi3_days", "dry30_to_wet_days"]
    for run, g in annual.groupby("run", sort=True):
        for period, (start, end) in PERIODS.items():
            p = g[g.year.between(start, end)]
            row = {"run": run, "period": period, "n_years": len(p)}
            for metric in metrics:
                row[f"mean_{metric}_per_year"] = p[metric].mean()
                row[f"total_{metric}"] = p[metric].sum()
            rows.append(row)
    by_run = pd.DataFrame(rows)
    ensemble_rows = []
    for period, g in by_run.groupby("period", sort=False):
        row = {"period": period, "n_runs": g.run.nunique()}
        for metric in metrics:
            col = f"mean_{metric}_per_year"
            row[f"n_available_runs_{metric}"] = int(g[col].notna().sum())
            row[f"ensemble_mean_{metric}_per_year"] = g[col].mean()
            row[f"ensemble_p10_{metric}_per_year"] = g[col].quantile(.10)
            row[f"ensemble_p90_{metric}_per_year"] = g[col].quantile(.90)
        ensemble_rows.append(row)
    return by_run, pd.DataFrame(ensemble_rows)


def make_figures(annual: pd.DataFrame, summary: pd.DataFrame,
                 events: pd.DataFrame) -> list[Path]:
    paths = []
    ensemble = annual.groupby("year", as_index=False)[
        [f"{c}_days" for c in EVENT_COLUMNS]].mean()
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    for (col, label), color in zip(EVENT_COLUMNS.items(), colors):
        y = ensemble[f"{col}_days"].rolling(10, min_periods=5).mean()
        ax.plot(ensemble.year, y, label=label, color=color, lw=2)
    ax.set(title="Compound hot-dry days - 10-year rolling ensemble mean",
           xlabel="Year", ylabel="Days/year")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    path = FIGURE_DIR / "72_compound_hot_dry_timeseries.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(path)

    order = list(PERIODS)
    s = summary.set_index("period").reindex(order)
    x = np.arange(len(order)); width = .24
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, ((col, label), color) in enumerate(zip(EVENT_COLUMNS.items(), colors)):
        metric = f"ensemble_mean_{col}_days_per_year"
        ax.bar(x + (i - 1) * width, s[metric], width, label=label, color=color)
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in order], rotation=15)
    ax.set(title="Mean compound hot-dry frequency", ylabel="Days/year")
    ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
    path = FIGURE_DIR / "72_compound_hot_dry_period_change.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 6)); width = .34
    ax.bar(x - width/2, s.ensemble_mean_dry_to_wet_spi3_days_per_year,
           width, label="SPI-3 drought + heavy rain", color="#3182bd")
    ax.bar(x + width/2, s.ensemble_mean_dry30_to_wet_days_per_year,
           width, label="Dry antecedent 30 days + heavy rain", color="#e6550d")
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in order], rotation=15)
    ax.set(title="Dry-to-wet transition frequency", ylabel="Transition days/year")
    ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
    path = FIGURE_DIR / "72_dry_to_wet_period_change.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(path)

    if not events.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        data = [events.loc[events.event_type.eq(c), "duration_days"]
                for c in EVENT_COLUMNS]
        ax.boxplot(data, tick_labels=list(EVENT_COLUMNS.values()), showfliers=True)
        ax.set(title="Duration of compound hot-dry events", ylabel="Consecutive days")
        ax.tick_params(axis="x", rotation=12); ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        path = FIGURE_DIR / "72_compound_event_duration.png"
        fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(path)
    return paths


def create_sources_pdf() -> Path:
    path = FIGURE_DIR / "72_Sources_compound_events.pdf"
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.08, .94, "Scientific sources - Compound climate events",
                 fontsize=18, weight="bold")
        fig.text(.08, .905,
                 "Script 72: Hot-dry, hot-dry-VPD and dry-to-wet transitions",
                 fontsize=11, color="#444444")
        y = .86
        for i, source in enumerate(SOURCES, 1):
            citation = textwrap.fill(f"{i}. {source['citation']}", 88)
            use = textwrap.fill(f"Use in analysis: {source['use']}", 92)
            url = textwrap.fill(source["url"], 92)
            fig.text(.08, y, citation, fontsize=10.2, weight="bold", va="top")
            y -= .018 * (citation.count("\n") + 1)
            fig.text(.10, y, use, fontsize=9.5, va="top")
            y -= .017 * (use.count("\n") + 1)
            fig.text(.10, y, url, fontsize=8.5, color="#1f5a94", va="top")
            y -= .024 * (url.count("\n") + 1) + .018
            if y < .12 and i < len(SOURCES):
                fig.text(.5, .04, "Sources compiled for the Sardinia climate analysis",
                         ha="center", fontsize=8, color="#666666")
                pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69)); y = .93
        fig.text(.08, max(y - .01, .07),
                 "Note: Percentile thresholds are estimated separately for each ensemble "
                 "member and calendar month using 1981-2010. This preserves seasonality "
                 "and avoids mixing model-specific climatologies. If daily relative "
                 "humidity is unavailable for a run, that run remains in the SPI, SPEI "
                 "and dry-to-wet analyses but is excluded only from VPD metrics.",
                 fontsize=9.2, va="top", wrap=True)
        fig.text(.5, .04, "Sources compiled for the Sardinia climate analysis",
                 ha="center", fontsize=8, color="#666666")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return path


def create_key_findings_pdf(summary: pd.DataFrame, events: pd.DataFrame) -> Path:
    path = FIGURE_DIR / "72_Key_findings_compound_events.pdf"
    order = list(PERIODS); s = summary.set_index("period").reindex(order)
    far = s.loc["far_2070_2099"]
    longest = (events.sort_values("duration_days", ascending=False).iloc[0]
               if not events.empty else None)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.08, .94, "Key findings: Compound climate events", fontsize=19,
                 weight="bold")
        lines = [
            "Definitions use fixed 1981-2010 thresholds, calculated separately for each run and calendar month.",
            f"Far-future mean hot + SPI-3 days: {far.ensemble_mean_hot_spi3_days_per_year:.1f} per year.",
            f"Far-future mean hot + SPEI-3 days: {far.ensemble_mean_hot_spei3_days_per_year:.1f} per year.",
            f"Far-future mean triple-stress days (hot + high VPD + SPEI-3): {far.ensemble_mean_hot_vpd_spei3_days_per_year:.1f} per year.",
            f"Far-future dry-to-wet transitions: {far.ensemble_mean_dry_to_wet_spi3_days_per_year:.2f} per year (SPI-3 definition).",
            f"Available ensemble members: {int(far.n_runs)} for SPI/SPEI and "
            f"{int(far.n_available_runs_hot_vpd_spei3_days)} for the VPD extension.",
        ]
        if longest is not None:
            lines.append(
                f"Longest detected hot-dry event: {int(longest.duration_days)} days "
                f"({longest.event_label}, run {longest.run}, start {int(longest.start_year)}).")
        y = .86
        for line in lines:
            wrapped = textwrap.fill(line, 82)
            fig.text(.10, y, u"\u2022 " + wrapped, fontsize=11.3, va="top")
            y -= .045 + .022 * wrapped.count("\n")
        fig.text(.08, y - .02, "Interpretation", fontsize=13, weight="bold")
        interpretation = (
            "Hot + SPI-3 is the clearest meteorological compound measure because SPI "
            "does not contain temperature. Hot + SPEI-3 and the VPD extension are more "
            "impact-oriented, but temperature also contributes to SPEI through PET. "
            "Dry-to-wet results indicate climatic transition potential; soil, slope and "
            "runoff observations are required to infer erosion or flooding.")
        fig.text(.08, y - .065, textwrap.fill(interpretation, 92), fontsize=10.5,
                 va="top")
        fig.text(.5, .04, "Sardinia regional ensemble analysis", ha="center",
                 fontsize=8, color="#666666")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return path


def main() -> None:
    daily, errors = collect_daily()
    drought = load_drought_indices()
    daily, thresholds = add_reference_thresholds(daily)
    daily = classify_events(daily, drought)
    events = event_catalogue(daily)
    annual = annual_summary(daily, events)
    by_run, ensemble = period_tables(annual)

    # Detailed daily output is intentionally limited to event-relevant columns.
    daily_columns = [
        "run", "year", "month", "day", "precipitation_mm", "tas_c", "tasmax_c",
        "relative_humidity_percent", "humidity_available", "vpd_kpa",
        "spi_3", "spei_3", "hot",
        "high_vpd", "hot_spi3", "hot_spei3", "hot_vpd_spei3", "heavy_rain",
        "antecedent_30d_precipitation_mm", "antecedent_30d_dry",
        "dry_to_wet_spi3", "dry30_to_wet",
    ]
    daily[daily_columns].to_csv(TABLE_DIR / "72_compound_daily_by_run.csv", index=False)
    thresholds.to_csv(TABLE_DIR / "72_reference_thresholds.csv", index=False)
    events.to_csv(TABLE_DIR / "72_compound_event_catalogue.csv", index=False)
    annual.to_csv(TABLE_DIR / "72_compound_annual_by_run.csv", index=False)
    by_run.to_csv(TABLE_DIR / "72_compound_period_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "72_compound_period_ensemble_summary.csv", index=False)
    errors.to_csv(TABLE_DIR / "72_processing_errors.csv", index=False)

    figures = make_figures(annual, ensemble, events)
    sources_pdf = create_sources_pdf()
    findings_pdf = create_key_findings_pdf(ensemble, events)

    expected_years = ANALYSIS.end_year - ANALYSIS.start_year + 1
    expected_annual = len(ANALYSIS.runs) * expected_years
    print("\nValidation:")
    print(f"  daily_records: {len(daily)}")
    print(f"  annual_records: {len(annual)} (expected {expected_annual})")
    print(f"  runs_with_data: {daily.run.nunique()} (expected {len(ANALYSIS.runs)})")
    print(f"  runs_with_humidity: {daily.loc[daily.humidity_available, 'run'].nunique()} "
          f"(VPD analysis only)")
    print(f"  compound_events: {len(events)}")
    print(f"  processing_errors: {len(errors)}")
    if len(annual) != expected_annual or daily.run.nunique() != len(ANALYSIS.runs) or len(errors):
        raise RuntimeError("Validierung fehlgeschlagen; 72_processing_errors.csv pruefen")

    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("72_*.csv")): print(f"  {path}")
    print("\nCreated figures:")
    for path in figures: print(f"  {path}")
    print(f"\nCreated key-findings PDF:\n  {findings_pdf}")
    print(f"\nCreated sources PDF:\n  {sources_pdf}")
    cols = ["period", "ensemble_mean_hot_spi3_days_per_year",
            "ensemble_mean_hot_spei3_days_per_year",
            "ensemble_mean_hot_vpd_spei3_days_per_year",
            "ensemble_mean_dry_to_wet_spi3_days_per_year",
            "ensemble_mean_dry30_to_wet_days_per_year"]
    print("\nCOMPOUND-EVENT PERIOD OVERVIEW")
    print(ensemble[cols].to_string(index=False))
    print("\nSkript 72 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
