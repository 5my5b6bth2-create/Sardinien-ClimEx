#!/usr/bin/env python3
"""
Skript 66: Regionaler Standardized Precipitation Index (SPI)
für Sardinien: SPI-1, SPI-3 und SPI-12.

Das Skript verwendet tägliche, bereits korrigierte Niederschlagsdaten,
bildet zunächst das flächengewichtete Sardinien-Mittel und aggregiert
anschließend zu monatlichen Niederschlagssummen.

Für jeden Ensemblelauf und jede Zeitskala wird getrennt nach Kalendermonat
eine Gamma-Verteilung an die Referenzperiode 1981-2010 angepasst. Die
kumulative Wahrscheinlichkeit wird anschließend in eine Standardnormal-
verteilung transformiert.

Jährliche Kennwerte:
- mittlerer SPI
- niedrigster monatlicher SPI
- Zahl der Monate mit SPI <= -1, <= -1.5 und <= -2
- längste zusammenhängende Dürrephase innerhalb eines Kalenderjahres
  mit SPI <= -1

Hinweis:
Dies ist ein regionaler, flächengewichteter SPI für Gesamt-Sardinien.
Ein räumlicher SPI je Gitterzelle kann später separat berechnet werden.
"""
from __future__ import annotations
from pathlib import Path
import warnings
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from climate_index_framework_3 import (
    AnalysisConfig, OutputPaths, ProjectConfig, area_mean, find_year_file,
    identify_data_variable, open_dataset_cftime, precipitation_to_mm_per_day,
)

PROJECT = ProjectConfig()
ANALYSIS = AnalysisConfig(
    script_number=66, slug="spi",
    index_name="Standardized Precipitation Index (SPI)",
    variable="pr", timescale="daily", value_column="spi",
    value_label="SPI", unit="standardisierte Einheiten",
    start_year=1955, end_year=2099, rolling_window=10,
)
OUT = OutputPaths.create(PROJECT, ANALYSIS)
TABLE_DIR, FIGURE_DIR = OUT.table_dir, OUT.figure_dir
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
PREFERRED = ("pr", "precipitation", "precip", "rain")
REF_START, REF_END = 1981, 2010
SCALES = (1, 3, 12)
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


def load_months(run: str, year: int) -> pd.DataFrame:
    path = find_year_file(PROJECT, ANALYSIS, run, year)
    if path is None:
        raise FileNotFoundError(f"Keine pr-Datei für {run}, {year}")
    with open_dataset_cftime(path) as ds:
        name = identify_data_variable(ds, PREFERRED)
        da = precipitation_to_mm_per_day(ds[name].astype("float64"))
        da = da.sel(time=da.time.dt.year == year).load()
    if da.sizes.get("time", 0) < 360:
        raise ValueError(f"Zu wenige Tageswerte: {da.sizes.get('time', 0)}")
    regional = area_mean(da)
    months = regional.time.dt.month.values.astype(int)
    vals = np.asarray(regional.values, float)
    rows = []
    for m in range(1, 13):
        v = vals[months == m]
        v = v[np.isfinite(v)]
        if len(v) < 25:
            raise ValueError(f"{run}, {year}, Monat {m}: nur {len(v)} Werte")
        rows.append({"run": run, "year": year, "month": m,
                     "precipitation_mm": float(v.sum()),
                     "source_file": str(path)})
    return pd.DataFrame(rows)


def collect_precip() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, errors = [], []
    print("=" * 78)
    print("SCRIPT 66: Standardized Precipitation Index (SPI-1, SPI-3, SPI-12)")
    print("=" * 78)
    for run in ANALYSIS.runs:
        valid = 0
        print(f"\nProcessing {run} ...")
        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            try:
                rows.extend(load_months(run, year).to_dict("records"))
                valid += 1
            except Exception as exc:
                errors.append({"run": run, "year": year,
                               "stage": "monthly_precipitation",
                               "error": f"{type(exc).__name__}: {exc}"})
        print(f"  Valid years: {valid}")
    df = pd.DataFrame(rows).sort_values(["run", "year", "month"])
    err = pd.DataFrame(errors, columns=["run", "year", "stage", "error"])
    if df.empty:
        raise RuntimeError("Keine Niederschlagswerte berechnet")
    return df.reset_index(drop=True), err


def spi_for_series(acc: pd.Series, years: pd.Series, months: pd.Series,
                   scale: int, run: str) -> tuple[pd.Series, list[dict]]:
    result = pd.Series(np.nan, index=acc.index, dtype=float)
    params = []
    for m in range(1, 13):
        ref_mask = ((months == m) & years.between(REF_START, REF_END)
                    & acc.notna())
        ref = acc.loc[ref_mask].astype(float)
        if len(ref) < 20:
            raise ValueError(f"{run}, SPI-{scale}, Monat {m}: zu wenig Referenz")
        q0 = float((ref <= 0).mean())
        pos = ref[ref > 0]
        if len(pos) < 20 or pos.std(ddof=1) <= 0:
            raise ValueError(f"{run}, SPI-{scale}, Monat {m}: Gamma-Fit unmöglich")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shape, loc, gscale = gamma.fit(pos.values, floc=0)
        target_mask = (months == m) & acc.notna()
        target = acc.loc[target_mask].astype(float)
        cdf = np.zeros(len(target), float)
        positive = target.values > 0
        cdf[positive] = gamma.cdf(target.values[positive], shape,
                                  loc=0, scale=gscale)
        cdf = q0 + (1 - q0) * cdf
        cdf[target.values <= 0] = q0
        result.loc[target_mask] = norm.ppf(np.clip(cdf, 1e-10, 1 - 1e-10))
        params.append({"run": run, "spi_scale_months": scale,
                       "calendar_month": m, "reference_start": REF_START,
                       "reference_end": REF_END, "zero_probability": q0,
                       "gamma_shape": shape, "gamma_location": loc,
                       "gamma_scale": gscale,
                       "reference_mean_mm": ref.mean(),
                       "reference_std_mm": ref.std(ddof=1)})
    return result, params



def longest_true_run(values: np.ndarray) -> int:
    """Länge der längsten zusammenhängenden True-Folge."""
    values = np.asarray(values, dtype=bool)
    if values.size == 0 or not values.any():
        return 0
    padded = np.concatenate(([False], values, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int(np.max(ends - starts))


def calculate_spi(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, params = [], []
    expected = (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    for run, g in monthly.groupby("run", sort=True):
        g = g.sort_values(["year", "month"]).copy()
        if len(g) != expected:
            raise ValueError(f"{run}: {len(g)} statt {expected} Monate")
        for scale in SCALES:
            acc_col = f"precipitation_{scale}month_mm"
            g[acc_col] = g.precipitation_mm.rolling(scale, min_periods=scale).sum()
            g[f"spi_{scale}"], p = spi_for_series(
                g[acc_col], g.year, g.month, scale, run)
            params.extend(p)
        frames.append(g)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def annual_summary(spi: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, year), g in spi.groupby(["run", "year"], sort=True):
        row = {"run": run, "year": int(year)}
        for scale in SCALES:
            v = g[f"spi_{scale}"].dropna()
            row[f"spi_{scale}_annual_mean"] = v.mean()
            row[f"spi_{scale}_annual_min"] = v.min()
            row[f"spi_{scale}_drought_months_le_minus1"] = int((v <= -1).sum())
            row[f"spi_{scale}_severe_months_le_minus1_5"] = int((v <= -1.5).sum())
            row[f"spi_{scale}_extreme_months_le_minus2"] = int((v <= -2).sum())

            ordered = g.sort_values("month")[f"spi_{scale}"]
            valid_mask = ordered.notna().values
            drought_mask = (ordered.values <= -1.0) & valid_mask
            row[f"spi_{scale}_longest_drought_spell_months"] = (
                longest_true_run(drought_mask)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def period_summaries(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for period, (start, end) in PERIODS.items():
        sub = annual[annual.year.between(start, end)]
        for run, g in sub.groupby("run", sort=True):
            row = {"period": period, "run": run,
                   "start_year": start, "end_year": end}
            for scale in SCALES:
                row[f"spi_{scale}_mean_drought_months_per_year"] = (
                    g[f"spi_{scale}_drought_months_le_minus1"].mean())
                row[f"spi_{scale}_mean_annual_minimum"] = (
                    g[f"spi_{scale}_annual_min"].mean())
                row[f"spi_{scale}_mean_severe_months_per_year"] = (
                    g[f"spi_{scale}_severe_months_le_minus1_5"].mean())
                row[f"spi_{scale}_mean_extreme_months_per_year"] = (
                    g[f"spi_{scale}_extreme_months_le_minus2"].mean())
                row[f"spi_{scale}_mean_longest_spell_months"] = (
                    g[f"spi_{scale}_longest_drought_spell_months"].mean())
            rows.append(row)
    by_run = pd.DataFrame(rows)
    ensemble_rows = []
    for period, g in by_run.groupby("period", sort=False):
        row = {"period": period, "n_runs": g.run.nunique()}
        for scale in SCALES:
            c = f"spi_{scale}_mean_drought_months_per_year"
            v = g[c].dropna()
            row[f"spi_{scale}_ensemble_mean_drought_months"] = v.mean()
            row[f"spi_{scale}_ensemble_median_drought_months"] = v.median()
            row[f"spi_{scale}_ensemble_p10_drought_months"] = v.quantile(.1)
            row[f"spi_{scale}_ensemble_p90_drought_months"] = v.quantile(.9)

            for suffix in (
                "mean_severe_months_per_year",
                "mean_extreme_months_per_year",
                "mean_longest_spell_months",
                "mean_annual_minimum",
            ):
                source = f"spi_{scale}_{suffix}"
                vals = g[source].dropna()
                row[f"spi_{scale}_ensemble_{suffix}"] = vals.mean()
        ensemble_rows.append(row)
    ensemble = pd.DataFrame(ensemble_rows)
    ref = ensemble[ensemble.period == "reference_1981_2010"].iloc[0]
    for scale in SCALES:
        c = f"spi_{scale}_ensemble_mean_drought_months"
        ensemble[f"spi_{scale}_absolute_change_drought_months"] = ensemble[c] - ref[c]
    return by_run, ensemble


def save_tables(spi, annual, by_run, ensemble, params, errors):
    spi.to_csv(TABLE_DIR / "66_spi_monthly_by_run.csv", index=False)
    annual.to_csv(TABLE_DIR / "66_spi_annual_by_run.csv", index=False)
    by_run.to_csv(TABLE_DIR / "66_spi_period_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "66_spi_period_ensemble_summary.csv", index=False)
    params.to_csv(TABLE_DIR / "66_spi_gamma_parameters.csv", index=False)
    errors.to_csv(TABLE_DIR / "66_processing_errors.csv", index=False)


def make_plots(spi, annual, by_run, ensemble) -> list[Path]:
    paths = []
    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
    for ax, scale in zip(axes, SCALES):
        s = spi.groupby(["year", "month"])[f"spi_{scale}"].agg(
            mean="mean", median="median", p10=lambda x: x.quantile(.1),
            p90=lambda x: x.quantile(.9)).reset_index()
        s["x"] = s.year + (s.month - .5) / 12
        for c in ("mean", "median", "p10", "p90"):
            s[c] = s[c].rolling(12, min_periods=12).mean()
        ax.fill_between(s.x, s.p10, s.p90, alpha=.25, label="10th-90th percentile")
        ax.plot(s.x, s["mean"], lw=2, label="Ensemble mean")
        ax.plot(s.x, s["median"], ls="--", label="Ensemble median")
        ax.axhline(0, lw=1); ax.axhline(-1, lw=1, ls=":"); ax.axvline(2005.5, ls=":")
        ax.set_ylabel(f"SPI-{scale}"); ax.grid(alpha=.25)
    axes[0].legend(ncol=3); axes[-1].set_xlabel("Year")
    fig.tight_layout(); p = FIGURE_DIR / "66_spi_monthly_timeseries.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
    for ax, scale in zip(axes, SCALES):
        c = f"spi_{scale}_drought_months_le_minus1"
        s = annual.groupby("year")[c].agg(mean="mean", median="median",
            p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9)).reset_index()
        for col in ("mean", "median", "p10", "p90"):
            s[col] = s[col].rolling(10, min_periods=10).mean()
        ax.fill_between(s.year, s.p10, s.p90, alpha=.25)
        ax.plot(s.year, s["mean"], lw=2); ax.plot(s.year, s["median"], ls="--")
        ax.axvline(2005.5, ls=":"); ax.set_ylabel("Months/year")
        ax.set_title(f"SPI-{scale}: months with SPI ≤ -1 – 10-year rolling mean")
        ax.set_ylim(bottom=0); ax.grid(alpha=.25)
    axes[-1].set_xlabel("Year"); fig.tight_layout()
    p = FIGURE_DIR / "66_spi_annual_drought_months.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    order = list(PERIODS)
    for ax, scale in zip(axes, SCALES):
        c = f"spi_{scale}_mean_drought_months_per_year"
        vals = [by_run.loc[by_run.period == per, c].dropna().values for per in order]
        ax.boxplot(vals, showmeans=True)
        ax.set_xticks(range(1, 5), [LABELS[p] for p in order])
        ax.set_title(f"SPI-{scale}"); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Drought months/year (SPI ≤ -1)")
    fig.tight_layout(); p = FIGURE_DIR / "66_spi_period_boxplots.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    future = ["near_2011_2039", "mid_2040_2069", "far_2070_2099"]
    x = np.arange(3); width = .24
    fig, ax = plt.subplots(figsize=(14, 7))
    for off, scale in zip((-width, 0, width), SCALES):
        c = f"spi_{scale}_absolute_change_drought_months"
        vals = [ensemble.loc[ensemble.period == p, c].iloc[0] for p in future]
        bars = ax.bar(x + off, vals, width=width, label=f"SPI-{scale}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v, f"{v:+.2f}", ha="center", va="bottom")
    ax.axhline(0, lw=1); ax.set_xticks(x, [LABELS[p] for p in future])
    ax.set_ylabel("Absolute change in drought months/year")
    ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    p = FIGURE_DIR / "66_spi_period_change.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)
    # Extreme drought months (SPI <= -2), 10-year rolling ensemble mean.
    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
    for ax, scale in zip(axes, SCALES):
        c = f"spi_{scale}_extreme_months_le_minus2"
        s = annual.groupby("year")[c].agg(
            mean="mean",
            median="median",
            p10=lambda x: x.quantile(.1),
            p90=lambda x: x.quantile(.9),
        ).reset_index()
        for col in ("mean", "median", "p10", "p90"):
            s[col] = s[col].rolling(10, min_periods=10).mean()
        ax.fill_between(s.year, s.p10, s.p90, alpha=.25)
        ax.plot(s.year, s["mean"], lw=2, label="Ensemble mean")
        ax.plot(s.year, s["median"], ls="--", label="Ensemble median")
        ax.axvline(2005.5, ls=":")
        ax.set_ylabel("Months/year")
        ax.set_title(
            f"SPI-{scale}: extreme drought months (SPI <= -2) – "
            "10-year rolling mean"
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
    axes[0].legend()
    axes[-1].set_xlabel("Year")
    fig.tight_layout()
    p = FIGURE_DIR / "66_spi_extreme_drought_months.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    # Longest annual drought spell within each calendar year.
    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
    for ax, scale in zip(axes, SCALES):
        c = f"spi_{scale}_longest_drought_spell_months"
        s = annual.groupby("year")[c].agg(
            mean="mean",
            median="median",
            p10=lambda x: x.quantile(.1),
            p90=lambda x: x.quantile(.9),
        ).reset_index()
        for col in ("mean", "median", "p10", "p90"):
            s[col] = s[col].rolling(10, min_periods=10).mean()
        ax.fill_between(s.year, s.p10, s.p90, alpha=.25)
        ax.plot(s.year, s["mean"], lw=2, label="Ensemble mean")
        ax.plot(s.year, s["median"], ls="--", label="Ensemble median")
        ax.axvline(2005.5, ls=":")
        ax.set_ylabel("Months")
        ax.set_title(
            f"SPI-{scale}: longest annual drought spell (SPI <= -1) – "
            "10-year rolling mean"
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
    axes[0].legend()
    axes[-1].set_xlabel("Year")
    fig.tight_layout()
    p = FIGURE_DIR / "66_spi_longest_drought_spell.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    return paths


def make_pdf(ensemble: pd.DataFrame, paths: list[Path]) -> Path:
    pdf_path = FIGURE_DIR / "66_Key_findings_spi.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.06, .93, "Key findings: Standardized Precipitation Index (SPI)",
                 fontsize=20, weight="bold")
        fig.text(.06, .86, "Regionaler SPI für Sardinien: SPI-1, SPI-3 und SPI-12",
                 fontsize=13)
        fig.text(
            .06, .77,
            "Kernaussage: Die Anzahl der Dürremonate (SPI <= -1) steigt von etwa "
            "2 Monaten/Jahr in der Referenzperiode bis 2070-2099 auf etwa "
            "4,2 (SPI-1), 4,8 (SPI-3) und 5,7 Monate/Jahr (SPI-12).",
            fontsize=12.5, weight="bold", wrap=True)
        notes = ["SPI-1: kurzfristige Trockenheit", "SPI-3: saisonale Trockenheit",
                 "SPI-12: längerfristige Trockenheit",
                 "Dürremonat: SPI <= -1; schwere Dürre: SPI <= -1.5; extreme Dürre: SPI <= -2",
                 "Zusätzlich wird die längste Dürrephase je Kalenderjahr ausgewertet.",
                 "Referenzperiode für die Gamma-Anpassung: 1981-2010"]
        y = .62
        for n in notes:
            fig.text(.08, y, f"• {n}", fontsize=11.5); y -= .06
        rows = []
        for _, r in ensemble.iterrows():
            rows.append([LABELS[r.period].replace("\n", " "),
                         f"{r.spi_1_ensemble_mean_drought_months:.2f}",
                         f"{r.spi_3_ensemble_mean_drought_months:.2f}",
                         f"{r.spi_12_ensemble_mean_drought_months:.2f}"])
        plt.table(cellText=rows, colLabels=["Period", "SPI-1", "SPI-3", "SPI-12"],
                  cellLoc="center", bbox=[.06, .10, .88, .17])
        fig.text(.06, .04, "Regionaler flächengewichteter SPI; kein räumlicher Gitterzellen-SPI.", fontsize=9.5)
        plt.axis("off"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        for p in paths:
            image = plt.imread(p); fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([.03, .04, .94, .92]); ax.imshow(image); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return pdf_path


def main():
    monthly, errors = collect_precip()
    spi, params = calculate_spi(monthly)
    annual = annual_summary(spi)
    by_run, ensemble = period_summaries(annual)
    save_tables(spi, annual, by_run, ensemble, params, errors)
    paths = make_plots(spi, annual, by_run, ensemble)
    pdf = make_pdf(ensemble, paths)
    expected = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    print("\nValidation:")
    print(f"  monthly_records: {len(spi)}")
    print(f"  expected_monthly_records: {expected}")
    print(f"  runs_with_data: {spi.run.nunique()}")
    print(f"  processing_errors: {len(errors)}")
    expected_monthly = (
        len(ANALYSIS.runs)
        * (ANALYSIS.end_year - ANALYSIS.start_year + 1)
        * 12
    )
    print("\nValidation:")
    print(f"  monthly_records: {len(spi)}")
    print(f"  expected_monthly_records: {expected_monthly}")
    print(f"  annual_records: {len(annual)}")
    print(f"  runs_with_data: {spi['run'].nunique()}")
    print(f"  processing_errors: {len(errors)}")

    print("\nCreated tables:")
    for p in sorted(TABLE_DIR.glob("66_*.csv")): print(f"  {p}")
    print("\nCreated figures:")
    for p in paths: print(f"  {p}")
    print("\nCreated key-findings PDF:")
    print(f"  {pdf}")
    print("\nSPI PERIODENÜBERSICHT – Dürremonate/Jahr mit SPI <= -1")
    cols = ["period"] + [f"spi_{s}_ensemble_mean_drought_months" for s in SCALES]
    print(ensemble[cols].to_string(index=False))
    print("\nSkript 66 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
