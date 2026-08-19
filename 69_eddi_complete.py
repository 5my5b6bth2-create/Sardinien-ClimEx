#!/usr/bin/env python3
"""Skript 69: Regionaler EDDI-1, EDDI-3 und EDDI-12 für Sardinien.

Der Evaporative Demand Drought Index standardisiert die potenzielle
Evapotranspiration (PET) rangbasiert gegen 1981-2010. PET wird täglich nach
Hargreaves-Samani aus tas, tasmin und tasmax bei 40°N berechnet. Positive
EDDI-Werte bedeuten überdurchschnittlichen atmosphärischen Trockenstress.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm

from climate_index_framework_3 import (
    AnalysisConfig, OutputPaths, ProjectConfig, area_mean, find_year_file,
    identify_data_variable, kelvin_to_celsius_if_needed, open_dataset_cftime,
)

PROJECT = ProjectConfig()
ANALYSIS = AnalysisConfig(
    script_number=69, slug="eddi",
    index_name="Evaporative Demand Drought Index (EDDI)",
    variable="tas", timescale="daily", value_column="eddi",
    value_label="EDDI", unit="standardisierte Einheiten",
    start_year=1955, end_year=2099, rolling_window=10,
)
OUT = OutputPaths.create(PROJECT, ANALYSIS)
TABLE_DIR, FIGURE_DIR = OUT.table_dir, OUT.figure_dir
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

REF_START, REF_END = 1981, 2010
LATITUDE_DEGREES = 40.0
SCALES = (1, 3, 12)
PERIODS, LABELS = ANALYSIS.periods, ANALYSIS.period_labels
NAMES = {
    "tas": ("tas", "temperature", "air_temperature"),
    "tasmin": ("tasmin", "tmin", "minimum_temperature"),
    "tasmax": ("tasmax", "tmax", "maximum_temperature"),
}


def variable_config(variable: str) -> AnalysisConfig:
    return AnalysisConfig(
        script_number=69, slug="eddi", index_name="EDDI input",
        variable=variable, timescale="daily", value_column=variable,
        value_label=variable, unit="", start_year=ANALYSIS.start_year,
        end_year=ANALYSIS.end_year,
    )


def extraterrestrial_radiation(day_of_year: np.ndarray) -> np.ndarray:
    """FAO-56 extraterrestrial radiation (MJ m-2 day-1) at 40°N."""
    j = np.asarray(day_of_year, float)
    phi = np.deg2rad(LATITUDE_DEGREES)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta)
        + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )


def load_temperature(run: str, year: int, variable: str) -> xr.DataArray:
    path = find_year_file(PROJECT, variable_config(variable), run, year)
    if path is None:
        raise FileNotFoundError(f"Keine {variable}-Datei für {run}, {year}")
    with open_dataset_cftime(path) as ds:
        name = identify_data_variable(ds, NAMES[variable])
        da = ds[name].astype("float64")
        da = da.sel(time=da.time.dt.year == year)
        da = area_mean(kelvin_to_celsius_if_needed(da)).load()
    if da.sizes.get("time", 0) < 360:
        raise ValueError(f"{variable}: nur {da.sizes.get('time', 0)} Tageswerte")
    return da


def load_monthly_pet(run: str, year: int) -> pd.DataFrame:
    tas = load_temperature(run, year, "tas")
    tmin = load_temperature(run, year, "tasmin")
    tmax = load_temperature(run, year, "tasmax")
    tas, tmin, tmax = xr.align(tas, tmin, tmax, join="inner")
    if tas.sizes.get("time", 0) < 360:
        raise ValueError("Zu wenige gemeinsame Temperatur-Zeitschritte")
    tm, tn, tx = (np.asarray(x.values, float) for x in (tas, tmin, tmax))
    ra = extraterrestrial_radiation(tas.time.dt.dayofyear.values)
    pet = 0.0023 * 0.408 * ra * np.maximum(tm + 17.8, 0.0) * np.sqrt(
        np.maximum(tx - tn, 0.0)
    )
    months = tas.time.dt.month.values.astype(int)
    rows = []
    for month in range(1, 13):
        values = pet[months == month]
        if np.isfinite(values).sum() < 25:
            raise ValueError(f"{run}, {year}, Monat {month}: zu wenige PET-Werte")
        rows.append({"run": run, "year": year, "month": month,
                     "pet_hargreaves_mm": float(np.nansum(values))})
    return pd.DataFrame(rows)


def collect_pet() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, errors = [], []
    print("=" * 78)
    print("SCRIPT 69: EDDI-1, EDDI-3 UND EDDI-12")
    print("=" * 78)
    for run in ANALYSIS.runs:
        valid = 0
        print(f"\nProcessing {run} ...")
        for year in range(ANALYSIS.start_year, ANALYSIS.end_year + 1):
            try:
                rows.extend(load_monthly_pet(run, year).to_dict("records"))
                valid += 1
            except Exception as exc:
                errors.append({"run": run, "year": year, "stage": "monthly_pet",
                               "error": f"{type(exc).__name__}: {exc}"})
        print(f"  Valid years: {valid}")
    if not rows:
        raise RuntimeError("Keine monatlichen PET-Werte berechnet")
    return (pd.DataFrame(rows).sort_values(["run", "year", "month"])
            .reset_index(drop=True),
            pd.DataFrame(errors, columns=["run", "year", "stage", "error"]))


def empirical_eddi(accumulated: pd.Series, years: pd.Series,
                   months: pd.Series, scale: int, run: str) -> pd.Series:
    """Tukey plotting positions, interpolated against the reference sample."""
    result = pd.Series(np.nan, index=accumulated.index, dtype=float)
    for month in range(1, 13):
        ref_mask = (months.eq(month) & years.between(REF_START, REF_END)
                    & accumulated.notna())
        reference = np.sort(accumulated.loc[ref_mask].astype(float).values)
        if reference.size < 20 or np.std(reference, ddof=1) <= 0:
            raise ValueError(f"{run}, EDDI-{scale}, Monat {month}: Referenz ungeeignet")
        ranks = np.arange(1, reference.size + 1, dtype=float)
        probabilities = (ranks - 0.33) / (reference.size + 0.33)
        target_mask = months.eq(month) & accumulated.notna()
        target = accumulated.loc[target_mask].astype(float).values
        probability = np.interp(
            target, reference, probabilities,
            left=probabilities[0], right=probabilities[-1],
        )
        result.loc[target_mask] = norm.ppf(probability)
    return result


def calculate_eddi(monthly: pd.DataFrame) -> pd.DataFrame:
    frames = []
    expected = (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    for run, g in monthly.groupby("run", sort=True):
        g = g.sort_values(["year", "month"]).copy()
        if len(g) != expected:
            raise ValueError(f"{run}: {len(g)} statt {expected} Monate")
        for scale in SCALES:
            col = f"pet_{scale}month_mm"
            g[col] = g.pet_hargreaves_mm.rolling(scale, min_periods=scale).sum()
            g[f"eddi_{scale}"] = empirical_eddi(g[col], g.year, g.month, scale, run)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def longest_run(values: np.ndarray) -> int:
    values = np.asarray(values, bool)
    if not values.any(): return 0
    changes = np.diff(np.r_[False, values, False].astype(np.int8))
    return int(np.max(np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)))


def annual_summary(eddi: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, year), g in eddi.groupby(["run", "year"], sort=True):
        row = {"run": run, "year": int(year),
               "annual_pet_hargreaves_mm": g.pet_hargreaves_mm.sum()}
        for scale in SCALES:
            values = g[f"eddi_{scale}"].dropna()
            row[f"eddi_{scale}_annual_mean"] = values.mean()
            row[f"eddi_{scale}_annual_max"] = values.max()
            row[f"eddi_{scale}_stress_months_ge_1"] = int((values >= 1).sum())
            row[f"eddi_{scale}_severe_months_ge_1_5"] = int((values >= 1.5).sum())
            row[f"eddi_{scale}_extreme_months_ge_2"] = int((values >= 2).sum())
            row[f"eddi_{scale}_longest_stress_spell_months"] = longest_run(
                g[f"eddi_{scale}"].notna().values & (g[f"eddi_{scale}"].values >= 1))
        rows.append(row)
    return pd.DataFrame(rows)


def reference_diagnostics(eddi: pd.DataFrame) -> pd.DataFrame:
    reference = eddi[eddi.year.between(REF_START, REF_END)]
    rows = []
    for scale in SCALES:
        values = reference[f"eddi_{scale}"].dropna()
        rows.append({"eddi_scale_months": scale, "n_reference_values": len(values),
                     "reference_mean": values.mean(),
                     "reference_std": values.std(ddof=1),
                     "reference_median": values.median(),
                     "reference_fraction_ge_1": (values >= 1).mean(),
                     "reference_stress_months_per_year": 12 * (values >= 1).mean()})
    diagnostics = pd.DataFrame(rows)
    failed = diagnostics[
        diagnostics.reference_mean.abs().gt(.10)
        | ~diagnostics.reference_std.between(.80, 1.15)
        | ~diagnostics.reference_stress_months_per_year.between(1.2, 2.6)
    ]
    if not failed.empty:
        raise RuntimeError("EDDI-Referenzstandardisierung fehlgeschlagen:\n"
                           + failed.to_string(index=False))
    return diagnostics


def period_tables(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for run, data in annual.groupby("run"):
        for period, (start, end) in PERIODS.items():
            p = data[data.year.between(start, end)]
            row = {"run": run, "period": period,
                   "start_year": start, "end_year": end,
                   "mean_annual_pet_hargreaves_mm": p.annual_pet_hargreaves_mm.mean()}
            for scale in SCALES:
                for metric in ("annual_mean", "annual_max", "stress_months_ge_1",
                               "severe_months_ge_1_5", "extreme_months_ge_2",
                               "longest_stress_spell_months"):
                    row[f"eddi_{scale}_mean_{metric}"] = p[f"eddi_{scale}_{metric}"].mean()
            rows.append(row)
    by_run = pd.DataFrame(rows)
    ensemble_rows = []
    for period, data in by_run.groupby("period", sort=False):
        row = {"period": period,
               "ensemble_mean_annual_pet_hargreaves_mm": data.mean_annual_pet_hargreaves_mm.mean()}
        for scale in SCALES:
            c = f"eddi_{scale}_mean_stress_months_ge_1"
            row[f"eddi_{scale}_ensemble_mean_stress_months"] = data[c].mean()
            row[f"eddi_{scale}_ensemble_median_stress_months"] = data[c].median()
            row[f"eddi_{scale}_ensemble_p10_stress_months"] = data[c].quantile(.1)
            row[f"eddi_{scale}_ensemble_p90_stress_months"] = data[c].quantile(.9)
        ensemble_rows.append(row)
    return by_run, pd.DataFrame(ensemble_rows)


def make_figures(eddi: pd.DataFrame, annual: pd.DataFrame,
                 by_run: pd.DataFrame, ensemble: pd.DataFrame) -> list[Path]:
    paths, colors = [], {1: "#d95f02", 3: "#7570b3", 12: "#1b9e77"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, scale in zip(axes, SCALES):
        s = eddi.groupby(["year", "month"])[f"eddi_{scale}"].mean().reset_index()
        s["date"] = pd.to_datetime(dict(year=s.year, month=s.month, day=1))
        s["smooth"] = s[f"eddi_{scale}"].rolling(120, min_periods=120).mean()
        ax.plot(s.date, s.smooth, color=colors[scale], lw=2)
        ax.axhline(0, color="black", lw=.8); ax.axhline(1, color="firebrick", ls="--", lw=.8)
        ax.set_ylabel(f"EDDI-{scale}"); ax.grid(alpha=.25)
    axes[0].set_title("EDDI ensemble mean - 10-year rolling mean")
    fig.tight_layout(); p = FIGURE_DIR / "69_eddi_monthly_timeseries.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 6))
    for scale in SCALES:
        s = annual.groupby("year")[f"eddi_{scale}_stress_months_ge_1"].mean()
        ax.plot(s.index, s.rolling(10, min_periods=10).mean(), color=colors[scale],
                label=f"EDDI-{scale}", lw=2)
    ax.set(title="Annual atmospheric stress months (EDDI >= 1), 10-year rolling mean",
           xlabel="Year", ylabel="Stress months/year")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    p = FIGURE_DIR / "69_eddi_annual_stress_months.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True); order = list(PERIODS)
    for ax, scale in zip(axes, SCALES):
        data = [by_run.loc[by_run.period.eq(period),
                f"eddi_{scale}_mean_stress_months_ge_1"].values for period in order]
        ax.boxplot(data, tick_labels=[LABELS[x].replace("\n", " ") for x in order])
        ax.set_title(f"EDDI-{scale}"); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Stress months/year")
    fig.suptitle("EDDI atmospheric stress months by period and ensemble member")
    fig.tight_layout(); p = FIGURE_DIR / "69_eddi_period_boxplots.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(10, 6)); x = np.arange(len(ensemble)); width = .24
    for i, scale in enumerate(SCALES):
        ax.bar(x + (i - 1) * width,
               ensemble[f"eddi_{scale}_ensemble_mean_stress_months"], width,
               label=f"EDDI-{scale}", color=colors[scale])
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in ensemble.period], rotation=15)
    ax.set_ylabel("Stress months/year"); ax.set_title("Mean EDDI atmospheric stress frequency")
    ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
    p = FIGURE_DIR / "69_eddi_period_change.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def make_pdf(ensemble: pd.DataFrame, paths: list[Path]) -> Path:
    pdf_path = FIGURE_DIR / "69_Key_findings_eddi.pdf"
    ref = ensemble.loc[ensemble.period.eq("reference_1981_2010")].iloc[0]
    far = ensemble.loc[ensemble.period.eq("far_2070_2099")].iloc[0]
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.06, .92, "Key findings: EDDI", fontsize=20, weight="bold")
        fig.text(.06, .85, "Evaporative Demand Drought Index for Sardinia", fontsize=13)
        statement = (
            "Kernaussage: Atmosphärische Stressmonate (EDDI >= 1) verändern sich von "
            f"{ref.eddi_1_ensemble_mean_stress_months:.1f}/"
            f"{ref.eddi_3_ensemble_mean_stress_months:.1f}/"
            f"{ref.eddi_12_ensemble_mean_stress_months:.1f} Monaten/Jahr in 1981-2010 auf "
            f"{far.eddi_1_ensemble_mean_stress_months:.1f}/"
            f"{far.eddi_3_ensemble_mean_stress_months:.1f}/"
            f"{far.eddi_12_ensemble_mean_stress_months:.1f} in 2070-2099 (EDDI-1/-3/-12).")
        fig.text(.06, .75, statement, fontsize=12.5, weight="bold", wrap=True)
        notes = ["EDDI measures anomalous atmospheric evaporative demand; positive values are dry.",
                 "PET: Hargreaves-Samani, daily tas/tasmin/tasmax, representative latitude 40°N.",
                 "Standardization: non-parametric Tukey plotting positions against 1981-2010.",
                 "Stress thresholds: >= 1 moderate, >= 1.5 severe, >= 2 extreme.",
                 "Regional area-weighted index for all 26 ensemble members."]
        y = .62
        for note in notes:
            fig.text(.08, y, f"• {note}", fontsize=11); y -= .06
        rows = [[LABELS[r.period].replace("\n", " "),
                 f"{r.eddi_1_ensemble_mean_stress_months:.2f}",
                 f"{r.eddi_3_ensemble_mean_stress_months:.2f}",
                 f"{r.eddi_12_ensemble_mean_stress_months:.2f}"] for _, r in ensemble.iterrows()]
        plt.table(cellText=rows, colLabels=["Period", "EDDI-1", "EDDI-3", "EDDI-12"],
                  cellLoc="center", bbox=[.06, .08, .88, .20])
        plt.axis("off"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        for path in paths:
            image = plt.imread(path); fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([.03, .04, .94, .92]); ax.imshow(image); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return pdf_path


def main() -> None:
    monthly, errors = collect_pet()
    eddi = calculate_eddi(monthly)
    diagnostics = reference_diagnostics(eddi)
    annual = annual_summary(eddi)
    by_run, ensemble = period_tables(annual)
    errors.to_csv(TABLE_DIR / "69_processing_errors.csv", index=False)
    monthly.to_csv(TABLE_DIR / "69_eddi_monthly_pet.csv", index=False)
    eddi.to_csv(TABLE_DIR / "69_eddi_monthly_by_run.csv", index=False)
    diagnostics.to_csv(TABLE_DIR / "69_eddi_reference_diagnostics.csv", index=False)
    annual.to_csv(TABLE_DIR / "69_eddi_annual_by_run.csv", index=False)
    by_run.to_csv(TABLE_DIR / "69_eddi_period_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "69_eddi_period_ensemble_summary.csv", index=False)
    expected_monthly = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    expected_annual = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1)
    print("\nValidation:")
    print(f"  monthly_records: {len(eddi)} (expected {expected_monthly})")
    print(f"  annual_records: {len(annual)} (expected {expected_annual})")
    print(f"  runs_with_data: {eddi.run.nunique()}")
    print(f"  processing_errors: {len(errors)}")
    print("\nReference standardization diagnostics:")
    print(diagnostics.to_string(index=False))
    if len(eddi) != expected_monthly or len(annual) != expected_annual or len(errors):
        raise RuntimeError("Validierung fehlgeschlagen; 69_processing_errors.csv prüfen")
    paths = make_figures(eddi, annual, by_run, ensemble)
    pdf = make_pdf(ensemble, paths)
    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("69_*.csv")): print(f"  {path}")
    print("\nCreated figures:")
    for path in paths: print(f"  {path}")
    print(f"\nCreated key-findings PDF:\n  {pdf}")
    columns = ["period"] + [f"eddi_{s}_ensemble_mean_stress_months" for s in SCALES]
    print("\nEDDI PERIODENÜBERSICHT - Stressmonate/Jahr mit EDDI >= 1")
    print(ensemble[columns].to_string(index=False))
    print("\nSkript 69 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
