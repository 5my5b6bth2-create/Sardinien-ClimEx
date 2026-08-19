#!/usr/bin/env python3
"""Skript 68: Regionaler SPEI-1, SPEI-3 und SPEI-12 für Sardinien.

Monatliche klimatische Wasserbilanz = Niederschlag - potenzielle
Evapotranspiration (PET). PET wird nach Hargreaves-Samani aus täglichem
tas, tasmin und tasmax bei 40°N berechnet. Für jeden Lauf und Kalendermonat
wird eine dreiparametrige log-logistische Verteilung an 1981-2010 angepasst.
Negative SPEI-Werte kennzeichnen trockene Bedingungen.
"""
from __future__ import annotations

from pathlib import Path
import warnings
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm

from climate_index_framework_3 import (
    AnalysisConfig, OutputPaths, ProjectConfig, area_mean, find_year_file,
    identify_data_variable, kelvin_to_celsius_if_needed, open_dataset_cftime,
    precipitation_to_mm_per_day,
)

PROJECT = ProjectConfig()
ANALYSIS = AnalysisConfig(
    script_number=68, slug="spei",
    index_name="Standardized Precipitation Evapotranspiration Index (SPEI)",
    variable="pr", timescale="daily", value_column="spei",
    value_label="SPEI", unit="standardisierte Einheiten",
    start_year=1955, end_year=2099, rolling_window=10,
)
OUT = OutputPaths.create(PROJECT, ANALYSIS)
TABLE_DIR, FIGURE_DIR = OUT.table_dir, OUT.figure_dir
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

REF_START, REF_END = 1981, 2010
SCALES = (1, 3, 12)
LATITUDE_DEGREES = 40.0
PERIODS = ANALYSIS.periods
LABELS = ANALYSIS.period_labels
NAMES = {
    "pr": ("pr", "precipitation", "precip", "rain"),
    "tas": ("tas", "temperature", "air_temperature"),
    "tasmin": ("tasmin", "tmin", "minimum_temperature"),
    "tasmax": ("tasmax", "tmax", "maximum_temperature"),
}


def variable_config(variable: str) -> AnalysisConfig:
    return AnalysisConfig(
        script_number=68, slug="spei", index_name="SPEI input",
        variable=variable, timescale="daily", value_column=variable,
        value_label=variable, unit="", start_year=ANALYSIS.start_year,
        end_year=ANALYSIS.end_year,
    )


def extraterrestrial_radiation(day_of_year: np.ndarray) -> np.ndarray:
    """FAO-56 extraterrestrial radiation, MJ m-2 day-1, at 40°N."""
    j = np.asarray(day_of_year, dtype=float)
    phi = np.deg2rad(LATITUDE_DEGREES)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    ws = np.arccos(x)
    return (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta)
        + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )


def load_daily_regional(run: str, year: int, variable: str) -> xr.DataArray:
    cfg = variable_config(variable)
    path = find_year_file(PROJECT, cfg, run, year)
    if path is None:
        raise FileNotFoundError(f"Keine {variable}-Datei für {run}, {year}")
    with open_dataset_cftime(path) as ds:
        name = identify_data_variable(ds, NAMES[variable])
        da = ds[name].astype("float64")
        da = da.sel(time=da.time.dt.year == year)
        if variable == "pr":
            da = precipitation_to_mm_per_day(da)
        else:
            da = kelvin_to_celsius_if_needed(da)
        da = area_mean(da).load()
    if da.sizes.get("time", 0) < 360:
        raise ValueError(f"{variable}: nur {da.sizes.get('time', 0)} Tageswerte")
    return da


def load_months(run: str, year: int) -> pd.DataFrame:
    pr = load_daily_regional(run, year, "pr")
    tas = load_daily_regional(run, year, "tas")
    tmin = load_daily_regional(run, year, "tasmin")
    tmax = load_daily_regional(run, year, "tasmax")
    pr, tas, tmin, tmax = xr.align(pr, tas, tmin, tmax, join="inner")
    if pr.sizes.get("time", 0) < 360:
        raise ValueError("Zu wenige gemeinsame Zeitschritte")

    tm = np.asarray(tas.values, float)
    tn = np.asarray(tmin.values, float)
    tx = np.asarray(tmax.values, float)
    ra = extraterrestrial_radiation(pr.time.dt.dayofyear.values)
    # Hargreaves-Samani reference ET; 0.408 converts MJ m-2 to mm water.
    pet = 0.0023 * 0.408 * ra * np.maximum(tm + 17.8, 0.0) * np.sqrt(
        np.maximum(tx - tn, 0.0)
    )
    months = pr.time.dt.month.values.astype(int)
    pvals = np.asarray(pr.values, float)
    rows = []
    for month in range(1, 13):
        mask = months == month
        if np.isfinite(pvals[mask]).sum() < 25 or np.isfinite(pet[mask]).sum() < 25:
            raise ValueError(f"{run}, {year}, Monat {month}: zu wenige Werte")
        p = float(np.nansum(pvals[mask]))
        e = float(np.nansum(pet[mask]))
        rows.append({"run": run, "year": year, "month": month,
                     "precipitation_mm": p, "pet_hargreaves_mm": e,
                     "water_balance_mm": p - e})
    return pd.DataFrame(rows)


def collect_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, errors = [], []
    print("=" * 78)
    print("SCRIPT 68: SPEI-1, SPEI-3 UND SPEI-12")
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
                               "stage": "monthly_water_balance",
                               "error": f"{type(exc).__name__}: {exc}"})
        print(f"  Valid years: {valid}")
    if not rows:
        raise RuntimeError("Keine monatlichen Wasserbilanzwerte berechnet")
    return (pd.DataFrame(rows).sort_values(["run", "year", "month"])
            .reset_index(drop=True),
            pd.DataFrame(errors, columns=["run", "year", "stage", "error"]))


def fit_loglogistic_ub_pwm(values: np.ndarray) -> tuple[float, float, float]:
    """Fit the SPEI generalized-logistic distribution with unbiased PWMs.

    Returns xi (location), alpha (scale), and kappa (shape), matching the
    ``pelglo``/``cdfglo`` parameterization used by the reference R SPEI package.
    """
    x = np.sort(np.asarray(values, dtype=float))
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4 or np.std(x, ddof=1) <= 0:
        raise ValueError("Zu wenige oder konstante Referenzwerte")

    rank = np.arange(1, n + 1, dtype=float)
    b0 = float(np.mean(x))
    b1 = float(np.sum(((rank - 1) / (n - 1)) * x) / n)
    b2 = float(np.sum(
        ((rank - 1) * (rank - 2) / ((n - 1) * (n - 2))) * x
    ) / n)
    l1 = b0
    l2 = 2.0 * b1 - b0
    l3 = 6.0 * b2 - 6.0 * b1 + b0
    if not np.isfinite(l2) or l2 <= 0:
        raise ValueError("Ungültiges zweites L-Moment")
    tau3 = l3 / l2
    kappa = -tau3
    if not np.isfinite(kappa) or abs(kappa) >= 1.0:
        raise ValueError(f"Ungültige GLO-Form: kappa={kappa}")

    if abs(kappa) < 1e-7:
        alpha = l2
        xi = l1
    else:
        g = np.pi * kappa / np.sin(np.pi * kappa)
        alpha = l2 / g
        xi = l1 - (alpha / kappa) * (1.0 - g)
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(xi):
        raise ValueError("Ungültige GLO-Lage oder -Skala")
    return float(xi), float(alpha), float(kappa)


def loglogistic_cdf(values: np.ndarray, xi: float,
                    alpha: float, kappa: float) -> np.ndarray:
    """CDF of the generalized logistic distribution used by SPEI/cdfglo."""
    x = np.asarray(values, dtype=float)
    if abs(kappa) < 1e-7:
        z = np.clip((x - xi) / alpha, -700, 700)
        return 1.0 / (1.0 + np.exp(-z))
    support = 1.0 - kappa * (x - xi) / alpha
    cdf = np.full(x.shape, 1.0 if kappa > 0 else 0.0, dtype=float)
    valid = support > 0
    exponent = np.clip(np.log(support[valid]) / kappa, -700, 700)
    cdf[valid] = 1.0 / (1.0 + np.exp(exponent))
    return cdf


def standardize(acc: pd.Series, years: pd.Series, months: pd.Series,
                scale: int, run: str) -> tuple[pd.Series, list[dict]]:
    result = pd.Series(np.nan, index=acc.index, dtype=float)
    params = []
    for month in range(1, 13):
        ref_mask = months.eq(month) & years.between(REF_START, REF_END) & acc.notna()
        ref = acc.loc[ref_mask].astype(float)
        if len(ref) < 20 or ref.std(ddof=1) <= 0:
            raise ValueError(f"{run}, SPEI-{scale}, Monat {month}: Fit unmöglich")
        xi, alpha, kappa = fit_loglogistic_ub_pwm(ref.values)
        target_mask = months.eq(month) & acc.notna()
        target = acc.loc[target_mask].astype(float)
        cdf = loglogistic_cdf(target.values, xi, alpha, kappa)
        result.loc[target_mask] = norm.ppf(np.clip(cdf, 1e-10, 1 - 1e-10))
        params.append({"run": run, "spei_scale_months": scale,
                       "calendar_month": month, "reference_start": REF_START,
                       "reference_end": REF_END, "distribution": "log-logistic",
                       "fit_method": "unbiased_probability_weighted_moments",
                       "xi_location": xi, "alpha_scale": alpha,
                       "kappa_shape": kappa,
                       "reference_mean_balance_mm": ref.mean(),
                       "reference_std_balance_mm": ref.std(ddof=1)})
    return result, params


def calculate_spei(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, params = [], []
    expected = (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    for run, g in monthly.groupby("run", sort=True):
        g = g.sort_values(["year", "month"]).copy()
        if len(g) != expected:
            raise ValueError(f"{run}: {len(g)} statt {expected} Monate")
        for scale in SCALES:
            col = f"water_balance_{scale}month_mm"
            g[col] = g.water_balance_mm.rolling(scale, min_periods=scale).sum()
            g[f"spei_{scale}"], fitted = standardize(
                g[col], g.year, g.month, scale, run)
            params.extend(fitted)
        frames.append(g)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def longest_run(values: np.ndarray) -> int:
    values = np.asarray(values, bool)
    if not values.any():
        return 0
    changes = np.diff(np.r_[False, values, False].astype(np.int8))
    return int(np.max(np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)))


def annual_summary(spei: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, year), g in spei.groupby(["run", "year"], sort=True):
        row = {"run": run, "year": int(year)}
        for scale in SCALES:
            v = g[f"spei_{scale}"].dropna()
            row[f"spei_{scale}_annual_mean"] = v.mean()
            row[f"spei_{scale}_annual_min"] = v.min()
            row[f"spei_{scale}_drought_months_le_minus1"] = int((v <= -1).sum())
            row[f"spei_{scale}_severe_months_le_minus1_5"] = int((v <= -1.5).sum())
            row[f"spei_{scale}_extreme_months_le_minus2"] = int((v <= -2).sum())
            row[f"spei_{scale}_longest_drought_spell_months"] = longest_run(
                g[f"spei_{scale}"].notna().values & (g[f"spei_{scale}"].values <= -1))
        rows.append(row)
    return pd.DataFrame(rows)


def period_tables(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for run, g in annual.groupby("run"):
        for period, (start, end) in PERIODS.items():
            p = g[g.year.between(start, end)]
            row = {"run": run, "period": period, "start_year": start, "end_year": end}
            for scale in SCALES:
                for metric in ("annual_mean", "annual_min", "drought_months_le_minus1",
                               "severe_months_le_minus1_5", "extreme_months_le_minus2",
                               "longest_drought_spell_months"):
                    row[f"spei_{scale}_mean_{metric}"] = p[f"spei_{scale}_{metric}"].mean()
            rows.append(row)
    by_run = pd.DataFrame(rows)
    ensemble_rows = []
    for period, g in by_run.groupby("period", sort=False):
        row = {"period": period}
        for scale in SCALES:
            c = f"spei_{scale}_mean_drought_months_le_minus1"
            row[f"spei_{scale}_ensemble_mean_drought_months"] = g[c].mean()
            row[f"spei_{scale}_ensemble_median_drought_months"] = g[c].median()
            row[f"spei_{scale}_ensemble_p10_drought_months"] = g[c].quantile(.1)
            row[f"spei_{scale}_ensemble_p90_drought_months"] = g[c].quantile(.9)
        ensemble_rows.append(row)
    return by_run, pd.DataFrame(ensemble_rows)


def reference_diagnostics(spei: pd.DataFrame) -> pd.DataFrame:
    """Verify that 1981-2010 is approximately N(0, 1) after fitting."""
    rows = []
    reference = spei[spei.year.between(REF_START, REF_END)]
    for scale in SCALES:
        values = reference[f"spei_{scale}"].dropna()
        rows.append({
            "spei_scale_months": scale,
            "n_reference_values": len(values),
            "reference_mean": values.mean(),
            "reference_std": values.std(ddof=1),
            "reference_median": values.median(),
            "reference_fraction_le_minus1": (values <= -1).mean(),
            "reference_drought_months_per_year": 12 * (values <= -1).mean(),
        })
    diagnostics = pd.DataFrame(rows)
    failed = diagnostics[
        diagnostics.reference_mean.abs().gt(.10)
        | ~diagnostics.reference_std.between(.85, 1.15)
        | ~diagnostics.reference_drought_months_per_year.between(1.2, 2.6)
    ]
    if not failed.empty:
        raise RuntimeError(
            "SPEI-Referenzstandardisierung fehlgeschlagen:\n"
            + failed.to_string(index=False)
        )
    return diagnostics


def make_figures(spei: pd.DataFrame, annual: pd.DataFrame,
                 by_run: pd.DataFrame, ensemble: pd.DataFrame) -> list[Path]:
    paths = []
    colors = {1: "#d95f02", 3: "#7570b3", 12: "#1b9e77"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, scale in zip(axes, SCALES):
        s = spei.groupby(["year", "month"])[f"spei_{scale}"].mean().reset_index()
        s["date"] = pd.to_datetime(dict(year=s.year, month=s.month, day=1))
        s["smooth"] = s[f"spei_{scale}"].rolling(120, min_periods=120).mean()
        ax.plot(s.date, s.smooth, color=colors[scale], lw=2)
        ax.axhline(0, color="black", lw=.8); ax.axhline(-1, color="firebrick", ls="--", lw=.8)
        ax.set_ylabel(f"SPEI-{scale}"); ax.grid(alpha=.25)
    axes[0].set_title("SPEI ensemble mean – 10-year rolling mean")
    fig.tight_layout(); p = FIGURE_DIR / "68_spei_monthly_timeseries.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 6))
    for scale in SCALES:
        s = annual.groupby("year")[f"spei_{scale}_drought_months_le_minus1"].mean()
        ax.plot(s.index, s.rolling(10, min_periods=10).mean(), label=f"SPEI-{scale}",
                color=colors[scale], lw=2)
    ax.set(title="Annual drought months (SPEI <= -1), 10-year rolling mean",
           xlabel="Year", ylabel="Drought months/year")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    p = FIGURE_DIR / "68_spei_annual_drought_months.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    order = list(PERIODS)
    for ax, scale in zip(axes, SCALES):
        data = [by_run.loc[by_run.period.eq(period),
                f"spei_{scale}_mean_drought_months_le_minus1"].values for period in order]
        ax.boxplot(data, tick_labels=[LABELS[x].replace("\n", " ") for x in order])
        ax.set_title(f"SPEI-{scale}"); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Drought months/year")
    fig.suptitle("SPEI drought months by period and ensemble member")
    fig.tight_layout(); p = FIGURE_DIR / "68_spei_period_boxplots.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(10, 6)); x = np.arange(len(ensemble)); width = .24
    for i, scale in enumerate(SCALES):
        ax.bar(x + (i - 1) * width, ensemble[f"spei_{scale}_ensemble_mean_drought_months"],
               width, label=f"SPEI-{scale}", color=colors[scale])
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in ensemble.period], rotation=15)
    ax.set_ylabel("Drought months/year"); ax.set_title("Mean SPEI drought frequency")
    ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
    p = FIGURE_DIR / "68_spei_period_change.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def make_pdf(ensemble: pd.DataFrame, paths: list[Path]) -> Path:
    pdf_path = FIGURE_DIR / "68_Key_findings_spei.pdf"
    ref = ensemble.loc[ensemble.period.eq("reference_1981_2010")].iloc[0]
    far = ensemble.loc[ensemble.period.eq("far_2070_2099")].iloc[0]
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.06, .92, "Key findings: SPEI", fontsize=20, weight="bold")
        fig.text(.06, .85, "Standardized Precipitation Evapotranspiration Index for Sardinia",
                 fontsize=13)
        statement = (
            "Kernaussage: Dürremonate (SPEI <= -1) verändern sich von "
            f"{ref.spei_1_ensemble_mean_drought_months:.1f}/{ref.spei_3_ensemble_mean_drought_months:.1f}/"
            f"{ref.spei_12_ensemble_mean_drought_months:.1f} Monaten/Jahr in 1981-2010 auf "
            f"{far.spei_1_ensemble_mean_drought_months:.1f}/{far.spei_3_ensemble_mean_drought_months:.1f}/"
            f"{far.spei_12_ensemble_mean_drought_months:.1f} in 2070-2099 (SPEI-1/-3/-12).")
        fig.text(.06, .75, statement, fontsize=12.5, weight="bold", wrap=True)
        notes = ["SPEI combines precipitation supply and atmospheric evaporative demand.",
                 "PET: Hargreaves-Samani, daily tas/tasmin/tasmax, representative latitude 40°N.",
                 "Reference distribution: generalized logistic with unbiased PWMs, 1981-2010.",
                 "Drought thresholds: <= -1 moderate, <= -1.5 severe, <= -2 extreme.",
                 "Regional area-weighted index for all 26 ensemble members."]
        y = .62
        for note in notes:
            fig.text(.08, y, f"• {note}", fontsize=11); y -= .06
        rows = [[LABELS[r.period].replace("\n", " "),
                 f"{r.spei_1_ensemble_mean_drought_months:.2f}",
                 f"{r.spei_3_ensemble_mean_drought_months:.2f}",
                 f"{r.spei_12_ensemble_mean_drought_months:.2f}"]
                for _, r in ensemble.iterrows()]
        plt.table(cellText=rows, colLabels=["Period", "SPEI-1", "SPEI-3", "SPEI-12"],
                  cellLoc="center", bbox=[.06, .08, .88, .20])
        plt.axis("off"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        for path in paths:
            image = plt.imread(path); fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([.03, .04, .94, .92]); ax.imshow(image); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return pdf_path


def main() -> None:
    monthly, errors = collect_monthly()
    spei, parameters = calculate_spei(monthly)
    diagnostics = reference_diagnostics(spei)
    annual = annual_summary(spei)
    by_run, ensemble = period_tables(annual)
    errors.to_csv(TABLE_DIR / "68_processing_errors.csv", index=False)
    monthly.to_csv(TABLE_DIR / "68_spei_monthly_water_balance.csv", index=False)
    spei.to_csv(TABLE_DIR / "68_spei_monthly_by_run.csv", index=False)
    parameters.to_csv(TABLE_DIR / "68_spei_loglogistic_parameters.csv", index=False)
    diagnostics.to_csv(TABLE_DIR / "68_spei_reference_diagnostics.csv", index=False)
    annual.to_csv(TABLE_DIR / "68_spei_annual_by_run.csv", index=False)
    by_run.to_csv(TABLE_DIR / "68_spei_period_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "68_spei_period_ensemble_summary.csv", index=False)
    expected_monthly = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1) * 12
    expected_annual = len(ANALYSIS.runs) * (ANALYSIS.end_year - ANALYSIS.start_year + 1)
    print("\nValidation:")
    print(f"  monthly_records: {len(spei)} (expected {expected_monthly})")
    print(f"  annual_records: {len(annual)} (expected {expected_annual})")
    print(f"  runs_with_data: {spei.run.nunique()}")
    print(f"  processing_errors: {len(errors)}")
    print("\nReference standardization diagnostics:")
    print(diagnostics.to_string(index=False))
    if len(spei) != expected_monthly or len(annual) != expected_annual or len(errors):
        raise RuntimeError("Validierung fehlgeschlagen; 68_processing_errors.csv prüfen")
    paths = make_figures(spei, annual, by_run, ensemble)
    pdf = make_pdf(ensemble, paths)
    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("68_*.csv")): print(f"  {path}")
    print("\nCreated figures:")
    for path in paths: print(f"  {path}")
    print(f"\nCreated key-findings PDF:\n  {pdf}")
    cols = ["period"] + [f"spei_{s}_ensemble_mean_drought_months" for s in SCALES]
    print("\nSPEI PERIODENÜBERSICHT – Dürremonate/Jahr mit SPEI <= -1")
    print(ensemble[cols].to_string(index=False))
    print("\nSkript 68 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
