#!/usr/bin/env python3
"""Skript 70: Mehrjährige Dürresequenzen und klimatischer Speicherstress.

Hydrologisches Jahr für Sardinien: Oktober bis September, bezeichnet nach
dem Kalenderjahr, in dem es endet. Hauptdefinition eines Dürrejahres:
SPEI-12 im September <= -1. Drei oder mehr aufeinanderfolgende Dürrejahre
werden als klimatische Speicherstress-Episode klassifiziert.

WICHTIG: Das Skript weist klimatische Stresspotenziale aus. Ohne beobachtete
Zuflüsse, Entnahmen, Anfangsfüllstände und Speicherkennlinien darf daraus
nicht unmittelbar abgeleitet werden, dass ein Reservoir tatsächlich leer ist.

Literaturgrundlage:
- WMO & GWP (2016): Handbook of Drought Indicators and Indices, WMO-No. 1173.
  https://www.droughtmanagement.info/literature/GWP_Handbook_of_Drought_Indicators_and_Indices_2016.pdf
- Pascale et al. (2025): Widespread Multi-Year Droughts in Italy:
  Identification and Causes of Development. International Journal of
  Climatology. https://doi.org/10.1002/joc.8827
- Piras et al. (2022): Climate Change Impacts on the Water Resources and
  Vegetation Dynamics of a Forested Sardinian Basin. Water 14, 3078.
  https://doi.org/10.3390/w14193078
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
SPI_PATH = ROOT / "7_tables/66_spi/66_spi_monthly_by_run.csv"
SPEI_PATH = ROOT / "7_tables/68_spei/68_spei_monthly_by_run.csv"
TABLE_DIR = ROOT / "7_tables/70_multiyear_drought_storage_stress"
FIGURE_DIR = ROOT / "6_figures/70_multiyear_drought_storage_stress"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MIN_CONSECUTIVE_YEARS = 3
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
DEFINITIONS = {
    "primary_spei12_sep_le_minus1": "SPEI-12 Sep <= -1",
    "spi12_sep_le_minus1": "SPI-12 Sep <= -1",
    "severe_spei12_sep_le_minus1_5": "SPEI-12 Sep <= -1.5",
    "persistent_6months_spei12_le_minus1": ">= 6 SPEI-12 drought months",
    "compound_spi12_and_spei12_le_minus1": "SPI-12 & SPEI-12 Sep <= -1",
}
PRIMARY = "primary_spei12_sep_le_minus1"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not SPI_PATH.exists():
        raise FileNotFoundError(f"SPI-Tabelle fehlt: {SPI_PATH}")
    if not SPEI_PATH.exists():
        raise FileNotFoundError(f"SPEI-Tabelle fehlt: {SPEI_PATH}")
    spi = pd.read_csv(SPI_PATH, usecols=["run", "year", "month", "spi_12"])
    spei = pd.read_csv(SPEI_PATH, usecols=["run", "year", "month", "spei_12"])
    expected = 26 * 145 * 12
    for name, data in (("SPI", spi), ("SPEI", spei)):
        if len(data) != expected:
            raise ValueError(f"{name}: {len(data)} statt {expected} Monatszeilen")
        if data.duplicated(["run", "year", "month"]).any():
            raise ValueError(f"{name}: doppelte run-year-month-Zeilen")
    merged = spi.merge(spei, on=["run", "year", "month"], how="inner",
                       validate="one_to_one")
    if len(merged) != expected:
        raise ValueError("SPI und SPEI konnten nicht vollständig verbunden werden")
    return merged.sort_values(["run", "year", "month"]), pd.DataFrame()


def classify_water_years(monthly: pd.DataFrame) -> pd.DataFrame:
    data = monthly.copy()
    data["water_year"] = np.where(data.month >= 10, data.year + 1, data.year)
    rows = []
    for (run, water_year), g in data.groupby(["run", "water_year"], sort=True):
        # Only complete October-September years are eligible.
        if len(g) != 12 or set(g.month) != set(range(1, 13)):
            continue
        september = g[g.month.eq(9)]
        if len(september) != 1:
            continue
        spi_sep = float(september.spi_12.iloc[0])
        spei_sep = float(september.spei_12.iloc[0])
        spei_drought_months = int((g.spei_12 <= -1).sum())
        rows.append({
            "run": run, "water_year": int(water_year),
            "water_year_start": int(water_year) - 1,
            "water_year_end": int(water_year),
            "spi12_september": spi_sep, "spei12_september": spei_sep,
            "spei12_drought_months_in_water_year": spei_drought_months,
            "primary_spei12_sep_le_minus1": bool(spei_sep <= -1),
            "spi12_sep_le_minus1": bool(spi_sep <= -1),
            "severe_spei12_sep_le_minus1_5": bool(spei_sep <= -1.5),
            "persistent_6months_spei12_le_minus1": bool(spei_drought_months >= 6),
            "compound_spi12_and_spei12_le_minus1": bool(
                spi_sep <= -1 and spei_sep <= -1),
        })
    result = pd.DataFrame(rows).sort_values(["run", "water_year"])
    if result.empty:
        raise RuntimeError("Keine vollständigen hydrologischen Jahre klassifiziert")
    for definition in DEFINITIONS:
        result[f"{definition}_three_year_window"] = (
            result.groupby("run")[definition]
            .rolling(MIN_CONSECUTIVE_YEARS, min_periods=MIN_CONSECUTIVE_YEARS)
            .sum().reset_index(level=0, drop=True).eq(MIN_CONSECUTIVE_YEARS)
        )
    return result.reset_index(drop=True)


def detect_events(classified: pd.DataFrame) -> pd.DataFrame:
    events = []
    for definition, label in DEFINITIONS.items():
        for run, g in classified.groupby("run", sort=True):
            g = g.sort_values("water_year")
            years = g.water_year.to_numpy(int)
            dry = g[definition].to_numpy(bool)
            padded = np.r_[False, dry, False]
            changes = np.diff(padded.astype(np.int8))
            for start_i, end_i in zip(np.flatnonzero(changes == 1),
                                      np.flatnonzero(changes == -1)):
                duration = int(end_i - start_i)
                if duration < MIN_CONSECUTIVE_YEARS:
                    continue
                segment = g.iloc[start_i:end_i]
                events.append({
                    "definition": definition, "definition_label": label,
                    "run": run, "start_water_year": int(years[start_i]),
                    "end_water_year": int(years[end_i - 1]),
                    "duration_years": duration,
                    "mean_spei12_september": segment.spei12_september.mean(),
                    "minimum_spei12_september": segment.spei12_september.min(),
                    "mean_spi12_september": segment.spi12_september.mean(),
                    "minimum_spi12_september": segment.spi12_september.min(),
                })
    return pd.DataFrame(events, columns=[
        "definition", "definition_label", "run", "start_water_year",
        "end_water_year", "duration_years", "mean_spei12_september",
        "minimum_spei12_september", "mean_spi12_september",
        "minimum_spi12_september",
    ])


def period_for_year(year: int) -> str | None:
    for period, (start, end) in PERIODS.items():
        if start <= year <= end:
            return period
    return None


def period_summaries(classified: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for definition, label in DEFINITIONS.items():
        window_col = f"{definition}_three_year_window"
        for run, g in classified.groupby("run", sort=True):
            for period, (start, end) in PERIODS.items():
                p = g[g.water_year.between(start, end)]
                eligible = p[p.water_year >= start + MIN_CONSECUTIVE_YEARS - 1]
                rows.append({
                    "definition": definition, "definition_label": label,
                    "run": run, "period": period, "start_year": start,
                    "end_year": end, "n_water_years": len(p),
                    "n_drought_years": int(p[definition].sum()),
                    "fraction_drought_years": p[definition].mean(),
                    "n_eligible_three_year_windows": len(eligible),
                    "n_three_year_drought_windows": int(eligible[window_col].sum()),
                    "fraction_three_year_drought_windows": eligible[window_col].mean(),
                    "any_three_year_drought_window": bool(eligible[window_col].any()),
                })
    by_run = pd.DataFrame(rows)
    ensemble_rows = []
    for (definition, period), g in by_run.groupby(["definition", "period"], sort=False):
        ensemble_rows.append({
            "definition": definition,
            "definition_label": DEFINITIONS[definition], "period": period,
            "ensemble_mean_fraction_drought_years": g.fraction_drought_years.mean(),
            "ensemble_mean_drought_years_per_period": g.n_drought_years.mean(),
            "ensemble_mean_fraction_three_year_windows":
                g.fraction_three_year_drought_windows.mean(),
            "ensemble_median_fraction_three_year_windows":
                g.fraction_three_year_drought_windows.median(),
            "ensemble_p10_fraction_three_year_windows":
                g.fraction_three_year_drought_windows.quantile(.1),
            "ensemble_p90_fraction_three_year_windows":
                g.fraction_three_year_drought_windows.quantile(.9),
            "fraction_runs_with_any_three_year_sequence":
                g.any_three_year_drought_window.mean(),
        })
    return by_run, pd.DataFrame(ensemble_rows)


def annual_ensemble_timeseries(classified: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for definition, label in DEFINITIONS.items():
        window_col = f"{definition}_three_year_window"
        for year, g in classified.groupby("water_year", sort=True):
            rows.append({
                "definition": definition, "definition_label": label,
                "water_year": int(year), "n_runs": g.run.nunique(),
                "fraction_runs_drought_year": g[definition].mean(),
                "fraction_runs_in_three_year_sequence": g[window_col].mean(),
            })
    return pd.DataFrame(rows)


def make_figures(classified: pd.DataFrame, events: pd.DataFrame,
                 summary: pd.DataFrame, timeseries: pd.DataFrame) -> list[Path]:
    paths = []
    primary = timeseries[timeseries.definition.eq(PRIMARY)].copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(primary.water_year, primary.fraction_runs_drought_year * 100,
            label="Drought year", color="#d95f02", lw=1.8)
    ax.plot(primary.water_year, primary.fraction_runs_in_three_year_sequence * 100,
            label=">=3 consecutive drought years", color="#7b3294", lw=2.2)
    ax.set(title="Ensemble members affected by drought years and 3-year sequences",
           xlabel="Hydrological year (ending in September)", ylabel="Ensemble members (%)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    p = FIGURE_DIR / "70_multiyear_drought_timeseries.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    s = summary[summary.definition.eq(PRIMARY)].copy()
    order = list(PERIODS); s["order"] = s.period.map({p: i for i, p in enumerate(order)})
    s = s.sort_values("order")
    fig, ax = plt.subplots(figsize=(10, 6)); x = np.arange(len(s))
    ax.bar(x, s.fraction_runs_with_any_three_year_sequence * 100, color="#7b3294")
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in s.period], rotation=15)
    ax.set(title="Runs with at least one 3-year drought sequence",
           ylabel="Ensemble members (%)")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    p = FIGURE_DIR / "70_three_year_sequence_probability.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    sens = summary.copy(); fig, ax = plt.subplots(figsize=(12, 6))
    width = .15; x = np.arange(len(order))
    for i, (definition, label) in enumerate(DEFINITIONS.items()):
        g = sens[sens.definition.eq(definition)].set_index("period").reindex(order)
        ax.bar(x + (i - 2) * width,
               g.ensemble_mean_fraction_three_year_windows * 100,
               width, label=label)
    ax.set_xticks(x, [LABELS[p].replace("\n", " ") for p in order], rotation=15)
    ax.set(title="Sensitivity of 3-year drought-window frequency",
           ylabel="Three-year windows classified as drought (%)")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    p = FIGURE_DIR / "70_definition_sensitivity.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)

    primary_events = events[events.definition.eq(PRIMARY)]
    fig, ax = plt.subplots(figsize=(10, 6))
    if primary_events.empty:
        ax.text(.5, .5, "No >=3-year events", ha="center", va="center", fontsize=16)
    else:
        data = []
        labels = []
        for period, (start, end) in PERIODS.items():
            values = primary_events.loc[
                primary_events.end_water_year.between(start, end), "duration_years"].values
            data.append(values if len(values) else np.array([np.nan])); labels.append(LABELS[period])
        ax.boxplot(data, tick_labels=[x.replace("\n", " ") for x in labels])
    ax.set(title="Duration of multi-year drought episodes",
           ylabel="Consecutive drought years")
    ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    p = FIGURE_DIR / "70_event_duration.png"
    fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def make_pdf(summary: pd.DataFrame, events: pd.DataFrame,
             paths: list[Path]) -> Path:
    pdf_path = FIGURE_DIR / "70_Key_findings_multiyear_drought.pdf"
    s = summary[summary.definition.eq(PRIMARY)].set_index("period")
    ref = 100 * s.loc["reference_1981_2010", "fraction_runs_with_any_three_year_sequence"]
    far = 100 * s.loc["far_2070_2099", "fraction_runs_with_any_three_year_sequence"]
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.06, .92, "Key findings: Multi-year drought and storage stress",
                 fontsize=19, weight="bold")
        fig.text(.06, .84,
                 f"Runs with at least one >=3-year drought sequence: {ref:.0f}% in "
                 f"1981-2010 versus {far:.0f}% in 2070-2099.",
                 fontsize=13, weight="bold")
        notes = [
            "Hydrological year: October-September, labelled by its ending year.",
            "Primary drought year: September SPEI-12 <= -1.",
            "Storage-stress episode: at least three consecutive drought years.",
            "Sensitivity tests include SPI, severe SPEI, persistence and compound drought.",
            "This is a climatic risk proxy, not a physical reservoir-emptying model.",
        ]
        y = .72
        for note in notes:
            fig.text(.08, y, f"• {note}", fontsize=11.5); y -= .065
        rows = []
        for period in PERIODS:
            r = s.loc[period]
            rows.append([LABELS[period].replace("\n", " "),
                         f"{100*r.ensemble_mean_fraction_drought_years:.1f}%",
                         f"{100*r.ensemble_mean_fraction_three_year_windows:.1f}%",
                         f"{100*r.fraction_runs_with_any_three_year_sequence:.1f}%"])
        plt.table(cellText=rows,
                  colLabels=["Period", "Drought years", "3-year windows", "Runs with event"],
                  cellLoc="center", bbox=[.06, .09, .88, .24])
        plt.axis("off"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        for path in paths:
            image = plt.imread(path); fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([.03, .04, .94, .92]); ax.imshow(image); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return pdf_path


def main() -> None:
    monthly, errors = load_inputs()
    classified = classify_water_years(monthly)
    events = detect_events(classified)
    by_run, ensemble = period_summaries(classified)
    timeseries = annual_ensemble_timeseries(classified)
    errors.to_csv(TABLE_DIR / "70_processing_errors.csv", index=False)
    classified.to_csv(TABLE_DIR / "70_drought_year_classification.csv", index=False)
    events.to_csv(TABLE_DIR / "70_multiyear_drought_events.csv", index=False)
    by_run.to_csv(TABLE_DIR / "70_period_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "70_period_ensemble_summary.csv", index=False)
    timeseries.to_csv(TABLE_DIR / "70_annual_ensemble_timeseries.csv", index=False)

    print("=" * 78)
    print("SCRIPT 70: MULTI-YEAR DROUGHT AND CLIMATIC STORAGE STRESS")
    print("=" * 78)
    print("\nValidation:")
    print(f"  monthly_input_records: {len(monthly)}")
    print(f"  runs: {classified.run.nunique()}")
    print(f"  complete_water_years: {len(classified)}")
    print(f"  water_year_range: {classified.water_year.min()}-{classified.water_year.max()}")
    print(f"  multiyear_events_all_definitions: {len(events)}")
    print(f"  processing_errors: {len(errors)}")
    if classified.run.nunique() != 26 or len(monthly) != 26 * 145 * 12:
        raise RuntimeError("Eingangsvalidierung fehlgeschlagen")
    paths = make_figures(classified, events, ensemble, timeseries)
    pdf = make_pdf(ensemble, events, paths)
    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("70_*.csv")): print(f"  {path}")
    print("\nCreated figures:")
    for path in paths: print(f"  {path}")
    print(f"\nCreated key-findings PDF:\n  {pdf}")
    columns = ["period", "ensemble_mean_fraction_drought_years",
               "ensemble_mean_fraction_three_year_windows",
               "fraction_runs_with_any_three_year_sequence"]
    print("\nPRIMARY DEFINITION: SPEI-12 SEPTEMBER <= -1")
    print(ensemble[ensemble.definition.eq(PRIMARY)][columns].to_string(index=False))
    print("\nSkript 70 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
