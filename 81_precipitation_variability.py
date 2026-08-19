#!/usr/bin/env python3
"""
Script 81: Precipitation variability and concentration in Sardinian
agricultural regions.

The analysis separates two complementary dimensions:

1. Within-year concentration: how strongly annual wet-day precipitation is
   concentrated in a few very wet days.
2. Between-year variability: how strongly annual precipitation and wet-day
   frequency fluctuate from year to year within each analysis period.

Agricultural regions and grid-cell weights are taken unchanged from Script 78.
"""

from __future__ import annotations

import os
import warnings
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
    ROOT
    / "7_tables"
    / "78_agricultural_recharge_potential"
    / "78_agricultural_cell_area_weights.csv"
)

FIG_DIR = OUTPUT_ROOT / "6_figures" / "81_precipitation_variability"
TABLE_DIR = OUTPUT_ROOT / "7_tables" / "81_precipitation_variability"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [f"kb{chr(code)}" for code in range(ord("a"), ord("z") + 1)]
YEARS = list(range(1981, 2100))
REFERENCE_YEARS = list(range(1981, 2011))

REGION_ORDER = [
    "Nurra",
    "Campidano di Oristano-lower Tirso",
    "Southern-Middle Campidano",
    "Gallura-Olbia",
    "Sulcis",
    "Nuoro-central interior",
    "Coghinas-Anglona",
    "Siniscola-Cedrino",
    "Muravera-Sarrabus",
]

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

PERIOD_ORDER = list(PERIODS)

RISK_CMAP = LinearSegmentedColormap.from_list(
    "risk_blue_red", ["#2166AC", "#67A9CF", "#F4A582", "#B2182B"]
)
WET_CMAP = RISK_CMAP.reversed()

REGION_COLORS = dict(zip(REGION_ORDER, plt.get_cmap("tab10").colors[:9]))

ANNUAL_METRICS = [
    "annual_wet_day_precipitation_mm",
    "wet_day_count",
    "sdii_mm_per_wet_day",
    "rx1day_mm",
    "top5_wettest_days_share_pct",
    "top10_wettest_days_share_pct",
    "n50_wettest_days",
    "r95ptot_share_pct",
    "r99ptot_share_pct",
]


def locate_daily_file(run: str, year: int) -> Path:
    folder = DATA_ROOT / run / "pr" / "daily"
    candidates = [
        folder / f"pr_{run}_{year}_daily.nc",
        folder / f"{year}.nc",
        folder / f"pr_{year}.nc",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(folder.glob(f"*{year}*.nc"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"No unique daily precipitation file for {run}, {year}: {folder}"
    )


def open_precipitation(run: str, year: int) -> np.ndarray:
    path = locate_daily_file(run, year)
    # Die Zeitkoordinate wird für diese tagesweise Auswertung nicht benötigt.
    # Ohne Zeitdekodierung funktioniert das Einlesen sowohl mit älteren als
    # auch mit aktuellen xarray-Versionen zuverlässig.
    with xr.open_dataset(path, decode_times=False) as ds:
        if "pr" in ds.data_vars:
            da = ds["pr"]
        else:
            numeric = [
                name
                for name, item in ds.data_vars.items()
                if "time" in item.dims and np.issubdtype(item.dtype, np.number)
            ]
            if len(numeric) != 1:
                raise ValueError(f"Cannot identify precipitation variable in {path}")
            da = ds[numeric[0]]

        spatial_dims = [dim for dim in da.dims if dim != "time"]
        if len(spatial_dims) != 2:
            raise ValueError(f"Expected time plus two spatial dimensions in {path}")
        da = da.transpose("time", *spatial_dims)
        values = np.asarray(da.values, dtype=float)
        units = str(da.attrs.get("units", "")).lower().replace(" ", "")

    if "s-1" in units or "/s" in units:
        values *= 86400.0
    values[np.isfinite(values) & (values < 0)] = 0.0
    return values


def period_for_year(year: int) -> str | None:
    for name, (start, end) in PERIODS.items():
        if start <= year <= end:
            return name
    return None


def weighted_daily_mean(cells: np.ndarray, weights: np.ndarray) -> np.ndarray:
    valid = np.isfinite(cells)
    numerator = np.nansum(cells * weights[None, :], axis=1)
    denominator = np.sum(valid * weights[None, :], axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(cells.shape[0], np.nan),
        where=denominator > 0,
    )


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights)
    if not valid.any() or weights[valid].sum() <= 0:
        return np.nan
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))


def minimum_days_for_share(values: np.ndarray, target_fraction: float = 0.5) -> float:
    wet = values[np.isfinite(values) & (values >= 1.0)]
    if wet.size == 0 or wet.sum() <= 0:
        return np.nan
    ranked = np.sort(wet)[::-1]
    return float(np.searchsorted(np.cumsum(ranked), target_fraction * ranked.sum()) + 1)


def top_n_share(values: np.ndarray, n: int) -> float:
    wet = values[np.isfinite(values) & (values >= 1.0)]
    if wet.size == 0 or wet.sum() <= 0:
        return np.nan
    return float(np.sort(wet)[::-1][:n].sum() / wet.sum() * 100.0)


def load_weights() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    weights = pd.read_csv(WEIGHTS_FILE)
    required = {
        "region",
        "grid_i",
        "grid_j",
        "agricultural_area_weight",
    }
    missing = required.difference(weights.columns)
    if missing:
        raise ValueError(f"Missing columns in Script-78 weights: {sorted(missing)}")

    weights = weights[weights["region"].isin(REGION_ORDER)].copy()
    weights["grid_i"] = weights["grid_i"].astype(int)
    weights["grid_j"] = weights["grid_j"].astype(int)
    grouped = {}
    for region in REGION_ORDER:
        part = weights.loc[weights["region"] == region].copy()
        if part.empty:
            raise ValueError(f"No agricultural cells found for {region}")
        total = part["agricultural_area_weight"].sum()
        if total <= 0:
            raise ValueError(f"Invalid agricultural weights for {region}")
        part["analysis_weight"] = part["agricultural_area_weight"] / total
        grouped[region] = part
    return weights, grouped


def extract_region_cells(
    full_grid: np.ndarray, region_weights: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    ii = region_weights["grid_i"].to_numpy(dtype=int)
    jj = region_weights["grid_j"].to_numpy(dtype=int)
    if ii.max() >= full_grid.shape[1] or jj.max() >= full_grid.shape[2]:
        raise IndexError(
            f"Agricultural grid index exceeds precipitation grid {full_grid.shape[1:]}"
        )
    cells = full_grid[:, ii, jj]
    weights = region_weights["analysis_weight"].to_numpy(dtype=float)
    return cells, weights


def reference_thresholds(
    reference_grids: dict[int, np.ndarray], grouped_weights: dict[str, pd.DataFrame]
) -> dict[str, dict[str, np.ndarray | float]]:
    thresholds = {}
    for region in REGION_ORDER:
        arrays = []
        weights = None
        for year in REFERENCE_YEARS:
            cells, weights = extract_region_cells(reference_grids[year], grouped_weights[region])
            arrays.append(cells)
        stacked = np.concatenate(arrays, axis=0)
        wet = np.where(stacked >= 1.0, stacked, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r95 = np.nanpercentile(wet, 95, axis=0)
            r99 = np.nanpercentile(wet, 99, axis=0)
        assert weights is not None
        thresholds[region] = {
            "r95_cells": r95,
            "r99_cells": r99,
            "r95_region_weighted_mm": weighted_mean(r95, weights),
            "r99_region_weighted_mm": weighted_mean(r99, weights),
        }
    return thresholds


def annual_metrics(
    run: str,
    year: int,
    region: str,
    grid: np.ndarray,
    region_weights: pd.DataFrame,
    threshold: dict[str, np.ndarray | float],
) -> dict[str, float | int | str]:
    cells, weights = extract_region_cells(grid, region_weights)
    regional_daily = weighted_daily_mean(cells, weights)
    regional_wet = regional_daily[np.isfinite(regional_daily) & (regional_daily >= 1.0)]

    cell_wet_total = np.nansum(np.where(cells >= 1.0, cells, 0.0), axis=0)
    annual_total = weighted_mean(cell_wet_total, weights)
    wet_day_count = int(regional_wet.size)

    r95_cells = np.asarray(threshold["r95_cells"], dtype=float)
    r99_cells = np.asarray(threshold["r99_cells"], dtype=float)
    r95_amount = np.nansum(np.where(cells > r95_cells[None, :], cells, 0.0), axis=0)
    r99_amount = np.nansum(np.where(cells > r99_cells[None, :], cells, 0.0), axis=0)
    r95_total = weighted_mean(r95_amount, weights)
    r99_total = weighted_mean(r99_amount, weights)

    return {
        "run": run,
        "region": region,
        "year": year,
        "period": period_for_year(year),
        "annual_wet_day_precipitation_mm": annual_total,
        "wet_day_count": wet_day_count,
        "sdii_mm_per_wet_day": (
            float(regional_wet.sum() / wet_day_count) if wet_day_count else np.nan
        ),
        "rx1day_mm": float(np.nanmax(regional_daily)),
        "top5_wettest_days_share_pct": top_n_share(regional_daily, 5),
        "top10_wettest_days_share_pct": top_n_share(regional_daily, 10),
        "n50_wettest_days": minimum_days_for_share(regional_daily, 0.5),
        "r95ptot_share_pct": (
            float(r95_total / annual_total * 100.0) if annual_total > 0 else np.nan
        ),
        "r99ptot_share_pct": (
            float(r99_total / annual_total * 100.0) if annual_total > 0 else np.nan
        ),
    }


def interannual_cv(series: pd.Series) -> float:
    values = series.dropna().to_numpy(dtype=float)
    if values.size < 2 or np.mean(values) == 0:
        return np.nan
    return float(np.std(values, ddof=1) / np.mean(values) * 100.0)


def build_period_tables(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = ["run", "region", "period"]
    period_by_run = annual.groupby(groups, observed=True)[ANNUAL_METRICS].mean().reset_index()
    counts = annual.groupby(groups, observed=True).size().rename("n_years").reset_index()
    cv_pr = (
        annual.groupby(groups, observed=True)["annual_wet_day_precipitation_mm"]
        .apply(interannual_cv)
        .rename("interannual_cv_annual_wet_day_precipitation_pct")
        .reset_index()
    )
    cv_wet = (
        annual.groupby(groups, observed=True)["wet_day_count"]
        .apply(interannual_cv)
        .rename("interannual_cv_wet_day_count_pct")
        .reset_index()
    )
    period_by_run = period_by_run.merge(counts, on=groups).merge(cv_pr, on=groups).merge(cv_wet, on=groups)

    metrics = ANNUAL_METRICS + [
        "interannual_cv_annual_wet_day_precipitation_pct",
        "interannual_cv_wet_day_count_pct",
    ]
    records = []
    for (region, period), part in period_by_run.groupby(["region", "period"], observed=True):
        row = {"region": region, "period": period, "n_runs": part["run"].nunique()}
        for metric in metrics:
            values = part[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_ensemble_mean"] = float(np.mean(values)) if values.size else np.nan
            row[f"{metric}_p10"] = float(np.percentile(values, 10)) if values.size else np.nan
            row[f"{metric}_median"] = float(np.median(values)) if values.size else np.nan
            row[f"{metric}_p90"] = float(np.percentile(values, 90)) if values.size else np.nan
        records.append(row)
    summary = pd.DataFrame(records)
    return period_by_run, summary


def heatmap_matrix(summary: pd.DataFrame, metric: str) -> np.ndarray:
    pivot = summary.pivot(index="region", columns="period", values=f"{metric}_ensemble_mean")
    return pivot.reindex(index=REGION_ORDER, columns=PERIOD_ORDER).to_numpy(dtype=float)


def annotate_heatmap(ax: plt.Axes, data: np.ndarray, fmt: str) -> None:
    finite = data[np.isfinite(data)]
    midpoint = float(np.nanmedian(finite)) if finite.size else 0.0
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            value = data[row, col]
            if not np.isfinite(value):
                text = "NA"
                color = "black"
            else:
                text = format(value, fmt)
                color = "white" if value < midpoint else "black"
            ax.text(col, row, text, ha="center", va="center", fontsize=9, color=color)


def draw_heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    title: str,
    unit: str,
    cmap,
    fmt: str,
) -> None:
    image = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(range(len(PERIOD_ORDER)), [PERIOD_LABELS[p] for p in PERIOD_ORDER], fontsize=9)
    ax.set_yticks(range(len(REGION_ORDER)), REGION_ORDER, fontsize=9)
    annotate_heatmap(ax, data, fmt)
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label(unit)


def plot_concentration_heatmaps(summary: pd.DataFrame) -> Path:
    path = FIG_DIR / "81_precipitation_concentration_heatmaps.png"
    specs = [
        ("top5_wettest_days_share_pct", "Annual precipitation from 5 wettest days", "%", RISK_CMAP, ".1f"),
        ("top10_wettest_days_share_pct", "Annual precipitation from 10 wettest days", "%", RISK_CMAP, ".1f"),
        ("n50_wettest_days", "Wettest days required for 50% of annual total", "days/year", WET_CMAP, ".1f"),
        ("r99ptot_share_pct", "Annual precipitation above fixed reference P99", "%", RISK_CMAP, ".1f"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(22, 16), constrained_layout=True)
    fig.suptitle("Agricultural regions: within-year precipitation concentration", fontsize=24)
    for ax, spec in zip(axes.flat, specs):
        metric, title, unit, cmap, fmt = spec
        draw_heatmap(ax, heatmap_matrix(summary, metric), title, unit, cmap, fmt)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_variability_heatmaps(summary: pd.DataFrame) -> Path:
    path = FIG_DIR / "81_interannual_variability_heatmaps.png"
    specs = [
        ("annual_wet_day_precipitation_mm", "Annual wet-day precipitation", "mm/year", WET_CMAP, ".0f"),
        ("wet_day_count", "Wet days (regional mean >= 1 mm)", "days/year", WET_CMAP, ".1f"),
        ("interannual_cv_annual_wet_day_precipitation_pct", "Interannual variability of annual precipitation", "coefficient of variation (%)", RISK_CMAP, ".1f"),
        ("interannual_cv_wet_day_count_pct", "Interannual variability of wet-day count", "coefficient of variation (%)", RISK_CMAP, ".1f"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(22, 16), constrained_layout=True)
    fig.suptitle("Agricultural regions: precipitation totals and between-year variability", fontsize=24)
    for ax, spec in zip(axes.flat, specs):
        metric, title, unit, cmap, fmt = spec
        draw_heatmap(ax, heatmap_matrix(summary, metric), title, unit, cmap, fmt)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ensemble_spread(summary: pd.DataFrame) -> Path:
    path = FIG_DIR / "81_precipitation_variability_ensemble_spread.png"
    specs = [
        ("top10_wettest_days_share_pct", "Annual total from 10 wettest days", "%"),
        ("n50_wettest_days", "Wettest days needed for 50% of annual total", "days/year"),
        ("interannual_cv_annual_wet_day_precipitation_pct", "Interannual variability of annual precipitation", "CV (%)"),
    ]
    x = np.arange(len(PERIOD_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(25, 8), constrained_layout=True)
    fig.suptitle("Ensemble mean and P10-P90 spread", fontsize=23)
    for ax, (metric, title, ylabel) in zip(axes, specs):
        for region in REGION_ORDER:
            part = summary.loc[summary["region"] == region].set_index("period").reindex(PERIOD_ORDER)
            mean = part[f"{metric}_ensemble_mean"].to_numpy(dtype=float)
            low = part[f"{metric}_p10"].to_numpy(dtype=float)
            high = part[f"{metric}_p90"].to_numpy(dtype=float)
            color = REGION_COLORS[region]
            ax.plot(x, mean, color=color, linewidth=2.6, label=region)
            ax.fill_between(x, low, high, color=color, alpha=0.10)
        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [PERIOD_LABELS[p] for p in PERIOD_ORDER], rotation=25, ha="right")
        ax.grid(alpha=0.25)
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectory(annual: pd.DataFrame) -> Path:
    path = FIG_DIR / "81_precipitation_concentration_trajectory.png"
    ensemble = (
        annual.groupby(["region", "year"], observed=True)["top10_wettest_days_share_pct"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(18, 9), constrained_layout=True)
    for region in REGION_ORDER:
        part = ensemble.loc[ensemble["region"] == region].sort_values("year")
        rolling = part["top10_wettest_days_share_pct"].rolling(10, center=True, min_periods=7).mean()
        ax.plot(part["year"], rolling, linewidth=2.5, color=REGION_COLORS[region], label=region)
    ax.set_title("Share of annual precipitation from the 10 wettest days\n10-year rolling ensemble mean", fontsize=20)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of annual wet-day precipitation (%)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def build_change_table(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "annual_wet_day_precipitation_mm",
        "wet_day_count",
        "top5_wettest_days_share_pct",
        "top10_wettest_days_share_pct",
        "n50_wettest_days",
        "r99ptot_share_pct",
        "interannual_cv_annual_wet_day_precipitation_pct",
        "interannual_cv_wet_day_count_pct",
    ]
    rows = []
    indexed = summary.set_index(["region", "period"])
    for region in REGION_ORDER:
        row = {"region": region}
        for metric in metrics:
            ref = indexed.loc[(region, "reference_1981_2010"), f"{metric}_ensemble_mean"]
            far = indexed.loc[(region, "far_2070_2099"), f"{metric}_ensemble_mean"]
            row[f"{metric}_reference"] = ref
            row[f"{metric}_far_future"] = far
            row[f"{metric}_absolute_change"] = far - ref
            row[f"{metric}_relative_change_pct"] = (
                (far - ref) / ref * 100.0 if np.isfinite(ref) and ref != 0 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def make_key_findings_pdf(summary: pd.DataFrame, figures: list[Path]) -> Path:
    path = FIG_DIR / "81_Key_findings_precipitation_variability.pdf"
    indexed = summary.set_index(["region", "period"])

    changes = []
    for region in REGION_ORDER:
        ref_top10 = indexed.loc[(region, "reference_1981_2010"), "top10_wettest_days_share_pct_ensemble_mean"]
        far_top10 = indexed.loc[(region, "far_2070_2099"), "top10_wettest_days_share_pct_ensemble_mean"]
        ref_n50 = indexed.loc[(region, "reference_1981_2010"), "n50_wettest_days_ensemble_mean"]
        far_n50 = indexed.loc[(region, "far_2070_2099"), "n50_wettest_days_ensemble_mean"]
        ref_cv = indexed.loc[(region, "reference_1981_2010"), "interannual_cv_annual_wet_day_precipitation_pct_ensemble_mean"]
        far_cv = indexed.loc[(region, "far_2070_2099"), "interannual_cv_annual_wet_day_precipitation_pct_ensemble_mean"]
        changes.append((region, far_top10 - ref_top10, far_n50 - ref_n50, far_cv - ref_cv))

    top10_region = max(changes, key=lambda item: item[1])
    n50_region = min(changes, key=lambda item: item[2])
    cv_region = max(changes, key=lambda item: item[3])

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.suptitle("Script 81 - Key findings: precipitation variability", fontsize=23, y=0.95)
        bullets = [
            "The analysis distinguishes concentration within a year from variability between years.",
            f"Largest rise in the share supplied by the 10 wettest days: {top10_region[0]} ({top10_region[1]:+.1f} percentage points).",
            f"Strongest reduction in days required to supply 50% of the annual total: {n50_region[0]} ({n50_region[2]:+.1f} days).",
            f"Largest increase in interannual precipitation variability: {cv_region[0]} ({cv_region[3]:+.1f} CV percentage points).",
            "A rising top-10 share together with a falling N50 means that rainfall is increasingly concentrated in fewer days.",
            "R95pTOT and R99pTOT are retained as context; the new contribution is the concentration and interannual-variability assessment.",
            "Regional means can smooth localized convective extremes; the indicators describe climatic exposure, not direct runoff or damage.",
        ]
        y = 0.84
        for bullet in bullets:
            fig.text(0.08, y, u"\u2022 " + bullet, fontsize=15, va="top", wrap=True)
            y -= 0.105
        fig.text(
            0.08,
            0.06,
            "Wet day: regional agricultural-area mean precipitation >= 1 mm/day. "
            "Reference P95/P99 thresholds are fixed from 1981-2010 wet days for each run and grid cell.",
            fontsize=11,
            color="dimgray",
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for image_path in figures:
            image = plt.imread(image_path)
            fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
            ax.imshow(image)
            ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return path


def main() -> None:
    print("=" * 78)
    print("SCRIPT 81: PRECIPITATION VARIABILITY AND CONCENTRATION")
    print("=" * 78)

    _, grouped_weights = load_weights()
    annual_rows = []
    threshold_rows = []
    errors = []

    for run in RUNS:
        print(f"\nProcessing {run} ...")
        try:
            reference_grids = {year: open_precipitation(run, year) for year in REFERENCE_YEARS}
            thresholds = reference_thresholds(reference_grids, grouped_weights)
            for region in REGION_ORDER:
                threshold_rows.append(
                    {
                        "run": run,
                        "region": region,
                        "reference_start_year": 1981,
                        "reference_end_year": 2010,
                        "wet_day_threshold_mm": 1.0,
                        "r95_region_weighted_threshold_mm": thresholds[region]["r95_region_weighted_mm"],
                        "r99_region_weighted_threshold_mm": thresholds[region]["r99_region_weighted_mm"],
                    }
                )

            for year in YEARS:
                grid = reference_grids[year] if year in reference_grids else open_precipitation(run, year)
                for region in REGION_ORDER:
                    annual_rows.append(
                        annual_metrics(
                            run,
                            year,
                            region,
                            grid,
                            grouped_weights[region],
                            thresholds[region],
                        )
                    )
            print(f"  Valid years: {len(YEARS)}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
            errors.append({"run": run, "stage": "processing", "error": str(exc)})

    annual = pd.DataFrame(annual_rows)
    thresholds_table = pd.DataFrame(threshold_rows)
    error_table = pd.DataFrame(errors, columns=["run", "stage", "error"])

    expected = len(RUNS) * len(YEARS) * len(REGION_ORDER)
    actual_runs = annual["run"].nunique() if not annual.empty else 0
    print("\nValidation:")
    print(f"  agricultural regions: {annual['region'].nunique() if not annual.empty else 0} (expected 9)")
    print(f"  precipitation runs: {actual_runs} (expected 26)")
    print(f"  annual region-run records: {len(annual)} (expected {expected})")
    print(f"  processing errors: {len(error_table)}")

    annual_path = TABLE_DIR / "81_precipitation_variability_annual_by_run.csv"
    period_path = TABLE_DIR / "81_precipitation_variability_period_by_run.csv"
    summary_path = TABLE_DIR / "81_precipitation_variability_period_ensemble_summary.csv"
    threshold_path = TABLE_DIR / "81_reference_thresholds_by_region_run.csv"
    error_path = TABLE_DIR / "81_processing_errors.csv"
    change_path = TABLE_DIR / "81_key_findings_far_future_changes.csv"

    error_table.to_csv(error_path, index=False)
    if actual_runs != len(RUNS) or len(annual) != expected or len(error_table) > 0:
        if not annual.empty:
            annual.to_csv(annual_path, index=False)
        raise RuntimeError("Validation failed; inspect 81_processing_errors.csv")

    period_by_run, summary = build_period_tables(annual)
    changes = build_change_table(summary)

    annual.to_csv(annual_path, index=False)
    period_by_run.to_csv(period_path, index=False)
    summary.to_csv(summary_path, index=False)
    thresholds_table.to_csv(threshold_path, index=False)
    changes.to_csv(change_path, index=False)

    concentration_fig = plot_concentration_heatmaps(summary)
    variability_fig = plot_variability_heatmaps(summary)
    spread_fig = plot_ensemble_spread(summary)
    trajectory_fig = plot_trajectory(annual)
    figures = [concentration_fig, variability_fig, spread_fig, trajectory_fig]
    pdf_path = make_key_findings_pdf(summary, figures)

    print("\nCreated tables:")
    for item in [annual_path, period_path, summary_path, threshold_path, change_path, error_path]:
        print(f"  {item}")
    print("\nCreated figures:")
    for item in figures:
        print(f"  {item}")
    print("\nCreated key-findings PDF:")
    print(f"  {pdf_path}")

    overview = changes.set_index("region")[[
        "top10_wettest_days_share_pct_absolute_change",
        "n50_wettest_days_absolute_change",
        "interannual_cv_annual_wet_day_precipitation_pct_absolute_change",
    ]]
    print("\nFAR FUTURE CHANGE VS. 1981-2010:")
    print(overview.round(2).to_string())
    print("\nSkript 81 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
