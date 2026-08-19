#!/usr/bin/env python3
"""
Skript 79: Beobachtete Entwicklung 2011-2025 im Vergleich mit ClimEx.

Die Analyse vergleicht E-OBS v33.0e mit dem ClimEx-Ensemble. Verglichen
werden nicht einzelne Wetterjahre im Sinne einer deterministischen
Vorhersage, sondern beobachtete Klimaaenderungen und die modellierte
Ensemblespannweite fuer denselben Zeitraum.

Indikatoren:
  - Jahresmitteltemperatur (Anomalie in degC)
  - Jahresniederschlag (relative Anomalie in %)
  - Rx1day (relative Anomalie des jaehrlichen 1-Tages-Maximums in %)
  - Tage oberhalb des rasterzellenspezifischen P99 der Referenzperiode

Die Schwellenwerte und Anomalien werden fuer E-OBS und fuer jeden
ClimEx-Lauf jeweils aus der eigenen Referenzperiode 1981-2010 berechnet.
Damit werden mittlere Modellabweichungen nicht mit dem Klimasignal
verwechselt.
"""

from __future__ import annotations

import urllib.request
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr


warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
REFERENCE_ROOT = ROOT / "4_reference_data"
EOBS_DIR = REFERENCE_ROOT / "EOBS_v33_full"
MASK_FILE = (
    REFERENCE_ROOT
    / "EOBS_landmask"
    / "eobs_sardinia_landmask_025deg.nc"
)
TABLE_DIR = ROOT / "7_tables" / "79_recent_observations_vs_climex"
FIGURE_DIR = ROOT / "6_figures" / "79_recent_observations_vs_climex"

RUNS = [f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz"]
REFERENCE_YEARS = (1981, 2010)
RECENT_YEARS = (2011, 2025)
MODEL_END_YEAR = 2099
OBSERVATION_YEARS = range(REFERENCE_YEARS[0], RECENT_YEARS[1] + 1)
MODEL_YEARS = range(REFERENCE_YEARS[0], MODEL_END_YEAR + 1)
WET_DAY_THRESHOLD_MM = 1.0
PERCENTILE = 99.0

EOBS_URLS = {
    "tg": (
        "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/"
        "Grid_0.25deg_reg_ensemble/tg_ens_mean_0.25deg_reg_v33.0e.nc"
    ),
    "rr": (
        "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/"
        "Grid_0.25deg_reg_ensemble/rr_ens_mean_0.25deg_reg_v33.0e.nc"
    ),
}
EOBS_FILES = {
    "tg": EOBS_DIR / "tg_ens_mean_0.25deg_reg_v33.0e.nc",
    "rr": EOBS_DIR / "rr_ens_mean_0.25deg_reg_v33.0e.nc",
}

COLORS = {
    "observed": "#202020",
    "ensemble": "#2878B5",
    "range": "#9ECAE1",
    "zero": "#777777",
}


def download_with_progress(url: str, destination: Path) -> None:
    """Download an E-OBS file once, using a recoverable temporary file."""
    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f"  Vorhanden: {destination.name}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()

    print(f"  Download: {destination.name}")
    print(f"    Quelle: {url}")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            out.write(block)
            copied += len(block)
            if total:
                percent = 100.0 * copied / total
                print(
                    f"\r    {copied / 1024**2:7.1f} / "
                    f"{total / 1024**2:7.1f} MB ({percent:5.1f} %)",
                    end="",
                    flush=True,
                )
    print()
    temporary.replace(destination)


def find_year_file(run: str, variable: str, year: int) -> Path | None:
    folder = DATA_ROOT / run / variable / "daily"
    candidates = [
        folder / f"{variable}_{run}_{year}_daily.nc",
        folder / f"{run}_{variable}_daily_{year}.nc",
        folder / f"{variable}_{year}.nc",
        folder / f"{year}.nc",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    return matches[0] if len(matches) == 1 else None


def identify_variable(ds: xr.Dataset, preferred: list[str]) -> str:
    for name in preferred:
        if name in ds.data_vars:
            return name
    candidates = [
        name
        for name, da in ds.data_vars.items()
        if "time" in da.dims and np.issubdtype(da.dtype, np.number)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Variable nicht eindeutig: {list(ds.data_vars)}")


def convert_temperature(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).lower()
    finite_mean = float(da.mean(skipna=True))
    if "kelvin" in units or units.strip() in {"k", "degk"} or finite_mean > 100:
        da = da - 273.15
    return da.astype("float64")


def convert_precipitation(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).lower()
    compact = units.replace(" ", "").replace("**", "^")
    if (
        "kgm-2s-1" in compact
        or "kgm^-2s^-1" in compact
        or "mms-1" in compact
        or "mm/s" in compact
    ):
        da = da * 86400.0
    elif units.strip() in {"m", "m/day", "m d-1", "m day-1"}:
        da = da * 1000.0
    da = da.astype("float64")
    # Preserve missing sea/outside-domain cells.  Replacing every value that
    # does not satisfy ``da >= 0`` with zero also converts NaNs to zero and
    # would strongly depress spatial precipitation means.
    return da.where(da.isnull() | (da >= 0), 0)


def spatial_dims(da: xr.DataArray) -> list[str]:
    return [dim for dim in da.dims if dim != "time"]


def latitude_weights(da: xr.DataArray) -> xr.DataArray | None:
    dims = set(spatial_dims(da))
    for name in ["lat", "latitude", "nav_lat"]:
        if name in da.coords and set(da[name].dims).issubset(dims):
            weights = np.cos(np.deg2rad(da[name]))
            return weights.where(np.isfinite(weights) & (weights > 0))
    return None


def area_mean(da: xr.DataArray) -> xr.DataArray:
    dims = spatial_dims(da)
    if not dims:
        return da
    weights = latitude_weights(da)
    if weights is None:
        return da.mean(dim=dims, skipna=True)
    return da.weighted(weights).mean(dim=dims, skipna=True)


def annual_metrics(
    temperature: xr.DataArray,
    precipitation: xr.DataArray,
    p99_grid: xr.DataArray,
) -> dict[str, float]:
    """Calculate four annual Sardinia-wide indicators."""
    temperature_grid = temperature.mean("time", skipna=True)
    # Keep cells with no valid daily observations as NaN.  Without min_count,
    # xarray turns an all-NaN annual sum into zero and sea cells would
    # artificially lower the Sardinia-wide absolute precipitation total.
    precipitation_grid = precipitation.sum("time", skipna=True, min_count=1)
    rx1day_grid = precipitation.max("time", skipna=True)
    valid_grid = precipitation.notnull().any("time")
    p99_count_grid = (precipitation > p99_grid).sum("time").where(valid_grid)
    return {
        "annual_mean_temperature_degC": float(area_mean(temperature_grid)),
        "annual_precipitation_mm": float(area_mean(precipitation_grid)),
        "rx1day_mm": float(area_mean(rx1day_grid)),
        "p99_exceedance_days": float(area_mean(p99_count_grid)),
    }


def calculate_p99(reference_precipitation: xr.DataArray) -> xr.DataArray:
    values = np.asarray(reference_precipitation.values, dtype="float64")
    wet = np.where(values >= WET_DAY_THRESHOLD_MM, values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        threshold = np.nanpercentile(wet, PERCENTILE, axis=0)
    dims = [dim for dim in reference_precipitation.dims if dim != "time"]
    coords = {dim: reference_precipitation.coords[dim] for dim in dims}
    return xr.DataArray(threshold, dims=dims, coords=coords, name="p99_mm_day")


def read_model_year(run: str, year: int) -> tuple[xr.DataArray, xr.DataArray]:
    tas_file = find_year_file(run, "tas", year)
    pr_file = find_year_file(run, "pr", year)
    if tas_file is None or pr_file is None:
        raise FileNotFoundError(
            f"Datei fehlt: tas={tas_file is not None}, pr={pr_file is not None}"
        )

    with xr.open_dataset(tas_file, decode_times=True, use_cftime=True) as ds:
        name = identify_variable(ds, ["tas", "tg", "temperature"])
        tas = convert_temperature(ds[name]).load()
    with xr.open_dataset(pr_file, decode_times=True, use_cftime=True) as ds:
        name = identify_variable(ds, ["pr", "rr", "precipitation"])
        pr = convert_precipitation(ds[name]).load()
    if tas.sizes.get("time", 0) < 360 or pr.sizes.get("time", 0) < 360:
        raise ValueError("Weniger als 360 Tageswerte")
    return tas, pr


def process_climex() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    annual_rows: list[dict] = []
    threshold_rows: list[dict] = []
    errors: list[dict] = []

    for run in RUNS:
        print(f"\nProcessing ClimEx {run} ...")
        reference_pr: list[xr.DataArray] = []
        cache: dict[int, tuple[xr.DataArray, xr.DataArray]] = {}
        for year in range(REFERENCE_YEARS[0], REFERENCE_YEARS[1] + 1):
            try:
                tas, pr = read_model_year(run, year)
                cache[year] = (tas, pr)
                reference_pr.append(pr)
            except Exception as exc:
                errors.append(
                    {
                        "source": "ClimEx",
                        "run": run,
                        "year": year,
                        "stage": "reference_read",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        if len(reference_pr) != 30:
            print(f"  SKIPPED: Referenzjahre {len(reference_pr)}/30")
            continue

        reference_all = xr.concat(reference_pr, dim="time")
        p99 = calculate_p99(reference_all)
        threshold_rows.append(
            {
                "source": "ClimEx",
                "run": run,
                "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
                "percentile": PERCENTILE,
                "area_mean_p99_mm_day": float(area_mean(p99)),
            }
        )

        valid = 0
        for year in MODEL_YEARS:
            try:
                tas, pr = cache.pop(year) if year in cache else read_model_year(run, year)
                row = annual_metrics(tas, pr, p99)
                row.update({"source": "ClimEx", "run": run, "year": year})
                annual_rows.append(row)
                valid += 1
            except Exception as exc:
                errors.append(
                    {
                        "source": "ClimEx",
                        "run": run,
                        "year": year,
                        "stage": "annual_metrics",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        print(f"  Valid years: {valid}/{len(MODEL_YEARS)}")

    return (
        pd.DataFrame(annual_rows),
        pd.DataFrame(threshold_rows),
        pd.DataFrame(errors),
    )


def eobs_sardinia_data(variable: str, mask: xr.DataArray) -> xr.DataArray:
    path = EOBS_FILES[variable]
    ds = xr.open_dataset(path, decode_times=True)
    name = identify_variable(ds, [variable])
    da = ds[name].sel(
        time=slice(f"{REFERENCE_YEARS[0]}-01-01", f"{RECENT_YEARS[1]}-12-31")
    )
    lat_name = "latitude" if "latitude" in da.coords else "lat"
    lon_name = "longitude" if "longitude" in da.coords else "lon"
    da = da.sel({lat_name: mask.latitude, lon_name: mask.longitude})
    rename = {}
    if lat_name != "latitude":
        rename[lat_name] = "latitude"
    if lon_name != "longitude":
        rename[lon_name] = "longitude"
    if rename:
        da = da.rename(rename)
    da = da.where(mask)
    da = convert_temperature(da) if variable == "tg" else convert_precipitation(da)
    loaded = da.load()
    ds.close()
    return loaded


def process_eobs() -> tuple[pd.DataFrame, pd.DataFrame]:
    with xr.open_dataset(MASK_FILE) as ds:
        mask = (ds["eobs_sardinia_landmask"] == 1).load()
    tg = eobs_sardinia_data("tg", mask)
    rr = eobs_sardinia_data("rr", mask)

    reference_rr = rr.sel(
        time=slice(f"{REFERENCE_YEARS[0]}-01-01", f"{REFERENCE_YEARS[1]}-12-31")
    )
    p99 = calculate_p99(reference_rr)
    threshold = pd.DataFrame(
        [
            {
                "source": "E-OBS v33.0e",
                "run": "observed_best_guess",
                "wet_day_threshold_mm": WET_DAY_THRESHOLD_MM,
                "percentile": PERCENTILE,
                "area_mean_p99_mm_day": float(area_mean(p99)),
            }
        ]
    )

    rows: list[dict] = []
    for year in OBSERVATION_YEARS:
        tas_y = tg.sel(time=str(year))
        pr_y = rr.sel(time=str(year))
        if tas_y.sizes.get("time", 0) < 360 or pr_y.sizes.get("time", 0) < 360:
            continue
        row = annual_metrics(tas_y, pr_y, p99)
        row.update({"source": "E-OBS v33.0e", "run": "observed", "year": year})
        rows.append(row)
    return pd.DataFrame(rows), threshold


METRICS = {
    "temperature_anomaly_degC": {
        "raw": "annual_mean_temperature_degC",
        "mode": "difference",
        "label": "Annual mean temperature anomaly (degC)",
        "short": "Temperature anomaly",
    },
    "precipitation_anomaly_percent": {
        "raw": "annual_precipitation_mm",
        "mode": "percent",
        "label": "Annual precipitation anomaly (%)",
        "short": "Annual precipitation",
    },
    "rx1day_anomaly_percent": {
        "raw": "rx1day_mm",
        "mode": "percent",
        "label": "Rx1day anomaly (%)",
        "short": "Rx1day",
    },
    "p99_exceedance_days": {
        "raw": "p99_exceedance_days",
        "mode": "raw",
        "label": "Days above reference P99 (days/year)",
        "short": "P99 exceedance days",
    },
}


def add_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for (_, run), group in df.groupby(["source", "run"], sort=False):
        group = group.copy().sort_values("year")
        reference = group[group.year.between(*REFERENCE_YEARS)]
        for output, meta in METRICS.items():
            raw = meta["raw"]
            baseline = float(reference[raw].mean())
            if meta["mode"] == "difference":
                group[output] = group[raw] - baseline
            elif meta["mode"] == "percent":
                group[output] = 100.0 * (group[raw] - baseline) / baseline
            else:
                group[output] = group[raw]
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def ensemble_annual_summary(model: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for year, group in model.groupby("year"):
        row: dict[str, float | int] = {"year": int(year), "n_runs": group.run.nunique()}
        for metric in METRICS:
            values = group[metric].dropna()
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_median"] = values.median()
            row[f"{metric}_p10"] = values.quantile(0.10)
            row[f"{metric}_p90"] = values.quantile(0.90)
            row[f"{metric}_min"] = values.min()
            row[f"{metric}_max"] = values.max()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("year")


def linear_slope(years: pd.Series, values: pd.Series) -> float:
    valid = years.notna() & values.notna()
    if valid.sum() < 3:
        return np.nan
    return float(np.polyfit(years[valid].astype(float), values[valid], 1)[0])


def comparison_summary(observed: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    obs_recent = observed[observed.year.between(*RECENT_YEARS)]
    model_recent = model[model.year.between(*RECENT_YEARS)]
    for metric, meta in METRICS.items():
        obs_mean = float(obs_recent[metric].mean())
        run_means = model_recent.groupby("run")[metric].mean()
        p10 = float(run_means.quantile(0.10))
        p90 = float(run_means.quantile(0.90))
        obs_slope = linear_slope(obs_recent.year, obs_recent[metric])
        run_slopes = pd.Series(
            {
                run: linear_slope(group.year, group[metric])
                for run, group in model_recent.groupby("run")
            },
            dtype="float64",
        )
        rows.append(
            {
                "metric": metric,
                "label": meta["short"],
                "observed_2011_2025_mean": obs_mean,
                "climex_2011_2025_ensemble_mean": float(run_means.mean()),
                "climex_2011_2025_p10": p10,
                "climex_2011_2025_p90": p90,
                "observed_mean_inside_climex_p10_p90": bool(p10 <= obs_mean <= p90),
                "observed_annual_slope": obs_slope,
                "climex_ensemble_mean_annual_slope": float(run_slopes.mean()),
                "fraction_runs_same_slope_sign_as_observed": float(
                    (np.sign(run_slopes) == np.sign(obs_slope)).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_trajectory(
    observed: pd.DataFrame,
    ensemble: pd.DataFrame,
    output: Path,
) -> None:
    """Plot one continuous 1981-2025 trajectory for the two core variables."""
    trajectory_metrics = [
        (
            "temperature_anomaly_degC",
            "Annual mean temperature",
            "Temperature anomaly relative to 1981-2010 (degC)",
        ),
        (
            "precipitation_anomaly_percent",
            "Annual precipitation",
            "Precipitation anomaly relative to 1981-2010 (%)",
        ),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    for panel_index, (ax, (metric, title, ylabel)) in enumerate(
        zip(axes, trajectory_metrics)
    ):
        ens = ensemble[ensemble.year.between(REFERENCE_YEARS[0], RECENT_YEARS[1])]
        obs = observed[observed.year.between(REFERENCE_YEARS[0], RECENT_YEARS[1])]

        ax.axvspan(
            REFERENCE_YEARS[0] - 0.5,
            REFERENCE_YEARS[1] + 0.5,
            color="#F2F2F2",
            zorder=0,
        )
        ax.fill_between(
            ens.year,
            ens[f"{metric}_p10"],
            ens[f"{metric}_p90"],
            color=COLORS["range"],
            alpha=0.42,
            label="ClimEx annual P10-P90",
        )
        ax.plot(
            ens.year,
            ens[f"{metric}_mean"],
            color=COLORS["ensemble"],
            lw=1.0,
            alpha=0.45,
            label="ClimEx annual ensemble mean",
        )
        ax.plot(
            obs.year,
            obs[metric],
            color=COLORS["observed"],
            lw=0.9,
            alpha=0.42,
            label="E-OBS annual value",
        )

        ens_smooth = ens[f"{metric}_mean"].rolling(5, center=True, min_periods=3).mean()
        obs_smooth = obs[metric].rolling(5, center=True, min_periods=3).mean()
        ax.plot(
            ens.year,
            ens_smooth,
            color=COLORS["ensemble"],
            lw=3.0,
            label="ClimEx 5-year mean",
        )
        ax.plot(
            obs.year,
            obs_smooth,
            color=COLORS["observed"],
            lw=3.0,
            label="E-OBS 5-year mean",
        )

        ax.axhline(0, color=COLORS["zero"], lw=0.9, ls="--")
        ax.axvline(2010.5, color="#555555", lw=1.2, ls=":")
        ax.text(
            0.02,
            0.08 if panel_index == 0 else 0.94,
            "Reference 1981-2010",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#555555",
        )
        ax.text(
            0.72,
            0.94,
            "Observed continuation 2011-2025",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#555555",
        )
        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=True, fontsize=9, loc="upper left", ncol=2)
    axes[-1].set_xlabel("Year")
    axes[-1].set_xlim(1980.5, 2025.5)
    fig.suptitle(
        "Continuous observed and modelled climate trajectory, 1981-2025",
        fontsize=18,
        y=0.99,
    )
    fig.text(
        0.5,
        0.012,
        "Thin lines show annual values; thick lines show centred 5-year means. "
        "Each data source is expressed relative to its own 1981-2010 baseline.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.955])
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_absolute_trajectory(
    observed_raw: pd.DataFrame,
    model_raw: pd.DataFrame,
    output: Path,
) -> None:
    """Plot absolute temperature and precipitation on their physical scales."""
    panels = [
        (
            "annual_mean_temperature_degC",
            "Annual mean temperature",
            "Annual mean temperature (degC)",
        ),
        (
            "annual_precipitation_mm",
            "Annual precipitation",
            "Annual precipitation (mm/year)",
        ),
    ]
    years = MODEL_YEARS
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)

    for panel_index, (ax, (metric, title, ylabel)) in enumerate(zip(axes, panels)):
        obs = observed_raw[
            observed_raw.year.between(REFERENCE_YEARS[0], RECENT_YEARS[1])
        ].sort_values("year")
        grouped = model_raw[
            model_raw.year.between(REFERENCE_YEARS[0], MODEL_END_YEAR)
        ].groupby("year")[metric]
        ens = pd.DataFrame(
            {
                "year": list(years),
                "mean": grouped.mean().reindex(years).to_numpy(),
                "p10": grouped.quantile(0.10).reindex(years).to_numpy(),
                "p90": grouped.quantile(0.90).reindex(years).to_numpy(),
            }
        )

        ax.axvspan(
            REFERENCE_YEARS[0] - 0.5,
            REFERENCE_YEARS[1] + 0.5,
            color="#F2F2F2",
            zorder=0,
        )
        ax.fill_between(
            ens.year,
            ens.p10,
            ens.p90,
            color=COLORS["range"],
            alpha=0.42,
            label="ClimEx annual P10-P90",
        )
        ax.plot(
            ens.year,
            ens["mean"],
            color=COLORS["ensemble"],
            lw=1.0,
            alpha=0.45,
            label="ClimEx annual ensemble mean",
        )
        ax.plot(
            obs.year,
            obs[metric],
            color=COLORS["observed"],
            lw=0.9,
            alpha=0.42,
            label="E-OBS annual value",
        )
        ax.plot(
            ens.year,
            ens["mean"].rolling(5, center=True, min_periods=3).mean(),
            color=COLORS["ensemble"],
            lw=3.0,
            label="ClimEx 5-year mean",
        )
        ax.plot(
            obs.year,
            obs[metric].rolling(5, center=True, min_periods=3).mean(),
            color=COLORS["observed"],
            lw=3.0,
            label="E-OBS 5-year mean",
        )

        ax.axvline(2010.5, color="#555555", lw=1.2, ls=":")
        ax.axvline(2025.5, color="#777777", lw=1.0, ls="--")
        ax.text(
            0.02,
            0.08 if panel_index == 0 else 0.94,
            "Reference 1981-2010",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#555555",
        )
        ax.text(
            0.20,
            0.84 if panel_index == 0 else 0.94,
            "Observed continuation 2011-2025",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#555555",
        )
        ax.text(
            0.62,
            0.94,
            "ClimEx projection 2026-2099",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color="#555555",
        )
        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=True, fontsize=9, loc="upper left", ncol=2)
    axes[-1].set_xlabel("Year")
    axes[-1].set_xlim(1980.5, 2100.5)
    axes[-1].set_xticks(
        [1981, 1990, 2000, 2010, 2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
    )
    fig.suptitle(
        "Absolute observed and modelled climate trajectory to the end of the century",
        fontsize=18,
        y=0.99,
    )
    fig.text(
        0.5,
        0.012,
        "Thin lines show annual values; thick lines show centred 5-year means. "
        "E-OBS ends in 2025; ClimEx continues through the last complete model year 2099. "
        "Absolute levels can differ between E-OBS and ClimEx because of dataset "
        "resolution and model bias; temporal changes are therefore interpreted separately.",
        ha="center",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.955])
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_period_comparison(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (_, row) in zip(axes.flat, summary.iterrows()):
        ax.hlines(
            y=0,
            xmin=row.climex_2011_2025_p10,
            xmax=row.climex_2011_2025_p90,
            color=COLORS["range"],
            lw=12,
            label="ClimEx P10-P90",
        )
        ax.plot(
            row.climex_2011_2025_ensemble_mean,
            0,
            marker="o",
            ms=10,
            color=COLORS["ensemble"],
            label="ClimEx mean",
        )
        ax.plot(
            row.observed_2011_2025_mean,
            0,
            marker="D",
            ms=9,
            color=COLORS["observed"],
            label="E-OBS mean",
        )
        ax.set_title(row.label, fontsize=13)
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.25)
        ax.set_ylim(-0.5, 0.5)
    axes[0, 0].legend(frameon=True, fontsize=9, loc="best")
    fig.suptitle(
        "Mean change in 2011-2025: observation and ClimEx ensemble spread",
        fontsize=18,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_key_findings_pdf(summary: pd.DataFrame, output: Path) -> None:
    lookup = summary.set_index("metric")
    lines = []
    for metric, meta in METRICS.items():
        row = lookup.loc[metric]
        inside = "innerhalb" if row.observed_mean_inside_climex_p10_p90 else "ausserhalb"
        lines.append(
            f"{meta['short']}: E-OBS-Mittel {row.observed_2011_2025_mean:+.2f}; "
            f"ClimEx {row.climex_2011_2025_ensemble_mean:+.2f} "
            f"(P10-P90 {row.climex_2011_2025_p10:+.2f} bis "
            f"{row.climex_2011_2025_p90:+.2f}). Beobachtung {inside} der Spannweite."
        )

    with PdfPages(output) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.06, 0.93, "Skript 79 - Beobachtete Entwicklung 2011-2025", fontsize=20, weight="bold")
        fig.text(
            0.06,
            0.865,
            "E-OBS v33.0e im Vergleich mit dem ClimEx-Ensemble",
            fontsize=14,
        )
        y = 0.80
        for line in lines:
            fig.text(0.08, y, "- " + line, fontsize=11.5, va="top", wrap=True)
            y -= 0.105
        fig.text(
            0.06,
            0.30,
            "Methodischer Hinweis",
            fontsize=14,
            weight="bold",
        )
        fig.text(
            0.08,
            0.255,
            "Klimamodelle reproduzieren nicht die genaue Abfolge einzelner Wetterjahre. "
            "Bewertet werden deshalb beobachtete Aenderungen, Trends und die Lage der "
            "Beobachtung innerhalb der Modellspannweite. Jede Datenquelle wird gegen "
            "ihre eigene Referenz 1981-2010 anomalisiert.",
            fontsize=11.5,
            va="top",
            wrap=True,
        )
        fig.text(
            0.06,
            0.12,
            "Daten: E-OBS 33.0e (Best-Guess-Felder, 0.25 Grad) und 26 ClimEx-Läufe. "
            "P99: 99. Perzentil der Niederschlagsmenge an Referenz-Niederschlagstagen "
            "mit mindestens 1 mm/Tag.",
            fontsize=9.5,
            color="#444444",
            wrap=True,
        )
        plt.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    print("=" * 78)
    print("SCRIPT 79: RECENT OBSERVATIONS VS. CLIMEX (2011-2025)")
    print("=" * 78)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    if not MASK_FILE.exists():
        raise FileNotFoundError(f"E-OBS-Sardinienmaske fehlt: {MASK_FILE}")

    print("\nE-OBS 33.0e bereitstellen ...")
    for variable in ["tg", "rr"]:
        download_with_progress(EOBS_URLS[variable], EOBS_FILES[variable])

    print("\nE-OBS verarbeiten ...")
    observed_raw, observed_threshold = process_eobs()

    print("\nClimEx verarbeiten ...")
    model_raw, model_thresholds, errors = process_climex()

    if observed_raw.year.nunique() != 45:
        raise RuntimeError(
            f"E-OBS-Jahre unvollstaendig: {observed_raw.year.nunique()}/45"
        )
    expected_model_years = len(MODEL_YEARS)
    complete_runs = model_raw.groupby("run").year.nunique()
    valid_runs = int((complete_runs == expected_model_years).sum())
    if valid_runs != 26:
        raise RuntimeError(
            f"ClimEx-Laeufe unvollstaendig: {valid_runs}/26; Fehlerdatei pruefen"
        )

    observed = add_anomalies(observed_raw)
    model = add_anomalies(model_raw)
    ensemble = ensemble_annual_summary(model)
    comparison = comparison_summary(observed, model)
    thresholds = pd.concat(
        [observed_threshold, model_thresholds], ignore_index=True
    )

    observed.to_csv(TABLE_DIR / "79_eobs_annual_metrics.csv", index=False)
    model.to_csv(TABLE_DIR / "79_climex_annual_metrics_by_run.csv", index=False)
    ensemble.to_csv(TABLE_DIR / "79_climex_annual_ensemble_summary.csv", index=False)
    comparison.to_csv(TABLE_DIR / "79_observation_ensemble_comparison.csv", index=False)
    thresholds.to_csv(TABLE_DIR / "79_reference_p99_thresholds.csv", index=False)
    if errors.empty:
        errors = pd.DataFrame(
            columns=["source", "run", "year", "stage", "error"]
        )
    errors.to_csv(TABLE_DIR / "79_processing_errors.csv", index=False)

    source_rows = [
        {
            "dataset": "E-OBS v33.0e daily mean temperature",
            "url": EOBS_URLS["tg"],
            "resolution": "0.25 degree",
            "use": "Observed temperature, 1981-2025",
        },
        {
            "dataset": "E-OBS v33.0e daily precipitation sum",
            "url": EOBS_URLS["rr"],
            "resolution": "0.25 degree",
            "use": "Observed precipitation and extremes, 1981-2025",
        },
    ]
    pd.DataFrame(source_rows).to_csv(TABLE_DIR / "79_data_sources.csv", index=False)

    plot_trajectory(
        observed,
        ensemble,
        FIGURE_DIR / "79_observed_vs_climex_annual_trajectory.png",
    )
    plot_absolute_trajectory(
        observed_raw,
        model_raw,
        FIGURE_DIR / "79_observed_vs_climex_absolute_trajectory.png",
    )
    plot_period_comparison(
        comparison,
        FIGURE_DIR / "79_observed_vs_climex_period_comparison.png",
    )
    create_key_findings_pdf(
        comparison,
        FIGURE_DIR / "79_Key_findings_recent_observations_vs_climex.pdf",
    )

    print("\nValidation:")
    print(f"  E-OBS years: {observed.year.nunique()} (expected 45)")
    print(f"  ClimEx complete runs: {valid_runs} (expected 26)")
    print(
        f"  ClimEx annual records: {len(model)} "
        f"(expected {26 * expected_model_years})"
    )
    print(f"  Processing errors: {len(errors)}")
    print("\n2011-2025 COMPARISON:")
    print(
        comparison[
            [
                "label",
                "observed_2011_2025_mean",
                "climex_2011_2025_ensemble_mean",
                "climex_2011_2025_p10",
                "climex_2011_2025_p90",
                "observed_mean_inside_climex_p10_p90",
            ]
        ].to_string(index=False)
    )
    print("\nCreated tables:")
    for path in sorted(TABLE_DIR.glob("79_*")):
        print(f"  {path}")
    print("\nCreated figures:")
    for path in sorted(FIGURE_DIR.glob("79_*")):
        print(f"  {path}")
    print("\nSkript 79 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
