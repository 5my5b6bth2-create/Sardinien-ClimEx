#!/usr/bin/env python3
"""Skript 75: Absolute raeumliche relative Luftfeuchtigkeit Sardiniens.

Das Skript berechnet aus den bereits aggregierten jaehrlichen hurs-Dateien
fuer jeden Ensemblelauf die Klimatologie der vier Analyseperioden. Danach
werden die Laeufe gleichgewichtet gemittelt und auf vier Sardinien-Karten mit
einer gemeinsamen Farbskala dargestellt.

Niedrige Luftfeuchtigkeit wird braun/rot, hohe Luftfeuchtigkeit blau gezeigt.
Die gemeinsame Skala macht sowohl die zeitliche Entwicklung als auch lokale
Unterschiede zwischen Kuesten-, Binnen- und Gebirgsregionen vergleichbar.

Hinweis: Fuer kbz liegen im bisherigen Datenbestand keine hurs-Daten vor.
Deshalb basiert die Karte erwartungsgemaess auf 25 Ensemblelaeufen.
"""
from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

FIGURE_DIR = OUTPUT_ROOT / "6_figures/75_spatial_relative_humidity"
TABLE_DIR = OUTPUT_ROOT / "7_tables/75_spatial_relative_humidity"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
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


def yearly_path(run: str, year: int) -> Path:
    folder = DATA_ROOT / run / "hurs" / "yearly"
    candidates = [
        folder / f"hurs_{run}_{year}_yearly.nc",
        folder / f"{year}.nc",
        folder / f"hurs_{year}.nc",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Keine eindeutige hurs-Jahresdatei: {run}, {year}")


def humidity_to_percent(values: np.ndarray, units: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    finite = result[np.isfinite(result)]
    if finite.size == 0:
        raise ValueError("Luftfeuchtigkeitsfeld enthaelt keine gueltigen Werte")
    normalized_units = units.strip().lower()
    if normalized_units in {"1", "fraction", "0-1", "unitless"}:
        result = result * 100.0
    elif normalized_units not in {"%", "percent", "percentage", "pct"}:
        if float(np.nanpercentile(finite, 99)) <= 1.5:
            result = result * 100.0
    return np.clip(result, 0.0, 100.0)


def load_year_field(run: str, year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = yearly_path(run, year)
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as dataset:
        if "hurs" in dataset.data_vars:
            name = "hurs"
        elif len(dataset.data_vars) == 1:
            name = next(iter(dataset.data_vars))
        else:
            candidates = [
                name
                for name, data in dataset.data_vars.items()
                if np.issubdtype(data.dtype, np.number)
            ]
            if len(candidates) != 1:
                raise ValueError(f"hurs ist in {path.name} nicht eindeutig")
            name = candidates[0]

        data = dataset[name].astype("float64")
        if "time" in data.dims:
            data = data.mean("time", skipna=True)
        data = data.squeeze(drop=True).load()
        values = humidity_to_percent(
            np.asarray(data.values, dtype=float),
            str(dataset[name].attrs.get("units", "")),
        )
        lat = np.asarray(dataset["lat"].values, dtype=float)
        lon = np.asarray(dataset["lon"].values, dtype=float)

    if values.shape != lat.shape or values.shape != lon.shape:
        raise ValueError(f"Inkonsistente Gitterform in {path}")
    return values, lat, lon


def collect_period_maps() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DataFrame, int]:
    period_by_run: dict[str, dict[str, np.ndarray]] = {}
    errors: list[dict[str, object]] = []
    reference_lat = reference_lon = None

    print("=" * 78)
    print("SCRIPT 75: ABSOLUTE SPATIAL RELATIVE HUMIDITY")
    print("=" * 78)

    for run in RUNS:
        folder = DATA_ROOT / run / "hurs" / "yearly"
        if not folder.exists() or not any(folder.glob("*.nc")):
            print(f"\nProcessing {run} ... SKIPPED (keine hurs-Daten)")
            errors.append({
                "run": run,
                "year": np.nan,
                "period": "all",
                "error": "MissingInput: keine hurs-Jahresdateien vorhanden",
            })
            continue

        print(f"\nProcessing {run} ...", end="", flush=True)
        run_maps: dict[str, np.ndarray] = {}
        run_ok = True
        for period, (start, end) in PERIODS.items():
            yearly_fields = []
            for year in range(start, end + 1):
                try:
                    field, lat, lon = load_year_field(run, year)
                    if reference_lat is None:
                        reference_lat, reference_lon = lat, lon
                    elif (
                        lat.shape != reference_lat.shape
                        or not np.allclose(lat, reference_lat, equal_nan=True)
                        or not np.allclose(lon, reference_lon, equal_nan=True)
                    ):
                        raise ValueError("Gitterkoordinaten weichen vom Referenzgitter ab")
                    yearly_fields.append(field)
                except Exception as exc:
                    run_ok = False
                    errors.append({
                        "run": run,
                        "year": year,
                        "period": period,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            expected = end - start + 1
            if len(yearly_fields) == expected:
                run_maps[period] = np.nanmean(np.stack(yearly_fields), axis=0)
            else:
                run_ok = False
        if run_ok:
            period_by_run[run] = run_maps
            print(" OK")
        else:
            print(" INCOMPLETE")

    if not period_by_run or reference_lat is None or reference_lon is None:
        raise RuntimeError("Keine vollstaendigen hurs-Laeufe gefunden")

    ensemble_maps = {
        period: np.nanmean(
            np.stack([run_maps[period] for run_maps in period_by_run.values()]),
            axis=0,
        )
        for period in PERIODS
    }
    error_frame = pd.DataFrame(
        errors, columns=["run", "year", "period", "error"]
    )
    return ensemble_maps, reference_lat, reference_lon, error_frame, len(period_by_run)


def load_sardinia_boundary() -> gpd.GeoDataFrame:
    if not SHAPE_FILE.exists():
        raise FileNotFoundError(f"GADM-Shapefile fehlt: {SHAPE_FILE}")
    regions = gpd.read_file(SHAPE_FILE)
    sardinia = regions[regions["NAME_1"].isin(["Sardegna", "Sardinia"])].copy()
    if sardinia.empty:
        raise ValueError("Sardinien wurde im GADM-Shapefile nicht gefunden")
    return sardinia.to_crs("EPSG:4326")


def boundary_clip_path(boundary: gpd.GeoDataFrame) -> MplPath:
    geometry = (
        boundary.geometry.union_all()
        if hasattr(boundary.geometry, "union_all")
        else boundary.geometry.unary_union
    )
    polygons = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    paths: list[MplPath] = []
    for polygon in polygons:
        for ring in [polygon.exterior, *polygon.interiors]:
            vertices = np.asarray(ring.coords, dtype=float)
            codes = np.full(len(vertices), MplPath.LINETO, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            codes[-1] = MplPath.CLOSEPOLY
            paths.append(MplPath(vertices, codes))
    return MplPath.make_compound_path(*paths)


def area_weighted_mean(field: np.ndarray, lat: np.ndarray) -> float:
    valid = np.isfinite(field) & np.isfinite(lat)
    weights = np.cos(np.deg2rad(lat[valid]))
    return float(np.average(field[valid], weights=weights))


def plot_maps(
    maps: dict[str, np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    boundary: gpd.GeoDataFrame,
) -> Path:
    all_values = np.concatenate([field[np.isfinite(field)] for field in maps.values()])
    vmin = np.floor(float(all_values.min()))
    vmax = np.ceil(float(all_values.max()))
    levels = np.arange(vmin, vmax + 1.0001, 1.0)
    norm = BoundaryNorm(levels, ncolors=256, clip=True)

    reference = maps["reference_1981_2010"]
    valid = np.isfinite(reference) & np.isfinite(lat) & np.isfinite(lon)
    extent = (
        float(lon[valid].min()) - 0.10,
        float(lon[valid].max()) + 0.10,
        float(lat[valid].min()) - 0.10,
        float(lat[valid].max()) + 0.10,
    )
    clip_path = boundary_clip_path(boundary)

    fig, axes = plt.subplots(1, 4, figsize=(17.0, 7.0))
    image = None
    for ax, period in zip(axes, PERIODS):
        field = maps[period]
        mean = area_weighted_mean(field, lat)
        image = ax.pcolormesh(
            lon,
            lat,
            field,
            shading="nearest",
            cmap="RdYlBu",
            norm=norm,
            rasterized=True,
        )
        image.set_clip_path(PathPatch(clip_path, transform=ax.transData))
        boundary.boundary.plot(ax=ax, color="#202020", linewidth=1.05, zorder=5)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"{PERIOD_LABELS[period]}\nIsland mean: {mean:.1f} %",
            fontsize=12,
            pad=10,
        )
        ax.set_xlabel("Longitude")
        ax.grid(color="#bdbdbd", linewidth=0.45, alpha=0.40)
        ax.set_facecolor("#eef3f5")
    axes[0].set_ylabel("Latitude")
    for ax in axes[1:]:
        ax.set_ylabel("")

    fig.suptitle(
        "Sardinia: absolute annual mean relative humidity by period",
        fontsize=18,
        y=0.965,
    )
    fig.subplots_adjust(left=0.05, right=0.96, top=0.78, bottom=0.20, wspace=0.10)
    color_axis = fig.add_axes([0.25, 0.075, 0.50, 0.028])
    colorbar = fig.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Annual mean relative humidity (%)")

    output = FIGURE_DIR / "75_spatial_absolute_relative_humidity_four_periods.png"
    fig.savefig(output, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def write_outputs(
    maps: dict[str, np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    n_runs: int,
) -> tuple[Path, Path]:
    rows = []
    reference_mean = area_weighted_mean(maps["reference_1981_2010"], lat)
    for period, field in maps.items():
        values = field[np.isfinite(field)]
        mean = area_weighted_mean(field, lat)
        rows.append({
            "period": period,
            "n_complete_runs": n_runs,
            "area_weighted_mean_relative_humidity_percent": mean,
            "change_from_reference_percentage_points": mean - reference_mean,
            "minimum_land_gridcell_percent": float(values.min()),
            "maximum_land_gridcell_percent": float(values.max()),
            "n_valid_land_cells": int(values.size),
        })
    summary_path = TABLE_DIR / "75_spatial_relative_humidity_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    dataset = xr.Dataset(
        {
            f"hurs_{period}": (("rlat", "rlon"), field)
            for period, field in maps.items()
        },
        coords={
            "lat": (("rlat", "rlon"), lat),
            "lon": (("rlat", "rlon"), lon),
            "rlat": np.arange(lat.shape[0]),
            "rlon": np.arange(lat.shape[1]),
        },
        attrs={
            "unit": "percent",
            "ensemble_method": "equal-weight mean of period climatologies",
            "n_complete_runs": n_runs,
        },
    )
    netcdf_path = TABLE_DIR / "75_spatial_relative_humidity_maps.nc"
    dataset.to_netcdf(netcdf_path)
    return summary_path, netcdf_path


def main() -> None:
    maps, lat, lon, errors, n_runs = collect_period_maps()
    errors_path = TABLE_DIR / "75_processing_errors.csv"
    errors.to_csv(errors_path, index=False)
    boundary = load_sardinia_boundary()
    figure = plot_maps(maps, lat, lon, boundary)
    summary, netcdf = write_outputs(maps, lat, lon, n_runs)

    print("\nValidation:")
    print(f"  complete_humidity_runs: {n_runs} (expected 25)")
    print(f"  grid_shape: {lat.shape}")
    print(f"  processing_errors: {len(errors)}")
    print("\nCreated figure:")
    print(f"  {figure}")
    print("\nCreated tables:")
    print(f"  {summary}")
    print(f"  {netcdf}")
    print(f"  {errors_path}")
    print("\nSkript 75 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
