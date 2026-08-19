#!/usr/bin/env python3
"""Skript 76: Absolute raeumliche Jahresniederschlaege Sardiniens.

Berechnet fuer jeden der 26 Ensemblelaeufe zuerst die mittlere jaehrliche
Niederschlagssumme in vier Perioden. Danach werden die Laufklimatologien mit
gleichem Gewicht gemittelt und auf einer gemeinsamen absoluten Farbskala
gezeichnet. Die Gitterfelder werden exakt an der GADM-Kuestenlinie Sardiniens
ausgeschnitten.

Ausgaben:
  6_figures/76_spatial_absolute_precipitation/
  76_spatial_absolute_precipitation_four_periods.png

  7_tables/76_spatial_absolute_precipitation/
  76_spatial_absolute_precipitation_summary.csv
  76_processing_errors.csv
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
FIGURE_DIR = OUTPUT_ROOT / "6_figures/76_spatial_absolute_precipitation"
TABLE_DIR = OUTPUT_ROOT / "7_tables/76_spatial_absolute_precipitation"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
PERIODS = (
    ("reference_1981_2010", 1981, 2010, "1981-2010\nReference"),
    ("near_2011_2039", 2011, 2039, "2011-2039\nNear Future"),
    ("mid_2040_2069", 2040, 2069, "2040-2069\nMid Future"),
    ("far_2070_2099", 2070, 2099, "2070-2099\nFar Future"),
)


def yearly_path(run: str, year: int) -> Path:
    folder = DATA_ROOT / run / "pr" / "yearly"
    candidates = (
        folder / f"pr_{run}_{year}_yearly.nc",
        folder / f"{year}.nc",
        folder / f"pr_{year}.nc",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Keine eindeutige pr-Jahresdatei: {run}, {year}")


def load_year(run: str, year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = yearly_path(run, year)
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as ds:
        name = "pr" if "pr" in ds else next(
            name for name, da in ds.data_vars.items()
            if "time" in da.dims and np.issubdtype(da.dtype, np.number)
        )
        values = np.asarray(
            ds[name].astype("float64").squeeze("time", drop=True).values,
            dtype=float,
        )
        lat = np.asarray(ds["lat"].values, dtype=float)
        lon = np.asarray(ds["lon"].values, dtype=float)
        units = str(ds[name].attrs.get("units", "")).lower()

    normalized = units.replace(" ", "").replace("**", "^")
    if "kgm-2s-1" in normalized or "kgm^-2s^-1" in normalized:
        values = values * 86400.0 * 365.0
    elif units.strip() in {"mm/day", "mm d-1", "mm day-1"}:
        values = values * 365.0
    if values.shape != lat.shape or values.shape != lon.shape:
        raise ValueError(f"Inkompatible Gitterform in {path}")
    return values, lat, lon


def collect_maps() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DataFrame]:
    run_maps: dict[str, list[np.ndarray]] = {key: [] for key, *_ in PERIODS}
    errors: list[dict] = []
    reference_lat = reference_lon = None

    for run in RUNS:
        print(f"Processing {run} ...", end="", flush=True)
        complete = True
        local: dict[str, np.ndarray] = {}
        for key, start, end, _ in PERIODS:
            years = []
            for year in range(start, end + 1):
                try:
                    values, lat, lon = load_year(run, year)
                    if reference_lat is None:
                        reference_lat, reference_lon = lat, lon
                    elif (
                        lat.shape != reference_lat.shape
                        or not np.allclose(lat, reference_lat, equal_nan=True)
                        or not np.allclose(lon, reference_lon, equal_nan=True)
                    ):
                        raise ValueError("Gitterkoordinaten weichen ab")
                    years.append(values)
                except Exception as exc:
                    errors.append({
                        "run": run,
                        "year": year,
                        "period": key,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    complete = False
            if len(years) == end - start + 1:
                local[key] = np.nanmean(np.stack(years), axis=0)
            else:
                complete = False
        if complete:
            for key in run_maps:
                run_maps[key].append(local[key])
            print(" OK")
        else:
            print(" INCOMPLETE")

    if reference_lat is None or reference_lon is None:
        raise RuntimeError("Kein raeumliches Gitter geladen")
    maps = {
        key: np.nanmean(np.stack(fields), axis=0)
        for key, fields in run_maps.items() if fields
    }
    if any(len(fields) != len(RUNS) for fields in run_maps.values()):
        raise RuntimeError("Nicht alle 26 Laeufe sind vollstaendig; Fehlerdatei pruefen")
    return maps, reference_lat, reference_lon, pd.DataFrame(
        errors, columns=["run", "year", "period", "error"]
    )


def sardinia_boundary() -> gpd.GeoDataFrame:
    regions = gpd.read_file(SHAPE_FILE)
    sardinia = regions[regions["NAME_1"].isin(["Sardegna", "Sardinia"])].copy()
    if sardinia.empty:
        raise ValueError("Sardinien nicht im GADM-Shapefile gefunden")
    return sardinia.to_crs("EPSG:4326")


def clip_path(boundary: gpd.GeoDataFrame) -> MplPath:
    geometry = (
        boundary.geometry.union_all()
        if hasattr(boundary.geometry, "union_all")
        else boundary.geometry.unary_union
    )
    polygons = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    paths = []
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
    return float(np.average(field[valid], weights=np.cos(np.deg2rad(lat[valid]))))


def plot_maps(
    maps: dict[str, np.ndarray], lat: np.ndarray, lon: np.ndarray,
    boundary: gpd.GeoDataFrame,
) -> Path:
    values = np.concatenate([field[np.isfinite(field)] for field in maps.values()])
    vmin = 300.0
    vmax = float(np.ceil(np.nanpercentile(values, 99) / 50.0) * 50.0)
    levels = np.arange(vmin, vmax + 50.1, 50.0)
    norm = BoundaryNorm(levels, ncolors=256, clip=True)
    reference = maps["reference_1981_2010"]
    valid = np.isfinite(reference) & np.isfinite(lat) & np.isfinite(lon)
    extent = (
        float(lon[valid].min()) - 0.10, float(lon[valid].max()) + 0.10,
        float(lat[valid].min()) - 0.10, float(lat[valid].max()) + 0.10,
    )
    clipping = clip_path(boundary)

    fig, axes = plt.subplots(1, 4, figsize=(17.0, 7.0))
    image = None
    for ax, (key, _, _, label) in zip(axes, PERIODS):
        field = maps[key]
        mean = area_weighted_mean(field, lat)
        image = ax.pcolormesh(
            lon, lat, field, shading="nearest", cmap="YlGnBu",
            norm=norm, rasterized=True,
        )
        image.set_clip_path(PathPatch(clipping, transform=ax.transData))
        boundary.boundary.plot(ax=ax, color="#202020", linewidth=1.05, zorder=5)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{label}\nIsland mean: {mean:.0f} mm/year", fontsize=12, pad=10)
        ax.set_xlabel("Longitude")
        ax.grid(color="#bdbdbd", linewidth=0.45, alpha=0.40)
        ax.set_facecolor("#eef3f5")
    axes[0].set_ylabel("Latitude")
    for ax in axes[1:]:
        ax.set_ylabel("")

    fig.suptitle(
        "Sardinia: absolute annual precipitation by period",
        fontsize=18, y=0.965,
    )
    fig.subplots_adjust(left=0.05, right=0.96, top=0.78, bottom=0.20, wspace=0.10)
    color_axis = fig.add_axes([0.25, 0.075, 0.50, 0.028])
    colorbar = fig.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Annual precipitation (mm/year)")
    output = FIGURE_DIR / "76_spatial_absolute_precipitation_four_periods.png"
    fig.savefig(output, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def write_summary(maps: dict[str, np.ndarray], lat: np.ndarray) -> Path:
    reference = area_weighted_mean(maps["reference_1981_2010"], lat)
    rows = []
    for key, _, _, label in PERIODS:
        field = maps[key]
        finite = field[np.isfinite(field)]
        mean = area_weighted_mean(field, lat)
        rows.append({
            "period": key,
            "label": label.replace("\n", " "),
            "area_weighted_mean_mm_per_year": mean,
            "absolute_change_from_reference_mm_per_year": mean - reference,
            "relative_change_from_reference_percent": 100.0 * (mean - reference) / reference,
            "minimum_land_gridcell_mm_per_year": float(finite.min()),
            "maximum_land_gridcell_mm_per_year": float(finite.max()),
            "n_valid_land_cells": int(finite.size),
        })
    output = TABLE_DIR / "76_spatial_absolute_precipitation_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def main() -> None:
    print("=" * 78)
    print("SCRIPT 76: ABSOLUTE SPATIAL PRECIPITATION CLIMATOLOGY")
    print("=" * 78)
    maps, lat, lon, errors = collect_maps()
    errors.to_csv(TABLE_DIR / "76_processing_errors.csv", index=False)
    boundary = sardinia_boundary()
    figure = plot_maps(maps, lat, lon, boundary)
    summary = write_summary(maps, lat)
    print("\nCreated figure:")
    print(f"  {figure}")
    print("\nCreated table:")
    print(f"  {summary}")
    print("\nSkript 76 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
