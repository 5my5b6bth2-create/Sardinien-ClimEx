#!/usr/bin/env python3
"""Skript 74: Absolute raeumliche Temperaturklimatologie Sardiniens.

Das Skript liest die bereits mit Skript 73 erzeugten Ensemble-Karten und
stellt die absolute Jahresmitteltemperatur fuer vier Zeitraeume nebeneinander
dar. Alle Karten verwenden dieselbe Farbskala. Dadurch bleiben sowohl die
Erwaermung zwischen den Perioden als auch lokale Unterschiede zwischen
Gebirgs-, Binnen- und Kuestenregionen direkt vergleichbar.

Eingabe:
  7_tables/73_spatial_temperature_precipitation/
  73_spatial_climate_change_maps.nc

Ausgaben:
  6_figures/74_spatial_absolute_temperature/
  74_spatial_absolute_temperature_four_periods.png

  7_tables/74_spatial_absolute_temperature/
  74_spatial_absolute_temperature_summary.csv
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
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
INPUT_FILE = (
    OUTPUT_ROOT
    / "7_tables/73_spatial_temperature_precipitation"
    / "73_spatial_climate_change_maps.nc"
)
SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

FIGURE_DIR = OUTPUT_ROOT / "6_figures/74_spatial_absolute_temperature"
TABLE_DIR = OUTPUT_ROOT / "7_tables/74_spatial_absolute_temperature"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

PERIODS = (
    ("reference_1981_2010", "1981-2010\nReference"),
    ("near_2011_2039", "2011-2039\nNear Future"),
    ("mid_2040_2069", "2040-2069\nMid Future"),
    ("far_2070_2099", "2070-2099\nFar Future"),
)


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


def load_absolute_temperature_maps() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Eingabedatei fehlt: {INPUT_FILE}\n"
            "Bitte zuerst Skript 73 ausfuehren."
        )
    with xr.open_dataset(INPUT_FILE) as ds:
        lat = np.asarray(ds["lat"].values, dtype=float)
        lon = np.asarray(ds["lon"].values, dtype=float)
        reference = np.asarray(
            ds["tas_reference_1981_2010_reference"].values, dtype=float
        )
        maps = {"reference_1981_2010": reference}
        for key, _ in PERIODS[1:]:
            change = np.asarray(ds[f"tas_{key}_change"].values, dtype=float)
            maps[key] = reference + change
    return maps, lat, lon


def plot_maps(
    maps: dict[str, np.ndarray],
    lat: np.ndarray,
    lon: np.ndarray,
    boundary: gpd.GeoDataFrame,
) -> Path:
    all_values = np.concatenate(
        [field[np.isfinite(field)] for field in maps.values()]
    )
    vmin = np.floor(float(all_values.min()) * 2.0) / 2.0
    vmax = np.ceil(float(all_values.max()) * 2.0) / 2.0
    levels = np.arange(vmin, vmax + 0.5001, 0.5)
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
    for ax, (key, label) in zip(axes, PERIODS):
        field = maps[key]
        mean = area_weighted_mean(field, lat)
        image = ax.pcolormesh(
            lon,
            lat,
            field,
            shading="nearest",
            cmap="RdYlBu_r",
            norm=norm,
            rasterized=True,
        )
        image.set_clip_path(PathPatch(clip_path, transform=ax.transData))
        boundary.boundary.plot(ax=ax, color="#202020", linewidth=1.05, zorder=5)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{label}\nIsland mean: {mean:.1f} degC", fontsize=12, pad=10)
        ax.set_xlabel("Longitude")
        ax.grid(color="#bdbdbd", linewidth=0.45, alpha=0.40)
        ax.set_facecolor("#eef3f5")
    axes[0].set_ylabel("Latitude")
    for ax in axes[1:]:
        ax.set_ylabel("")

    fig.suptitle(
        "Sardinia: absolute annual mean temperature by period",
        fontsize=18,
        y=0.965,
    )
    fig.subplots_adjust(left=0.05, right=0.96, top=0.78, bottom=0.20, wspace=0.10)
    color_axis = fig.add_axes([0.25, 0.075, 0.50, 0.028])
    colorbar = fig.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Annual mean temperature (degC)")

    output = FIGURE_DIR / "74_spatial_absolute_temperature_four_periods.png"
    fig.savefig(output, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def write_summary(maps: dict[str, np.ndarray], lat: np.ndarray) -> Path:
    rows = []
    reference_mean = area_weighted_mean(maps["reference_1981_2010"], lat)
    for key, label in PERIODS:
        field = maps[key]
        values = field[np.isfinite(field)]
        mean = area_weighted_mean(field, lat)
        rows.append(
            {
                "period": key,
                "label": label.replace("\n", " "),
                "area_weighted_mean_degC": mean,
                "change_from_reference_degC": mean - reference_mean,
                "minimum_land_gridcell_degC": float(values.min()),
                "maximum_land_gridcell_degC": float(values.max()),
                "n_valid_land_cells": int(values.size),
            }
        )
    output = TABLE_DIR / "74_spatial_absolute_temperature_summary.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def main() -> None:
    print("=" * 78)
    print("SCRIPT 74: ABSOLUTE SPATIAL TEMPERATURE CLIMATOLOGY")
    print("=" * 78)
    maps, lat, lon = load_absolute_temperature_maps()
    boundary = load_sardinia_boundary()
    figure = plot_maps(maps, lat, lon, boundary)
    summary = write_summary(maps, lat)
    print("\nCreated figure:")
    print(f"  {figure}")
    print("\nCreated table:")
    print(f"  {summary}")
    print("\nSkript 74 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
