#!/usr/bin/env python3
"""Skript 73: Raeumliche Klimaaenderung von Temperatur und Niederschlag.

Erzeugt Sardinien-Karten aus den jaehrlichen, landmaskierten ClimEx-Daten:

- Temperaturklima aller vier Perioden als absolute Werte auf gemeinsamer Skala
- Niederschlagsreferenz als absoluter Wert
- Niederschlagsaenderungen 2011-2039, 2040-2069 und 2070-2099
  gegen die Referenz

Temperatur wird als absolute Aenderung in Grad Celsius dargestellt.
Niederschlag wird als relative Aenderung in Prozent dargestellt. Die
Aenderungen werden zuerst je Ensemblelauf gegen dessen eigene Referenz
berechnet und danach ueber die 26 Laeufe gemittelt. Dadurch werden
systematische Unterschiede zwischen den Modellklimatologien nicht mit dem
Klimaaenderungssignal verwechselt.
"""
from __future__ import annotations

import os
from pathlib import Path
import textwrap

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
TABLE_DIR = OUTPUT_ROOT / "7_tables/73_spatial_temperature_precipitation"
FIGURE_DIR = OUTPUT_ROOT / "6_figures/73_spatial_temperature_precipitation"
SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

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
VARIABLES = {
    "tas": {
        "long_name": "Annual mean temperature",
        "reference_unit": "degC",
        "change_unit": "degC",
    },
    "pr": {
        "long_name": "Annual precipitation",
        "reference_unit": "mm/year",
        "change_unit": "%",
    },
}


def yearly_path(run: str, variable: str, year: int) -> Path:
    folder = DATA_ROOT / run / variable / "yearly"
    candidates = [
        folder / f"{variable}_{run}_{year}_yearly.nc",
        folder / f"{year}.nc",
        folder / f"{variable}_{year}.nc",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Keine eindeutige {variable}-Jahresdatei fuer {run}, {year}: {folder}")


def load_year_field(run: str, variable: str, year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = yearly_path(run, variable, year)
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as ds:
        if variable not in ds:
            candidates = [name for name, da in ds.data_vars.items()
                          if "time" in da.dims and np.issubdtype(da.dtype, np.number)]
            if len(candidates) != 1:
                raise ValueError(f"Variable {variable} nicht eindeutig in {path}")
            name = candidates[0]
        else:
            name = variable
        da = ds[name].astype("float64").squeeze("time", drop=True).load()
        lat = np.asarray(ds["lat"].values, float)
        lon = np.asarray(ds["lon"].values, float)
        values = np.asarray(da.values, float)
        units = str(ds[name].attrs.get("units", "")).lower()

    if variable == "tas" and ("kelvin" in units or units.strip() == "k"):
        values = values - 273.15
    if variable == "pr":
        # Defensive conversion only; the current yearly files already use mm/year.
        normalized = units.replace(" ", "").replace("**", "^")
        if "kgm-2s-1" in normalized or "kgm^-2s^-1" in normalized:
            values = values * 86400.0 * 365.0
        elif units.strip() in {"mm/day", "mm d-1", "mm day-1"}:
            values = values * 365.0
    if values.shape != lat.shape or values.shape != lon.shape:
        raise ValueError(f"Inkonsistente Gitterform in {path}")
    return values, lat, lon


def load_sardinia_boundary() -> gpd.GeoDataFrame:
    if not SHAPE_FILE.exists():
        raise FileNotFoundError(f"GADM-Shapefile fehlt: {SHAPE_FILE}")
    regions = gpd.read_file(SHAPE_FILE)
    if "NAME_1" not in regions:
        raise ValueError("NAME_1 fehlt im GADM-Level-1-Shapefile")
    sardinia = regions[regions.NAME_1.isin(["Sardegna", "Sardinia"])].copy()
    if sardinia.empty:
        raise ValueError("Sardinien wurde im Shapefile nicht gefunden")
    return sardinia.to_crs("EPSG:4326")


def collect_period_climatologies() -> tuple[dict, np.ndarray, np.ndarray, pd.DataFrame]:
    results: dict[str, dict[str, dict[str, np.ndarray]]] = {
        variable: {} for variable in VARIABLES}
    errors = []
    reference_lat = reference_lon = None

    print("=" * 78)
    print("SCRIPT 73: SPATIAL TEMPERATURE AND PRECIPITATION CHANGE")
    print("=" * 78)

    for variable in VARIABLES:
        print(f"\nVariable: {variable}")
        for run in RUNS:
            print(f"  Processing {run} ...", end="", flush=True)
            period_fields = {}
            run_ok = True
            for period, (start, end) in PERIODS.items():
                yearly = []
                for year in range(start, end + 1):
                    try:
                        values, lat, lon = load_year_field(run, variable, year)
                        if reference_lat is None:
                            reference_lat, reference_lon = lat, lon
                        elif (lat.shape != reference_lat.shape
                              or not np.allclose(lat, reference_lat, equal_nan=True)
                              or not np.allclose(lon, reference_lon, equal_nan=True)):
                            raise ValueError("Gitterkoordinaten weichen vom Referenzgitter ab")
                        yearly.append(values)
                    except Exception as exc:
                        errors.append({
                            "variable": variable, "run": run, "year": year,
                            "period": period,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        run_ok = False
                expected = end - start + 1
                if len(yearly) == expected:
                    period_fields[period] = np.nanmean(np.stack(yearly), axis=0)
                else:
                    run_ok = False
            if run_ok:
                results[variable][run] = period_fields
                print(" OK")
            else:
                print(" INCOMPLETE")

    if reference_lat is None or reference_lon is None:
        raise RuntimeError("Kein raeumliches Referenzgitter geladen")
    return results, reference_lat, reference_lon, pd.DataFrame(
        errors, columns=["variable", "run", "year", "period", "error"])


def ensemble_maps(run_climatologies: dict) -> dict[str, dict[str, np.ndarray]]:
    maps = {}
    for variable, runs in run_climatologies.items():
        if not runs:
            raise RuntimeError(f"Keine vollstaendigen Laeufe fuer {variable}")
        references = np.stack([
            periods["reference_1981_2010"] for periods in runs.values()])
        variable_maps = {
            "reference_1981_2010": np.nanmean(references, axis=0),
        }
        for period in ("near_2011_2039", "mid_2040_2069", "far_2070_2099"):
            changes = []
            for periods in runs.values():
                ref = periods["reference_1981_2010"]
                future = periods[period]
                if variable == "tas":
                    change = future - ref
                else:
                    change = np.where(np.abs(ref) > 1e-6,
                                      100.0 * (future - ref) / ref, np.nan)
                changes.append(change)
            variable_maps[period] = np.nanmean(np.stack(changes), axis=0)
        maps[variable] = variable_maps
    return maps


def finite_extent(lon: np.ndarray, lat: np.ndarray, field: np.ndarray) -> tuple[float, float, float, float]:
    valid = np.isfinite(field) & np.isfinite(lon) & np.isfinite(lat)
    if not valid.any():
        raise ValueError("Keine gueltigen Kartenwerte")
    return (float(lon[valid].min()) - .12, float(lon[valid].max()) + .12,
            float(lat[valid].min()) - .12, float(lat[valid].max()) + .12)


def rounded_symmetric_limit(fields: list[np.ndarray], step: float) -> float:
    values = np.concatenate([np.abs(f[np.isfinite(f)]) for f in fields])
    robust = float(np.nanpercentile(values, 99))
    maximum = float(np.nanmax(values))
    target = max(robust, 0.85 * maximum, step)
    return float(np.ceil(target / step) * step)


def style_map_axis(ax, boundary: gpd.GeoDataFrame,
                   extent: tuple[float, float, float, float]) -> None:
    boundary.boundary.plot(ax=ax, color="#202020", linewidth=1.0, zorder=5)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(color="#bdbdbd", linewidth=.45, alpha=.45)
    ax.set_facecolor("#eef3f5")


def boundary_clip_path(boundary: gpd.GeoDataFrame) -> MplPath:
    """Convert all Sardinia polygons to one Matplotlib clipping path."""
    geometry = (boundary.geometry.union_all()
                if hasattr(boundary.geometry, "union_all")
                else boundary.geometry.unary_union)
    polygons = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    paths = []
    for polygon in polygons:
        rings = [polygon.exterior, *polygon.interiors]
        for ring in rings:
            vertices = np.asarray(ring.coords, float)
            codes = np.full(len(vertices), MplPath.LINETO, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            codes[-1] = MplPath.CLOSEPOLY
            paths.append(MplPath(vertices, codes))
    if not paths:
        raise ValueError("Sardinien-Geometrie enthaelt keine Polygone")
    return MplPath.make_compound_path(*paths)


def clip_to_sardinia(mesh, ax, clip_path: MplPath) -> None:
    """Clip coloured grid cells exactly to the Sardinia coastline."""
    mesh.set_clip_path(PathPatch(clip_path, transform=ax.transData))


def plot_four_panel(variable: str, maps: dict[str, np.ndarray],
                    lon: np.ndarray, lat: np.ndarray,
                    boundary: gpd.GeoDataFrame) -> Path:
    reference = maps["reference_1981_2010"]
    future_keys = ["near_2011_2039", "mid_2040_2069", "far_2070_2099"]
    future = [maps[key] for key in future_keys]
    extent = finite_extent(lon, lat, reference)
    clip_path = boundary_clip_path(boundary)

    fig, axes = plt.subplots(1, 4, figsize=(16, 6.8), constrained_layout=False)
    if variable == "tas":
        ref_cmap, change_cmap = "YlOrRd", "YlOrRd"
        ref_label, change_label = "Annual mean temperature (degC)", "Change (degC)"
        change_norm = Normalize(vmin=0.0, vmax=5.5)
    else:
        ref_cmap, change_cmap = "YlGnBu", "RdBu"
        ref_label, change_label = "Annual precipitation (mm/year)", "Relative change (%)"
        limit = rounded_symmetric_limit(future, 5.0)
        change_norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    valid_ref = reference[np.isfinite(reference)]
    ref_vmin = float(np.nanpercentile(valid_ref, 2))
    ref_vmax = float(np.nanpercentile(valid_ref, 98))
    ref_plot = axes[0].pcolormesh(
        lon, lat, reference, shading="nearest", cmap=ref_cmap,
        vmin=ref_vmin, vmax=ref_vmax, rasterized=True)
    clip_to_sardinia(ref_plot, axes[0], clip_path)
    style_map_axis(axes[0], boundary, extent)
    axes[0].set_title(PERIOD_LABELS["reference_1981_2010"], fontsize=12)

    change_plot = None
    for ax, key, field in zip(axes[1:], future_keys, future):
        change_plot = ax.pcolormesh(
            lon, lat, field, shading="nearest", cmap=change_cmap,
            norm=change_norm, rasterized=True)
        clip_to_sardinia(change_plot, ax, clip_path)
        style_map_axis(ax, boundary, extent)
        ax.set_title(PERIOD_LABELS[key] + "\nvs. 1981-2010", fontsize=12)

    for ax in axes[1:]:
        ax.set_ylabel("")
    title = ("Spatial change in annual mean temperature" if variable == "tas"
             else "Spatial change in annual precipitation")
    fig.suptitle(title, fontsize=17, y=.965)
    fig.subplots_adjust(left=.055, right=.94, top=.78, bottom=.22, wspace=.12)
    cax_ref = fig.add_axes([.065, .085, .19, .024])
    cb_ref = fig.colorbar(ref_plot, cax=cax_ref, orientation="horizontal")
    cb_ref.set_label(ref_label)
    cax_change = fig.add_axes([.36, .085, .50, .024])
    cb_change = fig.colorbar(change_plot, cax=cax_change, orientation="horizontal")
    cb_change.set_label(change_label)
    path = FIGURE_DIR / f"73_spatial_{variable}_four_periods.png"
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_temperature_absolute_periods(
        maps: dict[str, np.ndarray], lon: np.ndarray, lat: np.ndarray,
        boundary: gpd.GeoDataFrame) -> Path:
    """Plot absolute ensemble-mean temperature in all four periods.

    Future absolute climatologies equal the ensemble reference climatology plus
    the ensemble-mean change.  One shared scale preserves both the warming
    level and the spatial coastal/inland and elevation-related contrasts.
    """
    order = list(PERIODS)
    reference = maps["reference_1981_2010"]
    absolute = {"reference_1981_2010": reference}
    for key in order[1:]:
        absolute[key] = reference + maps[key]

    extent = finite_extent(lon, lat, reference)
    clip_path = boundary_clip_path(boundary)
    all_values = np.concatenate([
        field[np.isfinite(field)] for field in absolute.values()])
    vmin = np.floor(np.nanpercentile(all_values, 1) * 2.0) / 2.0
    vmax = np.ceil(np.nanpercentile(all_values, 99) * 2.0) / 2.0
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(1, 4, figsize=(16, 6.8), constrained_layout=False)
    plot = None
    for ax, key in zip(axes, order):
        field = absolute[key]
        mean = area_weighted_mean(field, lat)
        plot = ax.pcolormesh(
            lon, lat, field, shading="nearest", cmap="YlOrRd", norm=norm,
            rasterized=True)
        clip_to_sardinia(plot, ax, clip_path)
        style_map_axis(ax, boundary, extent)
        ax.set_title(PERIOD_LABELS[key] + f"\nIsland mean: {mean:.1f} degC",
                     fontsize=11.5, pad=10)
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("Annual mean temperature by period", fontsize=17, y=.965)
    fig.subplots_adjust(left=.055, right=.945, top=.76, bottom=.22, wspace=.12)
    cax = fig.add_axes([.28, .085, .44, .024])
    cb = fig.colorbar(plot, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Annual mean temperature (degC)")
    path = FIGURE_DIR / "73_spatial_tas_four_periods.png"
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_temperature_spatial_contrast(
        maps: dict[str, np.ndarray], lon: np.ndarray, lat: np.ndarray,
        boundary: gpd.GeoDataFrame) -> Path:
    """Show local departures from Sardinia's mean warming.

    The normal temperature map deliberately uses one 0--5.5 degC scale so the
    magnitude remains comparable between periods.  Because the island-wide
    warming dominates, small coastal/inland contrasts are difficult to see.
    This complementary figure subtracts the area-weighted Sardinia mean from
    every future change field.  It therefore shows *where warming is stronger
    or weaker than the island average*, not warming versus the reference.
    """
    future_keys = ["near_2011_2039", "mid_2040_2069", "far_2070_2099"]
    reference = maps["reference_1981_2010"]
    extent = finite_extent(lon, lat, reference)
    clip_path = boundary_clip_path(boundary)

    centered = []
    means = []
    for key in future_keys:
        field = maps[key]
        mean = area_weighted_mean(field, lat)
        means.append(mean)
        centered.append(field - mean)

    all_values = np.concatenate([x[np.isfinite(x)] for x in centered])
    limit = max(.1, np.ceil(np.nanmax(np.abs(all_values)) * 10.0) / 10.0)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6), constrained_layout=False)
    change_plot = None
    for ax, key, field, mean in zip(axes, future_keys, centered, means):
        change_plot = ax.pcolormesh(
            lon, lat, field, shading="nearest", cmap="RdBu_r", norm=norm,
            rasterized=True)
        clip_to_sardinia(change_plot, ax, clip_path)
        style_map_axis(ax, boundary, extent)
        ax.set_title(PERIOD_LABELS[key] + f"\nIsland mean: +{mean:.2f} degC",
                     fontsize=12)
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle(
        "Spatial contrast in warming relative to the Sardinia-wide mean",
        fontsize=17, y=.98)
    fig.subplots_adjust(left=.06, right=.94, top=.82, bottom=.18, wspace=.12)
    cax = fig.add_axes([.25, .075, .50, .027])
    cb = fig.colorbar(change_plot, cax=cax, orientation="horizontal")
    cb.set_label("Local deviation from island-mean warming (degC)")
    path = FIGURE_DIR / "73_spatial_tas_relative_warming_pattern.png"
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_combined(maps: dict, lon: np.ndarray, lat: np.ndarray,
                  boundary: gpd.GeoDataFrame) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(16, 12.8), constrained_layout=False)
    order = list(PERIODS)
    clip_path = boundary_clip_path(boundary)

    # Row 1: absolute temperature in all periods on one shared scale.
    tas_ref = maps["tas"]["reference_1981_2010"]
    tas_abs = {order[0]: tas_ref}
    for key in order[1:]:
        tas_abs[key] = tas_ref + maps["tas"][key]
    tas_values = np.concatenate([x[np.isfinite(x)] for x in tas_abs.values()])
    tas_norm = Normalize(
        vmin=np.floor(np.nanpercentile(tas_values, 1) * 2) / 2,
        vmax=np.ceil(np.nanpercentile(tas_values, 99) * 2) / 2)
    tas_extent = finite_extent(lon, lat, tas_ref)
    tas_plot = None
    for col, key in enumerate(order):
        field = tas_abs[key]
        tas_plot = axes[0, col].pcolormesh(
            lon, lat, field, shading="nearest", cmap="YlOrRd", norm=tas_norm,
            rasterized=True)
        clip_to_sardinia(tas_plot, axes[0, col], clip_path)
        style_map_axis(axes[0, col], boundary, tas_extent)
        mean = area_weighted_mean(field, lat)
        axes[0, col].set_title(
            PERIOD_LABELS[key] + f"\nIsland mean: {mean:.1f} degC",
            fontsize=10.5, pad=8)
        if col:
            axes[0, col].set_ylabel("")

    # Row 2: absolute reference precipitation followed by relative changes.
    pr_ref = maps["pr"]["reference_1981_2010"]
    pr_future = [maps["pr"][key] for key in order[1:]]
    pr_extent = finite_extent(lon, lat, pr_ref)
    valid_pr = pr_ref[np.isfinite(pr_ref)]
    pr_ref_plot = axes[1, 0].pcolormesh(
        lon, lat, pr_ref, shading="nearest", cmap="YlGnBu",
        vmin=np.nanpercentile(valid_pr, 2), vmax=np.nanpercentile(valid_pr, 98),
        rasterized=True)
    clip_to_sardinia(pr_ref_plot, axes[1, 0], clip_path)
    style_map_axis(axes[1, 0], boundary, pr_extent)
    axes[1, 0].set_title(PERIOD_LABELS[order[0]], fontsize=10.5, pad=8)
    pr_limit = rounded_symmetric_limit(pr_future, 5.0)
    pr_norm = TwoSlopeNorm(vmin=-pr_limit, vcenter=0, vmax=pr_limit)
    pr_change_plot = None
    for col, key in enumerate(order[1:], 1):
        pr_change_plot = axes[1, col].pcolormesh(
            lon, lat, maps["pr"][key], shading="nearest", cmap="RdBu",
            norm=pr_norm, rasterized=True)
        clip_to_sardinia(pr_change_plot, axes[1, col], clip_path)
        style_map_axis(axes[1, col], boundary, pr_extent)
        axes[1, col].set_title(
            PERIOD_LABELS[key] + "\nvs. 1981-2010", fontsize=10.5, pad=8)
        axes[1, col].set_ylabel("")

    axes[0, 0].text(-.24, .5, "TEMPERATURE", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=12,
                    weight="bold")
    axes[1, 0].text(-.24, .5, "PRECIPITATION", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=12,
                    weight="bold")
    fig.suptitle("Sardinia: ensemble-mean spatial climate", fontsize=18, y=.975)
    fig.subplots_adjust(left=.07, right=.97, top=.89, bottom=.12,
                        wspace=.12, hspace=.50)

    # Explicit colour-bar axes keep legends clear of maps, titles and labels.
    cax_tas = fig.add_axes([.28, .505, .44, .018])
    cb_tas = fig.colorbar(tas_plot, cax=cax_tas, orientation="horizontal",
                          extend="both")
    cb_tas.set_label("Annual mean temperature (degC)")
    cax_pr_ref = fig.add_axes([.075, .045, .19, .018])
    cb_pr_ref = fig.colorbar(pr_ref_plot, cax=cax_pr_ref,
                             orientation="horizontal")
    cb_pr_ref.set_label("Annual precipitation (mm/year)")
    cax_pr_change = fig.add_axes([.38, .045, .48, .018])
    cb_pr_change = fig.colorbar(pr_change_plot, cax=cax_pr_change,
                                orientation="horizontal")
    cb_pr_change.set_label("Relative precipitation change (%)")
    path = FIGURE_DIR / "73_spatial_temperature_precipitation_combined.png"
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def area_weighted_mean(field: np.ndarray, lat: np.ndarray) -> float:
    valid = np.isfinite(field) & np.isfinite(lat)
    weights = np.cos(np.deg2rad(lat[valid]))
    return float(np.average(field[valid], weights=weights))


def write_outputs(maps: dict, lat: np.ndarray, lon: np.ndarray,
                  run_climatologies: dict) -> tuple[Path, Path, pd.DataFrame]:
    dataset_vars = {}
    rows = []
    for variable, variable_maps in maps.items():
        for period, field in variable_maps.items():
            suffix = "reference" if period == "reference_1981_2010" else "change"
            dataset_vars[f"{variable}_{period}_{suffix}"] = (("rlat", "rlon"), field)
        row = {"variable": variable,
               "n_complete_runs": len(run_climatologies[variable])}
        for period, field in variable_maps.items():
            row[f"area_weighted_{period}"] = area_weighted_mean(field, lat)
        rows.append(row)

    ds = xr.Dataset(
        dataset_vars,
        coords={
            "lat": (("rlat", "rlon"), lat),
            "lon": (("rlat", "rlon"), lon),
            "rlat": np.arange(lat.shape[0]),
            "rlon": np.arange(lat.shape[1]),
        },
        attrs={
            "reference_period": "1981-2010",
            "temperature_change_unit": "degC",
            "precipitation_change_unit": "percent",
            "ensemble_method": "change per run, followed by equal-weight ensemble mean",
        },
    )
    netcdf_path = TABLE_DIR / "73_spatial_climate_change_maps.nc"
    ds.to_netcdf(netcdf_path)

    grid = pd.DataFrame({"latitude": lat.ravel(), "longitude": lon.ravel()})
    for variable, variable_maps in maps.items():
        for period, field in variable_maps.items():
            grid[f"{variable}_{period}"] = field.ravel()
    grid = grid.dropna(subset=["tas_reference_1981_2010",
                              "pr_reference_1981_2010"], how="all")
    csv_path = TABLE_DIR / "73_spatial_climate_change_grid.csv"
    grid.to_csv(csv_path, index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "73_spatial_area_weighted_summary.csv", index=False)
    return netcdf_path, csv_path, summary


def create_key_findings_pdf(summary: pd.DataFrame, figure_paths: list[Path]) -> Path:
    path = FIGURE_DIR / "73_Key_findings_spatial_climate_change.pdf"
    tas = summary.set_index("variable").loc["tas"]
    pr = summary.set_index("variable").loc["pr"]
    lines = [
        f"Far-future area-weighted warming: {tas.area_weighted_far_2070_2099:.2f} degC relative to 1981-2010.",
        f"Far-future area-weighted precipitation change: {pr.area_weighted_far_2070_2099:.1f}% relative to 1981-2010.",
        "Temperature changes are absolute differences; precipitation changes are relative percentages.",
        "Changes were calculated separately for each model run and then averaged across the ensemble.",
        "Maps show the regional pattern on the landmasked ClimEx grid; the GADM boundary is used only as a geographic outline.",
    ]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.07, .94, "Key findings: Spatial climate change", fontsize=19,
                 weight="bold")
        fig.text(.07, .905, "Sardinia - temperature and precipitation",
                 fontsize=12, color="#444444")
        y = .85
        for line in lines:
            wrapped = textwrap.fill(line, 88)
            fig.text(.09, y, u"\u2022 " + wrapped, fontsize=11, va="top")
            y -= .047 + .02 * wrapped.count("\n")
        fig.text(.07, y - .02, "Interpretation note", fontsize=13, weight="bold")
        note = (
            "The maps describe ensemble-mean climatic changes. They do not show "
            "statistical significance or model agreement. A separate robustness map "
            "can later show the fraction of ensemble members agreeing on the sign of "
            "change at each grid cell.")
        fig.text(.07, y - .065, textwrap.fill(note, 92), fontsize=10.5, va="top")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        combined = next((p for p in figure_paths if "combined" in p.name), None)
        if combined is not None:
            image = plt.imread(combined)
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            ax.imshow(image); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return path


def main() -> None:
    run_climatologies, lat, lon, errors = collect_period_climatologies()
    errors.to_csv(TABLE_DIR / "73_processing_errors.csv", index=False)
    maps = ensemble_maps(run_climatologies)
    boundary = load_sardinia_boundary()

    figures = [
        plot_temperature_absolute_periods(maps["tas"], lon, lat, boundary),
        plot_four_panel("pr", maps["pr"], lon, lat, boundary),
    ]
    figures.append(plot_temperature_spatial_contrast(
        maps["tas"], lon, lat, boundary))
    figures.append(plot_combined(maps, lon, lat, boundary))
    netcdf_path, csv_path, summary = write_outputs(
        maps, lat, lon, run_climatologies)
    pdf_path = create_key_findings_pdf(summary, figures)

    print("\nValidation:")
    print(f"  complete_temperature_runs: {len(run_climatologies['tas'])} "
          f"(expected {len(RUNS)})")
    print(f"  complete_precipitation_runs: {len(run_climatologies['pr'])} "
          f"(expected {len(RUNS)})")
    print(f"  grid_shape: {lat.shape}")
    print(f"  valid_temperature_cells: "
          f"{np.isfinite(maps['tas']['reference_1981_2010']).sum()}")
    print(f"  valid_precipitation_cells: "
          f"{np.isfinite(maps['pr']['reference_1981_2010']).sum()}")
    print(f"  processing_errors: {len(errors)}")
    if (len(run_climatologies["tas"]) != len(RUNS)
            or len(run_climatologies["pr"]) != len(RUNS)
            or len(errors)):
        raise RuntimeError("Validierung fehlgeschlagen; 73_processing_errors.csv pruefen")

    print("\nCreated figures:")
    for path in figures: print(f"  {path}")
    print("\nCreated spatial tables:")
    print(f"  {netcdf_path}")
    print(f"  {csv_path}")
    print(f"  {TABLE_DIR / '73_spatial_area_weighted_summary.csv'}")
    print(f"\nCreated key-findings PDF:\n  {pdf_path}")
    print("\nAREA-WEIGHTED SPATIAL OVERVIEW")
    print(summary.to_string(index=False))
    print("\nSkript 73 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
