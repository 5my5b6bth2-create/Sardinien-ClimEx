#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 44: Comprehensive validation of the Sardinia mask, ClimEx grid and ERA-driven grid.

Purpose
-------
This script checks whether the Sardinia land mask was created and applied correctly,
with particular attention to:

1. the rotated-pole ClimEx coordinate system,
2. the GADM Sardinia polygon and its CRS,
3. agreement between the mask grid and corrected ClimEx data,
4. agreement between the mask grid and ERA-driven ClimEx data,
5. geometric coverage of the full Sardinia polygon by retained grid-cell polygons,
6. possible missing valid cells inside the retained Sardinia mask,
7. possible valid values outside the mask.

The original mask-generation workflow is reproduced independently from the stored
mask file. The newly reconstructed mask is then compared cell by cell with the
existing mask.

Outputs
-------
9_diagnostics/44_sardinia_mask_validation/
    44_mask_validation_red_green.png
    44_mask_validation_coverage.png
    44_mask_validation_report.txt

7_tables/44_sardinia_mask_validation/
    44_grid_comparison.csv
    44_mask_cell_comparison.csv
    44_data_validity_check.csv
    44_processing_messages.csv

Interpretation
--------------
A successful result should show:

- the shapefile is transformed to EPSG:4326,
- the ClimEx rotated-pole CRS is read from CF metadata,
- the reconstructed mask equals the stored mask,
- corrected and ERA-driven files use the same spatial grid as the mask,
- no valid values occur outside the mask,
- retained grid-cell polygons cover the complete Sardinia polygon.

The mask method retains every ClimEx grid cell whose polygon intersects Sardinia.
Because coastal cells extend beyond the coastline, the retained grid-cell union will
normally be larger than Sardinia. That is expected and is not an error.
"""

from __future__ import annotations

from pathlib import Path
import traceback

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
from shapely.ops import unary_union
import xarray as xr


# =============================================================================
# Paths
# =============================================================================

PROJECT_NEW = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
PROJECT_OLD = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx")

RAW_CLIMEX_FILE = Path(
    "/Volumes/T7/Masterarbeit_Sardinien_ClimEx/1_raw_data/kbz/pr/1958/"
    "pr_EUR-11_CCCma-CanESM2_historical_r3-r6i1p1_OURANOS-CRCM5_kbz_1h_195801.nc"
)

CORRECTED_CLIMEX_FILE = Path(
    "/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0/3_corrected_data/"
    "kbz/pr/daily/pr_kbz_1955_daily_corrected.nc"
)

SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

MASK_FILE = (
    PROJECT_NEW
    / "1_landmask"
    / "sardinia_landmask_climex_grid.nc"
)

PIXEL_SUMMARY_FILE = (
    PROJECT_NEW
    / "1_landmask"
    / "sardinia_landmask_pixel_summary.csv"
)

ERA_SEARCH_DIR = (
    PROJECT_NEW
    / "2_landmasked_data"
    / "ERA_driven_run"
)

CLIPPED_SEARCH_DIR = (
    PROJECT_OLD
    / "2_clipped_data"
)

FIGURE_DIR = (
    PROJECT_NEW
    / "9_diagnostics"
    / "44_sardinia_mask_validation"
)

TABLE_DIR = (
    PROJECT_NEW
    / "7_tables"
    / "44_sardinia_mask_validation"
)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = FIGURE_DIR / "44_mask_validation_report.txt"
RED_GREEN_PLOT = FIGURE_DIR / "44_mask_validation_red_green.png"
COVERAGE_PLOT = FIGURE_DIR / "44_mask_validation_coverage.png"

GRID_TABLE = TABLE_DIR / "44_grid_comparison.csv"
MASK_TABLE = TABLE_DIR / "44_mask_cell_comparison.csv"
VALIDITY_TABLE = TABLE_DIR / "44_data_validity_check.csv"
MESSAGE_TABLE = TABLE_DIR / "44_processing_messages.csv"


# =============================================================================
# Helpers
# =============================================================================

def first_existing_file(base: Path, pattern: str = "*.nc") -> Path | None:
    """Return the first matching file below a directory."""
    if not base.exists():
        return None

    files = sorted(base.rglob(pattern))
    return files[0] if files else None


def make_edges(values: np.ndarray) -> np.ndarray:
    """Create cell edges from one-dimensional cell-centre coordinates."""
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError("Grid-centre coordinates must be one-dimensional.")

    if len(values) < 2:
        raise ValueError("At least two grid-centre coordinates are required.")

    spacing = np.diff(values)
    edges = np.empty(len(values) + 1, dtype=float)
    edges[1:-1] = values[:-1] + spacing / 2.0
    edges[0] = values[0] - spacing[0] / 2.0
    edges[-1] = values[-1] + spacing[-1] / 2.0
    return edges


def identify_spatial_variable(ds: xr.Dataset) -> str:
    """Find a data variable with rlat and rlon dimensions."""
    preferred = ["pr", "hurs", "tas", "tasmax", "tasmin"]

    for name in preferred:
        if name in ds.data_vars:
            da = ds[name]
            if "rlat" in da.dims and "rlon" in da.dims:
                return name

    for name, da in ds.data_vars.items():
        if name == "rotated_pole":
            continue
        if "rlat" in da.dims and "rlon" in da.dims:
            return name

    raise ValueError("No spatial data variable with rlat/rlon dimensions found.")


def select_first_2d_slice(da: xr.DataArray) -> xr.DataArray:
    """Reduce a spatial variable to one rlat/rlon slice."""
    indexers = {}

    for dim in da.dims:
        if dim not in {"rlat", "rlon"}:
            indexers[dim] = 0

    if indexers:
        da = da.isel(indexers)

    return da.transpose("rlat", "rlon")


def coordinate_equal(
    first: xr.DataArray,
    second: xr.DataArray,
    tolerance: float = 1e-10,
) -> bool:
    """Test coordinate equality with a small numerical tolerance."""
    if first.shape != second.shape:
        return False

    return bool(
        np.allclose(
            np.asarray(first.values),
            np.asarray(second.values),
            rtol=0.0,
            atol=tolerance,
            equal_nan=True,
        )
    )


def spatial_grid_summary(
    label: str,
    path: Path | None,
    mask_ds: xr.Dataset,
) -> dict:
    """Summarise and compare one NetCDF spatial grid with the mask grid."""
    row = {
        "label": label,
        "path": str(path) if path else "",
        "file_exists": bool(path and path.exists()),
        "rlat_size": np.nan,
        "rlon_size": np.nan,
        "has_lat": False,
        "has_lon": False,
        "has_rotated_pole": False,
        "rlat_matches_mask": False,
        "rlon_matches_mask": False,
        "lat_matches_mask": False,
        "lon_matches_mask": False,
        "overall_grid_match": False,
        "message": "",
    }

    if path is None or not path.exists():
        row["message"] = "File not found; check skipped."
        return row

    try:
        with xr.open_dataset(path, decode_times=False) as ds:
            row["rlat_size"] = ds.sizes.get("rlat", np.nan)
            row["rlon_size"] = ds.sizes.get("rlon", np.nan)
            row["has_lat"] = "lat" in ds.coords or "lat" in ds.variables
            row["has_lon"] = "lon" in ds.coords or "lon" in ds.variables
            row["has_rotated_pole"] = "rotated_pole" in ds.variables

            if "rlat" in ds.coords and "rlat" in mask_ds.coords:
                row["rlat_matches_mask"] = coordinate_equal(
                    ds["rlat"],
                    mask_ds["rlat"],
                )

            if "rlon" in ds.coords and "rlon" in mask_ds.coords:
                row["rlon_matches_mask"] = coordinate_equal(
                    ds["rlon"],
                    mask_ds["rlon"],
                )

            if "lat" in ds.variables and "lat" in mask_ds.variables:
                row["lat_matches_mask"] = coordinate_equal(
                    ds["lat"],
                    mask_ds["lat"],
                    tolerance=1e-7,
                )

            if "lon" in ds.variables and "lon" in mask_ds.variables:
                row["lon_matches_mask"] = coordinate_equal(
                    ds["lon"],
                    mask_ds["lon"],
                    tolerance=1e-7,
                )

            row["overall_grid_match"] = bool(
                row["rlat_matches_mask"]
                and row["rlon_matches_mask"]
                and row["lat_matches_mask"]
                and row["lon_matches_mask"]
            )

            if row["overall_grid_match"]:
                row["message"] = "Spatial grid matches the stored mask grid."
            else:
                row["message"] = (
                    "At least one coordinate differs from the stored mask grid. "
                    "For the raw full-domain ClimEx file this may be expected if "
                    "the mask was built on a previously clipped subset."
                )

    except Exception as exc:
        row["message"] = f"{type(exc).__name__}: {exc}"

    return row


def find_sardinia_shape() -> tuple[gpd.GeoDataFrame, str]:
    """Load GADM and select the Sardinia regional polygon."""
    if not SHAPE_FILE.exists():
        raise FileNotFoundError(f"Shapefile not found: {SHAPE_FILE}")

    gdf = gpd.read_file(SHAPE_FILE)

    if "NAME_1" not in gdf.columns:
        raise ValueError(
            "NAME_1 column is missing. The expected file is gadm41_ITA_1.shp."
        )

    candidate_names = ["Sardegna", "Sardinia"]
    matches = gdf[gdf["NAME_1"].isin(candidate_names)].copy()

    if matches.empty:
        available = ", ".join(sorted(map(str, gdf["NAME_1"].dropna().unique())))
        raise ValueError(
            "Sardinia was not found in NAME_1. "
            f"Available NAME_1 values: {available}"
        )

    original_crs = str(matches.crs)
    matches = matches.to_crs("EPSG:4326")

    return matches, original_crs


def get_rotated_crs(ds: xr.Dataset) -> CRS:
    """Read the rotated-pole CRS from CF metadata."""
    if "rotated_pole" not in ds.variables:
        raise ValueError("Dataset has no rotated_pole grid-mapping variable.")

    attrs = dict(ds["rotated_pole"].attrs)

    if not attrs:
        raise ValueError("rotated_pole variable has no CF attributes.")

    return CRS.from_cf(attrs)


def build_grid_polygons(
    grid_ds: xr.Dataset,
    crs_ds: xr.Dataset,
) -> tuple[list[Polygon], np.ndarray, CRS]:
    """
    Build geographic polygons for the mask/corrected grid.

    The corrected annual files no longer necessarily contain the scalar
    ``rotated_pole`` grid-mapping variable. Therefore the spatial coordinates
    are taken from ``grid_ds`` (normally the stored mask), while the original
    CF rotated-pole metadata are read from ``crs_ds`` (an original ClimEx file).
    """
    required_grid = ["rlat", "rlon", "lat", "lon"]
    missing_grid = [
        name for name in required_grid
        if name not in grid_ds.variables
    ]

    if missing_grid:
        raise ValueError(
            f"Grid dataset lacks required variables: {missing_grid}"
        )

    if "rotated_pole" not in crs_ds.variables:
        raise ValueError(
            "CRS source dataset has no rotated_pole grid-mapping variable."
        )

    rlat = np.asarray(grid_ds["rlat"].values)
    rlon = np.asarray(grid_ds["rlon"].values)

    rlat_edges = make_edges(rlat)
    rlon_edges = make_edges(rlon)

    rotated_crs = get_rotated_crs(crs_ds)
    geographic_crs = CRS.from_epsg(4326)

    transformer = Transformer.from_crs(
        rotated_crs,
        geographic_crs,
        always_xy=True,
    )

    polygons: list[Polygon] = []
    index_pairs: list[tuple[int, int]] = []

    for iy in range(len(rlat)):
        for ix in range(len(rlon)):
            corners_rlon = [
                rlon_edges[ix],
                rlon_edges[ix + 1],
                rlon_edges[ix + 1],
                rlon_edges[ix],
            ]
            corners_rlat = [
                rlat_edges[iy],
                rlat_edges[iy],
                rlat_edges[iy + 1],
                rlat_edges[iy + 1],
            ]

            corners_lon, corners_lat = transformer.transform(
                corners_rlon,
                corners_rlat,
            )

            polygon = Polygon(zip(corners_lon, corners_lat))

            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            polygons.append(polygon)
            index_pairs.append((iy, ix))

    return polygons, np.asarray(index_pairs), rotated_crs


def reconstruct_mask(
    polygons: list[Polygon],
    index_pairs: np.ndarray,
    shape: tuple[int, int],
    sardinia_geometry,
) -> np.ndarray:
    """Reconstruct the original intersection-based Sardinia mask."""
    reconstructed = np.zeros(shape, dtype=bool)

    for polygon, (iy, ix) in zip(polygons, index_pairs):
        reconstructed[iy, ix] = polygon.intersects(sardinia_geometry)

    return reconstructed


def geometry_area_km2(geometry, source_crs: str = "EPSG:4326") -> float:
    """Calculate geometry area using a European equal-area projection."""
    series = gpd.GeoSeries([geometry], crs=source_crs)
    projected = series.to_crs("EPSG:3035")
    return float(projected.area.iloc[0] / 1_000_000.0)


def data_validity_check(
    label: str,
    path: Path | None,
    stored_mask: xr.DataArray,
) -> dict:
    """Check valid and missing values inside and outside the stored mask."""
    row = {
        "label": label,
        "path": str(path) if path else "",
        "file_exists": bool(path and path.exists()),
        "variable": "",
        "valid_inside_mask": np.nan,
        "missing_inside_mask": np.nan,
        "valid_outside_mask": np.nan,
        "missing_outside_mask": np.nan,
        "inside_cell_count": int(stored_mask.sum().values),
        "outside_cell_count": int((~stored_mask).sum().values),
        "status": "NOT_CHECKED",
        "message": "",
    }

    if path is None or not path.exists():
        row["message"] = "File not found; check skipped."
        return row

    try:
        with xr.open_dataset(path, decode_times=False) as ds:
            variable = identify_spatial_variable(ds)
            row["variable"] = variable

            da = select_first_2d_slice(ds[variable])

            if not (
                coordinate_equal(da["rlat"], stored_mask["rlat"])
                and coordinate_equal(da["rlon"], stored_mask["rlon"])
            ):
                row["status"] = "GRID_MISMATCH"
                row["message"] = (
                    "The data slice does not use the same rlat/rlon grid as the mask."
                )
                return row

            finite = da.notnull()
            inside = stored_mask
            outside = ~stored_mask

            row["valid_inside_mask"] = int((finite & inside).sum().values)
            row["missing_inside_mask"] = int((~finite & inside).sum().values)
            row["valid_outside_mask"] = int((finite & outside).sum().values)
            row["missing_outside_mask"] = int((~finite & outside).sum().values)

            if row["valid_outside_mask"] > 0:
                row["status"] = "VALID_VALUES_OUTSIDE_MASK"
                row["message"] = (
                    "Valid data values occur outside the stored Sardinia mask."
                )
            elif row["valid_inside_mask"] == 0:
                row["status"] = "NO_VALID_VALUES_INSIDE_MASK"
                row["message"] = "No valid data values occur inside the mask."
            elif row["missing_inside_mask"] > 0:
                row["status"] = "MISSING_VALUES_INSIDE_MASK"
                row["message"] = (
                    "Some retained mask cells are missing in this one sample slice. "
                    "This may be a physical input-data missing value and should be inspected."
                )
            else:
                row["status"] = "OK"
                row["message"] = (
                    "All retained cells are valid and all excluded cells are missing."
                )

    except Exception as exc:
        row["status"] = "ERROR"
        row["message"] = f"{type(exc).__name__}: {exc}"

    return row


def polygon_patches(polygons: list[Polygon]) -> list[MplPolygon]:
    """Convert Shapely polygons to Matplotlib patches."""
    patches = []

    for polygon in polygons:
        if polygon.is_empty:
            continue

        if polygon.geom_type == "Polygon":
            patches.append(
                MplPolygon(
                    np.asarray(polygon.exterior.coords),
                    closed=True,
                )
            )
        elif polygon.geom_type == "MultiPolygon":
            for part in polygon.geoms:
                patches.append(
                    MplPolygon(
                        np.asarray(part.exterior.coords),
                        closed=True,
                    )
                )

    return patches


def create_red_green_plot(
    polygons: list[Polygon],
    index_pairs: np.ndarray,
    stored_mask_values: np.ndarray,
    sardinia: gpd.GeoDataFrame,
) -> None:
    """Create the familiar red/green diagnostic mask map."""
    kept = []
    removed = []

    for polygon, (iy, ix) in zip(polygons, index_pairs):
        if stored_mask_values[iy, ix]:
            kept.append(polygon)
        else:
            removed.append(polygon)

    fig, ax = plt.subplots(figsize=(10, 10))

    removed_collection = PatchCollection(
        polygon_patches(removed),
        facecolor="lightcoral",
        edgecolor="grey",
        linewidth=0.45,
        alpha=0.35,
        label="Excluded grid cells",
    )
    kept_collection = PatchCollection(
        polygon_patches(kept),
        facecolor="mediumseagreen",
        edgecolor="black",
        linewidth=0.65,
        alpha=0.6,
        label="Retained grid cells",
    )

    ax.add_collection(removed_collection)
    ax.add_collection(kept_collection)

    sardinia.boundary.plot(
        ax=ax,
        color="black",
        linewidth=2.0,
        label="GADM Sardinia boundary",
    )

    bounds = sardinia.total_bounds
    ax.set_xlim(bounds[0] - 0.45, bounds[2] + 0.45)
    ax.set_ylim(bounds[1] - 0.45, bounds[3] + 0.45)

    ax.set_title(
        "Validation of the Sardinia mask on the rotated ClimEx grid\n"
        "Green = retained, red = excluded"
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(RED_GREEN_PLOT, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_coverage_plot(
    retained_union,
    sardinia_geometry,
    uncovered_geometry,
    bounds: np.ndarray,
) -> None:
    """Plot retained-cell coverage and any uncovered Sardinia geometry."""
    fig, ax = plt.subplots(figsize=(10, 10))

    retained_gdf = gpd.GeoDataFrame(
        geometry=[retained_union],
        crs="EPSG:4326",
    )
    sardinia_gdf = gpd.GeoDataFrame(
        geometry=[sardinia_geometry],
        crs="EPSG:4326",
    )

    retained_gdf.plot(
        ax=ax,
        color="lightgreen",
        edgecolor="darkgreen",
        alpha=0.45,
        label="Union of retained cells",
    )

    sardinia_gdf.boundary.plot(
        ax=ax,
        color="black",
        linewidth=2.0,
        label="Sardinia boundary",
    )

    if not uncovered_geometry.is_empty:
        uncovered_gdf = gpd.GeoDataFrame(
            geometry=[uncovered_geometry],
            crs="EPSG:4326",
        )
        uncovered_gdf.plot(
            ax=ax,
            color="magenta",
            edgecolor="purple",
            alpha=0.9,
            label="Uncovered Sardinia area",
        )

    ax.set_xlim(bounds[0] - 0.25, bounds[2] + 0.25)
    ax.set_ylim(bounds[1] - 0.25, bounds[3] + 0.25)
    ax.set_title(
        "Geometric coverage of Sardinia by retained ClimEx grid cells"
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(COVERAGE_PLOT, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main validation
# =============================================================================

def main() -> None:
    messages: list[dict] = []

    print("=" * 88)
    print("SCRIPT 44: SARDINIA MASK, CLIMEX CRS AND ERA GRID VALIDATION")
    print("=" * 88)

    for label, path in {
        "Raw ClimEx sample": RAW_CLIMEX_FILE,
        "Corrected ClimEx sample": CORRECTED_CLIMEX_FILE,
        "GADM level-1 shapefile": SHAPE_FILE,
        "Stored Sardinia mask": MASK_FILE,
    }.items():
        print(f"\n{label}:")
        print(f"  {path}")
        print(f"  Exists: {path.exists()}")

    if not MASK_FILE.exists():
        raise FileNotFoundError(
            f"Stored mask file not found: {MASK_FILE}"
        )

    if not CORRECTED_CLIMEX_FILE.exists():
        raise FileNotFoundError(
            f"Corrected ClimEx sample not found: {CORRECTED_CLIMEX_FILE}"
        )

    sardinia, shapefile_original_crs = find_sardinia_shape()
    sardinia_geometry = sardinia.geometry.union_all()

    with xr.open_dataset(MASK_FILE, decode_times=False) as mask_ds_open:
        mask_ds = mask_ds_open.load()

    if "sardinia_landmask" not in mask_ds:
        raise ValueError(
            "Stored mask file has no sardinia_landmask variable."
        )

    stored_mask = mask_ds["sardinia_landmask"] == 1
    stored_mask_values = np.asarray(stored_mask.values, dtype=bool)

    # The corrected files may legitimately lack the scalar rotated_pole
    # variable. Reconstruct the cell polygons from the stored mask coordinates
    # and obtain the original CF projection metadata from an original ClimEx
    # file. The mask was created from this same rotated CRCM5 grid.
    crs_source_file = first_existing_file(CLIPPED_SEARCH_DIR)

    if crs_source_file is None:
        crs_source_file = RAW_CLIMEX_FILE

    if crs_source_file is None or not crs_source_file.exists():
        raise FileNotFoundError(
            "No original ClimEx file with rotated_pole metadata was found."
        )

    with xr.open_dataset(crs_source_file, decode_times=False) as crs_ds:
        polygons, index_pairs, rotated_crs = build_grid_polygons(
            mask_ds,
            crs_ds,
        )
        reconstructed_mask = reconstruct_mask(
            polygons,
            index_pairs,
            stored_mask_values.shape,
            sardinia_geometry,
        )

        corrected_rotated_attrs = dict(
            crs_ds["rotated_pole"].attrs
        )

    mask_difference = reconstructed_mask ^ stored_mask_values
    different_cells = int(mask_difference.sum())

    mask_rows = []
    lat_values = np.asarray(mask_ds["lat"].values)
    lon_values = np.asarray(mask_ds["lon"].values)

    for polygon, (iy, ix) in zip(polygons, index_pairs):
        mask_rows.append({
            "iy": int(iy),
            "ix": int(ix),
            "rlat": float(mask_ds["rlat"].values[iy]),
            "rlon": float(mask_ds["rlon"].values[ix]),
            "lat_center": float(lat_values[iy, ix]),
            "lon_center": float(lon_values[iy, ix]),
            "stored_keep": bool(stored_mask_values[iy, ix]),
            "reconstructed_keep": bool(reconstructed_mask[iy, ix]),
            "mismatch": bool(mask_difference[iy, ix]),
            "cell_intersects_sardinia": bool(
                polygon.intersects(sardinia_geometry)
            ),
            "cell_center_inside_sardinia": bool(
                sardinia_geometry.covers(
                    polygon.centroid
                )
            ),
        })

    mask_comparison_df = pd.DataFrame(mask_rows)
    mask_comparison_df.to_csv(MASK_TABLE, index=False)

    retained_polygons = [
        polygon
        for polygon, (iy, ix) in zip(polygons, index_pairs)
        if stored_mask_values[iy, ix]
    ]

    retained_union = unary_union(retained_polygons)
    uncovered_geometry = sardinia_geometry.difference(retained_union)
    covered_geometry = sardinia_geometry.intersection(retained_union)

    sardinia_area_km2 = geometry_area_km2(sardinia_geometry)
    covered_area_km2 = geometry_area_km2(covered_geometry)
    uncovered_area_km2 = geometry_area_km2(uncovered_geometry)
    retained_union_area_km2 = geometry_area_km2(retained_union)

    coverage_percent = (
        100.0 * covered_area_km2 / sardinia_area_km2
        if sardinia_area_km2 > 0
        else np.nan
    )

    retained_cell_count = int(stored_mask_values.sum())
    total_cell_count = int(stored_mask_values.size)
    centre_inside_count = int(
        mask_comparison_df["cell_center_inside_sardinia"].sum()
    )

    era_file = first_existing_file(ERA_SEARCH_DIR)
    clipped_file = first_existing_file(CLIPPED_SEARCH_DIR)

    grid_rows = [
        spatial_grid_summary(
            "raw_climex_full_domain",
            RAW_CLIMEX_FILE,
            mask_ds,
        ),
        spatial_grid_summary(
            "old_clipped_climex_sample",
            clipped_file,
            mask_ds,
        ),
        spatial_grid_summary(
            "corrected_climex_sample",
            CORRECTED_CLIMEX_FILE,
            mask_ds,
        ),
        spatial_grid_summary(
            "era_driven_landmasked_sample",
            era_file,
            mask_ds,
        ),
    ]

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(GRID_TABLE, index=False)

    validity_rows = [
        data_validity_check(
            "corrected_climex_sample",
            CORRECTED_CLIMEX_FILE,
            stored_mask,
        ),
        data_validity_check(
            "era_driven_landmasked_sample",
            era_file,
            stored_mask,
        ),
    ]

    validity_df = pd.DataFrame(validity_rows)
    validity_df.to_csv(VALIDITY_TABLE, index=False)

    create_red_green_plot(
        polygons,
        index_pairs,
        stored_mask_values,
        sardinia,
    )

    create_coverage_plot(
        retained_union,
        sardinia_geometry,
        uncovered_geometry,
        sardinia.total_bounds,
    )

    # Compare historical pixel-summary CSV if available.
    historical_summary_message = "Historical pixel-summary CSV not found."

    if PIXEL_SUMMARY_FILE.exists():
        try:
            old_summary = pd.read_csv(PIXEL_SUMMARY_FILE)
            old_keep_count = int(
                old_summary["keep_sardinia"].astype(bool).sum()
            )

            historical_summary_message = (
                f"Historical pixel-summary retained cells: {old_keep_count}; "
                f"stored mask retained cells: {retained_cell_count}; "
                f"match: {old_keep_count == retained_cell_count}"
            )
        except Exception as exc:
            historical_summary_message = (
                f"Could not read historical pixel-summary CSV: "
                f"{type(exc).__name__}: {exc}"
            )

    # Overall status.
    corrected_grid_ok = bool(
        grid_df.loc[
            grid_df["label"] == "corrected_climex_sample",
            "overall_grid_match",
        ].iloc[0]
    )

    corrected_validity_status = validity_df.loc[
        validity_df["label"] == "corrected_climex_sample",
        "status",
    ].iloc[0]

    era_row = grid_df.loc[
        grid_df["label"] == "era_driven_landmasked_sample"
    ].iloc[0]

    era_available = bool(era_row["file_exists"])
    era_grid_ok = bool(era_row["overall_grid_match"]) if era_available else None

    coverage_ok = bool(coverage_percent >= 99.999)
    mask_reconstruction_ok = different_cells == 0
    corrected_values_ok = corrected_validity_status == "OK"

    core_checks_ok = bool(
        mask_reconstruction_ok
        and corrected_grid_ok
        and coverage_ok
        and corrected_values_ok
    )

    if core_checks_ok:
        overall_status = "PASS"
    else:
        overall_status = "CHECK_REQUIRED"

    report_lines = [
        "SARDINIA MASK, CLIMEX CRS AND ERA GRID VALIDATION",
        "=" * 72,
        "",
        f"Overall status: {overall_status}",
        "",
        "1. Shapefile",
        "-" * 72,
        f"Shapefile: {SHAPE_FILE}",
        f"Original shapefile CRS: {shapefile_original_crs}",
        "Working shapefile CRS: EPSG:4326",
        f"Selected feature: Sardegna (GADM level 1)",
        f"Sardinia polygon area (EPSG:3035): {sardinia_area_km2:.3f} km²",
        "",
        "2. ClimEx rotated-pole CRS",
        "-" * 72,
        f"CRS metadata source file: {crs_source_file}",
        f"Rotated CRS: {rotated_crs.to_string()}",
        f"Rotated CRS WKT: {rotated_crs.to_wkt()}",
        f"CF rotated-pole attributes: {corrected_rotated_attrs}",
        "Cell corners were transformed from the rotated CRS to EPSG:4326",
        "before intersection with the Sardinia polygon.",
        "",
        "3. Stored mask versus independent reconstruction",
        "-" * 72,
        f"Total cells in clipped mask grid: {total_cell_count}",
        f"Retained cells in stored mask: {retained_cell_count}",
        f"Cells with centre inside Sardinia: {centre_inside_count}",
        f"Stored/reconstructed mask mismatches: {different_cells}",
        f"Mask reconstruction status: {'PASS' if mask_reconstruction_ok else 'FAIL'}",
        "",
        "4. Geometric coverage",
        "-" * 72,
        f"Covered Sardinia area: {covered_area_km2:.6f} km²",
        f"Uncovered Sardinia area: {uncovered_area_km2:.9f} km²",
        f"Coverage of Sardinia polygon: {coverage_percent:.9f} %",
        f"Union area of retained cells: {retained_union_area_km2:.3f} km²",
        f"Coverage status: {'PASS' if coverage_ok else 'CHECK REQUIRED'}",
        "",
        "5. Grid agreement",
        "-" * 72,
        grid_df.to_string(index=False),
        "",
        "6. Data validity inside/outside mask",
        "-" * 72,
        validity_df.to_string(index=False),
        "",
        "7. Historical mask summary comparison",
        "-" * 72,
        historical_summary_message,
        "",
        "8. ERA-driven data",
        "-" * 72,
        f"ERA-driven sample found: {era_file if era_file else 'No'}",
        (
            f"ERA-driven grid match: {era_grid_ok}"
            if era_available
            else "ERA-driven grid check skipped because no file was found."
        ),
        "",
        "Interpretation",
        "-" * 72,
        "The original workflow handled the coordinate systems correctly if the",
        "mask reconstruction matches and geometric coverage is complete.",
        "The GADM polygon is explicitly converted to EPSG:4326, while the ClimEx",
        "grid-cell corners are transformed from the CF-defined rotated-pole CRS",
        "to EPSG:4326 before spatial intersection.",
        "",
        "A raw full-European ClimEx file is expected to have a larger grid than",
        "the stored Sardinia mask. The important checks are that the corrected",
        "and ERA-driven files match the mask grid and that no Sardinia geometry",
        "is left uncovered.",
        "",
        "Outputs",
        "-" * 72,
        f"Red/green map: {RED_GREEN_PLOT}",
        f"Coverage map: {COVERAGE_PLOT}",
        f"Grid table: {GRID_TABLE}",
        f"Mask comparison table: {MASK_TABLE}",
        f"Validity table: {VALIDITY_TABLE}",
    ]

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    messages.append({
        "level": "INFO",
        "message": f"Overall status: {overall_status}",
    })
    messages.append({
        "level": "INFO",
        "message": f"Mask mismatching cells: {different_cells}",
    })
    messages.append({
        "level": "INFO",
        "message": f"Sardinia coverage: {coverage_percent:.9f} %",
    })
    messages.append({
        "level": "INFO",
        "message": f"Corrected data validity status: {corrected_validity_status}",
    })

    if era_available:
        messages.append({
            "level": "INFO",
            "message": f"ERA-driven grid match: {era_grid_ok}",
        })
    else:
        messages.append({
            "level": "WARNING",
            "message": (
                "No ERA-driven landmasked file was found automatically. "
                "The ERA grid check was skipped."
            ),
        })

    pd.DataFrame(messages).to_csv(MESSAGE_TABLE, index=False)

    print("\n" + "=" * 88)
    print("RESULT")
    print("=" * 88)
    print(f"Overall status: {overall_status}")
    print(f"Stored/reconstructed mask mismatches: {different_cells}")
    print(f"Retained mask cells: {retained_cell_count}")
    print(f"Sardinia geometric coverage: {coverage_percent:.9f} %")
    print(f"Uncovered area: {uncovered_area_km2:.9f} km²")
    print(f"Corrected grid matches mask: {corrected_grid_ok}")
    print(f"Corrected validity status: {corrected_validity_status}")

    if era_available:
        print(f"ERA-driven sample: {era_file}")
        print(f"ERA-driven grid matches mask: {era_grid_ok}")
    else:
        print("ERA-driven sample: not found; check skipped.")

    print("\nCreated:")
    print(f"  {REPORT_FILE}")
    print(f"  {RED_GREEN_PLOT}")
    print(f"  {COVERAGE_PLOT}")
    print(f"  {GRID_TABLE}")
    print(f"  {MASK_TABLE}")
    print(f"  {VALIDITY_TABLE}")
    print(f"  {MESSAGE_TABLE}")

    if overall_status == "PASS":
        print("\nPASS: The stored Sardinia mask and corrected ClimEx data are")
        print("geometrically and coordinate-system consistent.")
    else:
        print("\nCHECK REQUIRED: Open the report and diagnostic tables for details.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nSCRIPT FAILED")
        print("=" * 88)
        traceback.print_exc()
        raise
