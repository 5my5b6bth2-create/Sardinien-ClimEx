#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 12:02:40 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import geopandas as gpd
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from pyproj import CRS, Transformer

# ============================================================
# Paths
# ============================================================

PROJECT_NEW = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
PROJECT_OLD = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx")

SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

TEST_FILE = (
    PROJECT_OLD
    / "2_clipped_data"
    / "kba"
    / "hurs"
    / "hurs_EUR-11_CCCma-CanESM2_historical_r1-r1i1p1_OURANOS-CRCM5_kba_3h_195501.nc"
)

OUT_MASK = PROJECT_NEW / "1_landmask" / "sardinia_landmask_climex_grid.nc"
OUT_CSV = PROJECT_NEW / "1_landmask" / "sardinia_landmask_pixel_summary.csv"
OUT_PLOT = PROJECT_NEW / "9_diagnostics" / "02_sardinia_landmask_pixels.png"

OUT_MASK.parent.mkdir(parents=True, exist_ok=True)
OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# Load Sardinia shape
# ============================================================

gdf = gpd.read_file(SHAPE_FILE)
sardinia = gdf[gdf["NAME_1"] == "Sardegna"].copy()
sardinia = sardinia.to_crs("EPSG:4326")
sardinia_geom = sardinia.geometry.union_all()

# ============================================================
# Load ClimEx test file
# ============================================================

ds = xr.open_dataset(TEST_FILE, decode_times=False)

rlat = ds["rlat"].values
rlon = ds["rlon"].values
lat = ds["lat"].values
lon = ds["lon"].values

ny = len(rlat)
nx = len(rlon)

print("Grid size:")
print("rlat:", ny)
print("rlon:", nx)
print("pixels:", ny * nx)

# ============================================================
# Build rotated grid cell edges
# ============================================================

def make_edges(values):
    spacing = np.diff(values)
    edges = np.zeros(len(values) + 1)
    edges[1:-1] = values[:-1] + spacing / 2
    edges[0] = values[0] - spacing[0] / 2
    edges[-1] = values[-1] + spacing[-1] / 2
    return edges

rlat_edges = make_edges(rlat)
rlon_edges = make_edges(rlon)

# ============================================================
# Transform rotated-pole cell corners to geographic lon/lat
# ============================================================

rotated_attrs = ds["rotated_pole"].attrs

print("\nRotated pole attributes:")
print(rotated_attrs)

rotated_crs = CRS.from_cf(rotated_attrs)
geo_crs = CRS.from_epsg(4326)

transformer = Transformer.from_crs(rotated_crs, geo_crs, always_xy=True)

# ============================================================
# Create pixel polygons and mask
# ============================================================

mask = np.zeros((ny, nx), dtype=bool)

kept_polygons = []
removed_polygons = []

rows = []

for iy in range(ny):
    for ix in range(nx):

        # Cell corners in rotated coordinates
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

        # Transform corners to geographic coordinates
        corners_lon, corners_lat = transformer.transform(corners_rlon, corners_rlat)

        coords = list(zip(corners_lon, corners_lat))
        poly = Polygon(coords)

        # Keep pixel if it touches/intersects Sardinia
        keep = poly.intersects(sardinia_geom)

        mask[iy, ix] = keep

        if keep:
            kept_polygons.append(poly)
        else:
            removed_polygons.append(poly)

        rows.append({
            "iy": iy,
            "ix": ix,
            "rlat": rlat[iy],
            "rlon": rlon[ix],
            "lat_center": lat[iy, ix],
            "lon_center": lon[iy, ix],
            "keep_sardinia": keep,
        })

summary = pd.DataFrame(rows)
summary.to_csv(OUT_CSV, index=False)

print("\nMask summary:")
print(summary["keep_sardinia"].value_counts())
print("Kept pixels:", int(mask.sum()))
print("Removed pixels:", int((~mask).sum()))

# ============================================================
# Save mask as NetCDF
# ============================================================

mask_da = xr.DataArray(
    mask.astype(np.int8),
    dims=("rlat", "rlon"),
    coords={
        "rlat": ds["rlat"],
        "rlon": ds["rlon"],
        "lat": (("rlat", "rlon"), lat),
        "lon": (("rlat", "rlon"), lon),
    },
    name="sardinia_landmask",
    attrs={
        "description": "1 = ClimEx pixel intersects Sardinia land polygon, 0 = outside Sardinia",
        "source_shape": str(SHAPE_FILE),
        "method": "rotated-grid pixel polygons transformed to EPSG:4326; intersects Sardinia geometry",
    }
)

mask_da.to_dataset().to_netcdf(OUT_MASK)

print("\nSaved mask:")
print(OUT_MASK)

print("\nSaved pixel summary:")
print(OUT_CSV)

# ============================================================
# Diagnostic plot
# ============================================================

fig, ax = plt.subplots(figsize=(9, 9))

# Removed pixels
removed_patches = [
    MplPolygon(np.asarray(poly.exterior.coords), closed=True)
    for poly in removed_polygons
]

removed_collection = PatchCollection(
    removed_patches,
    facecolor="lightcoral",
    edgecolor="grey",
    linewidth=0.5,
    alpha=0.35,
    label="removed pixels"
)

ax.add_collection(removed_collection)

# Kept pixels
kept_patches = [
    MplPolygon(np.asarray(poly.exterior.coords), closed=True)
    for poly in kept_polygons
]

kept_collection = PatchCollection(
    kept_patches,
    facecolor="mediumseagreen",
    edgecolor="black",
    linewidth=0.7,
    alpha=0.55,
    label="kept pixels"
)

ax.add_collection(kept_collection)

# Sardinia outline
sardinia.boundary.plot(ax=ax, color="black", linewidth=1.8)

# Grid centers
ax.scatter(
    lon.flatten(),
    lat.flatten(),
    s=8,
    color="black",
    alpha=0.5,
    label="grid centers"
)

ax.set_title("Sardinia landmask on ClimEx grid")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_aspect("equal", adjustable="box")
ax.grid(True, alpha=0.3)

ax.set_xlim(sardinia.total_bounds[0] - 0.4, sardinia.total_bounds[2] + 0.4)
ax.set_ylim(sardinia.total_bounds[1] - 0.4, sardinia.total_bounds[3] + 0.4)

ax.legend(loc="upper right")

plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=250)
plt.close()

print("\nSaved diagnostic plot:")
print(OUT_PLOT)

ds.close()