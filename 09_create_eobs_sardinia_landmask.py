#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

EOBS_FILE = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx/4_reference_data/EOBS_daily/eobs_tg_0.25deg_1980_1994_v32.0e.nc")
SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

OUT_DIR = PROJECT / "4_reference_data" / "EOBS_landmask"
PLOT_DIR = PROJECT / "5_plots" / "landmask"
LOG_DIR = PROJECT / "8_logs"

OUT_MASK = OUT_DIR / "eobs_sardinia_landmask_025deg.nc"
OUT_PLOT = PLOT_DIR / "09_eobs_sardinia_landmask_green_red.png"
OUT_LOG = LOG_DIR / "09_create_eobs_sardinia_landmask_log.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Load Sardinia geometry
gdf = gpd.read_file(SHAPE_FILE)
sardinia = gdf[gdf["NAME_1"] == "Sardegna"].to_crs("EPSG:4326")
sardinia_geom = sardinia.geometry.iloc[0]

# Load E-OBS grid
ds = xr.open_dataset(EOBS_FILE, decode_times=False)

lat_name = "latitude" if "latitude" in ds.coords else "lat"
lon_name = "longitude" if "longitude" in ds.coords else "lon"

lats = ds[lat_name].values
lons = ds[lon_name].values

lat_res = float(np.abs(np.diff(lats).mean()))
lon_res = float(np.abs(np.diff(lons).mean()))

# Restrict to a Sardinia-near bounding box for efficiency
minx, miny, maxx, maxy = sardinia.total_bounds
buffer = 1.0

lat_keep = (lats >= miny - buffer) & (lats <= maxy + buffer)
lon_keep = (lons >= minx - buffer) & (lons <= maxx + buffer)

lats_sub = lats[lat_keep]
lons_sub = lons[lon_keep]

mask = np.zeros((len(lats_sub), len(lons_sub)), dtype=np.int16)

cell_polygons = []
cell_status = []

for i, lat in enumerate(lats_sub):
    for j, lon in enumerate(lons_sub):
        cell = box(
            lon - lon_res / 2,
            lat - lat_res / 2,
            lon + lon_res / 2,
            lat + lat_res / 2,
        )

        intersects = cell.intersects(sardinia_geom)

        if intersects:
            mask[i, j] = 1

        cell_polygons.append(cell)
        cell_status.append(intersects)

mask_da = xr.DataArray(
    mask,
    dims=(lat_name, lon_name),
    coords={lat_name: lats_sub, lon_name: lons_sub},
    name="eobs_sardinia_landmask",
)

mask_ds = mask_da.to_dataset()
mask_ds.attrs["description"] = "Sardinia landmask on E-OBS 0.25 degree grid"
mask_ds.attrs["method"] = "Grid cell retained if cell polygon intersects Sardinia geometry"
mask_ds.attrs["source_grid"] = str(EOBS_FILE)
mask_ds.attrs["shapefile"] = str(SHAPE_FILE)

mask_ds.to_netcdf(OUT_MASK)

# Plot green/red check map
fig, ax = plt.subplots(figsize=(8, 8))

for cell, keep in zip(cell_polygons, cell_status):
    x, y = cell.exterior.xy

    if keep:
        ax.fill(
            x, y,
            color="green",
            alpha=0.6,
            edgecolor="black",
            linewidth=0.3
        )
    else:
        ax.fill(
            x, y,
            color="red",
            alpha=0.15,
            edgecolor="black",
            linewidth=0.3
        )

sardinia.boundary.plot(ax=ax, linewidth=1.5)

ax.set_title("E-OBS Sardinia landmask: retained vs discarded grid cells")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_aspect("equal", adjustable="box")

plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=300)
plt.close()

kept_pixels = int(mask.sum())
total_pixels = int(mask.size)

with open(OUT_LOG, "w", encoding="utf-8") as log:
    log.write("E-OBS SARDINIA LANDMASK LOG\n")
    log.write("=" * 60 + "\n\n")
    log.write(f"E-OBS file: {EOBS_FILE}\n")
    log.write(f"Shapefile: {SHAPE_FILE}\n")
    log.write(f"Latitude coord: {lat_name}\n")
    log.write(f"Longitude coord: {lon_name}\n")
    log.write(f"Latitude resolution: {lat_res}\n")
    log.write(f"Longitude resolution: {lon_res}\n")
    log.write(f"Subset pixels: {total_pixels}\n")
    log.write(f"Retained Sardinia pixels: {kept_pixels}\n")
    log.write(f"Output mask: {OUT_MASK}\n")
    log.write(f"Output plot: {OUT_PLOT}\n")

print("Done.")
print(f"Subset pixels: {total_pixels}")
print(f"Retained Sardinia pixels: {kept_pixels}")
print(f"Saved mask: {OUT_MASK}")
print(f"Saved plot: {OUT_PLOT}")
print(f"Saved log: {OUT_LOG}")

ds.close()
