#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 11:50:58 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import geopandas as gpd
import xarray as xr
import matplotlib.pyplot as plt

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

OUT_DIR = PROJECT_NEW / "9_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PLOT = OUT_DIR / "01_sardinia_shape_and_climex_grid.png"
OUT_INFO = OUT_DIR / "01_climex_grid_info.txt"

# ============================================================
# Load Sardinia shape
# ============================================================

gdf = gpd.read_file(SHAPE_FILE)
sardinia = gdf[gdf["NAME_1"] == "Sardegna"].copy()

# ============================================================
# Load ClimEx test file
# ============================================================

ds = xr.open_dataset(TEST_FILE, decode_times=False)

# ============================================================
# Write diagnostic information
# ============================================================

with open(OUT_INFO, "w", encoding="utf-8") as f:
    f.write("CLIMEX GRID AND SARDINIA SHAPE DIAGNOSTICS\n")
    f.write("=" * 60 + "\n\n")

    f.write("Input ClimEx file:\n")
    f.write(str(TEST_FILE) + "\n\n")

    f.write("Sardinia shape:\n")
    f.write(str(sardinia[["NAME_1", "TYPE_1", "ENGTYPE_1"]]) + "\n\n")

    f.write("Sardinia bounds:\n")
    f.write(str(sardinia.bounds) + "\n\n")

    f.write("Sardinia CRS:\n")
    f.write(str(sardinia.crs) + "\n\n")

    f.write("Dataset dimensions:\n")
    f.write(str(ds.dims) + "\n\n")

    f.write("Dataset coordinates:\n")
    f.write(str(list(ds.coords)) + "\n\n")

    f.write("Dataset data variables:\n")
    f.write(str(list(ds.data_vars)) + "\n\n")

    f.write("Dataset attributes:\n")
    f.write(str(ds.attrs) + "\n\n")

    f.write("Coordinate details:\n")
    for coord in ds.coords:
        f.write("\n--- " + coord + " ---\n")
        f.write(str(ds[coord]) + "\n")

# ============================================================
# Print information to terminal
# ============================================================

print("\nOpened ClimEx file:")
print(TEST_FILE)

print("\nDataset dimensions:")
print(ds.dims)

print("\nDataset coordinates:")
print(list(ds.coords))

print("\nDataset data variables:")
print(list(ds.data_vars))

print("\nSardinia bounds:")
print(sardinia.bounds)

print("\nSardinia CRS:")
print(sardinia.crs)

# ============================================================
# Try to identify usable geographic coordinates
# ============================================================

lat_name = None
lon_name = None

for possible_lat in ["lat", "latitude"]:
    if possible_lat in ds.coords:
        lat_name = possible_lat

for possible_lon in ["lon", "longitude"]:
    if possible_lon in ds.coords:
        lon_name = possible_lon

if lat_name is None or lon_name is None:
    print("\nNo regular lat/lon coordinate found.")
    print("This file probably only has rotated rlat/rlon coordinates.")
    print("Next step will be to inspect rotated pole metadata.")
else:
    print("\nFound geographic coordinates:")
    print("Latitude:", lat_name, ds[lat_name].shape)
    print("Longitude:", lon_name, ds[lon_name].shape)

    lat = ds[lat_name]
    lon = ds[lon_name]

    fig, ax = plt.subplots(figsize=(8, 8))

    sardinia.boundary.plot(ax=ax, color="black", linewidth=1.5)

    ax.scatter(
        lon.values.flatten(),
        lat.values.flatten(),
        s=20,
        alpha=0.7,
        label="ClimEx grid centers"
    )

    ax.set_title("Sardinia shape and ClimEx grid centers")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=200)
    plt.close()

    print("\nSaved diagnostic plot:")
    print(OUT_PLOT)

print("\nSaved diagnostic info:")
print(OUT_INFO)

ds.close()