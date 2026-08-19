#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 12:14:38 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import xarray as xr

# ============================================================
# Paths
# ============================================================

PROJECT_NEW = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
PROJECT_OLD = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx")

MASK_FILE = PROJECT_NEW / "1_landmask" / "sardinia_landmask_climex_grid.nc"

TEST_FILE = (
    PROJECT_OLD
    / "2_clipped_data"
    / "kba"
    / "hurs"
    / "hurs_EUR-11_CCCma-CanESM2_historical_r1-r1i1p1_OURANOS-CRCM5_kba_3h_195501.nc"
)

OUT_DIR = PROJECT_NEW / "2_landmasked_data" / "test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "hurs_kba_195501_landmasked_test.nc"

# ============================================================
# Load data and mask
# ============================================================

ds = xr.open_dataset(TEST_FILE, decode_times=False)
mask_ds = xr.open_dataset(MASK_FILE)

mask = mask_ds["sardinia_landmask"] == 1

print("\nInput file:")
print(TEST_FILE)

print("\nMask file:")
print(MASK_FILE)

print("\nDataset variables:")
print(list(ds.data_vars))

print("\nMask summary:")
print(mask_ds["sardinia_landmask"].to_series().value_counts())

# ============================================================
# Apply mask to all spatial data variables
# ============================================================

ds_out = ds.copy()

for var in ds.data_vars:
    if var == "rotated_pole":
        continue

    da = ds[var]

    if "rlat" in da.dims and "rlon" in da.dims:
        print(f"Applying mask to variable: {var}")
        ds_out[var] = da.where(mask)
    else:
        print(f"Skipping variable without rlat/rlon: {var}")

# ============================================================
# Add metadata
# ============================================================

ds_out.attrs["landmask_applied"] = "Sardinia landmask on original ClimEx rotated grid"
ds_out.attrs["landmask_file"] = str(MASK_FILE)
ds_out.attrs["landmask_method"] = "Pixels retained if ClimEx grid cell polygon intersects Sardinia geometry"

# ============================================================
# Save test output
# ============================================================

ds_out.to_netcdf(OUT_FILE)

print("\nSaved landmasked test file:")
print(OUT_FILE)

ds.close()
mask_ds.close()
ds_out.close()