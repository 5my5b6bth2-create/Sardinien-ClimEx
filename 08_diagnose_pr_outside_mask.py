#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import xarray as xr

# ============================================================
# Paths
# ============================================================

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

MASK_FILE = PROJECT / "1_landmask" / "sardinia_landmask_climex_grid.nc"

PR_FILE = (
    PROJECT
    / "3_aggregated_data"
    / "kba"
    / "pr"
    / "yearly"
    / "pr_kba_1955_yearly.nc"
)

OUT_FILE = PROJECT / "8_logs" / "08_diagnose_pr_outside_mask.txt"

# ============================================================
# Load data
# ============================================================

mask_ds = xr.open_dataset(MASK_FILE)
ds = xr.open_dataset(PR_FILE, decode_times=False)

mask = mask_ds["sardinia_landmask"] == 1
pr = ds["pr"]

if "time" in pr.dims:
    pr = pr.isel(time=0)

inside = pr.where(mask)
outside = pr.where(~mask)

# ============================================================
# Count values
# ============================================================

total_pixels = int(pr.size)
inside_mask_pixels = int(mask.sum().values)
outside_mask_pixels = int((~mask).sum().values)

inside_valid = int(inside.count().values)
outside_valid = int(outside.count().values)

outside_values = outside.values
outside_non_nan = outside_values[~np.isnan(outside_values)]

outside_unique = np.unique(outside_non_nan)

outside_has_positive = bool(np.any(outside_non_nan > 0))
outside_has_negative = bool(np.any(outside_non_nan < 0))
outside_all_zero = bool(outside_non_nan.size > 0 and np.all(outside_non_nan == 0))

# ============================================================
# Min/max
# ============================================================

def safe_minmax(arr):
    values = arr.values
    values = values[~np.isnan(values)]

    if values.size == 0:
        return None, None

    return float(np.min(values)), float(np.max(values))

inside_min, inside_max = safe_minmax(inside)
outside_min, outside_max = safe_minmax(outside)

# ============================================================
# Write report
# ============================================================

lines = []

lines.append("PR OUTSIDE MASK DIAGNOSTIC")
lines.append("=" * 60)
lines.append("")
lines.append(f"PR file: {PR_FILE}")
lines.append(f"Mask file: {MASK_FILE}")
lines.append("")
lines.append("Grid / mask:")
lines.append(f"  Total pixels: {total_pixels}")
lines.append(f"  Inside Sardinia mask pixels: {inside_mask_pixels}")
lines.append(f"  Outside mask pixels: {outside_mask_pixels}")
lines.append("")
lines.append("Valid values:")
lines.append(f"  Valid values inside mask: {inside_valid}")
lines.append(f"  Valid values outside mask: {outside_valid}")
lines.append("")
lines.append("Value ranges:")
lines.append(f"  Inside min: {inside_min}")
lines.append(f"  Inside max: {inside_max}")
lines.append(f"  Outside min: {outside_min}")
lines.append(f"  Outside max: {outside_max}")
lines.append("")
lines.append("Outside value check:")
lines.append(f"  Outside non-NaN count: {outside_non_nan.size}")
lines.append(f"  Outside all zero: {outside_all_zero}")
lines.append(f"  Outside has positive values: {outside_has_positive}")
lines.append(f"  Outside has negative values: {outside_has_negative}")
lines.append("")
lines.append("First unique outside values:")
lines.append(str(outside_unique[:20]))
lines.append("")

if outside_all_zero:
    lines.append("INTERPRETATION:")
    lines.append("  Outside the Sardinia mask, precipitation values are 0, not NaN.")
    lines.append("  This is likely caused by resample(...).sum(skipna=True),")
    lines.append("  because summing only NaN values returns 0.")
    lines.append("  The values are probably not physically problematic, but for")
    lines.append("  clean masked files we can reapply the landmask after precipitation aggregation.")
elif outside_has_positive:
    lines.append("INTERPRETATION:")
    lines.append("  There are positive precipitation values outside the Sardinia mask.")
    lines.append("  In that case, PR aggregation should be fixed and rerun.")
else:
    lines.append("INTERPRETATION:")
    lines.append("  Outside values are not positive. Check details above.")

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("\n".join(lines))

print("\nSaved report:")
print(OUT_FILE)

ds.close()
mask_ds.close()
