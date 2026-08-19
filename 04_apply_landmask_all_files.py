#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 12:49:33 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import xarray as xr
from tqdm import tqdm
import traceback

# ============================================================
# Paths
# ============================================================

PROJECT_OLD = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx")
PROJECT_NEW = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

INPUT_BASE = PROJECT_OLD / "2_clipped_data"
OUTPUT_BASE = PROJECT_NEW / "2_landmasked_data"

MASK_FILE = PROJECT_NEW / "1_landmask" / "sardinia_landmask_climex_grid.nc"
LOG_FILE = PROJECT_NEW / "8_logs" / "04_apply_landmask_all_files_log.txt"

OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# Settings
# ============================================================

runs = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]
variables = ["hurs", "pr", "tas", "tasmax", "tasmin"]

# ============================================================
# Load mask
# ============================================================

mask_ds = xr.open_dataset(MASK_FILE)
mask = mask_ds["sardinia_landmask"] == 1

# ============================================================
# Collect files
# ============================================================

tasks = []

for run in runs:
    for var in variables:
        in_dir = INPUT_BASE / run / var

        if not in_dir.exists():
            continue

        files = sorted(in_dir.glob("*.nc"))

        for in_file in files:
            out_dir = OUTPUT_BASE / run / var
            out_dir.mkdir(parents=True, exist_ok=True)

            out_file = out_dir / in_file.name
            tasks.append((run, var, in_file, out_file))

print(f"Found files: {len(tasks)}")

# ============================================================
# Apply mask
# ============================================================

success = 0
failed = 0
skipped = 0

with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write("LANDMASK APPLICATION LOG\n")
    log.write("=" * 60 + "\n\n")
    log.write(f"Input base: {INPUT_BASE}\n")
    log.write(f"Output base: {OUTPUT_BASE}\n")
    log.write(f"Mask file: {MASK_FILE}\n")
    log.write(f"Files found: {len(tasks)}\n\n")

    for run, var, in_file, out_file in tqdm(tasks, desc="Applying landmask"):

        if out_file.exists():
            skipped += 1
            log.write(f"SKIP existing: {out_file}\n")
            continue

        try:
            ds = xr.open_dataset(in_file, decode_times=False)
            ds_out = ds.copy()

            for data_var in ds.data_vars:
                if data_var == "rotated_pole":
                    continue

                da = ds[data_var]

                if "rlat" in da.dims and "rlon" in da.dims:
                    ds_out[data_var] = da.where(mask)

            ds_out.attrs["landmask_applied"] = "Sardinia landmask on original ClimEx grid"
            ds_out.attrs["landmask_file"] = str(MASK_FILE)
            ds_out.attrs["landmask_method"] = (
                "Pixels retained if ClimEx grid cell polygon intersects Sardinia geometry"
            )

            ds_out.to_netcdf(out_file)

            ds.close()
            ds_out.close()

            success += 1
            log.write(f"OK: {in_file} -> {out_file}\n")

        except Exception:
            failed += 1
            log.write(f"\nFAILED: {in_file}\n")
            log.write(traceback.format_exc())
            log.write("\n")

mask_ds.close()

print("\nDone.")
print(f"Success: {success}")
print(f"Skipped existing: {skipped}")
print(f"Failed: {failed}")
print("\nLog file:")
print(LOG_FILE)

print("\nOutput folder:")
print(OUTPUT_BASE)