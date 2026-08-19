#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 15:58:13 2026

@author: simonrein
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import xarray as xr
import numpy as np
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

OUT_TABLE = PROJECT_NEW / "7_tables" / "05_landmask_file_check_summary.csv"
OUT_LOG = PROJECT_NEW / "8_logs" / "05_landmask_file_check_log.txt"

OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
OUT_LOG.parent.mkdir(parents=True, exist_ok=True)

runs = [f"kb{chr(i)}" for i in range(ord("a"), ord("z") + 1)]
variables = ["hurs", "pr", "tas", "tasmax", "tasmin"]

# ============================================================
# Load mask
# ============================================================

mask_ds = xr.open_dataset(MASK_FILE)
mask = mask_ds["sardinia_landmask"] == 1

expected_keep_pixels = int(mask.sum().values)
expected_total_pixels = int(mask.size)

print("Expected total pixels:", expected_total_pixels)
print("Expected Sardinia pixels:", expected_keep_pixels)

rows = []

with open(OUT_LOG, "w", encoding="utf-8") as log:
    log.write("LANDMASK FILE CHECK LOG\n")
    log.write("=" * 60 + "\n\n")
    log.write(f"Input base: {INPUT_BASE}\n")
    log.write(f"Output base: {OUTPUT_BASE}\n")
    log.write(f"Mask file: {MASK_FILE}\n")
    log.write(f"Expected total pixels: {expected_total_pixels}\n")
    log.write(f"Expected Sardinia pixels: {expected_keep_pixels}\n\n")

    for run in runs:
        for var in variables:
            old_dir = INPUT_BASE / run / var
            new_dir = OUTPUT_BASE / run / var

            old_files = sorted(old_dir.glob("*.nc")) if old_dir.exists() else []
            new_files = sorted(new_dir.glob("*.nc")) if new_dir.exists() else []

            old_names = {f.name for f in old_files}
            new_names = {f.name for f in new_files}

            missing = sorted(old_names - new_names)
            extra = sorted(new_names - old_names)

            status = "OK"
            if missing or extra or len(old_files) != len(new_files):
                status = "FILE_COUNT_PROBLEM"

            # Stichprobe: erste, mittlere und letzte Datei prüfen
            sample_files = []
            if new_files:
                sample_files = [
                    new_files[0],
                    new_files[len(new_files) // 2],
                    new_files[-1],
                ]
                sample_files = list(dict.fromkeys(sample_files))

            sample_ok = True
            sample_messages = []

            for f in sample_files:
                try:
                    ds = xr.open_dataset(f, decode_times=False)

                    data_vars = [v for v in ds.data_vars if v != "rotated_pole"]

                    for data_var in data_vars:
                        da = ds[data_var]

                        if "rlat" not in da.dims or "rlon" not in da.dims:
                            continue

                        # erster Zeitschritt reicht für NaN-Strukturprüfung
                        test_da = da
                        if "time" in test_da.dims:
                            test_da = test_da.isel(time=0)
                        if "height" in test_da.dims:
                            test_da = test_da.isel(height=0)

                        valid_inside = int(test_da.where(mask).count().values)
                        valid_outside = int(test_da.where(~mask).count().values)

                        if valid_outside != 0:
                            sample_ok = False
                            sample_messages.append(
                                f"{f.name}: {data_var} has {valid_outside} valid values outside mask"
                            )

                        if valid_inside == 0:
                            sample_ok = False
                            sample_messages.append(
                                f"{f.name}: {data_var} has no valid values inside mask"
                            )

                    ds.close()

                except Exception:
                    sample_ok = False
                    sample_messages.append(f"FAILED sample check: {f}")
                    log.write(traceback.format_exc())
                    log.write("\n")

            if not sample_ok and status == "OK":
                status = "MASK_PROBLEM"

            row = {
                "run": run,
                "variable": var,
                "old_file_count": len(old_files),
                "new_file_count": len(new_files),
                "missing_files": len(missing),
                "extra_files": len(extra),
                "expected_total_pixels": expected_total_pixels,
                "expected_sardinia_pixels": expected_keep_pixels,
                "sample_check_ok": sample_ok,
                "status": status,
                "sample_messages": " | ".join(sample_messages),
            }

            rows.append(row)

            log.write(f"{run}/{var}: {status}\n")
            log.write(f"  old files: {len(old_files)}\n")
            log.write(f"  new files: {len(new_files)}\n")
            log.write(f"  missing: {len(missing)}\n")
            log.write(f"  extra: {len(extra)}\n")
            if sample_messages:
                for msg in sample_messages:
                    log.write(f"  {msg}\n")
            log.write("\n")

mask_ds.close()

summary = pd.DataFrame(rows)
summary.to_csv(OUT_TABLE, index=False)

print("\nCheck summary:")
print(summary[["run", "variable", "old_file_count", "new_file_count", "missing_files", "extra_files", "sample_check_ok", "status"]].to_string(index=False))

print("\nSaved table:")
print(OUT_TABLE)

print("\nSaved log:")
print(OUT_LOG)

print("\nProblem rows:")
problems = summary[summary["status"] != "OK"]
if len(problems) == 0:
    print("No problems found.")
else:
    print(problems.to_string(index=False))