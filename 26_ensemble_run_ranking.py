#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

DAILY_DIR = PROJECT / "6_sensitivity_analysis" / "daily_inputs"
INDICES_DIR = PROJECT / "6_sensitivity_analysis" / "indices"
OUT_DIR = PROJECT / "6_sensitivity_analysis" / "ensemble_ranking"

OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIMEX_DAILY = DAILY_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv"
PRECIP_INDICES = INDICES_DIR / "sensitivity_indices_all_runs_1981_2010.csv"
TEMP_INDICES = INDICES_DIR / "sensitivity_temperature_extreme_indices_all_runs_1981_2010.csv"

OUT_TABLE = OUT_DIR / "ensemble_run_ranking_1981_2010.csv"

print("Loading daily ClimEx data...")
daily = pd.read_csv(CLIMEX_DAILY)
daily["time"] = pd.to_datetime(daily["time"])

# Für das Ranking nehmen wir zuerst die korrigierten Daten,
# weil diese später auch die Arbeitsbasis für SPI/SPEI sein sollen.
d = daily[daily["version"] == "monthly_bias_corrected"].copy()

d["year"] = d["time"].dt.year
d["month"] = d["time"].dt.month

print("Loading index tables...")
precip = pd.read_csv(PRECIP_INDICES)
temp = pd.read_csv(TEMP_INDICES)

precip_corr = precip[
    (precip["dataset"] == "ClimEx") &
    (precip["version"] == "monthly_bias_corrected")
].copy()

temp_corr = temp[
    (temp["dataset"] == "ClimEx") &
    (temp["version"] == "monthly_bias_corrected")
].copy()

rows = []

for run, g in d.groupby("run"):
    row = {"run": run}

    # Mean climate
    row["tas_mean_degC"] = g["tas"].mean()
    row["pr_mean_mm_per_year"] = g.groupby("year")["pr"].sum().mean()
    row["hurs_mean_percent"] = g["hurs"].mean()
    row["hurs_JJA_mean_percent"] = g[g["month"].isin([6, 7, 8])]["hurs"].mean()

    # Precipitation extremes and drought-related indices
    p = precip_corr[precip_corr["run"] == run]
    if len(p) > 0:
        row["R10mm_days_per_year"] = p["R10mm_days"].mean()
        row["R20mm_days_per_year"] = p["R20mm_days"].mean()
        row["Rx1day_mm"] = p["Rx1day_mm"].mean()
        row["SDII_mm_per_wet_day"] = p["SDII_mm_per_wet_day"].mean()
        row["CDD_days"] = p["CDD_days"].mean()
    else:
        row["R10mm_days_per_year"] = np.nan
        row["R20mm_days_per_year"] = np.nan
        row["Rx1day_mm"] = np.nan
        row["SDII_mm_per_wet_day"] = np.nan
        row["CDD_days"] = np.nan

    # Temperature extremes
    t = temp_corr[temp_corr["run"] == run]
    if len(t) > 0:
        row["TX25_days_per_year"] = t["TX25_days"].mean()
        row["TX30_days_per_year"] = t["TX30_days"].mean()
        row["TX99_degC"] = t["TX99_degC"].mean()
        row["TN20_days_per_year"] = t["TN20_days"].mean()
        row["TN99_degC"] = t["TN99_degC"].mean()
    else:
        row["TX25_days_per_year"] = np.nan
        row["TX30_days_per_year"] = np.nan
        row["TX99_degC"] = np.nan
        row["TN20_days_per_year"] = np.nan
        row["TN99_degC"] = np.nan

    rows.append(row)

ranking = pd.DataFrame(rows)

# Rank directions:
# high tas = warm rank high
# low pr = dry rank high
# low hurs = dry-air rank high
ranking["rank_warm"] = ranking["tas_mean_degC"].rank(ascending=False, method="min")
ranking["rank_hot_extremes"] = ranking["TX99_degC"].rank(ascending=False, method="min")
ranking["rank_dry_pr"] = ranking["pr_mean_mm_per_year"].rank(ascending=True, method="min")
ranking["rank_dry_hurs"] = ranking["hurs_mean_percent"].rank(ascending=True, method="min")
ranking["rank_long_dry_spells"] = ranking["CDD_days"].rank(ascending=False, method="min")
ranking["rank_wet"] = ranking["pr_mean_mm_per_year"].rank(ascending=False, method="min")
ranking["rank_heavy_rain"] = ranking["Rx1day_mm"].rank(ascending=False, method="min")

# Composite scores
ranking["hot_dry_score"] = (
    ranking["rank_warm"] +
    ranking["rank_dry_pr"] +
    ranking["rank_dry_hurs"] +
    ranking["rank_long_dry_spells"]
)

ranking["wet_extreme_score"] = (
    ranking["rank_wet"] +
    ranking["rank_heavy_rain"] +
    ranking["R20mm_days_per_year"].rank(ascending=False, method="min")
)

ranking["hot_dry_rank"] = ranking["hot_dry_score"].rank(ascending=True, method="min")
ranking["wet_extreme_rank"] = ranking["wet_extreme_score"].rank(ascending=True, method="min")

ranking = ranking.sort_values("hot_dry_rank")

ranking.to_csv(OUT_TABLE, index=False)

print("\nSaved:")
print(OUT_TABLE)

print("\nTop 5 hot/dry runs:")
cols_hotdry = [
    "run", "tas_mean_degC", "pr_mean_mm_per_year", "hurs_mean_percent",
    "CDD_days", "TX99_degC", "hot_dry_rank"
]
print(ranking[cols_hotdry].head(5).round(2).to_string(index=False))

print("\nTop 5 wet/extreme-rain runs:")
cols_wet = [
    "run", "pr_mean_mm_per_year", "Rx1day_mm",
    "R20mm_days_per_year", "wet_extreme_rank"
]
print(ranking.sort_values("wet_extreme_rank")[cols_wet].head(5).round(2).to_string(index=False))

print("\nColdest 5 runs:")
print(
    ranking.sort_values("tas_mean_degC")
    [["run", "tas_mean_degC", "TX99_degC", "TN20_days_per_year"]]
    .head(5).round(2).to_string(index=False)
)

print("\nDriest 5 runs by annual precipitation:")
print(
    ranking.sort_values("pr_mean_mm_per_year")
    [["run", "pr_mean_mm_per_year", "CDD_days", "hurs_mean_percent"]]
    .head(5).round(2).to_string(index=False)
)
PYcat > "/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0/0_scripts/26_ensemble_run_ranking.py" <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

DAILY_DIR = PROJECT / "6_sensitivity_analysis" / "daily_inputs"
INDICES_DIR = PROJECT / "6_sensitivity_analysis" / "indices"
OUT_DIR = PROJECT / "6_sensitivity_analysis" / "ensemble_ranking"

OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIMEX_DAILY = DAILY_DIR / "sensitivity_daily_climex_original_corrected_1981_2010.csv"
PRECIP_INDICES = INDICES_DIR / "sensitivity_indices_all_runs_1981_2010.csv"
TEMP_INDICES = INDICES_DIR / "sensitivity_temperature_extreme_indices_all_runs_1981_2010.csv"

OUT_TABLE = OUT_DIR / "ensemble_run_ranking_1981_2010.csv"

print("Loading daily ClimEx data...")
daily = pd.read_csv(CLIMEX_DAILY)
daily["time"] = pd.to_datetime(daily["time"])

# Für das Ranking nehmen wir zuerst die korrigierten Daten,
# weil diese später auch die Arbeitsbasis für SPI/SPEI sein sollen.
d = daily[daily["version"] == "monthly_bias_corrected"].copy()

d["year"] = d["time"].dt.year
d["month"] = d["time"].dt.month

print("Loading index tables...")
precip = pd.read_csv(PRECIP_INDICES)
temp = pd.read_csv(TEMP_INDICES)

precip_corr = precip[
    (precip["dataset"] == "ClimEx") &
    (precip["version"] == "monthly_bias_corrected")
].copy()

temp_corr = temp[
    (temp["dataset"] == "ClimEx") &
    (temp["version"] == "monthly_bias_corrected")
].copy()

rows = []

for run, g in d.groupby("run"):
    row = {"run": run}

    # Mean climate
    row["tas_mean_degC"] = g["tas"].mean()
    row["pr_mean_mm_per_year"] = g.groupby("year")["pr"].sum().mean()
    row["hurs_mean_percent"] = g["hurs"].mean()
    row["hurs_JJA_mean_percent"] = g[g["month"].isin([6, 7, 8])]["hurs"].mean()

    # Precipitation extremes and drought-related indices
    p = precip_corr[precip_corr["run"] == run]
    if len(p) > 0:
        row["R10mm_days_per_year"] = p["R10mm_days"].mean()
        row["R20mm_days_per_year"] = p["R20mm_days"].mean()
        row["Rx1day_mm"] = p["Rx1day_mm"].mean()
        row["SDII_mm_per_wet_day"] = p["SDII_mm_per_wet_day"].mean()
        row["CDD_days"] = p["CDD_days"].mean()
    else:
        row["R10mm_days_per_year"] = np.nan
        row["R20mm_days_per_year"] = np.nan
        row["Rx1day_mm"] = np.nan
        row["SDII_mm_per_wet_day"] = np.nan
        row["CDD_days"] = np.nan

    # Temperature extremes
    t = temp_corr[temp_corr["run"] == run]
    if len(t) > 0:
        row["TX25_days_per_year"] = t["TX25_days"].mean()
        row["TX30_days_per_year"] = t["TX30_days"].mean()
        row["TX99_degC"] = t["TX99_degC"].mean()
        row["TN20_days_per_year"] = t["TN20_days"].mean()
        row["TN99_degC"] = t["TN99_degC"].mean()
    else:
        row["TX25_days_per_year"] = np.nan
        row["TX30_days_per_year"] = np.nan
        row["TX99_degC"] = np.nan
        row["TN20_days_per_year"] = np.nan
        row["TN99_degC"] = np.nan

    rows.append(row)

ranking = pd.DataFrame(rows)

# Rank directions:
# high tas = warm rank high
# low pr = dry rank high
# low hurs = dry-air rank high
ranking["rank_warm"] = ranking["tas_mean_degC"].rank(ascending=False, method="min")
ranking["rank_hot_extremes"] = ranking["TX99_degC"].rank(ascending=False, method="min")
ranking["rank_dry_pr"] = ranking["pr_mean_mm_per_year"].rank(ascending=True, method="min")
ranking["rank_dry_hurs"] = ranking["hurs_mean_percent"].rank(ascending=True, method="min")
ranking["rank_long_dry_spells"] = ranking["CDD_days"].rank(ascending=False, method="min")
ranking["rank_wet"] = ranking["pr_mean_mm_per_year"].rank(ascending=False, method="min")
ranking["rank_heavy_rain"] = ranking["Rx1day_mm"].rank(ascending=False, method="min")

# Composite scores
ranking["hot_dry_score"] = (
    ranking["rank_warm"] +
    ranking["rank_dry_pr"] +
    ranking["rank_dry_hurs"] +
    ranking["rank_long_dry_spells"]
)

ranking["wet_extreme_score"] = (
    ranking["rank_wet"] +
    ranking["rank_heavy_rain"] +
    ranking["R20mm_days_per_year"].rank(ascending=False, method="min")
)

ranking["hot_dry_rank"] = ranking["hot_dry_score"].rank(ascending=True, method="min")
ranking["wet_extreme_rank"] = ranking["wet_extreme_score"].rank(ascending=True, method="min")

ranking = ranking.sort_values("hot_dry_rank")

ranking.to_csv(OUT_TABLE, index=False)

print("\nSaved:")
print(OUT_TABLE)

print("\nTop 5 hot/dry runs:")
cols_hotdry = [
    "run", "tas_mean_degC", "pr_mean_mm_per_year", "hurs_mean_percent",
    "CDD_days", "TX99_degC", "hot_dry_rank"
]
print(ranking[cols_hotdry].head(5).round(2).to_string(index=False))

print("\nTop 5 wet/extreme-rain runs:")
cols_wet = [
    "run", "pr_mean_mm_per_year", "Rx1day_mm",
    "R20mm_days_per_year", "wet_extreme_rank"
]
print(ranking.sort_values("wet_extreme_rank")[cols_wet].head(5).round(2).to_string(index=False))

print("\nColdest 5 runs:")
print(
    ranking.sort_values("tas_mean_degC")
    [["run", "tas_mean_degC", "TX99_degC", "TN20_days_per_year"]]
    .head(5).round(2).to_string(index=False)
)

print("\nDriest 5 runs by annual precipitation:")
print(
    ranking.sort_values("pr_mean_mm_per_year")
    [["run", "pr_mean_mm_per_year", "CDD_days", "hurs_mean_percent"]]
    .head(5).round(2).to_string(index=False)
)
