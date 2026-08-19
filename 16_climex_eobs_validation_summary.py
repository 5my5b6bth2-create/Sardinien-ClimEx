from pathlib import Path
import pandas as pd

BASE = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")

CLIMEX = BASE / "4_reference_data" / "ClimEx_area_mean"
EOBS = BASE / "4_reference_data" / "EOBS_area_mean"

OUT = BASE / "6_bias_analysis" / "validation_summary_1981_2010.csv"

rows = []

# Temperatur
eobs_t = pd.read_csv(
    EOBS / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.csv"
)

climex_t = pd.read_csv(
    CLIMEX / "climex_sardinia_area_mean_tas_monthly_1981_2010.csv"
)

eobs_temp = eobs_t["tg"].mean()

temp_stats = climex_t.groupby("run")["tas"].mean()

rows.append({
    "variable": "Temperature",
    "unit": "degC",
    "eobs": eobs_temp,
    "climex_mean": temp_stats.mean(),
    "climex_min": temp_stats.min(),
    "climex_max": temp_stats.max(),
    "bias": temp_stats.mean() - eobs_temp
})

# Niederschlag
eobs_p = pd.read_csv(
    EOBS / "eobs_sardinia_area_mean_monthly_1981_2010_no_leap.csv"
)

climex_p = pd.read_csv(
    CLIMEX / "climex_sardinia_area_mean_pr_monthly_1981_2010.csv"
)

eobs_prec = eobs_p.groupby(
    pd.to_datetime(eobs_p["time"]).dt.year
)["rr"].sum().mean()

prec_stats = (
    climex_p.assign(
        year=pd.to_datetime(climex_p["time"]).dt.year
    )
    .groupby(["run", "year"])["pr"]
    .sum()
    .groupby("run")
    .mean()
)

bias_mm = prec_stats.mean() - eobs_prec
bias_pct = 100 * bias_mm / eobs_prec

rows.append({
    "variable": "Precipitation",
    "unit": "mm/year",
    "eobs": eobs_prec,
    "climex_mean": prec_stats.mean(),
    "climex_min": prec_stats.min(),
    "climex_max": prec_stats.max(),
    "bias": bias_mm,
    "bias_percent": bias_pct
})

summary = pd.DataFrame(rows)

summary.to_csv(OUT, index=False)

print(summary)
print()
print("Saved:")
print(OUT)
