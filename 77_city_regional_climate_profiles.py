#!/usr/bin/env python3
"""Skript 77: Regionale Klimaprofile fuer Orte auf Sardinien.

Das Skript vergleicht acht ausgewaehlte Stadt-/Agrarraeume auf Basis der
bereits erzeugten monatlichen ClimEx-NetCDF-Dateien. Fuer jeden Ort wird ein
kleines 3x3-Umfeld um die naechste Modellgitterzelle verwendet. Beruecksichtigt
werden nur Gitterzellzentren an Land; die Zellen werden mit cos(Breitengrad)
flaechengewichtet.

Standorte:
  Cagliari-Quartu Sant'Elena, Stintino-La Pelosa, Sassari, Alghero, Olbia,
  Nuoro, Oristano, Carbonia und Ussana (Agrar-/Hartweizenfokus).

Kennwerte:
  - Jahres- und JJA-Mitteltemperatur
  - Jahres- und JJA-Mittel der relativen Luftfeuchte
  - mittleres JJA-VPD (aus monatlicher Temperatur und Luftfeuchte)
  - Jahres-, Winterhalbjahres- (Oktober-Maerz) und JJA-Niederschlag
  - lokal neu standardisierter SPI-12 und Duerremonate mit SPI-12 <= -1
  - Duerrejahr: SPI-12 im September <= -1

Wichtiger Interpretationshinweis:
  Die Profile beschreiben das regionale Klima im Umfeld der Orte bei rund
  12-km-Modellaufloesung. Sie bilden keine staedtische Waermeinsel und keine
  kleinraeumigen Unterschiede innerhalb einer Stadt ab.

Eingaben:
  /Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0/3_aggregated_data/
    kb[a-z]/{tas,hurs,pr}/monthly/{variable}_{run}_{year}_monthly.nc
  /Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp

Ausgaben:
  6_figures/77_city_regional_climate_profiles/
  7_tables/77_city_regional_climate_profiles/
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
import shapefile
from shapely.geometry import Point, shape
from shapely.ops import unary_union
import xarray as xr


ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_1.shp")

FIGURE_DIR = OUTPUT_ROOT / "6_figures/77_city_regional_climate_profiles"
TABLE_DIR = OUTPUT_ROOT / "7_tables/77_city_regional_climate_profiles"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
START_YEAR = 1980  # Vorlauf fuer den rollierenden SPI-12
END_YEAR = 2099
REFERENCE_START = 1981
REFERENCE_END = 2010

PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}
PERIOD_SHORT = {
    "reference_1981_2010": "Reference\n1981-2010",
    "near_2011_2039": "Near Future\n2011-2039",
    "mid_2040_2069": "Mid Future\n2040-2069",
    "far_2070_2099": "Far Future\n2070-2099",
}

# Koordinaten dienen nur zur Auswahl der umgebenden Modellgitterzellen.
LOCATIONS = {
    "Cagliari-Quartu": {
        "latitude": 39.245,
        "longitude": 9.185,
        "type": "urban_coastal",
        "label": "Cagliari-Quartu\nSant'Elena",
    },
    "Stintino-La Pelosa": {
        "latitude": 40.967,
        "longitude": 8.209,
        "type": "northwest_tip_coastal",
        "label": "Stintino-\nLa Pelosa",
    },
    "Sassari": {
        "latitude": 40.726,
        "longitude": 8.560,
        "type": "urban_northwest",
        "label": "Sassari",
    },
    "Alghero": {
        "latitude": 40.558,
        "longitude": 8.319,
        "type": "urban_west_coastal",
        "label": "Alghero",
    },
    "Olbia": {
        "latitude": 40.923,
        "longitude": 9.497,
        "type": "urban_northeast_coastal",
        "label": "Olbia",
    },
    "Nuoro": {
        "latitude": 40.321,
        "longitude": 9.330,
        "type": "urban_interior_elevated",
        "label": "Nuoro",
    },
    "Oristano": {
        "latitude": 39.904,
        "longitude": 8.592,
        "type": "urban_west_plain",
        "label": "Oristano",
    },
    "Carbonia": {
        "latitude": 39.165,
        "longitude": 8.522,
        "type": "urban_southwest",
        "label": "Carbonia",
    },
    "Ussana": {
        "latitude": 39.393,
        "longitude": 9.075,
        "type": "agriculture_durum_wheat",
        "label": "Ussana\n(agriculture)",
    },
}

# Ruhige, einheitliche Standortdarstellung: Farbe plus Kreis und durchgezogene
# Linie. Die Legende ordnet die Farben den neun Standorten zu.
_TAB10 = plt.get_cmap("tab10").colors
LOCATION_COLORS = {
    location: _TAB10[index % len(_TAB10)]
    for index, location in enumerate(LOCATIONS)
}

# Blau-Gelb-Rot-Verlaeufe ohne weissen Mittelpunkt. Der helle gelbliche Bereich
# zeigt mittlere absolute Werte und bedeutet nicht "keine Aenderung".
BLUE_TO_RED = LinearSegmentedColormap.from_list(
    "blue_to_red_no_white",
    ["#174a8b", "#70b7d5", "#f4e7a1", "#ef8a47", "#9e1b32"],
)
RED_TO_BLUE = LinearSegmentedColormap.from_list(
    "red_to_blue_no_white",
    ["#9e1b32", "#ef8a47", "#f4e7a1", "#70b7d5", "#174a8b"],
)

VARIABLES = ("tas", "hurs", "pr")
METRICS = (
    "annual_mean_temperature_degC",
    "jja_mean_temperature_degC",
    "annual_mean_relative_humidity_pct",
    "jja_mean_relative_humidity_pct",
    "jja_mean_vpd_kPa",
    "annual_precipitation_mm",
    "oct_mar_precipitation_mm",
    "jja_precipitation_mm",
    "spi12_mean",
    "spi12_drought_months_le_minus1",
    "spi12_september",
    "drought_year_spi12_september_le_minus1",
)


def monthly_path(run: str, variable: str, year: int) -> Path:
    folder = DATA_ROOT / run / variable / "monthly"
    candidates = (
        folder / f"{variable}_{run}_{year}_monthly.nc",
        folder / f"{year}.nc",
        folder / f"{variable}_{year}.nc",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(folder.glob(f"*{year}*.nc")) if folder.exists() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Keine eindeutige Monatsdatei: run={run}, variable={variable}, year={year}"
    )


def identify_variable(dataset: xr.Dataset, preferred: str) -> str:
    if preferred in dataset.data_vars:
        return preferred
    numeric = [
        name for name, data in dataset.data_vars.items()
        if "time" in data.dims and np.issubdtype(data.dtype, np.number)
    ]
    if len(numeric) != 1:
        raise ValueError(f"Variable {preferred} ist nicht eindeutig: {numeric}")
    return numeric[0]


def load_sardinia():
    if not SHAPE_FILE.exists():
        raise FileNotFoundError(f"GADM-Shapefile fehlt: {SHAPE_FILE}")
    geometries = []
    source = shapefile.Reader(str(SHAPE_FILE))
    field_names = [field[0] for field in source.fields[1:]]
    try:
        name_index = field_names.index("NAME_1")
    except ValueError as exc:
        raise ValueError("Feld NAME_1 fehlt im GADM-Shapefile") from exc
    for shape_record in source.iterShapeRecords():
        if shape_record.record[name_index] in {"Sardegna", "Sardinia"}:
            geometries.append(shape(shape_record.shape.__geo_interface__))
    if not geometries:
        raise ValueError("Sardinien wurde im GADM-Shapefile nicht gefunden")
    return unary_union(geometries)


def read_reference_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = monthly_path("kba", "tas", REFERENCE_START)
    with xr.open_dataset(path) as dataset:
        lat = np.asarray(dataset["lat"].values, dtype=float)
        lon = np.asarray(dataset["lon"].values, dtype=float)
        name = identify_variable(dataset, "tas")
        sample = np.asarray(dataset[name].isel(time=0).values, dtype=float)
    if lat.shape != lon.shape or lat.shape != sample.shape:
        raise ValueError("Referenzgitter besitzt inkonsistente Formen")
    return lat, lon, np.isfinite(sample)


def choose_location_cells(
    lat: np.ndarray,
    lon: np.ndarray,
    finite: np.ndarray,
    sardinia,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    land = np.zeros(lat.shape, dtype=bool)
    for i, j in np.ndindex(lat.shape):
        if finite[i, j] and np.isfinite(lat[i, j]) and np.isfinite(lon[i, j]):
            land[i, j] = sardinia.covers(Point(float(lon[i, j]), float(lat[i, j])))

    selections: dict[str, dict[str, np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    for location, meta in LOCATIONS.items():
        target_lat = float(meta["latitude"])
        target_lon = float(meta["longitude"])
        # Equirectangular distance is sufficient over Sardinia.
        distance2 = (
            (lat - target_lat) ** 2
            + ((lon - target_lon) * np.cos(np.deg2rad(target_lat))) ** 2
        )
        distance2 = np.where(finite, distance2, np.inf)
        center_i, center_j = np.unravel_index(np.argmin(distance2), distance2.shape)
        candidate = np.zeros(lat.shape, dtype=bool)
        candidate[
            max(0, center_i - 1):min(lat.shape[0], center_i + 2),
            max(0, center_j - 1):min(lat.shape[1], center_j + 2),
        ] = True
        mask = candidate & land
        if not mask.any():
            # Coastal fallback: use the nearest land cell.
            land_distance = np.where(land, distance2, np.inf)
            i, j = np.unravel_index(np.argmin(land_distance), land_distance.shape)
            mask[i, j] = True
        ii, jj = np.where(mask)
        weights = np.cos(np.deg2rad(lat[ii, jj]))
        weights = weights / weights.sum()
        selections[location] = {"i": ii, "j": jj, "weights": weights}
        for rank, (i, j, weight) in enumerate(zip(ii, jj, weights), start=1):
            distance_km = 111.2 * np.sqrt(
                (float(lat[i, j]) - target_lat) ** 2
                + ((float(lon[i, j]) - target_lon)
                   * np.cos(np.deg2rad(target_lat))) ** 2
            )
            rows.append({
                "location": location,
                "location_type": meta["type"],
                "target_latitude": target_lat,
                "target_longitude": target_lon,
                "cell_rank": rank,
                "grid_i": int(i),
                "grid_j": int(j),
                "cell_latitude": float(lat[i, j]),
                "cell_longitude": float(lon[i, j]),
                "distance_to_location_km": distance_km,
                "area_weight": float(weight),
            })
    return selections, pd.DataFrame(rows)


def convert_values(values: np.ndarray, variable: str, units: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    normalized = units.strip().lower().replace(" ", "").replace("**", "^")
    finite = result[np.isfinite(result)]
    if variable == "tas":
        if "kelvin" in normalized or normalized in {"k", "degk"}:
            result = result - 273.15
        elif finite.size and float(np.nanmedian(finite)) > 100.0:
            result = result - 273.15
    elif variable == "hurs":
        if normalized in {"1", "fraction", "unitless", "0-1"}:
            result = result * 100.0
        elif finite.size and float(np.nanpercentile(finite, 99)) <= 1.5:
            result = result * 100.0
        result = np.clip(result, 0.0, 100.0)
    elif variable == "pr":
        if "kgm-2s-1" in normalized or "kgm^-2s^-1" in normalized:
            # Monatsdateien enthalten 12 Zeitschritte; spaeter mit Monatstagen
            # multiplizieren. Hier wird zunaechst mm/Tag erzeugt.
            result = result * 86400.0
        elif normalized in {"mm/day", "mmd-1", "mmday-1"}:
            pass
        elif normalized in {"mm/month", "mmmonth-1", "mmmon-1", "mm"}:
            pass
    return result


def extract_file(
    path: Path,
    variable: str,
    selections: dict[str, dict[str, np.ndarray]],
    year: int,
) -> list[dict[str, object]]:
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as dataset:
        name = identify_variable(dataset, variable)
        data = dataset[name].astype("float64").load()
        units = str(dataset[name].attrs.get("units", ""))
        if data.sizes.get("time", 0) != 12:
            raise ValueError(f"{path.name}: {data.sizes.get('time', 0)} statt 12 Monate")
        values = convert_values(np.asarray(data.values, dtype=float), variable, units)
        months = np.asarray(data.time.dt.month.values, dtype=int)

    rows: list[dict[str, object]] = []
    for location, selection in selections.items():
        cell_values = values[:, selection["i"], selection["j"]]
        weights = selection["weights"]
        valid = np.isfinite(cell_values)
        numerator = np.nansum(cell_values * weights[None, :], axis=1)
        denominator = np.sum(valid * weights[None, :], axis=1)
        regional = np.divide(
            numerator, denominator,
            out=np.full(12, np.nan, dtype=float), where=denominator > 0,
        )
        # Falls pr als Rate gespeichert ist, in Monatsmenge umrechnen.
        normalized = units.strip().lower().replace(" ", "").replace("**", "^")
        if variable == "pr" and (
            "kgm-2s-1" in normalized or "kgm^-2s^-1" in normalized
            or normalized in {"mm/day", "mmd-1", "mmday-1"}
        ):
            regional = regional * pd.PeriodIndex(
                [f"{year}-{month:02d}" for month in months], freq="M"
            ).days_in_month.to_numpy()
        for month, value in zip(months, regional):
            rows.append({
                "location": location,
                "year": year,
                "month": int(month),
                variable: float(value),
            })
    return rows


def collect_monthly(
    selections: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_runs: list[pd.DataFrame] = []
    errors: list[dict[str, object]] = []
    print("=" * 78)
    print("SCRIPT 77: CITY AND REGIONAL CLIMATE PROFILES")
    print("=" * 78)

    for run in RUNS:
        print(f"\nProcessing {run} ...")
        frames: dict[str, pd.DataFrame] = {}
        for variable in VARIABLES:
            rows: list[dict[str, object]] = []
            missing = False
            variable_folder = DATA_ROOT / run / variable / "monthly"
            if not variable_folder.exists() or not any(variable_folder.glob("*.nc")):
                errors.append({
                    "run": run,
                    "variable": variable,
                    "year": np.nan,
                    "error": "MissingInput: keine Monatsdateien vorhanden",
                })
                print(f"  {variable}: SKIPPED (keine Daten)")
                continue
            for year in range(START_YEAR, END_YEAR + 1):
                try:
                    path = monthly_path(run, variable, year)
                    rows.extend(extract_file(path, variable, selections, year))
                except Exception as exc:
                    missing = True
                    errors.append({
                        "run": run,
                        "variable": variable,
                        "year": year,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            if rows:
                frame = pd.DataFrame(rows)
                frame["run"] = run
                frames[variable] = frame
            status = "INCOMPLETE" if missing else "OK"
            print(f"  {variable}: {status}")

        # Temperatur und Niederschlag sind Pflicht. hurs darf fuer kbz fehlen.
        if not {"tas", "pr"}.issubset(frames):
            continue
        merged = frames["tas"].merge(
            frames["pr"], on=["run", "location", "year", "month"], how="inner"
        )
        if "hurs" in frames:
            merged = merged.merge(
                frames["hurs"],
                on=["run", "location", "year", "month"], how="left",
            )
        else:
            merged["hurs"] = np.nan
        all_runs.append(merged)

    if not all_runs:
        raise RuntimeError("Keine Standortdaten konnten verarbeitet werden")
    monthly = pd.concat(all_runs, ignore_index=True).sort_values(
        ["location", "run", "year", "month"]
    )
    errors_frame = pd.DataFrame(
        errors, columns=["run", "variable", "year", "error"]
    )
    return monthly.reset_index(drop=True), errors_frame


def saturation_vapour_pressure_kpa(temperature_degC: pd.Series) -> pd.Series:
    return 0.6108 * np.exp(17.27 * temperature_degC / (temperature_degC + 237.3))


def calculate_spi12(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    params: list[dict[str, object]] = []
    for (location, run), group in monthly.groupby(["location", "run"], sort=True):
        group = group.sort_values(["year", "month"]).copy()
        group["precipitation_12month_mm"] = group["pr"].rolling(
            12, min_periods=12
        ).sum()
        group["spi12"] = np.nan
        for calendar_month in range(1, 13):
            reference_mask = (
                group["year"].between(REFERENCE_START, REFERENCE_END)
                & group["month"].eq(calendar_month)
                & group["precipitation_12month_mm"].notna()
            )
            reference = group.loc[
                reference_mask, "precipitation_12month_mm"
            ].astype(float)
            if len(reference) < 20:
                raise ValueError(
                    f"{location}, {run}, Monat {calendar_month}: zu wenig SPI-Referenz"
                )
            q0 = float((reference <= 0).mean())
            positive_reference = reference[reference > 0]
            if len(positive_reference) < 20 or positive_reference.std(ddof=1) <= 0:
                raise ValueError(
                    f"{location}, {run}, Monat {calendar_month}: Gamma-Fit unmoeglich"
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shape, location_parameter, scale = gamma.fit(
                    positive_reference.values, floc=0
                )
            target_mask = (
                group["month"].eq(calendar_month)
                & group["precipitation_12month_mm"].notna()
            )
            target = group.loc[target_mask, "precipitation_12month_mm"].astype(float)
            cdf = np.zeros(len(target), dtype=float)
            positive = target.values > 0
            cdf[positive] = gamma.cdf(
                target.values[positive], shape, loc=0, scale=scale
            )
            cdf = q0 + (1.0 - q0) * cdf
            cdf[target.values <= 0] = q0
            group.loc[target_mask, "spi12"] = norm.ppf(
                np.clip(cdf, 1e-10, 1.0 - 1e-10)
            )
            params.append({
                "location": location,
                "run": run,
                "calendar_month": calendar_month,
                "reference_start": REFERENCE_START,
                "reference_end": REFERENCE_END,
                "zero_probability": q0,
                "gamma_shape": float(shape),
                "gamma_location": float(location_parameter),
                "gamma_scale": float(scale),
                "reference_mean_12month_precipitation_mm": float(reference.mean()),
                "reference_std_12month_precipitation_mm": float(reference.std(ddof=1)),
            })
        frames.append(group)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def annual_summary(monthly: pd.DataFrame) -> pd.DataFrame:
    monthly = monthly.copy()
    monthly["vpd_kPa"] = saturation_vapour_pressure_kpa(monthly["tas"]) * (
        1.0 - monthly["hurs"] / 100.0
    )
    rows: list[dict[str, object]] = []
    for (location, run, year), group in monthly.groupby(
        ["location", "run", "year"], sort=True
    ):
        jja = group[group["month"].isin([6, 7, 8])]
        oct_mar = group[group["month"].isin([10, 11, 12, 1, 2, 3])]
        september = group[group["month"].eq(9)]["spi12"]
        september_spi = float(september.iloc[0]) if len(september) else np.nan
        rows.append({
            "location": location,
            "run": run,
            "year": int(year),
            "annual_mean_temperature_degC": float(group["tas"].mean()),
            "jja_mean_temperature_degC": float(jja["tas"].mean()),
            "annual_mean_relative_humidity_pct": float(group["hurs"].mean()),
            "jja_mean_relative_humidity_pct": float(jja["hurs"].mean()),
            "jja_mean_vpd_kPa": float(jja["vpd_kPa"].mean()),
            "annual_precipitation_mm": float(group["pr"].sum()),
            "oct_mar_precipitation_mm": float(oct_mar["pr"].sum()),
            "jja_precipitation_mm": float(jja["pr"].sum()),
            "spi12_mean": float(group["spi12"].mean()),
            "spi12_drought_months_le_minus1": int((group["spi12"] <= -1.0).sum()),
            "spi12_september": september_spi,
            "drought_year_spi12_september_le_minus1": (
                float(september_spi <= -1.0) if np.isfinite(september_spi) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def period_summaries(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for period, (start, end) in PERIODS.items():
        subset = annual[annual["year"].between(start, end)]
        for (location, run), group in subset.groupby(["location", "run"], sort=True):
            row: dict[str, object] = {
                "location": location,
                "run": run,
                "period": period,
                "start_year": start,
                "end_year": end,
                "n_years": int(group["year"].nunique()),
            }
            for metric in METRICS:
                row[metric] = float(group[metric].mean())
            rows.append(row)
    by_run = pd.DataFrame(rows)

    ensemble_rows: list[dict[str, object]] = []
    for (location, period), group in by_run.groupby(
        ["location", "period"], sort=False
    ):
        reference_group = by_run[
            (by_run["location"] == location)
            & (by_run["period"] == "reference_1981_2010")
        ].set_index("run")
        for metric in METRICS:
            values = group.set_index("run")[metric].dropna()
            common = values.index.intersection(reference_group.index)
            paired_change = (
                values.loc[common] - reference_group.loc[common, metric]
                if len(common) else pd.Series(dtype=float)
            )
            reference_mean = float(reference_group[metric].mean())
            ensemble_mean = float(values.mean())
            ensemble_rows.append({
                "location": location,
                "period": period,
                "metric": metric,
                "n_runs": int(values.size),
                "ensemble_mean": ensemble_mean,
                "ensemble_p10": float(values.quantile(0.10)),
                "ensemble_median": float(values.median()),
                "ensemble_p90": float(values.quantile(0.90)),
                "change_from_reference_absolute": float(paired_change.mean())
                if len(paired_change) else 0.0,
                "change_from_reference_percent": (
                    100.0 * (ensemble_mean - reference_mean) / abs(reference_mean)
                    if period != "reference_1981_2010"
                    and np.isfinite(reference_mean) and abs(reference_mean) > 1e-12
                    else 0.0
                ),
            })
    return by_run, pd.DataFrame(ensemble_rows)


def plot_location_map(
    sardinia,
    selections: dict[str, dict[str, np.ndarray]],
    lat: np.ndarray,
    lon: np.ndarray,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 9.0))
    polygons = list(sardinia.geoms) if sardinia.geom_type == "MultiPolygon" else [sardinia]
    for polygon in polygons:
        x, y = polygon.exterior.xy
        ax.fill(x, y, facecolor="#edf3e8", edgecolor="#252525", linewidth=1.2)
        for interior in polygon.interiors:
            x, y = interior.xy
            ax.fill(x, y, facecolor="white", edgecolor="#252525", linewidth=0.5)
    city_locations = [location for location in LOCATIONS if location != "Ussana"]
    for location in city_locations:
        meta = LOCATIONS[location]
        color = LOCATION_COLORS[location]
        selection = selections[location]
        ax.scatter(
            lon[selection["i"], selection["j"]],
            lat[selection["i"], selection["j"]],
            s=27, marker="s", color=color, alpha=0.55, edgecolor="none",
        )
        ax.scatter(
            meta["longitude"], meta["latitude"], s=52, color=color,
            marker="o",
            edgecolor="white", linewidth=0.7, label=location, zorder=4,
        )
    ax.set_title(
        "Cities and climatically relevant regional profiles\n"
        "with selected 3x3 land-cell neighbourhoods",
        fontsize=14,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    output = FIGURE_DIR / "77_location_and_grid_selection.png"
    fig.savefig(output, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def heatmap_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    metric: str,
    title: str,
    unit: str,
    change: bool = False,
    cmap: str = "viridis",
) -> None:
    field = "change_from_reference_absolute" if change else "ensemble_mean"
    table = summary[summary["metric"] == metric].pivot(
        index="location", columns="period", values=field
    ).reindex(index=LOCATIONS.keys(), columns=PERIODS.keys())
    values = table.to_numpy(dtype=float)
    if change:
        maximum = float(np.nanmax(np.abs(values[:, 1:])))
        norm_object = TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum)
        image = ax.imshow(values, cmap=cmap, norm=norm_object, aspect="auto")
    else:
        image = ax.imshow(values, cmap=cmap, aspect="auto")
    ax.set_title(title, fontsize=12)
    ax.set_xticks(range(len(PERIODS)), [PERIOD_SHORT[p] for p in PERIODS], fontsize=8)
    ax.set_yticks(range(len(LOCATIONS)), [LOCATIONS[x]["label"] for x in LOCATIONS], fontsize=8)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            label = f"{value:+.1f}" if change and j > 0 else f"{value:.1f}"
            if change and j == 0:
                label = "0.0"
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            text_color = "black" if luminance > 0.52 else "white"
            ax.text(
                j, i, label, ha="center", va="center", fontsize=7.5,
                color=text_color,
            )
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label(unit, fontsize=9)


def plot_period_heatmaps(summary: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
    heatmap_panel(
        axes[0, 0], summary, "annual_mean_temperature_degC",
        "Annual mean temperature", "degC", change=False, cmap=BLUE_TO_RED,
    )
    heatmap_panel(
        axes[0, 1], summary, "annual_mean_relative_humidity_pct",
        "Annual relative humidity", "%", change=False, cmap=RED_TO_BLUE,
    )
    heatmap_panel(
        axes[1, 0], summary, "annual_precipitation_mm",
        "Annual precipitation", "mm/year", change=False, cmap=RED_TO_BLUE,
    )
    heatmap_panel(
        axes[1, 1], summary, "spi12_drought_months_le_minus1",
        "SPI-12 drought months", "months/year", change=False, cmap=BLUE_TO_RED,
    )
    fig.suptitle(
        "Regional climate profiles: ensemble means by period",
        fontsize=17, y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output = FIGURE_DIR / "77_location_period_heatmaps.png"
    fig.savefig(output, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_focus_changes(summary: pd.DataFrame) -> Path:
    focus = list(LOCATIONS)
    metrics = [
        ("jja_mean_temperature_degC", "JJA temperature", "degC"),
        ("jja_mean_relative_humidity_pct", "JJA relative humidity", "%"),
        ("oct_mar_precipitation_mm", "October-March precipitation", "mm"),
        ("drought_year_spi12_september_le_minus1", "Fraction of drought years", "fraction"),
    ]
    periods = list(PERIODS)
    x = np.arange(len(periods))
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), sharex=True)
    for ax, (metric, title, unit) in zip(axes.flat, metrics):
        subset = summary[summary["metric"] == metric]
        for location in focus:
            data = subset[subset["location"] == location].set_index("period").reindex(periods)
            mean = data["ensemble_mean"].to_numpy(dtype=float)
            lower = mean - data["ensemble_p10"].to_numpy(dtype=float)
            upper = data["ensemble_p90"].to_numpy(dtype=float) - mean
            ax.errorbar(
                x, mean, yerr=np.vstack([lower, upper]),
                marker="o", linestyle="-", linewidth=1.7,
                capsize=2.5, markersize=5.0, color=LOCATION_COLORS[location],
                label=location,
            )
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25)
        ax.set_xticks(x, [PERIOD_SHORT[p] for p in periods])
    axes[0, 0].legend(
        frameon=False, ncol=3, fontsize=8.2, loc="upper left"
    )
    fig.suptitle("All regional profiles (ensemble mean and P10-P90)", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output = FIGURE_DIR / "77_focus_locations_ensemble_spread.png"
    fig.savefig(output, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_agricultural_context(sardinia) -> Path:
    """Schematischer Kontext wichtiger Agrarraeume und vorhandener Profile."""
    fig, (ax, text_ax) = plt.subplots(
        1, 2, figsize=(13.8, 9.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    polygons = list(sardinia.geoms) if sardinia.geom_type == "MultiPolygon" else [sardinia]
    for polygon in polygons:
        x, y = polygon.exterior.xy
        ax.fill(x, y, facecolor="#f5f3ea", edgecolor="#252525", linewidth=1.2)

    analysed_regions = [
        {
            "code": "A",
            "name": "Nurra",
            "center": (8.48, 40.76),
            "width": 0.62,
            "height": 0.48,
            "angle": -8,
            "color": "#4477AA",
            "products": "wine, olives, cereals, forage,\nvegetables and artichokes",
        },
        {
            "code": "B",
            "name": "Campidano di Oristano / lower Tirso",
            "center": (8.62, 39.91),
            "width": 0.50,
            "height": 0.58,
            "angle": -8,
            "color": "#228833",
            "products": "rice, maize, vegetables, artichokes,\nforage and dairy farming",
        },
        {
            "code": "C",
            "name": "Southern and Middle Campidano",
            "center": (8.92, 39.38),
            "width": 0.76,
            "height": 0.82,
            "angle": -8,
            "color": "#CCBB44",
            "products": "durum wheat, other cereals, tomatoes,\nartichokes, vegetables, wine and olives",
        },
        {
            "code": "D",
            "name": "Gallura / Olbia",
            "center": (9.47, 40.92),
            "width": 0.64,
            "height": 0.54,
            "angle": -14,
            "color": "#66CCEE",
            "products": "Vermentino wine, olives, cork oak\nand livestock farming",
        },
        {
            "code": "E",
            "name": "Sulcis",
            "center": (8.50, 39.20),
            "width": 0.52,
            "height": 0.48,
            "angle": 8,
            "color": "#AA3377",
            "products": "Carignano wine, olives\nand extensive livestock farming",
        },
        {
            "code": "F",
            "name": "Nuoro / central interior",
            "center": (9.23, 40.27),
            "width": 0.52,
            "height": 0.46,
            "angle": 0,
            "color": "#BBBBBB",
            "products": "sheep and goats, forage, and locally\nolives and mountain viticulture",
        },
    ]
    for region in analysed_regions:
        patch = Ellipse(
            region["center"], region["width"], region["height"],
            angle=region["angle"], facecolor=region["color"], alpha=0.22,
            edgecolor=region["color"], linewidth=2.0, linestyle="--",
        )
        ax.add_patch(patch)
        ax.text(
            region["center"][0], region["center"][1], region["code"],
            ha="center", va="center", fontsize=10.5, fontweight="bold",
            color="#252525",
        )

    context_regions = [
        ("G", "Coghinas / Anglona", (8.84, 40.93), 0.34, 0.28, -5),
        ("H", "Siniscola-Cedrino", (9.62, 40.48), 0.30, 0.48, -8),
        ("I", "Muravera / Sarrabus", (9.57, 39.43), 0.28, 0.40, -8),
    ]
    for code, _, center, width, height, angle in context_regions:
        patch = Ellipse(
            center, width, height, angle=angle, facecolor="none",
            edgecolor="#555555", linewidth=1.4, linestyle=":",
        )
        ax.add_patch(patch)
        ax.text(
            center[0], center[1], code, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#333333",
        )

    for location, meta in LOCATIONS.items():
        ax.scatter(
            meta["longitude"], meta["latitude"], s=38,
            marker="o",
            color=LOCATION_COLORS[location], edgecolor="white", linewidth=0.6,
            label=location, zorder=5,
        )
    ax.annotate(
        "Nuoro: elevated interior reference\n(not a high-mountain site)",
        xy=(LOCATIONS["Nuoro"]["longitude"], LOCATIONS["Nuoro"]["latitude"]),
        xytext=(9.37, 40.46), fontsize=8.2,
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
    )
    ax.set_xlim(8.05, 9.92)
    ax.set_ylim(38.72, 41.36)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.22)
    ax.set_title("Agricultural regions and available climate profiles", fontsize=14)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False,
        ncol=3, fontsize=7.6,
    )

    text_ax.axis("off")
    text_ax.set_title("Agricultural context", fontsize=14, loc="left", pad=12)
    y = 0.97
    for region in analysed_regions:
        text_ax.text(
            0.0, y, f"{region['code']}  {region['name']}",
            transform=text_ax.transAxes, fontsize=10.0, fontweight="bold",
            color=region["color"], va="top",
        )
        text_ax.text(
            0.04, y - 0.035, region["products"], transform=text_ax.transAxes,
            fontsize=8.7, color="#303030", va="top", linespacing=1.25,
        )
        y -= 0.135
    text_ax.text(
        0.0, y - 0.005, "Other important agricultural areas (context only)",
        transform=text_ax.transAxes, fontsize=9.5, fontweight="bold",
        color="#333333", va="top",
    )
    y -= 0.055
    for code, name, *_ in context_regions:
        text_ax.text(
            0.02, y, f"{code}  {name}", transform=text_ax.transAxes,
            fontsize=8.8, color="#444444", va="top",
        )
        y -= 0.040
    text_ax.text(
        0.0, y - 0.025,
        "Ussana is the dedicated durum-wheat case study.\n"
        "The outlined context areas have no separate climate profiles.",
        transform=text_ax.transAxes, fontsize=8.8, color="#333333",
        va="top", linespacing=1.35,
    )
    fig.text(
        0.055, 0.018,
        "Schematic agricultural context only; ellipses are not exact land-use or administrative boundaries.",
        fontsize=8.5, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.075, 1, 1])
    output = FIGURE_DIR / "77_agricultural_regions_context.png"
    fig.savefig(output, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def write_key_findings(summary: pd.DataFrame) -> Path:
    far = summary[summary["period"] == "far_2070_2099"]
    selected_metrics = {
        "annual_mean_temperature_degC": "Annual temperature change (degC)",
        "annual_mean_relative_humidity_pct": "Annual RH change (percentage points)",
        "annual_precipitation_mm": "Annual precipitation change (mm/year)",
        "spi12_drought_months_le_minus1": "SPI-12 drought-month change (months/year)",
        "drought_year_spi12_september_le_minus1": "Drought-year fraction change",
    }
    rows = []
    for location in LOCATIONS:
        row: dict[str, object] = {"location": location}
        for metric, label in selected_metrics.items():
            match = far[(far["location"] == location) & (far["metric"] == metric)]
            row[label] = (
                float(match["change_from_reference_absolute"].iloc[0])
                if not match.empty else np.nan
            )
        rows.append(row)
    output = TABLE_DIR / "77_key_findings_far_future_changes.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def main() -> None:
    required = [DATA_ROOT, SHAPE_FILE]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Fehlende Eingabepfade:\n  " + "\n  ".join(map(str, missing)))

    sardinia = load_sardinia()
    lat, lon, finite = read_reference_grid()
    selections, selection_table = choose_location_cells(
        lat, lon, finite, sardinia
    )
    monthly, errors = collect_monthly(selections)
    monthly, spi_parameters = calculate_spi12(monthly)
    annual = annual_summary(monthly)
    annual = annual[annual["year"].between(1981, END_YEAR)].copy()
    by_run, ensemble = period_summaries(annual)

    table_paths = []
    for frame, filename in (
        (selection_table, "77_location_grid_selection.csv"),
        (annual, "77_location_annual_by_run.csv"),
        (by_run, "77_location_period_by_run.csv"),
        (ensemble, "77_location_period_ensemble_summary.csv"),
        (spi_parameters, "77_location_spi12_gamma_parameters.csv"),
        (errors, "77_processing_errors.csv"),
    ):
        path = TABLE_DIR / filename
        frame.to_csv(path, index=False)
        table_paths.append(path)
    key_findings = write_key_findings(ensemble)
    table_paths.append(key_findings)

    figure_paths = [
        plot_location_map(sardinia, selections, lat, lon),
        plot_agricultural_context(sardinia),
        plot_period_heatmaps(ensemble),
        plot_focus_changes(ensemble),
    ]

    expected_annual = len(LOCATIONS) * len(RUNS) * (END_YEAR - 1981 + 1)
    print("\nValidation:")
    print(f"  locations: {annual['location'].nunique()} (expected {len(LOCATIONS)})")
    print(f"  temperature/precipitation runs: {annual['run'].nunique()} (expected 26)")
    print(
        "  annual location-run records: "
        f"{len(annual)} (expected {expected_annual})"
    )
    print(
        "  humidity runs with data: "
        f"{annual.dropna(subset=['annual_mean_relative_humidity_pct'])['run'].nunique()} "
        "(expected 25)"
    )
    print(f"  logged input errors: {len(errors)}")

    if annual["location"].nunique() != len(LOCATIONS) or annual["run"].nunique() != 26:
        raise RuntimeError("Validierung fehlgeschlagen; 77_processing_errors.csv pruefen")
    if len(annual) != expected_annual:
        raise RuntimeError(
            "Unvollstaendige Jahresdaten; 77_processing_errors.csv pruefen"
        )

    print("\nCreated tables:")
    for path in table_paths:
        print(f"  {path}")
    print("\nCreated figures:")
    for path in figure_paths:
        print(f"  {path}")

    far = ensemble[
        (ensemble["period"] == "far_2070_2099")
        & ensemble["metric"].isin([
            "annual_mean_temperature_degC",
            "annual_mean_relative_humidity_pct",
            "annual_precipitation_mm",
            "spi12_drought_months_le_minus1",
        ])
    ].pivot(index="location", columns="metric", values="change_from_reference_absolute")
    print("\nFAR FUTURE CHANGE VS. 1981-2010:")
    print(far.round(2).to_string())
    print("\nSkript 77 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
