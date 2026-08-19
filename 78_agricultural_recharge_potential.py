#!/usr/bin/env python3
"""Skript 78: Agrarraeume und klimatisches Wiederauffuellungspotenzial.

Untersucht neun fuer Sardiniens Landwirtschaft relevante Makroregionen auf
dem rund 12-km-ClimEx-Gitter. Die Analysegebiete werden aus vollstaendigen
Gemeindegeometrien aufgebaut und mit den amtlich kartierten Agrarflaechen
der sardischen Landnutzungskarte 2008 verschnitten. Klimagitterzellen werden
nach ihrer tatsaechlichen Ueberlappungsflaeche mit diesen Agrarflaechen
gewichtet; es werden keine 3x3-Fenster oder repraesentativen Punkte benutzt.

Kernfragen:
  - Wie veraendern sich Niederschlag, PET und P-PET im Auffuellhalbjahr
    Oktober bis Maerz?
  - Wie oft erholt sich SPI-12 nach einem Duerrezustand im September bis zum
    folgenden Maerz teilweise (SPI-12 > -1) oder vollstaendig (SPI-12 >= 0)?
  - Wie veraendert sich das Erholungspotenzial nach 1, 2 oder mindestens 3
    aufeinanderfolgenden Duerrejahren?

PET wird analog zu Skript 68 nach Hargreaves-Samani aus tas, tasmin und
tasmax berechnet. Die monatliche Approximation nutzt extraterrestrische
Strahlung am Monatsmittelpunkt und die Zahl der Kalendertage. Das Ergebnis
ist ein klimatischer Proxy und keine Simulation realer Speicherfuellstaende,
Zufluesse, Entnahmen, Boeden oder Bewaesserungssysteme.
"""
from __future__ import annotations

import os
import re
import unicodedata
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from shapely.geometry import Polygon
from shapely.ops import unary_union
import xarray as xr


ROOT = Path("/Volumes/T7/Masterarbeit_Sardinien_ClimEx_2_0")
DATA_ROOT = ROOT / "3_aggregated_data"
OUTPUT_ROOT = Path(os.environ.get("CLIMEX_OUTPUT_ROOT", str(ROOT)))
MUNICIPAL_SHAPE_FILE = Path("/Volumes/T7/gadm41_ITA_shp/gadm41_ITA_3.shp")
GEODATA_ROOT = Path(os.environ.get(
    "CLIMEX_GEODATA_ROOT",
    str(ROOT / "2_geodata/78_agricultural_regions"),
))
LAND_USE_FILE = GEODATA_ROOT / "UsoSuolo2008_areali_gb.shp"
FIGURE_DIR = OUTPUT_ROOT / "6_figures/78_agricultural_recharge_potential"
TABLE_DIR = OUTPUT_ROOT / "7_tables/78_agricultural_recharge_potential"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RUNS = tuple(f"kb{letter}" for letter in "abcdefghijklmnopqrstuvwxyz")
START_YEAR, END_YEAR = 1980, 2099
REFERENCE_START, REFERENCE_END = 1981, 2010
PERIODS = {
    "reference_1981_2010": (1981, 2010),
    "near_2011_2039": (2011, 2039),
    "mid_2040_2069": (2040, 2069),
    "far_2070_2099": (2070, 2099),
}
PERIOD_LABELS = {
    "reference_1981_2010": "1981-2010\nReference",
    "near_2011_2039": "2011-2039\nNear Future",
    "mid_2040_2069": "2040-2069\nMid Future",
    "far_2070_2099": "2070-2099\nFar Future",
}

# Forschungsregionen als Vereinigungen vollstaendiger Gemeindegebiete.
# Die Zuordnung ist bewusst explizit und wird als CSV ausgegeben. Sie bildet
# funktionale Agrarraeume ab, keine eigene amtliche Verwaltungsebene.
REGION_MUNICIPALITIES = {
    "Nurra": (
        "Alghero", "Olmedo", "Porto Torres", "Sassari", "Stintino", "Uri",
    ),
    "Campidano di Oristano-lower Tirso": (
        "Arborea", "Baratili San Pietro", "Cabras", "Marrubiu", "Nurachi",
        "Ollastra Simaxis", "Oristano", "Palmas Arborea", "Riola Sardo",
        "San Nicolò d'Arcidano", "San Vero Milis", "Santa Giusta",
        "Siamaggiore", "Simaxis", "Solarussa", "Terralba", "Uras",
        "Zeddiani", "Zerfaliu",
    ),
    "Southern-Middle Campidano": (
        "Assemini", "Decimomannu", "Decimoputzu", "Furtei", "Gonnosfanadiga",
        "Guasila", "Monastir", "Nuraminis", "Pabillonis", "Samassi",
        "San Gavino Monreale", "San Sperate", "Sanluri", "Sardara", "Segariu",
        "Serramanna", "Serrenti", "Sestu", "Ussana", "Uta", "Vallermosa",
        "Villacidro", "Villasor", "Villaspeciosa",
    ),
    "Gallura-Olbia": (
        "Aggius", "Aglientu", "Arzachena", "Badesi", "Bortigiadas",
        "Calangianus", "Golfo Aranci", "Luogosanto",
        "Luras", "Monti", "Olbia", "Padru", "Palau",
        "Sant'Antonio di Gallura", "Santa Teresa Gallura", "Telti",
        "Tempio Pausania", "Trinità d'Agultu e Vignola",
    ),
    "Sulcis": (
        "Calasetta", "Carbonia", "Giba", "Gonnesa", "Masainas", "Narcao",
        "Nuxis", "Perdaxius", "Piscinas", "Portoscuso", "San Giovanni Suergiu",
        "Sant'Anna Arresi", "Sant'Antioco", "Santadi", "Teulada", "Tratalias",
        "Villaperuccio",
    ),
    "Nuoro-central interior": (
        "Bitti", "Fonni", "Gavoi", "Lodine", "Lula", "Mamoiada", "Nuoro",
        "Oliena", "Ollolai", "Olzai", "Oniferi", "Orani", "Orgosolo",
        "Orotelli", "Orune",
    ),
    "Coghinas-Anglona": (
        "Bulzi", "Castelsardo", "Chiaramonti", "Erula", "Laerru", "Martis",
        "Nulvi", "Perfugas", "Santa Maria Coghinas", "Sedini", "Tergu",
        "Valledoria", "Viddalba",
    ),
    "Siniscola-Cedrino": (
        "Galtelli", "Irgoli", "Loculi", "Lodè", "Onifai", "Orosei", "Posada",
        "Siniscola", "Torpè",
    ),
    "Muravera-Sarrabus": (
        "Castiadas", "Muravera", "San Vito", "Villaputzu", "Villasimius",
    ),
}
REGION_PRODUCTS = {
    "Nurra": "wine, olives, cereals, forage, vegetables and artichokes",
    "Campidano di Oristano-lower Tirso": (
        "rice, maize, vegetables, artichokes, forage and dairy farming"
    ),
    "Southern-Middle Campidano": (
        "durum wheat, cereals, tomatoes, artichokes, vegetables, wine and olives"
    ),
    "Gallura-Olbia": "Vermentino wine, olives, cork oak and livestock farming",
    "Sulcis": "Carignano wine, olives and extensive livestock farming",
    "Nuoro-central interior": "sheep, goats, forage, olives and mountain viticulture",
    "Coghinas-Anglona": "horticulture, vineyards, olives and forage",
    "Siniscola-Cedrino": "citrus, vegetables, olives and livestock",
    "Muravera-Sarrabus": "citrus, vegetables and vineyards",
}
REGIONS = tuple(REGION_MUNICIPALITIES)
VARIABLES = ("tas", "tasmin", "tasmax", "pr")
REGION_COLORS = dict(zip(REGIONS, plt.get_cmap("tab10").colors[:9]))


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
        f"Keine eindeutige Monatsdatei: {run}, {variable}, {year}"
    )


def identify_variable(dataset: xr.Dataset, preferred: str) -> str:
    if preferred in dataset.data_vars:
        return preferred
    numeric = [
        name for name, data in dataset.data_vars.items()
        if "time" in data.dims and np.issubdtype(data.dtype, np.number)
    ]
    if len(numeric) != 1:
        raise ValueError(f"Variable {preferred} nicht eindeutig: {numeric}")
    return numeric[0]


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_spatial_masks():
    """Build agricultural masks from municipalities x agricultural land use."""
    for required in (MUNICIPAL_SHAPE_FILE, LAND_USE_FILE):
        if not required.exists():
            raise FileNotFoundError(f"Geodatei fehlt: {required}")

    municipalities = gpd.read_file(MUNICIPAL_SHAPE_FILE)
    municipalities = municipalities[
        municipalities["NAME_1"].astype(str).str.lower().eq("sardegna")
    ].copy()
    if municipalities.empty:
        raise ValueError("Keine sardischen Gemeinden im GADM-Shapefile gefunden")
    municipalities = municipalities.to_crs(4326)
    municipalities["normalized_name"] = municipalities["NAME_3"].map(normalize_name)
    available = dict(zip(municipalities["normalized_name"], municipalities["NAME_3"]))

    # CORINE/UDS main class 2 = agricultural areas, including arable land,
    # permanent crops, managed pastures and heterogeneous agricultural areas.
    # The source contains both three-digit level-3 codes (e.g. 221) and
    # four-digit level-4 codes (e.g. 2111), so both numeric ranges are needed.
    agriculture = gpd.read_file(
        LAND_USE_FILE,
        where=(
            "(UDSCOD >= 200 AND UDSCOD < 300) OR "
            "(UDSCOD >= 2000 AND UDSCOD < 3000)"
        ),
    )[["UDSCOD", "UDSDESC", "geometry"]]
    agriculture = agriculture[agriculture.geometry.notna() & ~agriculture.geometry.is_empty]
    agriculture = agriculture.to_crs(32632)
    agriculture_index = agriculture.sindex

    municipality_rows = []
    region_rows = []
    sardinia = unary_union(municipalities.geometry.values)
    for region, requested_names in REGION_MUNICIPALITIES.items():
        normalized = [normalize_name(name) for name in requested_names]
        missing = [name for name, key in zip(requested_names, normalized) if key not in available]
        if missing:
            raise ValueError(f"Unbekannte Gemeinden fuer {region}: {missing}")
        selected = municipalities[municipalities["normalized_name"].isin(normalized)].copy()
        if len(selected) != len(set(normalized)):
            raise ValueError(
                f"Gemeindeauswahl fuer {region} unvollstaendig: "
                f"{len(selected)} statt {len(set(normalized))}"
            )
        for municipality in sorted(selected["NAME_3"].astype(str)):
            municipality_rows.append({
                "region": region,
                "municipality": municipality,
                "main_products": REGION_PRODUCTS[region],
            })

        administrative_wgs84 = unary_union(selected.geometry.values)
        administrative_utm = gpd.GeoSeries(
            [administrative_wgs84], crs=4326
        ).to_crs(32632).iloc[0]
        candidate_indices = agriculture_index.query(
            administrative_utm, predicate="intersects"
        )
        candidates = agriculture.iloc[np.asarray(candidate_indices, dtype=int)]
        clipped_geometries = [
            geometry.intersection(administrative_utm)
            for geometry in candidates.geometry
            if geometry.intersects(administrative_utm)
        ]
        clipped_geometries = [
            geometry for geometry in clipped_geometries
            if not geometry.is_empty and geometry.area > 0
        ]
        if not clipped_geometries:
            raise ValueError(f"Keine Agrarflaechen fuer {region} gefunden")
        agricultural_utm = unary_union(clipped_geometries)
        agricultural_wgs84 = gpd.GeoSeries(
            [agricultural_utm], crs=32632
        ).to_crs(4326).iloc[0]
        region_rows.append({
            "region": region,
            "main_products": REGION_PRODUCTS[region],
            "n_municipalities": len(selected),
            "administrative_area_km2": administrative_utm.area / 1e6,
            "agricultural_area_km2": agricultural_utm.area / 1e6,
            "agricultural_share_pct": (
                100.0 * agricultural_utm.area / administrative_utm.area
            ),
            "geometry": agricultural_wgs84,
        })

    masks = gpd.GeoDataFrame(region_rows, geometry="geometry", crs=4326)
    municipality_table = pd.DataFrame(municipality_rows)
    return sardinia, masks, municipality_table


def reference_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = monthly_path("kba", "tas", REFERENCE_START)
    with xr.open_dataset(path) as dataset:
        lat = np.asarray(dataset["lat"].values, dtype=float)
        lon = np.asarray(dataset["lon"].values, dtype=float)
        variable = identify_variable(dataset, "tas")
        finite = np.isfinite(np.asarray(dataset[variable].isel(time=0).values))
    return lat, lon, finite


def grid_corners(values: np.ndarray) -> np.ndarray:
    """Estimate (n+1,m+1) cell corners from a 2-D centre-coordinate grid."""
    n_rows, n_columns = values.shape
    padded = np.empty((n_rows + 2, n_columns + 2), dtype=float)
    padded[1:-1, 1:-1] = values
    padded[0, 1:-1] = 2 * values[0] - values[1]
    padded[-1, 1:-1] = 2 * values[-1] - values[-2]
    padded[1:-1, 0] = 2 * values[:, 0] - values[:, 1]
    padded[1:-1, -1] = 2 * values[:, -1] - values[:, -2]
    padded[0, 0] = 2 * padded[1, 0] - padded[2, 0]
    padded[0, -1] = 2 * padded[1, -1] - padded[2, -1]
    padded[-1, 0] = 2 * padded[-2, 0] - padded[-3, 0]
    padded[-1, -1] = 2 * padded[-2, -1] - padded[-3, -1]
    return 0.25 * (
        padded[:-1, :-1] + padded[1:, :-1]
        + padded[:-1, 1:] + padded[1:, 1:]
    )


def choose_region_cells(lat, lon, finite, region_masks):
    lat_corner = grid_corners(lat)
    lon_corner = grid_corners(lon)
    grid_rows = []
    for i, j in np.ndindex(lat.shape):
        if not finite[i, j] or not np.isfinite(lat[i, j]) or not np.isfinite(lon[i, j]):
            continue
        polygon = Polygon([
            (lon_corner[i, j], lat_corner[i, j]),
            (lon_corner[i, j + 1], lat_corner[i, j + 1]),
            (lon_corner[i + 1, j + 1], lat_corner[i + 1, j + 1]),
            (lon_corner[i + 1, j], lat_corner[i + 1, j]),
        ])
        if polygon.is_valid and polygon.area > 0:
            grid_rows.append({
                "grid_i": i, "grid_j": j,
                "cell_latitude": float(lat[i, j]),
                "cell_longitude": float(lon[i, j]),
                "geometry": polygon,
            })
    grid = gpd.GeoDataFrame(grid_rows, geometry="geometry", crs=4326).to_crs(32632)

    selections, weight_rows = {}, []
    mask_utm = region_masks.to_crs(32632).set_index("region")
    for region in REGIONS:
        agricultural_geometry = mask_utm.loc[region, "geometry"]
        intersections = np.asarray([
            cell.intersection(agricultural_geometry).area
            if cell.intersects(agricultural_geometry) else 0.0
            for cell in grid.geometry
        ])
        selected = intersections > 0
        if not selected.any():
            raise ValueError(f"Keine Klimagitter-Ueberlappung fuer {region}")
        chosen = grid.loc[selected].copy()
        areas = intersections[selected]
        weights = areas / areas.sum()
        ii = chosen["grid_i"].to_numpy(dtype=int)
        jj = chosen["grid_j"].to_numpy(dtype=int)
        selections[region] = {"i": ii, "j": jj, "weights": weights}
        for rank, (_, cell), overlap, weight in zip(
            range(1, len(chosen) + 1), chosen.iterrows(), areas, weights
        ):
            weight_rows.append({
                "region": region,
                "main_products": REGION_PRODUCTS[region],
                "cell_rank": rank,
                "grid_i": int(cell["grid_i"]),
                "grid_j": int(cell["grid_j"]),
                "cell_latitude": float(cell["cell_latitude"]),
                "cell_longitude": float(cell["cell_longitude"]),
                "agricultural_overlap_km2": float(overlap / 1e6),
                "agricultural_area_weight": float(weight),
            })
    return selections, pd.DataFrame(weight_rows)


def convert_values(values: np.ndarray, variable: str, units: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    unit = units.strip().lower().replace(" ", "").replace("**", "^")
    finite = result[np.isfinite(result)]
    if variable in {"tas", "tasmin", "tasmax"}:
        if "kelvin" in unit or unit in {"k", "degk"} or (
            finite.size and np.nanmedian(finite) > 100
        ):
            result -= 273.15
    elif variable == "pr" and (
        "kgm-2s-1" in unit or "kgm^-2s^-1" in unit
    ):
        result *= 86400.0
    return result


def extract_file(path, variable, selections, year):
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(path, decode_times=coder) as dataset:
        name = identify_variable(dataset, variable)
        data = dataset[name].astype("float64").load()
        units = str(dataset[name].attrs.get("units", ""))
        if data.sizes.get("time", 0) != 12:
            raise ValueError(f"{path.name}: keine 12 Monate")
        values = convert_values(np.asarray(data.values), variable, units)
        months = np.asarray(data.time.dt.month.values, dtype=int)
    rows = []
    for region, selection in selections.items():
        cells = values[:, selection["i"], selection["j"]]
        weights = selection["weights"]
        valid = np.isfinite(cells)
        denominator = np.sum(valid * weights[None, :], axis=1)
        regional = np.divide(
            np.nansum(cells * weights[None, :], axis=1), denominator,
            out=np.full(12, np.nan), where=denominator > 0,
        )
        unit = units.strip().lower().replace(" ", "").replace("**", "^")
        if variable == "pr" and (
            "kgm-2s-1" in unit or "kgm^-2s^-1" in unit
            or unit in {"mm/day", "mmd-1", "mmday-1"}
        ):
            days = pd.PeriodIndex(
                [f"{year}-{month:02d}" for month in months], freq="M"
            ).days_in_month.to_numpy()
            regional *= days
        rows.extend({
            "region": region, "year": year, "month": int(month),
            variable: float(value),
        } for month, value in zip(months, regional))
    return rows


def collect_monthly(selections):
    all_runs, errors = [], []
    print("=" * 78)
    print("SCRIPT 78: AGRICULTURAL REGIONS AND CLIMATIC RECHARGE POTENTIAL")
    print("=" * 78)
    for run in RUNS:
        print(f"\nProcessing {run} ...")
        frames = {}
        for variable in VARIABLES:
            rows, incomplete = [], False
            for year in range(START_YEAR, END_YEAR + 1):
                try:
                    rows.extend(extract_file(
                        monthly_path(run, variable, year), variable, selections, year
                    ))
                except Exception as exc:
                    incomplete = True
                    errors.append({
                        "run": run, "variable": variable, "year": year,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            if rows:
                frame = pd.DataFrame(rows)
                frame["run"] = run
                frames[variable] = frame
            print(f"  {variable}: {'INCOMPLETE' if incomplete else 'OK'}")
        if not set(VARIABLES).issubset(frames):
            continue
        merged = frames["tas"]
        for variable in VARIABLES[1:]:
            merged = merged.merge(
                frames[variable], on=["run", "region", "year", "month"],
                how="inner",
            )
        all_runs.append(merged)
    if not all_runs:
        raise RuntimeError("Keine Agrarraumdaten verarbeitet")
    monthly = pd.concat(all_runs, ignore_index=True).sort_values(
        ["region", "run", "year", "month"]
    )
    return monthly.reset_index(drop=True), pd.DataFrame(
        errors, columns=["run", "variable", "year", "error"]
    )


def extraterrestrial_radiation(latitude_deg, day_of_year):
    latitude = np.deg2rad(latitude_deg)
    j = np.asarray(day_of_year, dtype=float)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    x = np.clip(-np.tan(latitude) * np.tan(delta), -1.0, 1.0)
    sunset = np.arccos(x)
    return (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        sunset * np.sin(latitude) * np.sin(delta)
        + np.cos(latitude) * np.cos(delta) * np.sin(sunset)
    )


def add_pet(monthly, region_masks):
    monthly = monthly.copy()
    centroid_latitudes = region_masks.to_crs(32632).copy()
    centroid_latitudes["latitude"] = gpd.GeoSeries(
        centroid_latitudes.geometry.centroid, crs=32632
    ).to_crs(4326).y
    latitude = monthly["region"].map(
        centroid_latitudes.set_index("region")["latitude"].to_dict()
    )
    dates = pd.to_datetime(dict(
        year=monthly["year"], month=monthly["month"], day=15
    ))
    days = dates.dt.days_in_month.to_numpy(dtype=float)
    radiation = extraterrestrial_radiation(
        latitude.to_numpy(dtype=float), dates.dt.dayofyear.to_numpy(dtype=float)
    )
    pet_daily = (
        0.0023 * 0.408 * radiation
        * np.maximum(monthly["tas"].to_numpy() + 17.8, 0.0)
        * np.sqrt(np.maximum(
            monthly["tasmax"].to_numpy() - monthly["tasmin"].to_numpy(), 0.0
        ))
    )
    monthly["pet_hargreaves_mm"] = pet_daily * days
    monthly["water_balance_mm"] = monthly["pr"] - monthly["pet_hargreaves_mm"]
    return monthly


def calculate_spi12(monthly):
    frames, parameters = [], []
    for (region, run), group in monthly.groupby(["region", "run"], sort=True):
        group = group.sort_values(["year", "month"]).copy()
        group["precipitation_12month_mm"] = group["pr"].rolling(12, min_periods=12).sum()
        group["spi12"] = np.nan
        for month in range(1, 13):
            ref_mask = (
                group["year"].between(REFERENCE_START, REFERENCE_END)
                & group["month"].eq(month)
                & group["precipitation_12month_mm"].notna()
            )
            ref = group.loc[ref_mask, "precipitation_12month_mm"].astype(float)
            positive_ref = ref[ref > 0]
            if len(positive_ref) < 20 or positive_ref.std(ddof=1) <= 0:
                raise ValueError(f"Gamma-Fit unmoeglich: {region}, {run}, {month}")
            q0 = float((ref <= 0).mean())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shape_value, location, scale = gamma.fit(positive_ref.values, floc=0)
            target_mask = group["month"].eq(month) & group["precipitation_12month_mm"].notna()
            target = group.loc[target_mask, "precipitation_12month_mm"].to_numpy(float)
            cdf = np.where(
                target > 0,
                q0 + (1.0 - q0) * gamma.cdf(target, shape_value, loc=0, scale=scale),
                q0,
            )
            group.loc[target_mask, "spi12"] = norm.ppf(np.clip(cdf, 1e-10, 1 - 1e-10))
            parameters.append({
                "region": region, "run": run, "calendar_month": month,
                "zero_probability": q0, "gamma_shape": shape_value,
                "gamma_location": location, "gamma_scale": scale,
            })
        frames.append(group)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(parameters)


def hydrological_years(monthly):
    rows = []
    for (region, run), group in monthly.groupby(["region", "run"], sort=True):
        group = group.set_index(["year", "month"]).sort_index()
        drought_streak = 0
        for water_year in range(REFERENCE_START, END_YEAR):
            try:
                sep_spi = float(group.loc[(water_year, 9), "spi12"])
                mar_spi = float(group.loc[(water_year + 1, 3), "spi12"])
                recharge = pd.concat([
                    group.loc[[(water_year, m) for m in (10, 11, 12)]],
                    group.loc[[(water_year + 1, m) for m in (1, 2, 3)]],
                ])
            except KeyError:
                continue
            drought = bool(np.isfinite(sep_spi) and sep_spi <= -1.0)
            drought_streak = drought_streak + 1 if drought else 0
            rows.append({
                "region": region, "run": run, "water_year": water_year,
                "spi12_september": sep_spi,
                "drought_at_september": float(drought),
                "consecutive_drought_years_to_september": drought_streak,
                "next_march_spi12": mar_spi,
                "partial_recovery_by_march": (
                    float(mar_spi > -1.0) if drought and np.isfinite(mar_spi) else np.nan
                ),
                "full_recovery_by_march": (
                    float(mar_spi >= 0.0) if drought and np.isfinite(mar_spi) else np.nan
                ),
                "oct_mar_precipitation_mm": float(recharge["pr"].sum()),
                "oct_mar_pet_hargreaves_mm": float(recharge["pet_hargreaves_mm"].sum()),
                "oct_mar_water_balance_mm": float(recharge["water_balance_mm"].sum()),
                "positive_oct_mar_water_balance": float(recharge["water_balance_mm"].sum() > 0),
            })
    return pd.DataFrame(rows)


SUMMARY_METRICS = (
    "drought_at_september", "oct_mar_precipitation_mm",
    "oct_mar_pet_hargreaves_mm", "oct_mar_water_balance_mm",
    "positive_oct_mar_water_balance", "partial_recovery_by_march",
    "full_recovery_by_march",
)


def period_summaries(hydro):
    rows = []
    for period, (start, end) in PERIODS.items():
        part = hydro[hydro["water_year"].between(start, min(end, END_YEAR - 1))]
        for (region, run), group in part.groupby(["region", "run"], sort=True):
            row = {"region": region, "run": run, "period": period,
                   "n_hydrological_years": group["water_year"].nunique()}
            for metric in SUMMARY_METRICS:
                row[metric] = float(group[metric].mean())
            for streak in (1, 2, 3):
                selected = group[
                    group["consecutive_drought_years_to_september"] >= streak
                ]
                row[f"n_events_after_{streak}plus_drought_years"] = len(selected)
                row[f"partial_recovery_after_{streak}plus_drought_years"] = float(
                    selected["partial_recovery_by_march"].mean()
                )
                row[f"full_recovery_after_{streak}plus_drought_years"] = float(
                    selected["full_recovery_by_march"].mean()
                )
            rows.append(row)
    by_run = pd.DataFrame(rows)
    numeric = [column for column in by_run.columns if column not in {
        "region", "run", "period"
    }]
    ensemble_rows = []
    for (region, period), group in by_run.groupby(["region", "period"], sort=False):
        for metric in numeric:
            values = group[metric].dropna()
            ensemble_rows.append({
                "region": region, "period": period, "metric": metric,
                "n_runs": len(values), "ensemble_mean": values.mean(),
                "ensemble_p10": values.quantile(.1),
                "ensemble_median": values.median(),
                "ensemble_p90": values.quantile(.9),
            })
    return by_run, pd.DataFrame(ensemble_rows)


def draw_outline(ax, sardinia):
    polygons = list(sardinia.geoms) if sardinia.geom_type == "MultiPolygon" else [sardinia]
    for polygon in polygons:
        x, y = polygon.exterior.xy
        ax.fill(x, y, facecolor="#f3f1e8", edgecolor="#252525", linewidth=1.0)


def plot_region_map(sardinia, region_masks, grid_weights, lat, lon):
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    draw_outline(ax, sardinia)
    for region in REGIONS:
        color = REGION_COLORS[region]
        geometry = region_masks.set_index("region").loc[region, "geometry"]
        parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        for part in parts:
            x, y = part.exterior.xy
            ax.fill(x, y, color=color, alpha=.52, linewidth=0)
            ax.plot(x, y, color=color, linewidth=1.1)
        cells = grid_weights[grid_weights["region"].eq(region)]
        ax.scatter(
            cells["cell_longitude"], cells["cell_latitude"],
            s=12 + 110 * cells["agricultural_area_weight"],
            color=color, edgecolor="white", linewidth=.35, alpha=.9,
        )
        representative = geometry.representative_point()
        ax.scatter(
            representative.x, representative.y, s=55, color=color,
            edgecolor="white", linewidth=.7, label=region, zorder=5,
        )
    ax.set(xlabel="Longitude", ylabel="Latitude", aspect="equal")
    ax.set_title(
        "Agricultural land masks and contributing ClimEx grid cells\n"
        "Point size indicates agricultural overlap weight"
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    path = FIGURE_DIR / "78_agricultural_region_grid_selection.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def summary_matrix(summary, metric):
    return summary[summary["metric"].eq(metric)].pivot(
        index="region", columns="period", values="ensemble_mean"
    ).reindex(index=REGIONS, columns=PERIODS)


def plot_heatmaps(summary):
    definitions = [
        ("oct_mar_precipitation_mm", "October-March precipitation", "RdYlBu", ".0f", "mm", False),
        ("oct_mar_water_balance_mm", "October-March climatic balance P-PET", "RdBu", ".0f", "mm", True),
        ("partial_recovery_by_march", "Partial recovery after any drought year (>=1)\nMarch SPI-12 > -1", "RdYlBu", ".2f", "fraction", False),
        ("full_recovery_by_march", "Full recovery after any drought year (>=1)\nMarch SPI-12 >= 0", "RdYlBu", ".2f", "fraction", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, (metric, title, cmap, fmt, unit, center_zero) in zip(axes.flat, definitions):
        matrix = summary_matrix(summary, metric)
        finite = matrix.values[np.isfinite(matrix.values)]
        norm = None
        if center_zero and finite.size and finite.min() < 0 < finite.max():
            norm = TwoSlopeNorm(vmin=finite.min(), vcenter=0, vmax=finite.max())
        image = ax.imshow(matrix.values, aspect="auto", cmap=cmap, norm=norm)
        for i, j in np.ndindex(matrix.shape):
            value = matrix.iloc[i, j]
            if np.isfinite(value):
                rgba = image.cmap(image.norm(value))
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                ax.text(j, i, format(value, fmt), ha="center", va="center",
                        fontsize=8, color="black" if luminance > .55 else "white")
        ax.set_title(title)
        ax.set_xticks(range(len(PERIODS)), [PERIOD_LABELS[p] for p in PERIODS], fontsize=8)
        ax.set_yticks(range(len(REGIONS)), list(REGIONS), fontsize=8)
        colorbar = fig.colorbar(image, ax=ax, fraction=.035, pad=.02)
        colorbar.set_label(unit)
    fig.suptitle("Agricultural regions: recharge-climate indicators", fontsize=16)
    fig.text(
        .5, .955,
        "Red = lower precipitation/balance/recovery; blue = higher values. "
        "P-PET is centred at 0 mm. Recovery panels include every September drought "
        "(SPI-12 <= -1), equivalent to a streak of at least one year.",
        ha="center", va="top", fontsize=9, color="dimgray",
    )
    fig.tight_layout(rect=(0, 0, 1, .94))
    path = FIGURE_DIR / "78_recharge_indicator_heatmaps.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_recovery_after_streak(summary):
    """Show conditional partial recovery for one-, two- and three-year streaks.

    Every panel uses the same colour scale so that the decreasing recovery
    probability towards the far future can be compared directly.  The event
    condition is stated explicitly in each title.
    """
    periods = list(PERIODS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True)
    for ax, streak in zip(axes, (1, 2, 3)):
        metric = f"partial_recovery_after_{streak}plus_drought_years"
        matrix = summary_matrix(summary, metric) * 100
        image = ax.imshow(
            matrix.values, aspect="auto", cmap="RdYlBu", vmin=35, vmax=100
        )
        for i, j in np.ndindex(matrix.shape):
            value = matrix.iloc[i, j]
            if np.isfinite(value):
                rgba = image.cmap(image.norm(value))
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                ax.text(
                    j, i, f"{value:.0f}%", ha="center", va="center",
                    fontsize=8.5, color="black" if luminance > .55 else "white",
                )
            else:
                ax.text(j, i, "no events", ha="center", va="center",
                        fontsize=7.5, color="dimgray")
        ax.set_title(
            f"After at least {streak} consecutive drought "
            f"year{'s' if streak > 1 else ''}\n"
            "September SPI-12 <= -1"
        )
        ax.set_xticks(
            range(len(periods)), [PERIOD_LABELS[p] for p in periods], fontsize=8
        )
        ax.set_yticks(range(len(REGIONS)), list(REGIONS), fontsize=8)
    axes[0].set_ylabel("Agricultural region")
    colorbar_axis = fig.add_axes([.925, .15, .016, .69])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Partial recovery by next March (%)")
    fig.suptitle(
        "Partial climatic recovery becomes less likely towards 2100",
        fontsize=16,
    )
    fig.text(
        .5, .025,
        "Recovery means SPI-12 > -1 by the following March. "
        "The >=3-year category contains fewer events, especially in the reference period.",
        ha="center", fontsize=9, color="dimgray",
    )
    fig.subplots_adjust(left=.17, right=.90, bottom=.15, top=.84, wspace=.10)
    path = FIGURE_DIR / "78_recovery_after_drought_streaks.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def event_period(year):
    """Return the analysis period used for a hydrological-year event."""
    for period, (start, end) in PERIODS.items():
        if start <= int(year) <= end:
            return period
    return "outside_analysis_period"


def select_key_events(events):
    """Select one reproducible extreme event of each type per region.

    The full event catalogue remains available separately. This compact table
    is intended for interpretation and presentation, not for return-period
    estimation.
    """
    data = events.copy()
    data["period"] = data["water_year"].map(event_period)
    data["spi12_change_to_march"] = (
        data["next_march_spi12"] - data["spi12_september"]
    )
    data["recovery_class"] = np.select(
        [
            data["full_recovery_by_march"].eq(1),
            data["partial_recovery_by_march"].eq(1),
        ],
        ["full recovery", "partial recovery"],
        default="no recovery",
    )

    selections = []
    definitions = [
        (
            "longest drought sequence",
            ["region", "consecutive_drought_years_to_september", "spi12_september"],
            [True, False, True],
        ),
        (
            "strongest September drought",
            ["region", "spi12_september", "consecutive_drought_years_to_september"],
            [True, True, False],
        ),
        (
            "strongest recovery to March",
            ["region", "spi12_change_to_march", "spi12_september"],
            [True, False, True],
        ),
    ]
    for event_type, columns, ascending in definitions:
        selected = (
            data.sort_values(columns + ["run", "water_year"],
                             ascending=ascending + [True, True])
            .groupby("region", sort=False, as_index=False)
            .head(1)
            .copy()
        )
        selected.insert(0, "event_type", event_type)
        selections.append(selected)

    columns = [
        "event_type", "region", "run", "water_year", "period",
        "consecutive_drought_years_to_september", "spi12_september",
        "next_march_spi12", "spi12_change_to_march", "recovery_class",
        "oct_mar_precipitation_mm", "oct_mar_pet_hargreaves_mm",
        "oct_mar_water_balance_mm",
    ]
    return pd.concat(selections, ignore_index=True)[columns]


def plot_key_changes(summary):
    """Show key reference-to-future changes as paired horizontal bars."""
    definitions = [
        ("drought_at_september", "Hydrological years in drought\n(SPI-12 Sep <= -1)", 100, "%"),
        ("partial_recovery_by_march", "Partial recovery after any drought year (>=1)\n(March SPI-12 > -1)", 100, "%"),
        ("full_recovery_by_march", "Full recovery after any drought year (>=1)\n(March SPI-12 >= 0)", 100, "%"),
        ("oct_mar_water_balance_mm", "October-March climatic balance\n(P-PET)", 1, "mm"),
    ]
    reference_color = "#2166ac"
    future_color = "#b2182b"
    y = np.arange(len(REGIONS))
    bar_height = .34
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
    for ax, (metric, title, factor, unit) in zip(axes.flat, definitions):
        matrix = summary_matrix(summary, metric)
        reference = matrix["reference_1981_2010"].to_numpy() * factor
        future = matrix["far_2070_2099"].to_numpy() * factor
        ax.barh(
            y - bar_height / 2, reference, height=bar_height,
            color=reference_color, label="1981-2010", alpha=.9,
        )
        ax.barh(
            y + bar_height / 2, future, height=bar_height,
            color=future_color, label="2070-2099", alpha=.9,
        )
        for i, (start, end) in enumerate(zip(reference, future)):
            ax.annotate(
                f"{start:.0f}", (start, i - bar_height / 2),
                xytext=(4 if start >= 0 else -4, 0), textcoords="offset points",
                ha="left" if start >= 0 else "right", va="center",
                fontsize=7.5, color=reference_color,
            )
            ax.annotate(
                f"{end:.0f}", (end, i + bar_height / 2),
                xytext=(4 if end >= 0 else -4, 0), textcoords="offset points",
                ha="left" if end >= 0 else "right", va="center",
                fontsize=7.5, color=future_color,
            )
        ax.set_title(title)
        ax.set_xlabel(unit)
        ax.set_yticks(y, REGIONS, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.25)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(
        "Agricultural regions: key changes in drought and climatic recovery",
        fontsize=16,
    )
    fig.text(
        .5, .02,
        "Recovery is a conditional SPI-12 climate indicator and does not represent "
        "observed reservoir filling.",
        ha="center", fontsize=9, color="dimgray",
    )
    fig.tight_layout(rect=(0, .04, 1, .95))
    path = FIGURE_DIR / "78_key_changes_reference_vs_far_future.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_selected_event_table(selected_events):
    """Render a compact visual table of the most notable simulated events."""
    short_region_names = {
        "Campidano di Oristano-lower Tirso": "Oristano-lower Tirso",
        "Southern-Middle Campidano": "S./Middle Campidano",
        "Nuoro-central interior": "Nuoro-central interior",
    }
    sorting = {
        "longest drought sequence": [
            "consecutive_drought_years_to_september", "spi12_september"
        ],
        "strongest September drought": ["spi12_september"],
        "strongest recovery to March": ["spi12_change_to_march"],
    }
    ascending = {
        "longest drought sequence": [False, True],
        "strongest September drought": [True],
        "strongest recovery to March": [False],
    }
    titles = {
        "longest drought sequence": "Longest drought sequences",
        "strongest September drought": "Strongest September droughts",
        "strongest recovery to March": "Largest SPI-12 recoveries by March",
    }
    display_columns = [
        "Region", "Run / year", "Streak", "Sep SPI", "Mar SPI",
        "Delta SPI", "P-PET", "Recovery",
    ]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10.5))
    for ax, event_type in zip(axes, sorting):
        ax.axis("off")
        subset = selected_events[selected_events["event_type"].eq(event_type)]
        subset = subset.sort_values(
            sorting[event_type], ascending=ascending[event_type]
        ).head(6)
        rows = []
        row_colors = []
        for row in subset.itertuples(index=False):
            rows.append([
                short_region_names.get(row.region, row.region),
                f"{row.run} / {int(row.water_year)}",
                f"{int(row.consecutive_drought_years_to_september)} y",
                f"{row.spi12_september:.2f}",
                f"{row.next_march_spi12:.2f}",
                f"{row.spi12_change_to_march:+.2f}",
                f"{row.oct_mar_water_balance_mm:.0f} mm",
                row.recovery_class,
            ])
            color = {
                "full recovery": "#d9ecf7",
                "partial recovery": "#fff2cc",
                "no recovery": "#f7d6d0",
            }[row.recovery_class]
            row_colors.append([color] * len(display_columns))
        table = ax.table(
            cellText=rows, colLabels=display_columns, cellLoc="center",
            colLoc="center", cellColours=row_colors, bbox=[0, 0, 1, .82],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.35)
        for col in range(len(display_columns)):
            cell = table[(0, col)]
            cell.set_facecolor("#355c7d")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        ax.set_title(titles[event_type], fontsize=13, pad=8)
    fig.suptitle(
        "Selected simulated drought and recovery events",
        fontsize=16, y=.995,
    )
    fig.text(
        .5, .005,
        "One reproducibly selected regional extreme per category is retained in the CSV; "
        "the figure shows the six leading cases. These are model events, not observations.",
        ha="center", fontsize=8.5, color="dimgray",
    )
    fig.tight_layout(rect=(0, .025, 1, .98))
    path = FIGURE_DIR / "78_selected_extreme_events.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def create_pdf(summary):
    path = FIGURE_DIR / "78_Key_findings_agricultural_recharge.pdf"
    far = summary[
        summary["period"].eq("far_2070_2099")
        & summary["metric"].isin([
            "oct_mar_water_balance_mm", "partial_recovery_by_march",
            "full_recovery_by_march", "drought_at_september",
        ])
    ].pivot(index="region", columns="metric", values="ensemble_mean")
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.suptitle("Script 78 - Agricultural recharge potential", fontsize=18, y=.95)
        text = [
            "Purpose: compare climatic recharge potential in nine agricultural macroregions.",
            "Drought state: SPI-12 in September <= -1.",
            "Recovery summaries use every September drought (at least one drought year).",
            "Partial recovery: SPI-12 by the following March > -1; full recovery: SPI-12 >= 0.",
            "PET: Hargreaves-Samani; recharge-season balance: October-March precipitation minus PET.",
            "Important: climatic proxy only, not observed or modelled reservoir storage.",
            "",
            "Far future (2070-2099):",
        ]
        for region, row in far.iterrows():
            text.append(
                f"{region}: drought years {100*row.get('drought_at_september', np.nan):.0f}%, "
                f"P-PET {row.get('oct_mar_water_balance_mm', np.nan):.0f} mm, "
                f"partial/full recovery {100*row.get('partial_recovery_by_march', np.nan):.0f}%/"
                f"{100*row.get('full_recovery_by_march', np.nan):.0f}%"
            )
        fig.text(.06, .86, "\n".join(text), va="top", fontsize=10.5, linespacing=1.45)
        fig.text(
            .06, .06,
            "Masks combine documented municipal groupings with mapped agricultural land-use "
            "polygons; they are analytical agricultural regions, not a separate administrative level.",
            fontsize=9, color="#555555",
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return path


def main():
    for required in (DATA_ROOT, MUNICIPAL_SHAPE_FILE, LAND_USE_FILE):
        if not required.exists():
            raise FileNotFoundError(required)
    sardinia, region_masks, municipality_table = load_spatial_masks()
    lat, lon, finite = reference_grid()
    selections, grid_weights = choose_region_cells(
        lat, lon, finite, region_masks
    )
    monthly, errors = collect_monthly(selections)
    monthly = add_pet(monthly, region_masks)
    monthly, parameters = calculate_spi12(monthly)
    hydro = hydrological_years(monthly)
    events = hydro[hydro["drought_at_september"].eq(1)].copy()
    selected_events = select_key_events(events)
    by_run, ensemble = period_summaries(hydro)

    mask_summary = pd.DataFrame(region_masks.drop(columns="geometry"))
    sources = pd.DataFrame([
        {
            "dataset": "GADM 4.1 Italy level 3 municipalities",
            "purpose": "municipality unions used to delimit analytical macroregions",
            "local_path": str(MUNICIPAL_SHAPE_FILE),
            "source_url": "https://gadm.org/download_country.html",
        },
        {
            "dataset": "Regione Sardegna land-use map 2008 - polygon layer",
            "purpose": "official mapped agricultural areas (UDSCOD main class 2)",
            "local_path": str(LAND_USE_FILE),
            "source_url": (
                "https://webgis.regione.sardegna.it/scaricocartografiaETL/"
                "usoSuolo/usoSuolo2008/usoSuolo2008Areali.zip"
            ),
        },
    ])
    tables = [
        (municipality_table, "78_agricultural_region_municipalities.csv"),
        (mask_summary, "78_agricultural_region_mask_summary.csv"),
        (grid_weights, "78_agricultural_cell_area_weights.csv"),
        (sources, "78_geodata_sources.csv"),
        (monthly, "78_agricultural_monthly_by_run.csv"),
        (parameters, "78_region_spi12_gamma_parameters.csv"),
        (hydro, "78_hydrological_year_by_run.csv"),
        (events, "78_recharge_events_after_drought.csv"),
        (selected_events, "78_selected_extreme_events.csv"),
        (by_run, "78_period_by_run.csv"),
        (ensemble, "78_period_ensemble_summary.csv"),
        (errors, "78_processing_errors.csv"),
    ]
    for frame, name in tables:
        frame.to_csv(TABLE_DIR / name, index=False)

    mask_path = TABLE_DIR / "78_agricultural_region_masks.gpkg"
    region_masks.to_file(
        mask_path, layer="agricultural_regions", driver="GPKG", mode="w"
    )
    shapefile_dir = TABLE_DIR / "78_agricultural_region_masks_shapefile"
    shapefile_dir.mkdir(parents=True, exist_ok=True)
    shapefile_path = shapefile_dir / "78_agricultural_region_masks.shp"
    shapefile_masks = region_masks.rename(columns={
        "main_products": "products",
        "n_municipalities": "n_munis",
        "administrative_area_km2": "admin_km2",
        "agricultural_area_km2": "agr_km2",
        "agricultural_share_pct": "agr_pct",
    })
    shapefile_masks.to_file(
        shapefile_path, driver="ESRI Shapefile", encoding="UTF-8"
    )

    figures = [
        plot_region_map(sardinia, region_masks, grid_weights, lat, lon),
        plot_heatmaps(ensemble),
        plot_recovery_after_streak(ensemble),
        plot_key_changes(ensemble),
        plot_selected_event_table(selected_events),
    ]
    pdf = create_pdf(ensemble)

    expected_monthly = len(REGIONS) * len(RUNS) * (END_YEAR - START_YEAR + 1) * 12
    print("\nValidation:")
    print(f"  agricultural_regions: {monthly.region.nunique()} (expected {len(REGIONS)})")
    print(f"  agricultural_mask_area_km2: {region_masks['agricultural_area_km2'].sum():.1f}")
    print(f"  runs: {monthly.run.nunique()} (expected {len(RUNS)})")
    print(f"  monthly_records: {len(monthly)} (expected {expected_monthly})")
    print(f"  hydrological_year_records: {len(hydro)}")
    print(f"  drought_recovery_events: {len(events)}")
    print(f"  processing_errors: {len(errors)}")
    weight_sums = grid_weights.groupby("region")["agricultural_area_weight"].sum()
    valid_weights = (
        len(weight_sums) == len(REGIONS)
        and np.allclose(weight_sums.to_numpy(), 1.0, atol=1e-10)
    )
    print(f"  area_weight_sums_equal_one: {valid_weights}")
    if len(monthly) != expected_monthly or len(errors) or not valid_weights:
        raise RuntimeError("Validierung fehlgeschlagen; 78_processing_errors.csv pruefen")
    print("\nCreated tables:")
    for _, name in tables:
        print(f"  {TABLE_DIR / name}")
    print(f"  {mask_path}")
    print(f"  {shapefile_path}")
    print("\nCreated figures:")
    for path in figures:
        print(f"  {path}")
    print(f"\nCreated key-findings PDF:\n  {pdf}")
    print("\nSkript 78 wurde erfolgreich abgeschlossen.")


if __name__ == "__main__":
    main()
