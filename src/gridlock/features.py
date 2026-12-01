"""Feature engineering for the Gridlock traffic-demand model.

This is the exact feature pipeline from the final competition script
(notebooks/03_Model_Proper.ipynb), split into reusable functions so the same
code runs at training time and at inference time.
"""
from __future__ import annotations

import geohash2
import numpy as np
import pandas as pd

FEATURES = [
    "geohash", "geo_p4", "geo_p5",
    "hour", "minute", "time_slot", "hour_sin", "hour_cos", "slot_sin", "slot_cos",
    "lat", "lon",
    "RoadType", "NumberofLanes", "LargeVehicles", "Landmarks", "Temperature", "Weather",
]

CAT_FEATURES = [
    "geohash", "geo_p4", "geo_p5", "hour", "minute", "time_slot",
    "RoadType", "LargeVehicles", "Landmarks", "Weather",
]

RAW_COLUMNS = [
    "geohash", "day", "timestamp", "RoadType", "NumberofLanes",
    "LargeVehicles", "Landmarks", "Temperature", "Weather",
]

ROAD_TYPES = ["Residential", "Street", "Highway"]
WEATHER_TYPES = ["Sunny", "Cloudy", "Rainy", "Snowy"]
DEFAULT_ROAD_TYPE = "Residential"  # training-set mode
DEFAULT_WEATHER = "Sunny"          # training-set mode


def decode_geohash(gh: str) -> tuple[float, float]:
    lat, lon = geohash2.decode_exactly(gh)[:2]
    return float(lat), float(lon)


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time, cyclical, coordinate and geohash-prefix features."""
    df = df.copy()

    parts = df["timestamp"].astype(str).str.split(":", expand=True).astype(int)
    df["hour"] = parts[0]
    df["minute"] = parts[1]
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["slot_sin"] = np.sin(2 * np.pi * df["time_slot"] / 96)
    df["slot_cos"] = np.cos(2 * np.pi * df["time_slot"] / 96)

    coords = df["geohash"].map(decode_geohash)
    df["lat"] = coords.map(lambda c: c[0])
    df["lon"] = coords.map(lambda c: c[1])

    df["geo_p4"] = df["geohash"].str[:4]
    df["geo_p5"] = df["geohash"].str[:5]
    return df


def fit_temperature_imputer(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Impute training Temperature with (geo_p4, day) medians, then the global median.

    Returns the imputed frame plus the statistics needed to impute new data the
    same way the competition script imputed the test set.
    """
    train = train.copy()
    group_median = train.groupby(["geo_p4", "day"])["Temperature"].transform("median")
    train["Temperature"] = train["Temperature"].fillna(group_median)
    train["Temperature"] = train["Temperature"].fillna(train["Temperature"].median())

    # Computed after imputation, exactly as in the original script.
    median_map = train.groupby(["geo_p4", "day"])["Temperature"].median()
    stats = {
        "group_medians": {f"{g}|{int(d)}": float(v) for (g, d), v in median_map.items()},
        "global_median": float(train["Temperature"].median()),
    }
    return train, stats


def apply_temperature_imputer(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    missing = df["Temperature"].isna()
    if missing.any():
        if "day" in df.columns:
            keys = df.loc[missing, "geo_p4"] + "|" + df.loc[missing, "day"].astype("Int64").astype(str)
            df.loc[missing, "Temperature"] = keys.map(stats["group_medians"])
        df["Temperature"] = df["Temperature"].fillna(stats["global_median"])
    return df


def fill_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RoadType"] = df["RoadType"].fillna(DEFAULT_ROAD_TYPE)
    df["Weather"] = df["Weather"].fillna(DEFAULT_WEATHER)
    return df


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select model features and cast categorical columns to str for CatBoost."""
    X = df[FEATURES].copy()
    for c in CAT_FEATURES:
        X[c] = X[c].astype(str)
    return X


def prepare_inference_frame(raw: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Raw rows (same columns as test.csv) -> CatBoost-ready feature frame."""
    raw = raw.copy()
    for col in ("RoadType", "Weather", "Temperature"):
        if col not in raw.columns:
            raw[col] = np.nan
    df = add_base_features(raw)
    df = apply_temperature_imputer(df, stats)
    df = fill_categoricals(df)
    return to_model_frame(df)
