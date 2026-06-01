from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT / "data" / "raw" / "car_scrape.xlsx"
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "cars_clean.csv"


CANONICAL_COLUMNS = [
    "vehicle",
    "brand",
    "model",
    "year",
    "age",
    "odometer",
    "location",
    "is_imported",
    "engine",
    "transmission",
    "fuel",
    "paint",
    "price",
]


def normalize_column_name(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def _first_available(df: pd.DataFrame, candidates: Iterable[str], default: object = np.nan) -> pd.Series:
    for column in candidates:
        if column in df.columns:
            return df[column]
    return pd.Series(default, index=df.index)


def load_raw_data(path: str | Path = RAW_DATA_PATH, sheet_name: str = "car_scrape") -> pd.DataFrame:
    """Load the workbook sheet that contains the listing-level car scrape."""
    return pd.read_excel(path, sheet_name=sheet_name)


def clean_vehicle_data(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Normalize the scraped workbook into a modeling-ready table."""
    data = df.copy()
    data.columns = [normalize_column_name(column) for column in data.columns]

    vehicle = _first_available(data, ["cars", "column1", "vehicle", "car", "name"])
    location = _first_available(data, ["location", "location_", "old_location", "unnamed:_12"])

    cleaned = pd.DataFrame(
        {
            "vehicle": vehicle,
            "odometer": _first_available(data, ["odometer", "mileage"]),
            "location": location,
            "is_imported": _first_available(data, ["isimported", "is_imported", "import_status"]),
            "engine": _first_available(data, ["engine"]),
            "transmission": _first_available(data, ["transmission"]),
            "fuel": _first_available(data, ["fuel"]),
            "paint": _first_available(data, ["paint", "color", "colour"]),
            "price": _first_available(data, ["price"]),
            "year": _first_available(data, ["year"]),
        }
    )

    cleaned = cleaned.dropna(subset=["vehicle", "price", "year"])
    cleaned["vehicle"] = cleaned["vehicle"].astype(str).str.strip()
    cleaned["brand"] = cleaned["vehicle"].str.split().str[0].str.title()
    cleaned["model"] = cleaned["vehicle"].str.split(n=1).str[1].fillna("Unknown").str.strip()

    for column in ["location", "is_imported", "engine", "transmission", "fuel", "paint"]:
        cleaned[column] = cleaned[column].fillna("Unknown").astype(str).str.strip()

    cleaned["location"] = cleaned["location"].str.lower()
    cleaned["transmission"] = cleaned["transmission"].str.lower()
    cleaned["fuel"] = cleaned["fuel"].str.lower()
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")
    cleaned["year"] = pd.to_numeric(cleaned["year"], errors="coerce").astype("Int64")
    cleaned["odometer"] = pd.to_numeric(cleaned["odometer"], errors="coerce")
    cleaned = cleaned.dropna(subset=["price", "year", "odometer"])
    cleaned = cleaned[(cleaned["price"] > 0) & (cleaned["odometer"] >= 0)]
    cleaned["year"] = cleaned["year"].astype(int)
    cleaned["age"] = (current_year - cleaned["year"]).clip(lower=0)

    return cleaned[CANONICAL_COLUMNS].reset_index(drop=True)


def load_clean_data(path: str | Path = RAW_DATA_PATH, save: bool = False) -> pd.DataFrame:
    if Path(path).suffix.lower() == ".csv":
        return pd.read_csv(path)

    cleaned = clean_vehicle_data(load_raw_data(path))
    if save:
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
    return cleaned


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        [
            "brand",
            "model",
            "year",
            "age",
            "odometer",
            "location",
            "is_imported",
            "engine",
            "transmission",
            "fuel",
            "paint",
        ]
    ].copy()

