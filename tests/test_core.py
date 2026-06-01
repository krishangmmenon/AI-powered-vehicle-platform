from __future__ import annotations

import pandas as pd

from car_price_intelligence.data import clean_vehicle_data
from car_price_intelligence.recommendation import recommend_cars
from car_price_intelligence.valuation import rate_deal


def sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cars": ["Toyota Corolla", "Honda Civic", "Hyundai Elantra"],
            "odometer": [60000, 80000, 70000],
            "location ": ["lagos", "abuja", "lagos"],
            "isimported": ["Foreign Used", "Locally used", "Foreign Used"],
            "engine": ["4-cylinder(I4)", "4-cylinder(I4)", "4-cylinder(I4)"],
            "transmission": ["automatic", "automatic", "manual"],
            "fuel": ["petrol", "petrol", "petrol"],
            "paint": ["Silver", "Black", "White"],
            "price": [4500000, 4200000, 3900000],
            "year": [2014, 2015, 2016],
        }
    )


def test_clean_vehicle_data_adds_features() -> None:
    cleaned = clean_vehicle_data(sample_raw())
    assert list(cleaned["brand"]) == ["Toyota", "Honda", "Hyundai"]
    assert "age" in cleaned.columns
    assert cleaned["location"].tolist() == ["lagos", "abuja", "lagos"]


def test_rate_deal_marks_undervalued_listing() -> None:
    valuation = rate_deal(500000, 450000)
    assert valuation.deal_rating == "Great Deal"
    assert round(valuation.savings_pct, 2) == 0.10


def test_recommendations_return_budget_matches() -> None:
    cleaned = clean_vehicle_data(sample_raw())
    recs = recommend_cars(cleaned, budget=4300000, fuel="petrol", top_n=2)
    assert not recs.empty
    assert recs["price"].max() <= 4300000

