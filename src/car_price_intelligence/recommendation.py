from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RECOMMEND_FEATURES = ["brand", "model", "year", "odometer", "location", "fuel", "transmission", "engine"]


def filter_candidates(
    df: pd.DataFrame,
    budget: float,
    fuel: str | None = None,
    transmission: str | None = None,
    city: str | None = None,
    max_mileage: float | None = None,
) -> pd.DataFrame:
    candidates = df[df["price"] <= budget].copy()

    if fuel:
        candidates = candidates[candidates["fuel"].str.lower() == fuel.lower()]
    if transmission:
        candidates = candidates[candidates["transmission"].str.lower() == transmission.lower()]
    if city:
        candidates = candidates[candidates["location"].str.lower() == city.lower()]
    if max_mileage:
        candidates = candidates[candidates["odometer"] <= max_mileage]

    if candidates.empty:
        candidates = df[df["price"] <= budget].copy()

    return candidates.sort_values(["year", "price"], ascending=[False, False])


def recommend_cars(
    df: pd.DataFrame,
    budget: float,
    fuel: str | None = None,
    transmission: str | None = None,
    city: str | None = None,
    max_mileage: float | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    candidates = filter_candidates(df, budget, fuel, transmission, city, max_mileage)
    if candidates.empty:
        return candidates

    target = pd.DataFrame(
        [
            {
                "brand": candidates["brand"].mode().iat[0],
                "model": candidates["model"].mode().iat[0],
                "year": candidates["year"].quantile(0.75),
                "odometer": max_mileage if max_mileage else candidates["odometer"].median(),
                "location": city or candidates["location"].mode().iat[0],
                "fuel": fuel or candidates["fuel"].mode().iat[0],
                "transmission": transmission or candidates["transmission"].mode().iat[0],
                "engine": candidates["engine"].mode().iat[0],
            }
        ]
    )

    categorical = ["brand", "model", "location", "fuel", "transmission", "engine"]
    numeric = ["year", "odometer"]
    transformer = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    pipeline = Pipeline(
        [
            ("transformer", transformer),
            ("knn", NearestNeighbors(n_neighbors=min(top_n, len(candidates)), metric="cosine")),
        ]
    )
    x = candidates[RECOMMEND_FEATURES]
    pipeline.fit(x)
    distances, indices = pipeline.named_steps["knn"].kneighbors(
        pipeline.named_steps["transformer"].transform(target[RECOMMEND_FEATURES])
    )

    recommendations = candidates.iloc[indices[0]].copy()
    recommendations["match_score"] = (1 - distances[0]).clip(0, 1)
    recommendations["budget_headroom"] = budget - recommendations["price"]
    return recommendations[
        [
            "vehicle",
            "brand",
            "model",
            "year",
            "price",
            "odometer",
            "fuel",
            "transmission",
            "location",
            "engine",
            "match_score",
            "budget_headroom",
        ]
    ]

