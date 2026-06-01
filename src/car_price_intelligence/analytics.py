from __future__ import annotations

import pandas as pd


def brand_price_trends(df: pd.DataFrame, min_listings: int = 8) -> pd.DataFrame:
    summary = (
        df.groupby("brand")
        .agg(
            listings=("price", "size"),
            median_price=("price", "median"),
            average_price=("price", "mean"),
            median_year=("year", "median"),
            median_odometer=("odometer", "median"),
        )
        .reset_index()
    )
    return summary[summary["listings"] >= min_listings].sort_values("median_price", ascending=False)


def depreciation_by_year(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("year")
        .agg(listings=("price", "size"), median_price=("price", "median"))
        .reset_index()
        .sort_values("year")
    )


def geographic_price_differences(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("location")
        .agg(
            listings=("price", "size"),
            median_price=("price", "median"),
            median_odometer=("odometer", "median"),
        )
        .reset_index()
        .sort_values("median_price", ascending=False)
    )


def mileage_impact(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["mileage_band"] = pd.cut(
        data["odometer"],
        bins=[0, 30000, 60000, 90000, 120000, 180000, float("inf")],
        labels=["0-30k", "30-60k", "60-90k", "90-120k", "120-180k", "180k+"],
        include_lowest=True,
    )
    return (
        data.groupby("mileage_band", observed=False)
        .agg(listings=("price", "size"), median_price=("price", "median"))
        .reset_index()
    )


def engine_type_analysis(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("engine")
        .agg(listings=("price", "size"), median_price=("price", "median"))
        .reset_index()
        .sort_values("median_price", ascending=False)
    )


def import_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("is_imported")
        .agg(
            listings=("price", "size"),
            median_price=("price", "median"),
            median_year=("year", "median"),
            median_odometer=("odometer", "median"),
        )
        .reset_index()
        .sort_values("median_price", ascending=False)
    )


def analytics_bundle(df: pd.DataFrame) -> dict[str, list[dict]]:
    return {
        "brand_price_trends": brand_price_trends(df).to_dict(orient="records"),
        "depreciation_by_year": depreciation_by_year(df).to_dict(orient="records"),
        "geographic_price_differences": geographic_price_differences(df).to_dict(orient="records"),
        "mileage_impact": mileage_impact(df).to_dict(orient="records"),
        "engine_type_analysis": engine_type_analysis(df).to_dict(orient="records"),
        "import_comparison": import_comparison(df).to_dict(orient="records"),
    }

