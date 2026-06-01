from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

from car_price_intelligence.analytics import (
    brand_price_trends,
    depreciation_by_year,
    engine_type_analysis,
    geographic_price_differences,
    import_comparison,
    mileage_impact,
)
from car_price_intelligence.data import load_clean_data
from car_price_intelligence.explain import build_purchase_explanation
from car_price_intelligence.modeling import METRICS_PATH, predict_price
from car_price_intelligence.recommendation import recommend_cars
from car_price_intelligence.valuation import format_inr, rate_deal


st.set_page_config(page_title="CarGPT Price Intelligence", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    .small-note {color: #667085; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def data() -> pd.DataFrame:
    return load_clean_data(save=True)


@st.cache_data
def metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


df = data()

st.title("CarGPT Price Intelligence")
st.caption("Used-car valuation, recommendations, and market analytics from scraped listings.")

overview, analytics_tab, valuation_tab, recommendations_tab, model_tab = st.tabs(
    ["Overview", "Analytics", "Valuation", "Recommendations", "Model"]
)

with overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Listings", f"{len(df):,}")
    col2.metric("Median price", format_inr(df["price"].median()))
    col3.metric("Median year", f"{df['year'].median():.0f}")
    col4.metric("Median odometer", f"{df['odometer'].median():,.0f} km")

    left, right = st.columns([1.2, 1])
    with left:
        top_brands = brand_price_trends(df).head(12)
        fig = px.bar(
            top_brands,
            x="brand",
            y="median_price",
            color="listings",
            labels={"median_price": "Median price", "brand": "Brand"},
            title="Median Price by Brand",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(
            df,
            x="odometer",
            y="price",
            color="fuel",
            hover_data=["vehicle", "year", "location"],
            labels={"odometer": "Odometer", "price": "Price"},
            title="Mileage vs Price",
        )
        st.plotly_chart(fig, use_container_width=True)

with analytics_tab:
    left, right = st.columns(2)
    with left:
        depreciation = depreciation_by_year(df)
        st.plotly_chart(
            px.line(depreciation, x="year", y="median_price", markers=True, title="Depreciation Curve"),
            use_container_width=True,
        )
        st.dataframe(geographic_price_differences(df), use_container_width=True, hide_index=True)
    with right:
        st.plotly_chart(
            px.bar(mileage_impact(df), x="mileage_band", y="median_price", title="Mileage Band Impact"),
            use_container_width=True,
        )
        st.dataframe(engine_type_analysis(df), use_container_width=True, hide_index=True)

    st.subheader("Import vs Locally Used")
    st.dataframe(import_comparison(df), use_container_width=True, hide_index=True)

with valuation_tab:
    st.subheader("Fair Market Valuation")
    brands = sorted(df["brand"].dropna().unique())
    brand = st.selectbox("Brand", brands, index=brands.index("Toyota") if "Toyota" in brands else 0)
    model_options = sorted(df.loc[df["brand"] == brand, "model"].dropna().unique())
    model = st.selectbox("Model", model_options or ["Corolla"])

    c1, c2, c3, c4 = st.columns(4)
    year = c1.number_input("Year", min_value=1980, max_value=2026, value=2014)
    odometer = c2.number_input("Odometer", min_value=0, value=75000, step=5000)
    listing_price = c3.number_input("Listing price", min_value=1, value=4500000, step=100000)
    location = c4.selectbox("City", sorted(df["location"].dropna().unique()))

    c5, c6, c7, c8 = st.columns(4)
    fuel = c5.selectbox("Fuel", sorted(df["fuel"].dropna().unique()))
    transmission = c6.selectbox("Transmission", sorted(df["transmission"].dropna().unique()))
    engine = c7.selectbox("Engine", sorted(df["engine"].dropna().unique()))
    is_imported = c8.selectbox("Import status", sorted(df["is_imported"].dropna().unique()))

    paint = st.selectbox("Paint", sorted(df["paint"].dropna().unique()))
    record = {
        "brand": brand,
        "model": model,
        "year": int(year),
        "age": 2026 - int(year),
        "odometer": float(odometer),
        "location": location,
        "is_imported": is_imported,
        "engine": engine,
        "transmission": transmission,
        "fuel": fuel,
        "paint": paint,
    }

    if st.button("Calculate Valuation", type="primary"):
        market_price = predict_price(record)
        valuation = rate_deal(market_price, listing_price)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted value", format_inr(market_price))
        m2.metric("Deal rating", valuation.deal_rating)
        m3.metric("Fair price score", f"{valuation.fair_price_score}/100")
        m4.metric("Risk", valuation.risk_score)

        peers = df[(df["brand"] == brand) & (df["model"] == model)]
        peer_mileage = float(peers["odometer"].median()) if not peers.empty else None
        st.info(
            build_purchase_explanation(
                valuation,
                odometer=float(odometer),
                peer_median_odometer=peer_mileage,
                vehicle_label=f"{int(year)} {brand} {model}",
            )
        )

with recommendations_tab:
    st.subheader("Budget-Based Recommendations")
    c1, c2, c3, c4 = st.columns(4)
    budget = c1.number_input("Budget", min_value=100000, value=8000000, step=100000)
    pref_fuel = c2.selectbox("Fuel preference", ["Any"] + sorted(df["fuel"].dropna().unique()))
    pref_transmission = c3.selectbox("Transmission", ["Any"] + sorted(df["transmission"].dropna().unique()))
    pref_city = c4.selectbox("City", ["Any"] + sorted(df["location"].dropna().unique()))
    max_mileage = st.slider("Maximum odometer", 0, int(df["odometer"].max()), 120000, 5000)

    recs = recommend_cars(
        df,
        budget=budget,
        fuel=None if pref_fuel == "Any" else pref_fuel,
        transmission=None if pref_transmission == "Any" else pref_transmission,
        city=None if pref_city == "Any" else pref_city,
        max_mileage=max_mileage,
        top_n=8,
    )
    st.dataframe(recs, use_container_width=True, hide_index=True)

with model_tab:
    st.subheader("Model Performance")
    model_metrics = metrics()
    if model_metrics:
        st.metric("Best model", model_metrics["best_model"])
        rows = []
        for model_name, values in model_metrics["metrics"].items():
            rows.append({"model": model_name, **values})
        st.dataframe(pd.DataFrame(rows).sort_values("r2", ascending=False), hide_index=True, use_container_width=True)
    else:
        st.warning("Run `python scripts/train_model.py` to generate model metrics.")
