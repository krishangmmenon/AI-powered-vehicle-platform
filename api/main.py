from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fastapi import FastAPI, File, UploadFile

from car_price_intelligence.analytics import analytics_bundle
from car_price_intelligence.data import load_clean_data
from car_price_intelligence.explain import build_purchase_explanation
from car_price_intelligence.modeling import predict_price
from car_price_intelligence.recommendation import recommend_cars
from car_price_intelligence.valuation import rate_deal

from .schemas import CarInput, ExplanationRequest, PredictionResponse, RecommendationRequest

app = FastAPI(
    title="AI Used Car Valuation API",
    version="0.1.0",
    description="Prediction, valuation, recommendation, and explanation APIs for used car listings.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/analytics")
def analytics() -> dict[str, list[dict]]:
    return analytics_bundle(load_clean_data())


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CarInput) -> PredictionResponse:
    record = payload.model_dump(exclude={"listing_price"})
    record["age"] = 2026 - record["year"]
    market_price = predict_price(record)

    if payload.listing_price:
        valuation = rate_deal(market_price, payload.listing_price)
        return PredictionResponse(
            predicted_market_price=market_price,
            listing_price=payload.listing_price,
            fair_price_score=valuation.fair_price_score,
            deal_rating=valuation.deal_rating,
            risk_score=valuation.risk_score,
            confidence=valuation.confidence,
        )

    return PredictionResponse(predicted_market_price=market_price)


@app.post("/recommend")
def recommend(payload: RecommendationRequest) -> list[dict]:
    df = load_clean_data()
    recs = recommend_cars(
        df,
        budget=payload.budget,
        fuel=payload.fuel,
        transmission=payload.transmission,
        city=payload.city,
        max_mileage=payload.max_mileage,
        top_n=payload.top_n,
    )
    return recs.to_dict(orient="records")


@app.post("/explain")
def explain(payload: ExplanationRequest) -> dict[str, object]:
    record = payload.model_dump(exclude={"listing_price", "question"})
    record["age"] = 2026 - record["year"]
    market_price = predict_price(record)
    listing_price = payload.listing_price or market_price
    valuation = rate_deal(market_price, listing_price)

    df = load_clean_data()
    peers = df[
        (df["brand"].str.lower() == payload.brand.lower())
        & (df["model"].str.lower().str.contains(payload.model.lower(), regex=False))
    ]
    peer_median_odometer = float(peers["odometer"].median()) if not peers.empty else None
    text = build_purchase_explanation(
        valuation,
        odometer=payload.odometer,
        peer_median_odometer=peer_median_odometer,
        vehicle_label=f"{payload.year} {payload.brand} {payload.model}",
    )

    return {
        "answer": text,
        "predicted_market_price": market_price,
        "deal_rating": valuation.deal_rating,
        "risk_score": valuation.risk_score,
        "confidence": valuation.confidence,
    }


@app.post("/upload-listing")
async def upload_listing(file: UploadFile = File(...)) -> dict[str, object]:
    content = await file.read()
    return {
        "filename": file.filename,
        "bytes_received": len(content),
        "status": "received",
        "next_step": "Connect YOLOv8/Detectron2 to detect dents, scratches, and visible condition signals.",
    }

