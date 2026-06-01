from __future__ import annotations

from pydantic import BaseModel, Field


class CarInput(BaseModel):
    brand: str
    model: str
    year: int = Field(ge=1980, le=2026)
    odometer: float = Field(ge=0)
    fuel: str = "petrol"
    transmission: str = "automatic"
    location: str = "lagos"
    engine: str = "4-cylinder(I4)"
    is_imported: str = "Foreign Used"
    paint: str = "Unknown"
    listing_price: float | None = Field(default=None, gt=0)


class PredictionResponse(BaseModel):
    predicted_market_price: float
    listing_price: float | None = None
    fair_price_score: int | None = None
    deal_rating: str | None = None
    risk_score: str | None = None
    confidence: float | None = None


class RecommendationRequest(BaseModel):
    budget: float = Field(gt=0)
    fuel: str | None = None
    transmission: str | None = None
    city: str | None = None
    max_mileage: float | None = Field(default=None, ge=0)
    top_n: int = Field(default=5, ge=1, le=20)


class ExplanationRequest(CarInput):
    question: str = "Should I buy this car?"

