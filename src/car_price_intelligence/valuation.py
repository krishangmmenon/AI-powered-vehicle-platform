from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Valuation:
    market_price: float
    listing_price: float
    savings_amount: float
    savings_pct: float
    fair_price_score: int
    deal_rating: str
    risk_score: str
    confidence: float


def rate_deal(market_price: float, listing_price: float) -> Valuation:
    if market_price <= 0 or listing_price <= 0:
        raise ValueError("market_price and listing_price must be positive")

    savings_amount = market_price - listing_price
    savings_pct = savings_amount / market_price
    fair_price_score = round(max(0, min(100, 50 + savings_pct * 250)))

    if savings_pct >= 0.10:
        deal_rating = "Great Deal"
        risk_score = "Low"
    elif savings_pct >= -0.05:
        deal_rating = "Fair Deal"
        risk_score = "Medium"
    else:
        deal_rating = "Overpriced"
        risk_score = "High"

    confidence = max(0.55, min(0.95, 0.78 + abs(savings_pct) * 0.5))

    return Valuation(
        market_price=float(market_price),
        listing_price=float(listing_price),
        savings_amount=float(savings_amount),
        savings_pct=float(savings_pct),
        fair_price_score=int(fair_price_score),
        deal_rating=deal_rating,
        risk_score=risk_score,
        confidence=float(confidence),
    )


def format_inr(value: float) -> str:
    rounded = int(round(value))
    text = str(abs(rounded))
    if len(text) <= 3:
        grouped = text
    else:
        grouped = text[-3:]
        text = text[:-3]
        while text:
            grouped = text[-2:] + "," + grouped
            text = text[:-2]
    return f"{'-' if rounded < 0 else ''}₹{grouped}"

