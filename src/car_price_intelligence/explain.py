from __future__ import annotations

from .valuation import Valuation, format_inr


def build_purchase_explanation(
    valuation: Valuation,
    odometer: float,
    peer_median_odometer: float | None = None,
    vehicle_label: str = "This vehicle",
) -> str:
    savings = abs(valuation.savings_pct) * 100
    direction = "below" if valuation.savings_pct >= 0 else "above"
    mileage_sentence = ""
    if peer_median_odometer is not None:
        if odometer <= peer_median_odometer:
            mileage_sentence = (
                f" Similar vehicles average {peer_median_odometer:,.0f} km while this one has "
                f"{odometer:,.0f} km, which is favorable."
            )
        else:
            mileage_sentence = (
                f" Similar vehicles average {peer_median_odometer:,.0f} km while this one has "
                f"{odometer:,.0f} km, so budget for added wear."
            )

    recommendation = {
        "Great Deal": "Recommended purchase if inspection and documents check out.",
        "Fair Deal": "Reasonable purchase, but negotiate using comparable listings.",
        "Overpriced": "Wait, negotiate hard, or compare alternatives before buying.",
    }[valuation.deal_rating]

    return (
        f"{vehicle_label} is priced {savings:.1f}% {direction} predicted market value. "
        f"Predicted value is {format_inr(valuation.market_price)} and listing price is "
        f"{format_inr(valuation.listing_price)}.{mileage_sentence} "
        f"Deal rating: {valuation.deal_rating}. Risk: {valuation.risk_score}. {recommendation}"
    )

