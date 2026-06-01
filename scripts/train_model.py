from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from car_price_intelligence.modeling import METRICS_PATH, MODEL_PATH, train_price_model


def main() -> None:
    result = train_price_model()
    best_metrics = result.metrics[result.model_name]
    print(f"Best model: {result.model_name}")
    print(f"R2: {best_metrics['r2']:.4f}")
    print(f"MAE: {best_metrics['mae']:,.0f}")
    print(f"RMSE: {best_metrics['rmse']:,.0f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()

