from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from car_price_intelligence.analytics import analytics_bundle
from car_price_intelligence.data import load_clean_data


def main() -> None:
    df = load_clean_data(save=True)
    output = ROOT / "reports" / "analytics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(analytics_bundle(df), indent=2), encoding="utf-8")
    print(f"Saved analytics: {output}")


if __name__ == "__main__":
    main()

