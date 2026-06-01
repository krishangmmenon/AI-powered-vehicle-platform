# AI-Powered Used Car Valuation and Recommendation Platform

An end-to-end price intelligence platform for used cars. It cleans scraped listing data, trains regression models, serves predictions with FastAPI, recommends vehicles by user preference, and explains deal quality in plain language.

## What is included

- Advanced analytics: brand trends, depreciation, geography, mileage, engine, and import-status analysis.
- Machine learning: Linear Regression, Random Forest, Extra Trees, Gradient Boosting, and optional XGBoost/LightGBM when installed.
- Valuation engine: fair price score, undervalued percentage, deal rating, risk score, and confidence.
- Recommendation system: budget, fuel, transmission, city, and mileage-aware content/KNN recommendations.
- API layer: prediction, recommendations, analytics, chatbot-style explanation, and listing upload endpoints.
- Streamlit dashboard: exploratory analytics, model metrics, valuation form, and recommendations.
- MLOps hooks: repeatable training script, model artifact, metrics JSON, Dockerfile, and optional MLflow logging.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_model.py
streamlit run app/streamlit_app.py
```

In a second terminal:

```bash
uvicorn api.main:app --reload
```

## Dataset

The workbook is stored at `data/raw/car_scrape.xlsx`. The training pipeline uses the `car_scrape` sheet and normalizes the original column names into a clean schema:

`vehicle, brand, model, year, odometer, location, is_imported, engine, transmission, fuel, paint, price`

## Model note

The current local dataset has 1,450 listings. On the held-out split tested in this workspace, tree models perform best, with R² around the low 0.70s due to large price outliers and limited listing attributes. The code reports honest metrics in `reports/metrics.json`; with more data, richer features, and tuned XGBoost/LightGBM, the target 90%+ R² becomes more realistic.

## API examples

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"brand":"Toyota","model":"Corolla","year":2014,"odometer":75000,"fuel":"petrol","transmission":"automatic","location":"lagos","engine":"4-cylinder(I4)","is_imported":"Foreign Used","paint":"Silver"}'
```

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"budget":8000000,"fuel":"petrol","transmission":"automatic","city":"lagos","max_mileage":120000}'
```

## Standout extension: CarGPT

The API has an `/explain` endpoint for LLM-style purchase advice and an `/upload-listing` endpoint stub for multimodal listing analysis. Add YOLOv8/Detectron2 image condition detection and a production LLM provider to combine tabular, text, and image features into a final valuation.

