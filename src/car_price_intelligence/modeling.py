from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import ROOT, load_clean_data, model_features


MODEL_PATH = ROOT / "models" / "price_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
PREDICTIONS_PATH = ROOT / "reports" / "holdout_predictions.csv"

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "location",
    "is_imported",
    "engine",
    "transmission",
    "fuel",
    "paint",
]
NUMERIC_FEATURES = ["year", "age", "odometer"]


@dataclass
class TrainingResult:
    model_name: str
    pipeline: Pipeline
    metrics: dict[str, dict[str, float]]


def has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def make_preprocessor() -> ColumnTransformer:
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=3)),
        ]
    )
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numeric", numeric, NUMERIC_FEATURES),
        ]
    )


def candidate_models() -> dict[str, object]:
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=350,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    if has_package("xgboost"):
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror",
        )

    if has_package("lightgbm"):
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.04,
            random_state=42,
            verbose=-1,
        )

    return models


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_price_model(df: pd.DataFrame | None = None, test_size: float = 0.2) -> TrainingResult:
    data = load_clean_data(save=True) if df is None else df.copy()
    x = model_features(data)
    y = np.log1p(data["price"])

    x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
        x,
        y,
        data.index,
        test_size=test_size,
        random_state=42,
    )

    metrics: dict[str, dict[str, float]] = {}
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidate_models().items():
        pipeline = Pipeline(
            [
                ("preprocessor", make_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = np.expm1(pipeline.predict(x_test))
        metrics[name] = evaluate_predictions(data.loc[idx_test, "price"], predictions)
        pipelines[name] = pipeline

    best_name = max(metrics, key=lambda name: metrics[name]["r2"])
    best_pipeline = pipelines[best_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    payload = {
        "best_model": best_name,
        "rows": int(len(data)),
        "target": "price",
        "metrics": metrics,
        "features": CATEGORICAL_FEATURES + NUMERIC_FEATURES,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    holdout = data.loc[idx_test].copy()
    holdout["predicted_price"] = np.expm1(best_pipeline.predict(x_test))
    holdout["absolute_error"] = (holdout["price"] - holdout["predicted_price"]).abs()
    holdout.to_csv(PREDICTIONS_PATH, index=False)

    return TrainingResult(best_name, best_pipeline, metrics)


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        train_price_model()
    return joblib.load(MODEL_PATH)


def predict_price(record: dict | pd.DataFrame) -> float:
    model = load_model()
    frame = pd.DataFrame([record]) if isinstance(record, dict) else record.copy()
    if "age" not in frame and "year" in frame:
        frame["age"] = 2026 - frame["year"].astype(int)
    prediction = np.expm1(model.predict(frame[CATEGORICAL_FEATURES + NUMERIC_FEATURES]))[0]
    return float(max(prediction, 0.0))

