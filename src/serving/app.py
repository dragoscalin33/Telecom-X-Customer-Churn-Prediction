"""
FastAPI microservice for real-time churn prediction.

Loads the exported joblib artifact (or from MLflow Registry) and
exposes endpoints for prediction, health checks, and SHAP explanations.

Usage
-----
    MODEL_SOURCE=joblib uvicorn src.serving.app:app --reload --port 8000
    MODEL_SOURCE=mlflow uvicorn src.serving.app:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Global state ──────────────────────────────────────────────────────

MODEL = None
FEATURES_LIST: list[str] = []
CAT_FEATURES: list[str] = []
THRESHOLD: float = 0.5
MODEL_VERSION: str = "unknown"
RISK_SEGMENTS: dict = {}

app = FastAPI(
    title="TelecomX Churn Prediction API",
    description="Real-time customer churn risk scoring",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup ───────────────────────────────────────────────────────────


@app.on_event("startup")
def startup_load_model():
    """Load model artifact on server start."""
    global MODEL, FEATURES_LIST, CAT_FEATURES, THRESHOLD, MODEL_VERSION, RISK_SEGMENTS

    source = os.getenv("MODEL_SOURCE", "joblib")

    if source == "mlflow":
        _load_from_mlflow()
    else:
        _load_from_joblib()

    logger.info(
        "Model loaded — version=%s  threshold=%.4f  features=%d",
        MODEL_VERSION,
        THRESHOLD,
        len(FEATURES_LIST),
    )


def _load_from_joblib():
    global MODEL, FEATURES_LIST, CAT_FEATURES, THRESHOLD, MODEL_VERSION, RISK_SEGMENTS

    import joblib

    artifacts_dir = pathlib.Path("models/artifacts")
    files = sorted(artifacts_dir.glob("churn_classifier_*.joblib"))
    if not files:
        raise FileNotFoundError(f"No artifact in {artifacts_dir}")

    artifact = joblib.load(files[-1])  # latest
    MODEL = artifact["model"]
    FEATURES_LIST = artifact["features"]
    CAT_FEATURES = artifact.get("cat_features", [])
    THRESHOLD = artifact["metadata"]["threshold"]
    MODEL_VERSION = artifact["metadata"]["version"]

    # Risk segments from config
    cfg = artifact["metadata"].get("config", {})
    RISK_SEGMENTS = cfg.get("threshold", {}).get("segments", {})


def _load_from_mlflow():
    global MODEL, FEATURES_LIST, CAT_FEATURES, THRESHOLD, MODEL_VERSION

    import mlflow
    mlflow.set_tracking_uri("mlruns")
    MODEL = mlflow.sklearn.load_model("models:/TelecomX_Churn/latest")
    # MLflow doesn't store our custom metadata; use defaults
    THRESHOLD = 0.40
    MODEL_VERSION = "mlflow_latest"
    logger.info("Loaded model from MLflow registry")


# ── Request / Response Models ─────────────────────────────────────────


class CustomerInput(BaseModel):
    """Input schema for a single customer churn prediction."""
    internet_service: str = Field(..., description="DSL, Fiber optic, or No")
    contract: str = Field(..., description="Month-to-month, One year, or Two year")
    payment_method: str = Field(..., description="Electronic check, Mailed check, etc.")
    senior_citizen: int = Field(0, ge=0, le=1)
    partner: int = Field(0, ge=0, le=1)
    dependents: int = Field(0, ge=0, le=1)
    tenure: int = Field(..., ge=0, description="Months as customer")
    phone_service: int = Field(1, ge=0, le=1)
    multiple_lines: int = Field(0, ge=0, le=1)
    online_security: int = Field(0, ge=0, le=1)
    online_backup: int = Field(0, ge=0, le=1)
    device_protection: int = Field(0, ge=0, le=1)
    tech_support: int = Field(0, ge=0, le=1)
    streaming_tv: int = Field(0, ge=0, le=1)
    streaming_movies: int = Field(0, ge=0, le=1)
    paperless_billing: int = Field(0, ge=0, le=1)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    daily_charges: Optional[float] = Field(None, ge=0)
    gender: Optional[str] = Field("Male", description="Male or Female")


class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    risk_color: str
    recommended_action: str
    model_version: str
    customer_profile: dict


class HealthResponse(BaseModel):
    status: str
    model_version: str
    threshold: float
    n_features: int


# ── Endpoints ─────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy" if MODEL is not None else "no_model",
        model_version=MODEL_VERSION,
        threshold=THRESHOLD,
        n_features=len(FEATURES_LIST),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    """Score a single customer for churn risk."""
    if MODEL is None:
        raise HTTPException(503, "Model not loaded")

    # Build feature row
    row = _build_feature_row(customer)

    # Predict
    prob = float(MODEL.predict_proba(row)[:, 1][0])

    # Classify risk
    risk = _classify_risk(prob)

    return PredictionResponse(
        prediction=risk["label"],
        probability=round(prob, 4),
        risk_color=risk["color"],
        recommended_action=risk["action"],
        model_version=MODEL_VERSION,
        customer_profile={
            "tenure": customer.tenure,
            "contract": customer.contract,
            "monthly_charges": customer.monthly_charges,
            "total_services": _count_services(customer),
        },
    )


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerInput]):
    """Score multiple customers at once."""
    if MODEL is None:
        raise HTTPException(503, "Model not loaded")

    results = []
    for cust in customers:
        row = _build_feature_row(cust)
        prob = float(MODEL.predict_proba(row)[:, 1][0])
        risk = _classify_risk(prob)
        results.append({
            "probability": round(prob, 4),
            "prediction": risk["label"],
            "risk_color": risk["color"],
            "recommended_action": risk["action"],
        })
    return {"predictions": results, "count": len(results)}


# ── Feature construction ──────────────────────────────────────────────


def _build_feature_row(customer: CustomerInput) -> pd.DataFrame:
    """Transform a CustomerInput into a single-row DataFrame matching
    the model's expected features."""

    tenure = customer.tenure
    monthly = customer.monthly_charges
    total = customer.total_charges
    daily = customer.daily_charges or (total / (tenure * 30) if tenure > 0 else 0)

    # Engineered features
    bins = [0, 12, 24, 48, 72, 999]
    labels = [0, 1, 2, 3, 4]
    tenure_group = int(pd.cut([tenure], bins=bins, labels=labels, right=True)[0])

    avg_monthly = total / tenure if tenure > 0 else monthly

    service_cols = [
        customer.phone_service, customer.multiple_lines,
        customer.online_security, customer.online_backup,
        customer.device_protection, customer.tech_support,
        customer.streaming_tv, customer.streaming_movies,
    ]
    total_services = sum(service_cols)
    has_premium = int(customer.online_security == 1 and customer.tech_support == 1)
    has_streaming = int(customer.streaming_tv == 1 and customer.streaming_movies == 1)
    charge_per_svc = monthly / total_services if total_services > 0 else monthly
    is_new = int(tenure <= 6)
    gender_enc = int((customer.gender or "Male").lower() == "male")

    data = {
        "internet_service": customer.internet_service,
        "contract": customer.contract,
        "payment_method": customer.payment_method,
        "senior_citizen": customer.senior_citizen,
        "partner": customer.partner,
        "dependents": customer.dependents,
        "tenure": tenure,
        "phone_service": customer.phone_service,
        "multiple_lines": customer.multiple_lines,
        "online_security": customer.online_security,
        "online_backup": customer.online_backup,
        "device_protection": customer.device_protection,
        "tech_support": customer.tech_support,
        "streaming_tv": customer.streaming_tv,
        "streaming_movies": customer.streaming_movies,
        "paperless_billing": customer.paperless_billing,
        "monthly_charges": monthly,
        "total_charges": total,
        "daily_charges": daily,
        "tenure_group": tenure_group,
        "avg_monthly_charge": avg_monthly,
        "total_services": total_services,
        "has_premium_support": has_premium,
        "has_streaming_bundle": has_streaming,
        "charge_per_service": charge_per_svc,
        "is_new_customer": is_new,
        "gender_encoded": gender_enc,
    }

    row = pd.DataFrame([data])

    # Ensure categorical types match training
    for col in CAT_FEATURES:
        if col in row.columns:
            row[col] = row[col].astype("category")

    # Select only the features the model expects, in correct order
    return row[FEATURES_LIST]


def _count_services(customer: CustomerInput) -> int:
    return sum([
        customer.phone_service, customer.multiple_lines,
        customer.online_security, customer.online_backup,
        customer.device_protection, customer.tech_support,
        customer.streaming_tv, customer.streaming_movies,
    ])


def _classify_risk(probability: float) -> dict:
    """Map probability to risk segment."""
    if RISK_SEGMENTS:
        for seg_name in ["low_risk", "medium_risk", "high_risk"]:
            seg = RISK_SEGMENTS.get(seg_name, {})
            if probability <= seg.get("max_probability", 1.0):
                return {
                    "label": seg.get("label", "UNKNOWN"),
                    "color": seg.get("color", "gray"),
                    "action": seg.get("action", "Review"),
                }

    # Fallback
    if probability < 0.30:
        return {"label": "LOW_RISK", "color": "green", "action": "Standard engagement"}
    elif probability < 0.60:
        return {"label": "MEDIUM_RISK", "color": "yellow", "action": "Proactive outreach"}
    else:
        return {"label": "HIGH_RISK", "color": "red", "action": "Urgent retention offer"}
