"""REST API для получения модельного скора по одной заявке."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from credit_risk.modeling import FEATURES  # noqa: E402


app = FastAPI(title="Учебный сервис кредитного риска", version="1.0")


class CreditApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    revolving_utilization: float = Field(ge=0)
    late_30_59: int = Field(ge=0)
    debt_ratio: float = Field(ge=0)
    monthly_income: float | None = Field(default=None, ge=0)
    open_credit_lines: int = Field(ge=0)
    late_90: int = Field(ge=0)
    real_estate_loans: int = Field(ge=0)
    late_60_89: int = Field(ge=0)
    dependents: int | None = Field(default=None, ge=0)


@lru_cache(maxsize=1)
def load_artifact():
    model_path = ROOT / "artifacts/model.joblib"
    metadata_path = ROOT / "artifacts/model_metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Модель не обучена. Сначала выполните python train.py")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["feature_columns"] != FEATURES:
        raise ValueError("Список признаков не совпадает с версией сервиса")
    return joblib.load(model_path), metadata


@app.get("/health")
def health():
    return {"status": "ok" if (ROOT / "artifacts/model.joblib").is_file() else "model_missing"}


@app.post("/predict")
def predict(application: CreditApplication):
    try:
        model, info = load_artifact()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    features = application.model_dump()
    features["monthly_income_missing"] = int(features["monthly_income"] is None)
    features["dependents_missing"] = int(features["dependents"] is None)
    features["total_late_payments"] = sum(features[key] for key in ("late_30_59", "late_60_89", "late_90"))
    score = float(model.predict_proba(pd.DataFrame([features], columns=FEATURES))[0, 1])
    threshold = float(info["threshold"])
    return {"score": score, "threshold": threshold, "review_required": score >= threshold,
            "model": info["model"]}
