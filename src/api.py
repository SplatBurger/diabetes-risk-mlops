"""API FastAPI : prédiction du risque de diabète (données synthétiques, usage pédagogique)."""
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))

app = FastAPI(
    title="Diabetes Risk MLOps API",
    description="Outil pédagogique, pas un dispositif médical. Données synthétiques.",
    version="1.0.0",
)

_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Modèle non disponible")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class Patient(BaseModel):
    age: int = Field(..., ge=0, le=120, examples=[52])
    bmi: float = Field(..., ge=10, le=70, examples=[31.5])
    glucose: float = Field(..., ge=30, le=400, examples=[140])
    blood_pressure: float = Field(..., ge=20, le=200, examples=[75])
    insulin: float = Field(..., ge=0, le=900, examples=[110])
    skin_thickness: float = Field(..., ge=0, le=100, examples=[28])
    pregnancies: int = Field(..., ge=0, le=20, examples=[2])
    family_history: int = Field(..., ge=0, le=1, examples=[1])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/model/info")
def model_info():
    b = get_bundle()
    return {"features": b["features"], "metrics": b["metrics"]}


@app.post("/predict")
def predict(p: Patient):
    b = get_bundle()
    row = pd.DataFrame([p.model_dump()])[b["features"]]
    proba = float(b["model"].predict_proba(row)[0][1])
    return {
        "risk_probability": round(proba, 4),
        "risk_class": "élevé" if proba >= 0.5 else "faible",
        "disclaimer": "Outil pédagogique, pas un dispositif médical.",
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return TEMPLATES.TemplateResponse(request, "index.html")
