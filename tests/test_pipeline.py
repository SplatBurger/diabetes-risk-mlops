"""Tests : données, validation, modèle et API."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.generate_data import generate
from src.train import FEATURES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    from src.api import app
    return TestClient(app)


def test_generate_shape():
    df = generate(100, 1)
    assert len(df) == 100
    assert list(df.columns) == FEATURES + ["risk"]


def test_generate_reproducible():
    assert generate(50, 7).equals(generate(50, 7))


def test_generate_no_missing():
    assert not generate(200, 3).isnull().any().any()


def test_risk_is_binary():
    assert set(generate(300, 5)["risk"].unique()) <= {0, 1}


def test_model_file_exists():
    assert (ROOT / "models" / "model.joblib").exists()


def test_metrics_pass_quality_gate():
    m = json.loads((ROOT / "models" / "metrics.json").read_text())
    assert m["recall"] >= 0.70
    assert m["accuracy"] >= 0.70


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict(client):
    r = client.post("/predict", json={
        "age": 60, "bmi": 38, "glucose": 190, "blood_pressure": 80,
        "insulin": 150, "skin_thickness": 30, "pregnancies": 3, "family_history": 1})
    assert r.status_code == 200
    assert 0 <= r.json()["risk_probability"] <= 1


def test_predict_validation_error(client):
    r = client.post("/predict", json={"age": -5})
    assert r.status_code == 422
