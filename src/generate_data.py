"""Génère un jeu de patients FICTIFS (données synthétiques, usage pédagogique)."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 81, n)
    bmi = np.clip(rng.normal(30, 6, n), 16, 55)
    glucose = np.clip(rng.normal(120, 30, n), 60, 250)
    blood_pressure = np.clip(rng.normal(72, 12, n), 40, 120)
    insulin = np.clip(rng.normal(100, 50, n), 10, 400)
    skin_thickness = np.clip(rng.normal(25, 8, n), 5, 60)
    pregnancies = rng.integers(0, 10, n)
    family_history = rng.integers(0, 2, n)

    z = -10.5 + 0.05 * glucose + 0.08 * bmi + 0.03 * age + 0.8 * family_history
    proba = 1 / (1 + np.exp(-z))
    risk = (rng.random(n) < proba).astype(int)

    return pd.DataFrame({
        "age": age,
        "bmi": bmi.round(1),
        "glucose": glucose.round(1),
        "blood_pressure": blood_pressure.round(1),
        "insulin": insulin.round(1),
        "skin_thickness": skin_thickness.round(1),
        "pregnancies": pregnancies,
        "family_history": family_history,
        "risk": risk,
    })


if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))["data"]
    df = generate(params["n_samples"], params["seed"])
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/raw.csv", index=False)
    print(f"{len(df)} patients générés, taux de risque = {df['risk'].mean():.2%}")
