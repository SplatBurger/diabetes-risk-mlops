"""Entraînement : régression logistique + porte de qualité sur le RAPPEL."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "bmi", "glucose", "blood_pressure", "insulin",
            "skin_thickness", "pregnancies", "family_history"]


def main() -> int:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    tp, qp = params["train"], params["quality"]

    df = pd.read_csv("data/raw.csv")
    X, y = df[FEATURES], df["risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=tp["test_size"], random_state=tp["random_state"], stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=tp["C"], max_iter=tp["max_iter"],
                                   class_weight="balanced")),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
    }
    print("Métriques :", metrics)

    Path("models").mkdir(exist_ok=True)
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if metrics["recall"] < qp["min_recall"] or metrics["accuracy"] < qp["min_accuracy"]:
        print(f"PORTE DE QUALITÉ : modèle rejeté (rappel min {qp['min_recall']}, "
              f"accuracy min {qp['min_accuracy']})")
        return 1

    joblib.dump({"model": model, "features": FEATURES, "metrics": metrics},
                "models/model.joblib")
    print("Porte de qualité OK : modèle sauvegardé dans models/model.joblib")
    return 0


if __name__ == "__main__":
    sys.exit(main())
