"""Contrôle de qualité des données : le pipeline s'arrête si elles sont invalides."""
import json
import sys

import pandas as pd

EXPECTED = ["age", "bmi", "glucose", "blood_pressure", "insulin",
            "skin_thickness", "pregnancies", "family_history", "risk"]
RANGES = {
    "age": (0, 120), "bmi": (10, 70), "glucose": (30, 400),
    "blood_pressure": (20, 200), "insulin": (0, 900),
    "skin_thickness": (0, 100), "pregnancies": (0, 20),
    "family_history": (0, 1), "risk": (0, 1),
}


def main() -> int:
    df = pd.read_csv("data/raw.csv")
    errors = []

    if list(df.columns) != EXPECTED:
        errors.append(f"colonnes inattendues : {list(df.columns)}")
    else:
        if df.isnull().any().any():
            errors.append("valeurs manquantes détectées")
        for col, (lo, hi) in RANGES.items():
            if not df[col].between(lo, hi).all():
                errors.append(f"{col} hors de [{lo}, {hi}]")
        rate = df["risk"].mean()
        if not 0.10 <= rate <= 0.90:
            errors.append(f"classes trop déséquilibrées (taux = {rate:.2f})")

    report = {"rows": int(len(df)), "ok": not errors, "errors": errors}
    with open("data/validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if errors:
        print("VALIDATION ÉCHOUÉE :", *errors, sep="\n - ")
        return 1
    print(f"Validation OK : {len(df)} lignes, aucune erreur")
    return 0


if __name__ == "__main__":
    sys.exit(main())
