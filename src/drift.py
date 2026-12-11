"""Détection de dérive : compare des données récentes aux données d'entraînement."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.generate_data import generate
from src.train import FEATURES

THRESHOLD = 0.05


def main() -> int:
    ref = pd.read_csv("data/raw.csv")
    new = generate(1000, seed=99)
    # Population simulée qui change : plus âgée, glycémie et IMC plus hauts
    new["age"] = (new["age"] + 12).clip(upper=80)
    new["glucose"] = new["glucose"] + 25
    new["bmi"] = new["bmi"] + 3

    drifted = []
    for col in FEATURES:
        p = ks_2samp(ref[col], new[col]).pvalue
        flag = "DÉRIVE" if p < THRESHOLD else "ok"
        print(f"{col:16s} p-value = {p:.4f}  {flag}")
        if p < THRESHOLD:
            drifted.append(col)

    if drifted:
        print(f"\nDérive détectée sur : {', '.join(drifted)} -> réentraînement conseillé")
        return 1
    print("\nAucune dérive détectée")
    return 0


if __name__ == "__main__":
    sys.exit(main())
