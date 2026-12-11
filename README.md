# Diabetes Risk MLOps

Projet de fin de semestre : prédiction du risque de diabète à partir de 8 mesures cliniques, avec un pipeline MLOps complet.

**Outil pédagogique, pas un dispositif médical. Les données sont synthétiques (patients fictifs).**

## Ce que fait le projet

| Brique | Outil |
|---|---|
| Pipeline reproductible (données, validation, entraînement) | DVC (`dvc.yaml`, `params.yaml`) |
| Porte de qualité sur le rappel (>= 0,70) | `src/train.py` |
| API de prédiction + page web | FastAPI (`/predict`, `/health`, `/docs`) |
| Tests automatiques | pytest (9 tests) |
| CI à chaque push et chaque PR | GitHub Actions |
| Conteneurisation avec healthcheck | Docker |
| Publication de l'image à chaque tag | ghcr.io |
| Détection de dérive | test de Kolmogorov-Smirnov (`src/drift.py`) |
| Versions et retour arrière | tags `v1.0.0`, `v1.1.0` + DVC |

## Démarrage rapide

```bash
git clone https://github.com/SplatBurger/diabetes-risk-mlops.git
cd diabetes-risk-mlops
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
dvc repro
pytest -q
uvicorn src.api:app --port 8000
```

Page web : http://localhost:8000 · Documentation API : http://localhost:8000/docs

## Docker

```bash
docker build -t diabetes-risk .
docker run -d -p 8000:8000 diabetes-risk
```

## Workflow Git

Branches `feature/*` vers `develop` par Pull Request (CI verte obligatoire), puis PR `develop` vers `main` et tag `vX.Y.Z` qui publie l'image.

## Versions

| Tag | Rappel | Accuracy |
|---|---|---|
| v1.0.0 | 0,7088 | 0,7225 |
| v1.1.0 (réentraînement sur nouvelles données) | 0,7297 | 0,7400 |

Comparer deux versions : `dvc metrics diff v1.0.0`
