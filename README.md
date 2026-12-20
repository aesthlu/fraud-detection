# fraud-detection

[![CI](https://github.com/aesthlu/fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/aesthlu/fraud-detection/actions/workflows/ci.yml)

Détection de fraude sur des transactions par carte bancaire (XGBoost), utilisée comme projet d'apprentissage MLOps.

Choix techniques et architecture : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation

```bash
uv sync
```

## Données

Le dataset n'est pas versionné dans Git (144 Mo). Télécharger `creditcard.csv` depuis
[Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
et le placer dans `data/creditcard.csv`.

## Suivi des expériences

```bash
uv run mlflow ui
```

## Serving (API)

```bash
uv run fraud-detection export                      # copie le champion du registry dans model/
uv run uvicorn fraud_detection.api:app --reload    # API sur http://localhost:8000/docs
```

Avec Docker :

```bash
uv run fraud-detection export
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

| Endpoint | Rôle |
|---|---|
| `GET /health` | Version du modèle chargé et seuil de décision |
| `POST /predict` | Une transaction (`Time`, `V1`…`V28`, `Amount`) → probabilité + décision |
| `POST /predict/batch` | Jusqu'à 1000 transactions |

La décision `is_fraud` applique le seuil métier choisi sur la validation à l'entraînement.

## Front (Streamlit)

Interface pour analyser une transaction ou un fichier CSV. Elle appelle l'API, qui doit tourner :

```bash
MODEL_DIR=model uv run uvicorn fraud_detection.api:app --port 8001   # terminal 1 : l'API
uv run streamlit run src/fraud_detection/front/app.py                 # terminal 2 : http://localhost:8501
```

L'adresse de l'API se règle avec la variable `API_URL` (défaut : `http://localhost:8001`).

## Développement

```bash
uv run pre-commit install      # une fois : vérifications automatiques à chaque commit
uv run pytest                  # tous les tests (~55 s, Java requis pour les tests Spark)
uv run pytest -m "not slow and not spark"   # tests rapides (~7 s)
uv run ruff check . && uv run ruff format --check . && uv run mypy src
```

Les tests n'utilisent pas `data/creditcard.csv` : ils génèrent un petit dataset
synthétique avec les mêmes colonnes (`tests/conftest.py`), ce qui permet de les
lancer en CI sans télécharger les données.
