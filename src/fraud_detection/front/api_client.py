"""Client HTTP de l'API de scoring : le front ne charge jamais le modèle lui-même.

Toute la logique de décision (modèle + seuil) reste dans l'API ; ce module ne fait que
l'appeler et traduire ses erreurs en messages compréhensibles.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8001").rstrip("/")
TIMEOUT_SECONDS = 10
BATCH_SIZE = 1000  # maximum accepté par /predict/batch

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
EXAMPLES_PATH = Path(__file__).with_name("examples.json")


class ApiError(RuntimeError):
    """L'API est injoignable ou a refusé la requête. Le message est destiné à l'utilisateur."""


def _request(method: str, path: str, **kwargs) -> dict:
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.ConnectionError as e:
        raise ApiError(f"L'API ne répond pas à l'adresse {API_URL}. Est-elle lancée ?") from e
    except requests.Timeout as e:
        raise ApiError(f"L'API n'a pas répondu en {TIMEOUT_SECONDS} s.") from e
    except requests.RequestException as e:
        raise ApiError(f"Erreur réseau : {e}") from e

    if response.status_code == 422:
        # Pydantic décrit chaque champ refusé : on garde les noms de champs.
        details = response.json().get("detail", [])
        fields = sorted({str(d["loc"][-1]) for d in details if d.get("loc")})
        raise ApiError(f"Données refusées par l'API. Champs en cause : {', '.join(fields) or '?'}")
    if response.status_code == 503:
        raise ApiError("L'API est lancée mais le modèle n'est pas chargé.")
    if not response.ok:
        raise ApiError(f"L'API a répondu {response.status_code} : {response.text[:200]}")
    return response.json()


def get_health() -> dict:
    return _request("GET", "/health")


def predict(transaction: dict) -> dict:
    return _request("POST", "/predict", json=transaction)


def predict_batch(
    transactions: pd.DataFrame, on_progress: Callable[[float], Any] | None = None
) -> pd.DataFrame:
    """Score un DataFrame de transactions, par paquets de BATCH_SIZE. Une ligne par transaction."""
    results = []
    for start in range(0, len(transactions), BATCH_SIZE):
        chunk = transactions.iloc[start : start + BATCH_SIZE][FEATURES]
        body = {"transactions": json.loads(chunk.to_json(orient="records"))}
        results.extend(_request("POST", "/predict/batch", json=body)["predictions"])
        if on_progress:
            on_progress(min(1.0, (start + BATCH_SIZE) / len(transactions)))
    return pd.DataFrame(results, index=transactions.index)


def load_examples() -> list[dict]:
    """Transactions réelles tirées du jeu de test (gold), pour essayer l'outil sans rien saisir."""
    return json.loads(EXAMPLES_PATH.read_text())
