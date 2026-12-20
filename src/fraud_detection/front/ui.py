"""Éléments d'interface partagés par les pages."""

from typing import NoReturn

import streamlit as st

from fraud_detection.front.api_client import ApiError, get_health
from fraud_detection.schema import SECONDS_PER_DAY


@st.cache_data(ttl=10, show_spinner=False)
def cached_health() -> dict | None:
    """État de l'API, revérifié au plus toutes les 10 s (le script tourne à chaque clic)."""
    try:
        return get_health()
    except ApiError:
        return None


def pct(x: float, digits: int = 1) -> str:
    """0.0153 → « 1,5 % » (format français)."""
    return f"{x:.{digits}%}".replace(".", ",").replace("%", " %")


def num(n: int) -> str:
    """12345 → « 12 345 » (séparateur de milliers français)."""
    return f"{n:,}".replace(",", " ")


def hour_of(time_seconds: float) -> str:
    """Heure de la journée de la transaction, comme la feature `hour` du modèle."""
    hours, rest = divmod(int(time_seconds) % SECONDS_PER_DAY, 3600)
    return f"{hours:02d} h {rest // 60:02d}"


def fail(message: str, icon: str = "⚠️") -> NoReturn:
    """Affiche l'erreur et arrête la page ici (st.stop lève une exception interne à Streamlit)."""
    st.error(message, icon=icon)
    st.stop()
    raise AssertionError  # jamais atteint : pour les vérificateurs de types


def require_api() -> dict:
    """Arrête la page avec un message clair si l'API ne répond pas."""
    if (health := cached_health()) is None:
        fail(
            "L'API de scoring ne répond pas, l'analyse est impossible pour le moment.\n\n"
            "Lance-la dans un terminal :\n\n"
            "`MODEL_DIR=model uv run uvicorn fraud_detection.api:app --port 8001`",
            icon="🔌",
        )
    return health
