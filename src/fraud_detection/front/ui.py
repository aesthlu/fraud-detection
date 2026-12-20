"""Éléments d'interface partagés par les pages."""

import streamlit as st

from fraud_detection.front.api_client import ApiError, get_health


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


def hour_of(time_seconds: float) -> str:
    """Heure de la journée de la transaction, comme la feature `hour` du modèle."""
    seconds = int(time_seconds) % 86400
    return f"{seconds // 3600:02d} h {seconds % 3600 // 60:02d}"


def require_api() -> dict:
    """Arrête la page avec un message clair si l'API ne répond pas."""
    health = cached_health()
    if health is None:
        st.error(
            "L'API de scoring ne répond pas, l'analyse est impossible pour le moment.\n\n"
            "Lance-la dans un terminal :\n\n"
            "`MODEL_DIR=model uv run uvicorn fraud_detection.api:app --port 8001`",
            icon="🔌",
        )
        st.stop()
    return health
