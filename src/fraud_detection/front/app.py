"""Front Streamlit de la détection de fraude.

Lancer (l'API doit tourner sur le port 8001) :
    uv run streamlit run src/fraud_detection/front/app.py
"""

from pathlib import Path

import streamlit as st

from fraud_detection.front.api_client import API_URL
from fraud_detection.front.ui import cached_health

st.set_page_config(page_title="Détection de fraude", page_icon="🛡️", layout="wide")

VIEWS = Path(__file__).with_name("views")


pages = st.navigation(
    [
        st.Page(VIEWS / "accueil.py", title="Accueil", icon="🏠", default=True),
        st.Page(VIEWS / "transaction.py", title="Analyser une transaction", icon="🔎"),
        st.Page(VIEWS / "lot.py", title="Analyser un fichier", icon="📄"),
    ]
)

with st.sidebar:
    health = cached_health()
    if health:
        st.success(f"API connectée · modèle v{health['model_version']}", icon="🟢")
    else:
        st.error("API injoignable", icon="🔴")
        st.caption(f"Adresse : `{API_URL}`")
    if st.button("Revérifier la connexion", width="stretch"):
        cached_health.clear()
        st.rerun()

pages.run()
