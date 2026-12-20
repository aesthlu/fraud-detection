import pandas as pd
import streamlit as st

from fraud_detection.front.api_client import FEATURES, ApiError, load_examples, predict
from fraud_detection.front.ui import hour_of, pct, require_api

st.title("🔎 Analyser une transaction")
require_api()

EXAMPLES = {e["label"]: e for e in load_examples()}
MANUAL = "Saisie manuelle (tout à zéro)"
V_COLUMNS = [f for f in FEATURES if f.startswith("V")]

# Les champs du formulaire gardent leur valeur dans st.session_state (clé "f_<colonne>").
# Choisir un exemple réécrit ces valeurs, puis Streamlit réaffiche le formulaire rempli.
if "f_Time" not in st.session_state:
    for f in FEATURES:
        st.session_state[f"f_{f}"] = 0.0


def fill_from_example() -> None:
    choice = st.session_state["example"]
    values = EXAMPLES[choice]["transaction"] if choice in EXAMPLES else dict.fromkeys(FEATURES, 0.0)
    for f in FEATURES:
        st.session_state[f"f_{f}"] = float(values[f])
    st.session_state.pop("last_result", None)


st.selectbox(
    "Partir d'un exemple réel du jeu de test",
    [MANUAL, *EXAMPLES],
    index=None,
    placeholder="Choisir un exemple…",
    key="example",
    on_change=fill_from_example,
    help="Transactions réelles dont on connaît la vraie nature : utile pour voir le modèle se tromper.",
)

with st.form("transaction"):
    c1, c2, c3 = st.columns(3)
    c1.number_input("Montant (€)", min_value=0.0, step=1.0, format="%.2f", key="f_Amount")
    c2.number_input(
        "Time (secondes)",
        min_value=0.0,
        step=60.0,
        format="%.0f",
        key="f_Time",
        help="Secondes écoulées depuis la première transaction du jeu de données.",
    )
    c3.text_input("Heure de la journée", hour_of(st.session_state["f_Time"]), disabled=True)

    with st.expander("Composantes anonymisées V1 à V28", expanded=False):
        st.caption("Issues d'une ACP : remplies automatiquement quand vous choisissez un exemple.")
        cols = st.columns(4)
        for i, f in enumerate(V_COLUMNS):
            cols[i % 4].number_input(f, format="%.4f", key=f"f_{f}")

    submitted = st.form_submit_button("Analyser", type="primary", width="stretch")

if submitted:
    transaction = {f: st.session_state[f"f_{f}"] for f in FEATURES}
    try:
        with st.spinner("Analyse en cours…"):
            result = predict(transaction)
    except ApiError as e:
        st.error(str(e), icon="⚠️")
        st.stop()
    st.session_state["last_result"] = result
    example = EXAMPLES.get(st.session_state.get("example") or "")
    st.session_state.setdefault("history", []).insert(
        0,
        {
            "Transaction": st.session_state.get("example") or "Saisie manuelle",
            "Montant (€)": transaction["Amount"],
            "Heure": hour_of(transaction["Time"]),
            "Probabilité": result["fraud_probability"],
            "Verdict": "🚨 Fraude suspectée" if result["is_fraud"] else "✅ Normale",
            "Réalité": ("Fraude" if example["is_fraud"] else "Légitime") if example else "—",
            "Modèle": f"v{result['model_version']}",
        },
    )

last = st.session_state.get("last_result")
if last:
    proba, threshold = last["fraud_probability"], last["threshold"]
    with st.container(border=True):
        if last["is_fraud"]:
            st.error("### 🚨 Fraude suspectée\nCette transaction dépasse le seuil d'alerte.", icon=None)
        else:
            st.success("### ✅ Transaction normale\nCette transaction reste sous le seuil d'alerte.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilité de fraude", pct(proba, 2))
        m2.metric("Seuil d'alerte", pct(threshold))
        m3.metric(
            "Rapport au seuil",
            f"× {proba / threshold:.1f}".replace(".", ","),
            help="Probabilité divisée par le seuil : au-delà de × 1, la transaction est signalée.",
        )
        # Barre : le seuil est tout petit (1,5 %), on affiche donc la position relative au seuil,
        # plafonnée à 2 × seuil pour que la barre reste lisible.
        st.progress(min(proba / (2 * threshold), 1.0), text="Position par rapport au seuil (milieu = seuil)")

        shown = EXAMPLES.get(st.session_state.get("example") or "")
        if shown:
            truth = "une fraude" if shown["is_fraud"] else "légitime"
            right = shown["is_fraud"] == last["is_fraud"]
            msg = f"En réalité, cette transaction était **{truth}** : le modèle "
            msg += "a vu juste." if right else "s'est trompé."
            (st.info if right else st.warning)(msg, icon="🎯" if right else "🤔")
        st.caption(f"Verdict rendu par le modèle v{last['model_version']} via l'API.")

history = st.session_state.get("history", [])
if history:
    st.divider()
    h1, h2 = st.columns([4, 1])
    h1.subheader(f"Historique de la session ({len(history)})")
    if h2.button("Effacer", width="stretch"):
        st.session_state["history"] = []
        st.rerun()
    st.dataframe(
        pd.DataFrame(history),
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilité": st.column_config.NumberColumn(format="percent"),
            "Montant (€)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
