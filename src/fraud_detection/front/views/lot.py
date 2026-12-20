import hashlib

import pandas as pd
import streamlit as st

from fraud_detection.front.api_client import ApiError, load_examples, predict_batch
from fraud_detection.front.ui import fail, num, pct, require_api
from fraud_detection.schema import FEATURES, TARGET

MAX_ROWS = 100_000
HIDDEN = {"threshold", "model_version"}  # identiques sur toutes les lignes : affichés sous le tableau

st.title("📄 Analyser un fichier")
require_api()

st.markdown(
    "Déposez un fichier **CSV** avec une ligne par transaction et les colonnes "
    "`Time`, `V1` à `V28`, `Amount`. Les autres colonnes sont conservées ; une colonne `Class` "
    "(0 = légitime, 1 = fraude) permet de comparer le verdict à la réalité."
)

template = pd.DataFrame([{**e["transaction"], TARGET: int(e["is_fraud"])} for e in load_examples()])
st.download_button(
    "Télécharger un fichier d'exemple (8 transactions)",
    template.to_csv(index=False).encode(),
    file_name="exemple_transactions.csv",
    mime="text/csv",
)

uploaded = st.file_uploader("Fichier de transactions", type="csv")
if uploaded is None:
    st.stop()

try:
    df = pd.read_csv(uploaded)
except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as e:
    fail(f"Impossible de lire ce fichier comme un CSV : {e}")

# Vérifications avant d'appeler l'API, pour des messages plus clairs que « erreur 422 ».
if missing := [c for c in FEATURES if c not in df.columns]:
    fail(f"Colonnes manquantes : {', '.join(missing)}")
if df.empty:
    fail("Le fichier ne contient aucune transaction.")
if len(df) > MAX_ROWS:
    fail(f"{num(len(df))} lignes : le maximum est {num(MAX_ROWS)}.")

numeric = df[FEATURES].apply(pd.to_numeric, errors="coerce")
invalid = numeric.isna().any(axis=1) | (numeric["Amount"] < 0) | (numeric["Time"] < 0)
if invalid.any():
    st.error(
        f"{invalid.sum()} ligne(s) invalide(s) (valeur manquante, non numérique, ou montant/temps "
        "négatif). Corrigez-les ou retirez-les, puis redéposez le fichier.",
        icon="⚠️",
    )
    st.dataframe(df[invalid].head(20), width="stretch")  # l'erreur d'abord, puis les lignes en cause
    st.stop()

# Le script tourne à chaque clic : on garde le résultat en mémoire pour ce fichier précis,
# afin de ne pas rappeler l'API quand on change un filtre.
file_key = hashlib.md5(uploaded.getvalue()).hexdigest()
if st.session_state.get("batch_key") != file_key:
    bar = st.progress(0.0, text=f"Analyse de {len(df)} transactions…")
    try:
        predictions = predict_batch(numeric, on_progress=bar.progress)
    except ApiError as e:
        fail(str(e))
    bar.empty()
    st.session_state["batch_key"] = file_key
    st.session_state["batch_result"] = pd.concat([df, predictions], axis=1)

result: pd.DataFrame = st.session_state["batch_result"]
alerts = int(result["is_fraud"].sum())

c1, c2, c3 = st.columns(3)
c1.metric("Transactions analysées", num(len(result)))
c2.metric("Alertes", num(alerts))
c3.metric("Taux d'alerte", pct(alerts / len(result), 2))

has_truth = TARGET in result.columns and result[TARGET].isin([0, 1]).all()
if has_truth:
    truth = result[TARGET] == 1
    tp = int((truth & result["is_fraud"]).sum())
    fn = int((truth & ~result["is_fraud"]).sum())
    fp = int((~truth & result["is_fraud"]).sum())
    with st.container(border=True):
        st.markdown("**Comparaison avec la colonne `Class`**")
        k1, k2, k3 = st.columns(3)
        k1.metric("Fraudes détectées", f"{tp} / {tp + fn}")
        k2.metric("Fraudes manquées", fn)
        k3.metric("Fausses alertes", fp)

only_alerts = st.toggle("Afficher seulement les alertes", value=alerts > 0)
view = result[result["is_fraud"]] if only_alerts else result
view = view.sort_values("fraud_probability", ascending=False)

st.dataframe(
    view,
    width="stretch",
    column_order=[
        "fraud_probability",
        "is_fraud",
        *([TARGET] if has_truth else []),
        "Amount",
        "Time",
        *[
            c
            for c in result.columns
            if c not in {*FEATURES, *HIDDEN, TARGET, "fraud_probability", "is_fraud"}
        ],
        *[f for f in FEATURES if f not in ("Amount", "Time")],
    ],
    column_config={
        "fraud_probability": st.column_config.ProgressColumn(
            "Probabilité", format="percent", min_value=0.0, max_value=1.0
        ),
        "is_fraud": st.column_config.CheckboxColumn("Alerte"),
        TARGET: st.column_config.NumberColumn("Réalité (Class)"),
        "Amount": st.column_config.NumberColumn("Montant (€)", format="%.2f"),
    },
)
st.caption(f"Seuil d'alerte : {pct(result['threshold'].iloc[0])} · modèle v{result['model_version'].iloc[0]}")

st.download_button(
    "Télécharger les résultats (CSV)",
    result.to_csv(index=False).encode(),
    file_name=f"resultats_{uploaded.name}",
    mime="text/csv",
    type="primary",
)
