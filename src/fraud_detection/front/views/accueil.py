import streamlit as st

from fraud_detection.front.ui import cached_health, pct

st.title("🛡️ Détection de fraude bancaire")
st.markdown(
    "Cet outil estime, pour chaque transaction par carte, **la probabilité qu'elle soit frauduleuse**, "
    "puis la compare à un **seuil d'alerte**. Au-dessus du seuil, la transaction est signalée."
)

col1, col2 = st.columns(2)
with col1, st.container(border=True):
    st.subheader("🔎 Une transaction")
    st.write("Saisissez une transaction, ou partez d'un exemple réel, et obtenez un verdict immédiat.")
    st.page_link("views/transaction.py", label="Analyser une transaction", icon="➡️")
with col2, st.container(border=True):
    st.subheader("📄 Un fichier")
    st.write("Déposez un CSV de transactions : toutes sont analysées, triées par risque, téléchargeables.")
    st.page_link("views/lot.py", label="Analyser un fichier", icon="➡️")

st.divider()
st.subheader("Le modèle en service")

health = cached_health()
if health is None:
    st.warning("L'API ne répond pas : les informations du modèle sont indisponibles.", icon="🔌")
    st.stop()

metrics = health.get("metrics", {})
c1, c2, c3, c4 = st.columns(4)
c1.metric("Version", f"v{health['model_version']}")
c2.metric(
    "Seuil d'alerte",
    pct(health["threshold"]),
    help="Probabilité à partir de laquelle une transaction est signalée.",
)
if "test_recall" in metrics:
    c3.metric(
        "Fraudes détectées",
        pct(metrics["test_recall"], 0),
        help="Rappel : part des vraies fraudes que le modèle signale, mesurée sur le jeu de test.",
    )
if "test_precision" in metrics:
    c4.metric(
        "Alertes justifiées",
        pct(metrics["test_precision"], 0),
        help="Précision : part des alertes qui sont de vraies fraudes, mesurée sur le jeu de test.",
    )

if "test_recall" in metrics and "test_precision" in metrics:
    recall, precision = metrics["test_recall"], metrics["test_precision"]
    st.info(
        f"**En clair** : sur 100 fraudes, le modèle en signale environ **{recall * 100:.0f}**. "
        f"Sur 100 alertes, environ **{precision * 100:.0f}** sont de vraies fraudes : les autres "
        "sont des clients légitimes à vérifier. Ce compromis est voulu : le seuil est choisi pour "
        "qu'une fraude manquée coûte 100 fois plus cher qu'une fausse alerte.",
        icon="💡",
    )

with st.expander("Comment le modèle décide-t-il ?"):
    st.markdown(
        """
- Le modèle est un **XGBoost** entraîné sur 170 000 transactions européennes de 2013
  (jeu public *Credit Card Fraud Detection*), dont environ 0,2 % de fraudes.
- Les colonnes **V1 à V28** sont des composantes anonymisées (ACP) : elles ne correspondent
  à aucune information lisible comme le commerçant ou le pays.
- `Time` est le nombre de secondes depuis la première transaction du jeu de données ;
  le modèle n'en garde que **l'heure de la journée**.
- Le verdict est rendu par l'**API** : ce front ne fait que l'afficher.
        """
    )
    st.caption(f"Modèle `{health['model_name']}` · run MLflow `{health['run_id']}`")
