"""Contrat des données, partagé par l'ingestion, l'entraînement, l'API et le front.

Source unique de vérité : changer une colonne ici la change partout.
Module sans dépendance : le front l'importe sans installer le modèle ni Spark.
"""

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"
COLUMNS = [*FEATURES, TARGET]

SPLITS = ("train", "val", "test")
SECONDS_PER_DAY = 24 * 3600
MAX_BATCH_SIZE = 1000  # transactions maximum par appel à /predict/batch
