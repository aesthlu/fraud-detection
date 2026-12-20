import json
import os
from pathlib import Path

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found at {path}")

    df = pd.read_csv(path)

    return df


def basic_data_checks(df: pd.DataFrame):
    print("=== SHAPE ===")
    print(df.shape)

    print("\n=== FRAUD RATIO ===")
    print(df["Class"].value_counts(normalize=True))

    print("\n=== GENERAL STATS ===")
    print(df.describe())

    print("\n=== TIME RANGE ===")
    print(df["Time"].min(), "→", df["Time"].max())


def temporal_split(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    """Découpe en train / validation / test selon le temps (pas de mélange aléatoire).

    Un split aléatoire laisserait le modèle « voir le futur » : en production,
    on prédit toujours des transactions postérieures aux données d'entraînement.
    """
    train_end = df["Time"].quantile(train_ratio)
    val_end = df["Time"].quantile(train_ratio + val_ratio)

    train = df[df["Time"] <= train_end]
    val = df[(df["Time"] > train_end) & (df["Time"] <= val_end)]
    test = df[df["Time"] > val_end]

    return train, val, test


def load_gold_splits(gold_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Lit les splits préparés par la couche gold (Spark), avec pandas : pas besoin de Spark ici.

    Retourne train, val, test et le manifeste (bornes, effectifs, empreinte des données).
    """
    manifest_path = Path(gold_path, "_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pas de couche gold dans {gold_path} : lance `fraud-detection ingest`.")
    manifest = json.loads(manifest_path.read_text())

    splits = []
    for name in ("train", "val", "test"):
        df = pd.read_parquet(gold_path, filters=[("split", "==", name)]).drop(columns="split")
        # Parquet ne garantit pas l'ordre des lignes : on le fixe pour que
        # deux entraînements sur les mêmes données donnent exactement le même modèle.
        df = df.sort_values(list(df.columns), kind="stable").reset_index(drop=True)
        expected = manifest["splits"][name]["rows"]
        if len(df) != expected:
            raise ValueError(f"{name} : {len(df)} lignes lues, {expected} attendues d'après le manifeste")
        splits.append(df)
    return splits[0], splits[1], splits[2], manifest
