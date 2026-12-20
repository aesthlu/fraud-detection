import hashlib
import json
from pathlib import Path

import pandas as pd

from fraud_detection.schema import SPLITS


def file_md5(path: str | Path) -> str:
    """Empreinte d'un fichier, lue par blocs d'1 Mo (pas de chargement complet en mémoire)."""
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)  # FileNotFoundError si le fichier est absent


def temporal_split(
    df: pd.DataFrame, train_ratio: float, val_ratio: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe en train / validation / test selon le temps (pas de mélange aléatoire).

    Un split aléatoire laisserait le modèle « voir le futur » : en production,
    on prédit toujours des transactions postérieures aux données d'entraînement.
    """
    train_end, val_end = df["Time"].quantile([train_ratio, train_ratio + val_ratio])
    return (
        df[df["Time"] <= train_end],
        df[(df["Time"] > train_end) & (df["Time"] <= val_end)],
        df[df["Time"] > val_end],
    )


def load_gold_splits(gold_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Lit les splits préparés par la couche gold (Spark), avec pandas : pas besoin de Spark ici.

    Retourne train, val, test et le manifeste (bornes, effectifs, empreinte des données).
    """
    manifest_path = Path(gold_path, "_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pas de couche gold dans {gold_path} : lance `fraud-detection ingest`.")
    manifest = json.loads(manifest_path.read_text())

    def read(name: str) -> pd.DataFrame:
        df = pd.read_parquet(gold_path, filters=[("split", "==", name)]).drop(columns="split")
        # Parquet ne garantit pas l'ordre des lignes : on le fixe pour que
        # deux entraînements sur les mêmes données donnent exactement le même modèle.
        df = df.sort_values(list(df.columns), kind="stable", ignore_index=True)
        if len(df) != (expected := manifest["splits"][name]["rows"]):
            raise ValueError(f"{name} : {len(df)} lignes lues, {expected} attendues d'après le manifeste")
        return df

    train, val, test = (read(name) for name in SPLITS)
    return train, val, test, manifest
