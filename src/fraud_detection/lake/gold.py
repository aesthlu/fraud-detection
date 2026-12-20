"""Couche gold : la donnée prête pour un usage précis, ici l'entraînement du modèle de fraude.

Gold ne nettoie plus rien (c'est le rôle de silver) : elle met en forme pour le ML.
- découpage temporel train / val / test, mêmes règles que `ingestion.temporal_split` ;
- un dossier Parquet par split (`split=train/`, ...) : l'entraînement lit seulement ce qu'il lui faut ;
- un manifeste qui décrit la version exacte des données (bornes, effectifs, empreinte).
"""

import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from fraud_detection.lake.silver import BUSINESS_COLUMNS, TARGET, check_schema

SPLITS = ("train", "val", "test")


def temporal_cutoffs(df: DataFrame, train_ratio: float, val_ratio: float) -> tuple[float, float]:
    """Bornes de temps du découpage.

    `percentile` est exact et interpole comme pandas.quantile : on retrouve les mêmes bornes.
    `percentile_approx` serait plus rapide sur des milliards de lignes, mais approché.
    """
    row = df.agg(
        F.percentile("Time", train_ratio).alias("train_end"),
        F.percentile("Time", train_ratio + val_ratio).alias("val_end"),
    ).first()
    assert row is not None
    return float(row["train_end"]), float(row["val_end"])


def fingerprint(df: DataFrame) -> str:
    """Empreinte du contenu, indépendante de l'ordre des lignes.

    Chaque ligne est hachée (xxhash64), puis on additionne : deux jeux de données
    identiques donnent la même empreinte, même écrits dans un autre ordre ou découpage.
    """
    row = df.agg(F.sum(F.xxhash64(*BUSINESS_COLUMNS).cast("decimal(38,0)")).alias("h"), F.count("*")).first()
    assert row is not None
    return f"{int(row[0]) % (1 << 64):016x}-{row[1]}"


def build_gold(
    spark: SparkSession,
    silver_path: str | Path,
    gold_path: str | Path,
    train_ratio: float,
    val_ratio: float,
) -> dict:
    silver = spark.read.parquet(str(silver_path))
    check_schema(silver)  # contrat : gold ne démarre que sur une silver conforme

    train_end, val_end = temporal_cutoffs(silver, train_ratio, val_ratio)

    gold = silver.select(*BUSINESS_COLUMNS).withColumn(
        "split",
        F.when(F.col("Time") <= train_end, "train").when(F.col("Time") <= val_end, "val").otherwise("test"),
    )
    gold.write.mode("overwrite").partitionBy("split").parquet(str(gold_path))

    written = spark.read.parquet(str(gold_path))
    counts = {
        r["split"]: {"rows": r["rows"], "frauds": r["frauds"]}
        for r in written.groupBy("split")
        .agg(F.count("*").alias("rows"), F.sum(TARGET).alias("frauds"))
        .collect()
    }
    manifest = {
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "cutoffs": {"train_end": train_end, "val_end": val_end},
        "splits": {s: counts.get(s, {"rows": 0, "frauds": 0}) for s in SPLITS},
        "fingerprint": fingerprint(written),
    }
    silver_report = Path(silver_path, "_quality_report.json")
    if silver_report.exists():
        manifest["silver_quality"] = json.loads(silver_report.read_text())
    Path(gold_path, "_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest
