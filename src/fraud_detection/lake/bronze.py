"""Couche bronze : la donnée brute, telle qu'elle est arrivée, jamais modifiée.

Règles de la couche :
- on garde toutes les colonnes en texte (string) : aucune interprétation des valeurs,
  donc rien ne peut être perdu ou mal converti à cette étape ;
- on ajoute seulement des métadonnées d'ingestion (quand, depuis quel fichier) ;
- on ne fait qu'ajouter (append) : bronze est l'historique de tout ce qui est entré ;
- ingérer deux fois le même fichier ne crée pas de doublon (idempotence).
"""

import hashlib
import uuid
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def already_ingested(spark: SparkSession, bronze_path: Path, source_md5: str) -> bool:
    if not bronze_path.exists():
        return False
    existing = spark.read.parquet(str(bronze_path))
    return existing.filter(F.col("_source_md5") == source_md5).limit(1).count() > 0


def ingest_bronze(spark: SparkSession, source_csv: str | Path, bronze_path: str | Path) -> dict:
    """Ajoute le CSV source à la table bronze. Retourne un petit rapport."""
    source_csv, bronze_path = Path(source_csv), Path(bronze_path)
    source_md5 = file_md5(source_csv)

    if already_ingested(spark, bronze_path, source_md5):
        return {"status": "skipped", "reason": "fichier déjà ingéré", "source_md5": source_md5}

    ingestion_id = uuid.uuid4().hex
    raw: DataFrame = spark.read.csv(str(source_csv), header=True, inferSchema=False)  # tout en string

    bronze = (
        raw.withColumn("_ingestion_id", F.lit(ingestion_id))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_ingestion_date", F.to_date(F.col("_ingested_at")))
        .withColumn("_source_file", F.lit(source_csv.name))
        .withColumn("_source_md5", F.lit(source_md5))
    )
    # Un dossier par jour d'ingestion : on peut relire ou rejouer une journée précise.
    bronze.write.mode("append").partitionBy("_ingestion_date").parquet(str(bronze_path))

    return {
        "status": "ingested",
        "ingestion_id": ingestion_id,
        "source_md5": source_md5,
        "rows": spark.read.parquet(str(bronze_path)).filter(F.col("_ingestion_id") == ingestion_id).count(),
    }
