"""Couche silver : la donnée propre et typée, une ligne = une transaction valide.

Ce que fait cette couche, à partir de tout bronze :
1. impose un schéma (types attendus) au lieu de deviner ;
2. sépare les lignes invalides et les met en quarantaine, avec la raison du rejet,
   au lieu de les supprimer en silence ;
3. retire les doublons (même transaction ingérée deux fois, ou en double dans la source) ;
4. produit un rapport qualité, et échoue si la qualité est trop mauvaise.

Silver est recalculée entièrement depuis bronze à chaque exécution (overwrite) :
si on corrige une règle, on relance et tout est cohérent.
"""

import json
from functools import reduce
from operator import or_
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from fraud_detection.schema import COLUMNS, FEATURES, TARGET

# Le contrat de la couche silver : nom et type de chaque colonne métier.
SILVER_SCHEMA = StructType(
    [StructField(c, DoubleType(), nullable=False) for c in FEATURES]
    + [StructField(TARGET, IntegerType(), nullable=False)]
)

LINEAGE_COLUMNS = ["_ingestion_id", "_ingested_at", "_source_file"]


class DataQualityError(RuntimeError):
    """Levée quand une règle bloquante échoue : silver n'est pas écrite."""


def _rejection_reason() -> Column:
    """Première règle violée par la ligne, ou NULL si la ligne est valide.

    L'ordre compte : on signale d'abord le problème le plus fondamental.
    """
    missing = reduce(or_, [F.col(c).isNull() for c in COLUMNS])
    unparsable = reduce(or_, [F.col(c).isNotNull() & F.col(f"_typed_{c}").isNull() for c in COLUMNS])
    return (
        F.when(missing, F.lit("valeur manquante"))
        .when(unparsable, F.lit("valeur non numérique"))
        .when(~F.col(f"_typed_{TARGET}").isin(0, 1), F.lit("Class hors de {0, 1}"))
        .when(F.col("_typed_Amount") < 0, F.lit("montant négatif"))
        .when(F.col("_typed_Time") < 0, F.lit("temps négatif"))
    )


def build_silver(
    spark: SparkSession,
    bronze_path: str | Path,
    silver_path: str | Path,
    quarantine_path: str | Path,
    max_rejected_ratio: float = 0.01,
) -> dict:
    bronze = spark.read.parquet(str(bronze_path))

    # Règles bloquantes : sans ces colonnes ou sans données, rien n'a de sens.
    if missing_cols := sorted(set(COLUMNS) - set(bronze.columns)):
        raise DataQualityError(f"Colonnes absentes de bronze : {missing_cols}")
    if bronze.isEmpty():
        raise DataQualityError("Bronze est vide.")

    # 1. Typage. try_cast renvoie NULL au lieu de planter si "abc" ne se convertit pas en nombre :
    #    on peut alors repérer la ligne et la mettre en quarantaine.
    typed = bronze.select(
        *COLUMNS,
        *LINEAGE_COLUMNS,
        *[F.col(f.name).try_cast(f.dataType).alias(f"_typed_{f.name}") for f in SILVER_SCHEMA.fields],
    ).withColumn("_rejection_reason", _rejection_reason())

    typed.cache()  # réutilisé plusieurs fois : on évite de relire et retyper bronze à chaque fois
    try:
        # 2. Quarantaine : les lignes invalides, brutes, avec leur raison. Rien n'est perdu.
        is_rejected = F.col("_rejection_reason").isNotNull()
        rejected = typed.filter(is_rejected).select(*COLUMNS, *LINEAGE_COLUMNS, "_rejection_reason")
        valid = typed.filter(~is_rejected).select(
            *[F.col(f"_typed_{c}").alias(c) for c in COLUMNS], *LINEAGE_COLUMNS
        )

        # 3. Doublons : même contenu métier. On garde la première ingestion (déterministe),
        #    plutôt que dropDuplicates() qui garde une ligne au hasard.
        first_seen = Window.partitionBy(*COLUMNS).orderBy("_ingested_at", "_ingestion_id")
        silver = valid.withColumn("_rank", F.row_number().over(first_seen)).filter("_rank = 1").drop("_rank")

        total = typed.count()
        by_reason = {
            r["_rejection_reason"]: r["count"]
            for r in rejected.groupBy("_rejection_reason").count().collect()
        }
        n_rejected = sum(by_reason.values())
        report: dict = {
            "bronze_rows": total,
            "rejected_rows": n_rejected,
            "rejected_by_reason": by_reason,
            "duplicate_rows_removed": total - n_rejected - silver.count(),
            "rejected_ratio": round(n_rejected / total, 6),
        }

        # On préfère ne rien produire plutôt que des données douteuses.
        if report["rejected_ratio"] > max_rejected_ratio:
            raise DataQualityError(
                f"{report['rejected_ratio']:.2%} de lignes rejetées "
                f"(max {max_rejected_ratio:.2%}) : {by_reason}"
            )

        silver.write.mode("overwrite").parquet(str(silver_path))
        rejected.write.mode("overwrite").parquet(str(quarantine_path))
    finally:
        typed.unpersist()

    stats = (
        spark.read.parquet(str(silver_path))
        .agg(
            F.count("*").alias("rows"),
            F.sum(TARGET).alias("frauds"),
            F.min("Time").alias("time_min"),
            F.max("Time").alias("time_max"),
        )
        .first()
    )
    assert stats is not None
    report |= {
        "silver_rows": stats["rows"],
        "frauds": stats["frauds"],
        "fraud_rate": round(stats["frauds"] / stats["rows"], 6),
        "time_range": [stats["time_min"], stats["time_max"]],
    }
    Path(silver_path, "_quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def check_schema(df: DataFrame) -> None:
    """Vérifie qu'un DataFrame respecte le contrat silver (utile aux couches suivantes)."""
    actual = {f.name: f.dataType for f in df.schema.fields}
    for f in SILVER_SCHEMA.fields:
        if (found := actual.get(f.name)) != f.dataType:
            raise DataQualityError(f"{f.name} : attendu {f.dataType}, trouvé {found}")
