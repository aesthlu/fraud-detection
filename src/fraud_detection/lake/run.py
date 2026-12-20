"""Enchaîne les trois couches : CSV → bronze → silver → gold, et trace le tout dans MLflow."""

import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow

HOMEBREW_JAVA = "/opt/homebrew/opt/openjdk@21"


def ensure_java() -> None:
    """Spark a besoin de Java. Si JAVA_HOME n'est pas défini, on essaie le Java de Homebrew.

    Attention : sur macOS, /usr/bin/java existe toujours, mais ce n'est qu'un raccourci qui
    échoue s'il n'y a pas de vrai Java installé. On vérifie donc que `java -version` marche.
    """
    if os.environ.get("JAVA_HOME"):
        return
    if Path(HOMEBREW_JAVA, "bin", "java").exists():
        os.environ["JAVA_HOME"] = HOMEBREW_JAVA
        return
    java = shutil.which("java")
    if java and subprocess.run([java, "-version"], capture_output=True).returncode == 0:
        return
    raise RuntimeError("Java introuvable : installe-le (brew install openjdk@21) ou définis JAVA_HOME.")


@contextmanager
def timed(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Mesure la durée du bloc et la range dans `timings[f"{name}_seconds"]`."""
    start = time.perf_counter()
    yield
    timings[f"{name}_seconds"] = time.perf_counter() - start


def run_ingest(cfg: dict) -> dict:
    # Imports ici : `fraud-detection train` ne doit pas dépendre de PySpark.
    from fraud_detection.lake.bronze import ingest_bronze
    from fraud_detection.lake.gold import build_gold
    from fraud_detection.lake.silver import build_silver
    from fraud_detection.lake.spark import get_spark

    ensure_java()
    lake = cfg["lake"]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(lake["experiment_name"])

    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        with mlflow.start_run(run_name="ingest") as run:
            timings: dict[str, float] = {}
            with timed("bronze", timings):
                bronze = ingest_bronze(spark, cfg["data"]["path"], lake["bronze_path"])
            print(f"🥉 bronze : {bronze['status']} ({bronze.get('rows', 'déjà présent')})")

            with timed("silver", timings):
                silver = build_silver(
                    spark,
                    lake["bronze_path"],
                    lake["silver_path"],
                    lake["quarantine_path"],
                    lake["max_rejected_ratio"],
                )
            print(
                f"🥈 silver : {silver['silver_rows']} lignes, {silver['rejected_rows']} rejetées, "
                f"{silver['duplicate_rows_removed']} doublons retirés"
            )

            with timed("gold", timings):
                gold = build_gold(
                    spark,
                    lake["silver_path"],
                    lake["gold_path"],
                    cfg["split"]["train_ratio"],
                    cfg["split"]["val_ratio"],
                )
            splits = gold["splits"]
            counts = ", ".join(f"{s} {v['rows']}" for s, v in splits.items())
            print(f"🥇 gold : {counts} — empreinte {gold['fingerprint']}")

            mlflow.set_tags(
                {
                    "bronze_status": bronze["status"],
                    "source_md5": bronze["source_md5"],
                    "data_fingerprint": gold["fingerprint"],
                }
            )
            silver_metrics = (
                "bronze_rows",
                "rejected_rows",
                "rejected_ratio",
                "duplicate_rows_removed",
                "silver_rows",
            )
            mlflow.log_metrics(
                timings
                | {k: silver[k] for k in silver_metrics}
                | {"silver_fraud_rate": silver["fraud_rate"]}
                | {f"gold_{s}_rows": v["rows"] for s, v in splits.items()}
            )
            mlflow.log_dict(gold, "gold_manifest.json")
            print(f"Run d'ingestion {run.info.run_id}")
    finally:
        spark.stop()
    return gold
