"""Tests des couches médaillon (bronze → silver → gold) sur des données synthétiques.

Une seule session Spark pour tout le fichier : la démarrer coûte quelques secondes.
"""

import json

import pandas as pd
import pytest
from conftest import make_transactions

from fraud_detection.ingestion import load_gold_splits, temporal_split

pyspark = pytest.importorskip("pyspark")

from fraud_detection.lake.bronze import ingest_bronze  # noqa: E402
from fraud_detection.lake.gold import build_gold, fingerprint  # noqa: E402
from fraud_detection.lake.run import ensure_java  # noqa: E402
from fraud_detection.lake.silver import DataQualityError, build_silver  # noqa: E402

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark():
    try:
        ensure_java()
    except RuntimeError as e:
        pytest.skip(str(e))
    from fraud_detection.lake.spark import get_spark

    session = get_spark("fraud-detection-tests")
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def lake(tmp_path):
    """Chemins d'un lake isolé dans un dossier temporaire."""
    return {name: tmp_path / name for name in ("bronze", "silver", "quarantine", "gold")}


def write_csv(df: pd.DataFrame, path) -> str:
    df.to_csv(path, index=False)
    return str(path)


def corrupted_transactions() -> pd.DataFrame:
    """1000 transactions, dont 4 invalides (une par règle) et 1 doublon."""
    df = make_transactions(n_rows=1000).astype(object)
    df.loc[0, "Amount"] = -50
    df.loc[1, "Class"] = 2
    df.loc[2, "V3"] = "abc"
    df.loc[3, "V7"] = None
    df.loc[5] = df.loc[4]
    return df


# --- bronze -----------------------------------------------------------------


def test_bronze_keeps_raw_strings_and_lineage(spark, lake, tmp_path):
    csv = write_csv(make_transactions(n_rows=200), tmp_path / "src.csv")

    report = ingest_bronze(spark, csv, lake["bronze"])

    assert report["status"] == "ingested"
    assert report["rows"] == 200
    bronze = spark.read.parquet(str(lake["bronze"]))
    types = dict(bronze.dtypes)
    assert types["Amount"] == "string" and types["Class"] == "string"
    for col in ("_ingestion_id", "_ingested_at", "_source_file", "_source_md5", "_ingestion_date"):
        assert col in types


def test_bronze_is_idempotent(spark, lake, tmp_path):
    csv = write_csv(make_transactions(n_rows=200), tmp_path / "src.csv")

    ingest_bronze(spark, csv, lake["bronze"])
    second = ingest_bronze(spark, csv, lake["bronze"])

    assert second["status"] == "skipped"
    assert spark.read.parquet(str(lake["bronze"])).count() == 200


# --- silver -----------------------------------------------------------------


def test_silver_quarantines_each_invalid_row_with_its_reason(spark, lake, tmp_path):
    ingest_bronze(spark, write_csv(corrupted_transactions(), tmp_path / "bad.csv"), lake["bronze"])

    report = build_silver(spark, lake["bronze"], lake["silver"], lake["quarantine"])

    assert report["rejected_by_reason"] == {
        "montant négatif": 1,
        "Class hors de {0, 1}": 1,
        "valeur non numérique": 1,
        "valeur manquante": 1,
    }
    assert report["duplicate_rows_removed"] == 1
    assert report["silver_rows"] == 1000 - 4 - 1
    assert spark.read.parquet(str(lake["quarantine"])).count() == 4
    silver_types = dict(spark.read.parquet(str(lake["silver"])).dtypes)
    assert silver_types["Amount"] == "double" and silver_types["Class"] == "int"


def test_silver_deduplicates_across_ingestions(spark, lake, tmp_path):
    df = make_transactions(n_rows=201)
    # b.csv recouvre a.csv (200 lignes communes) avec une ligne de plus : fichier différent,
    # donc bronze l'accepte, et silver doit retirer les 200 lignes vues deux fois.
    ingest_bronze(spark, write_csv(df.iloc[:200], tmp_path / "a.csv"), lake["bronze"])
    ingest_bronze(spark, write_csv(df, tmp_path / "b.csv"), lake["bronze"])

    report = build_silver(spark, lake["bronze"], lake["silver"], lake["quarantine"])

    assert report["bronze_rows"] == 401
    assert report["duplicate_rows_removed"] == 200
    assert report["silver_rows"] == 201
    sources = spark.read.parquet(str(lake["silver"])).groupBy("_source_file").count().collect()
    # La première ingestion est gardée : seule la ligne nouvelle vient de b.csv.
    assert {r["_source_file"]: r["count"] for r in sources} == {"a.csv": 200, "b.csv": 1}


def test_bronze_skips_same_content_under_another_name(spark, lake, tmp_path):
    df = make_transactions(n_rows=50)
    ingest_bronze(spark, write_csv(df, tmp_path / "a.csv"), lake["bronze"])

    # L'idempotence repose sur le contenu (MD5), pas sur le nom du fichier.
    assert ingest_bronze(spark, write_csv(df, tmp_path / "copie.csv"), lake["bronze"])["status"] == "skipped"


def test_silver_fails_and_writes_nothing_above_rejection_threshold(spark, lake, tmp_path):
    ingest_bronze(spark, write_csv(corrupted_transactions(), tmp_path / "bad.csv"), lake["bronze"])

    with pytest.raises(DataQualityError, match="lignes rejetées"):
        build_silver(spark, lake["bronze"], lake["silver"], lake["quarantine"], max_rejected_ratio=0.001)
    assert not lake["silver"].exists()


def test_silver_fails_when_a_column_is_missing(spark, lake, tmp_path):
    df = make_transactions(n_rows=50).drop(columns="V12")
    ingest_bronze(spark, write_csv(df, tmp_path / "src.csv"), lake["bronze"])

    with pytest.raises(DataQualityError, match="V12"):
        build_silver(spark, lake["bronze"], lake["silver"], lake["quarantine"])


# --- gold -------------------------------------------------------------------


@pytest.fixture
def gold(spark, lake, tmp_path):
    df = make_transactions(n_rows=1000)
    ingest_bronze(spark, write_csv(df, tmp_path / "src.csv"), lake["bronze"])
    build_silver(spark, lake["bronze"], lake["silver"], lake["quarantine"])
    manifest = build_gold(spark, lake["silver"], lake["gold"], 0.6, 0.2)
    return df, manifest


def test_gold_split_matches_pandas_temporal_split(gold):
    df, manifest = gold
    train, val, test = temporal_split(df, 0.6, 0.2)

    assert manifest["cutoffs"] == {"train_end": df.Time.quantile(0.6), "val_end": df.Time.quantile(0.8)}
    assert {s: v["rows"] for s, v in manifest["splits"].items()} == {
        "train": len(train),
        "val": len(val),
        "test": len(test),
    }


def test_gold_is_read_back_by_training_without_spark(gold, lake):
    df, manifest = gold

    train, val, test, read_manifest = load_gold_splits(str(lake["gold"]))

    assert read_manifest == json.loads((lake["gold"] / "_manifest.json").read_text())
    assert list(train.columns) == list(df.columns)  # même schéma que le CSV d'origine
    assert len(train) + len(val) + len(test) == len(df)
    assert train.Time.max() < val.Time.min() <= val.Time.max() < test.Time.min()


def test_fingerprint_ignores_row_order_but_not_content(spark, gold, lake):
    from pyspark.sql import functions as F

    data = spark.read.parquet(str(lake["gold"])).drop("split")
    reference = fingerprint(data)

    assert fingerprint(data.orderBy(F.rand(0)).repartition(3)) == reference
    assert fingerprint(data.limit(data.count() - 1)) != reference
