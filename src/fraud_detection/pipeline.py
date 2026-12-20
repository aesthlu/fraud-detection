import hashlib
import time

import mlflow
from mlflow import MlflowClient
from mlflow.data.pandas_dataset import from_pandas
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from fraud_detection.config import flatten
from fraud_detection.evaluate import business_threshold, compute_metrics, plot_pr_curve
from fraud_detection.ingestion import load_data, load_gold_splits, temporal_split
from fraud_detection.registry import CHAMPION, promote_if_better
from fraud_detection.train import build_model

TRUSTED_TYPES = [
    "fraud_detection.features.FeatureBuilder",
    "imblearn.pipeline.Pipeline",
    "imblearn.combine._smote_enn.SMOTEENN",
    "imblearn.over_sampling._smote.base.SMOTE",
    "imblearn.under_sampling._prototype_selection._edited_nearest_neighbours.EditedNearestNeighbours",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rescore_champion(client, model_name, metric, X_test, y_test, cost_fn, cost_fp) -> float | None:
    """Fait repasser au champion l'examen sur le test actuel, avec son propre seuil.

    Si les données ont changé (nouvelle ingestion, dédoublonnage...), le score enregistré
    du champion vient d'un autre test : le comparer tel quel ne serait pas équitable.
    """
    if not metric.startswith("test_"):
        return None
    try:
        champion = client.get_model_version_by_alias(model_name, CHAMPION)
    except MlflowException:
        return None  # pas encore de champion
    model = mlflow.sklearn.load_model(f"models:/{model_name}@{CHAMPION}")
    threshold = float(champion.tags["threshold"])
    metrics = compute_metrics(y_test, model.predict_proba(X_test)[:, 1], threshold, cost_fn, cost_fp)
    score = metrics[metric.removeprefix("test_")]
    print(f"Champion v{champion.version} réévalué sur ce test : {metric} = {score:.4f}")
    return score


def run_training(cfg: dict) -> str:
    """Entraîne, évalue et enregistre le modèle dans un seul run MLflow. Retourne le run_id."""
    target = cfg["data"]["target"]
    cost_fn, cost_fp = cfg["costs"]["false_negative"], cfg["costs"]["false_positive"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    source = cfg["data"].get("source", "csv")
    if source == "gold":
        train, val, test, manifest = load_gold_splits(cfg["lake"]["gold_path"])
        data_tags = {"data_source": "gold", "data_fingerprint": manifest["fingerprint"]}
    elif source == "csv":
        df = load_data(cfg["data"]["path"])
        train, val, test = temporal_split(df, cfg["split"]["train_ratio"], cfg["split"]["val_ratio"])
        manifest = None
        data_tags = {"data_source": "csv", "data_md5": file_md5(cfg["data"]["path"])}
    else:
        raise ValueError(f"data.source doit valoir 'gold' ou 'csv', pas {source!r}")
    X_train, y_train = train.drop(columns=target), train[target]
    X_val, y_val = val.drop(columns=target), val[target]
    X_test, y_test = test.drop(columns=target), test[target]

    with mlflow.start_run(run_name=f"xgb-{cfg['resampling']}") as run:
        # 1. Traçabilité : config, version des données, tailles des splits
        mlflow.log_params(flatten(cfg))
        mlflow.set_tags(data_tags)
        if manifest is not None:
            mlflow.log_dict(manifest, "gold_manifest.json")
        mlflow.log_input(from_pandas(train, targets=target, name="train"), context="training")
        for name, split in [("train", train), ("val", val), ("test", test)]:
            mlflow.log_metric(f"{name}_rows", len(split))
            mlflow.log_metric(f"{name}_fraud_rate", split[target].mean())

        # 2. Entraînement
        model = build_model(cfg, y_train)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        mlflow.log_metric("fit_seconds", time.perf_counter() - start)

        # 3. Seuil choisi sur la validation, performance mesurée sur le test
        threshold = business_threshold(y_val, model.predict_proba(X_val)[:, 1], cost_fn, cost_fp)
        mlflow.log_metric("threshold", threshold)

        for name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
            probs = model.predict_proba(X)[:, 1]
            metrics = compute_metrics(y, probs, threshold, cost_fn, cost_fp)
            mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})

        mlflow.log_figure(plot_pr_curve(y_test, probs, threshold), "pr_curve.png")

        # 4. Modèle + signature (schéma des entrées) + enregistrement dans le registry
        model_name = cfg["mlflow"]["registered_model_name"]
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(X_test.head(100), model.predict_proba(X_test.head(100))),
            input_example=X_test.head(5),
            registered_model_name=model_name,
            # MLflow sérialise avec skops (format sûr, contrairement à pickle) :
            # on déclare explicitement les classes autorisées au chargement.
            skops_trusted_types=TRUSTED_TYPES,
        )
        client = MlflowClient()
        version = str(info.registered_model_version)
        client.set_model_version_tag(model_name, version, "threshold", f"{threshold:.4f}")

        print(
            f"Run {run.info.run_id} — test AP = {metrics['average_precision']:.4f}, seuil = {threshold:.3f}"
        )

    metric = cfg["mlflow"]["promotion_metric"]
    champion_score = rescore_champion(client, model_name, metric, X_test, y_test, cost_fn, cost_fp)
    promote_if_better(client, model_name, version, metric, cfg["mlflow"]["promotion_mode"], champion_score)
    return run.info.run_id
