import time

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.data.pandas_dataset import from_pandas
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from fraud_detection.config import flatten
from fraud_detection.evaluate import business_threshold, compute_metrics, plot_pr_curve
from fraud_detection.ingestion import file_md5, load_data, load_gold_splits, temporal_split
from fraud_detection.registry import CHAMPION, promote_if_better
from fraud_detection.schema import SPLITS, TARGET
from fraud_detection.train import build_model

# MLflow sérialise avec skops (format sûr, contrairement à pickle) :
# seules ces classes sont autorisées au chargement du modèle.
TRUSTED_TYPES = [
    "fraud_detection.features.FeatureBuilder",
    "imblearn.pipeline.Pipeline",
    "imblearn.combine._smote_enn.SMOTEENN",
    "imblearn.over_sampling._smote.base.SMOTE",
    "imblearn.under_sampling._prototype_selection._edited_nearest_neighbours.EditedNearestNeighbours",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def load_splits(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict, dict | None]:
    """Splits train/val/test, tags décrivant les données, et manifeste gold (ou None)."""
    manifest: dict | None = None
    match source := cfg["data"].get("source", "csv"):
        case "gold":
            train, val, test, manifest = load_gold_splits(cfg["lake"]["gold_path"])
            splits = [train, val, test]
            tags = {"data_source": "gold", "data_fingerprint": manifest["fingerprint"]}
        case "csv":
            df = load_data(cfg["data"]["path"])
            splits = list(temporal_split(df, cfg["split"]["train_ratio"], cfg["split"]["val_ratio"]))
            tags = {"data_source": "csv", "data_md5": file_md5(cfg["data"]["path"])}
        case _:
            raise ValueError(f"data.source doit valoir 'gold' ou 'csv', pas {source!r}")
    return dict(zip(SPLITS, splits, strict=True)), tags, manifest


def rescore_champion(
    client: MlflowClient, model_name: str, metric: str, X_test, y_test, cost_fn: float, cost_fp: float
) -> float | None:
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
    probs = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, probs, float(champion.tags["threshold"]), cost_fn, cost_fp)
    score = metrics[metric.removeprefix("test_")]
    print(f"Champion v{champion.version} réévalué sur ce test : {metric} = {score:.4f}")
    return score


def run_training(cfg: dict) -> str:
    """Entraîne, évalue et enregistre le modèle dans un seul run MLflow. Retourne le run_id."""
    cost_fn, cost_fp = cfg["costs"]["false_negative"], cfg["costs"]["false_positive"]
    model_name = cfg["mlflow"]["registered_model_name"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    splits, data_tags, manifest = load_splits(cfg)
    X = {name: df.drop(columns=TARGET) for name, df in splits.items()}
    y = {name: df[TARGET] for name, df in splits.items()}

    with mlflow.start_run(run_name=f"xgb-{cfg['resampling']}") as run:
        # 1. Traçabilité : config, version des données, tailles des splits
        mlflow.log_params(flatten(cfg))
        mlflow.set_tags(data_tags)
        if manifest is not None:
            mlflow.log_dict(manifest, "gold_manifest.json")
        mlflow.log_input(from_pandas(splits["train"], targets=TARGET, name="train"), context="training")
        for name in SPLITS:
            mlflow.log_metrics({f"{name}_rows": len(y[name]), f"{name}_fraud_rate": y[name].mean()})

        # 2. Entraînement
        model = build_model(cfg, y["train"])
        start = time.perf_counter()
        model.fit(X["train"], y["train"])
        mlflow.log_metric("fit_seconds", time.perf_counter() - start)

        # 3. Seuil choisi sur la validation, performance mesurée sur le test
        probs = {name: model.predict_proba(X[name])[:, 1] for name in ("val", "test")}
        threshold = business_threshold(y["val"], probs["val"], cost_fn, cost_fp)
        mlflow.log_metric("threshold", threshold)
        metrics = {
            name: compute_metrics(y[name], p, threshold, cost_fn, cost_fp) for name, p in probs.items()
        }
        mlflow.log_metrics({f"{name}_{k}": v for name, m in metrics.items() for k, v in m.items()})
        mlflow.log_figure(plot_pr_curve(y["test"], probs["test"], threshold), "pr_curve.png")

        # 4. Modèle + signature (schéma des entrées) + enregistrement dans le registry
        sample = X["test"].head(100)
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=infer_signature(sample, model.predict_proba(sample)),
            input_example=sample.head(5),
            registered_model_name=model_name,
            skops_trusted_types=TRUSTED_TYPES,
        )
        client = MlflowClient()
        version = str(info.registered_model_version)
        client.set_model_version_tag(model_name, version, "threshold", f"{threshold:.4f}")
        print(
            f"Run {run.info.run_id} — test AP = {metrics['test']['average_precision']:.4f}, "
            f"seuil = {threshold:.3f}"
        )

    metric = cfg["mlflow"]["promotion_metric"]
    champion_score = rescore_champion(client, model_name, metric, X["test"], y["test"], cost_fn, cost_fp)
    promote_if_better(client, model_name, version, metric, cfg["mlflow"]["promotion_mode"], champion_score)
    return run.info.run_id
