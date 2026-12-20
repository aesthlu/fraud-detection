import argparse


def main() -> None:
    # Options communes à toutes les commandes.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/train.yaml")

    parser = argparse.ArgumentParser(prog="fraud-detection")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", parents=[common], help="CSV → bronze → silver → gold avec Spark")
    sub.add_parser("train", parents=[common], help="Entraîner, évaluer et enregistrer un modèle")
    export = sub.add_parser("export", parents=[common], help="Exporter le modèle champion pour le serving")
    export.add_argument("--output", default="model")
    args = parser.parse_args()

    # Imports à la demande : `train` ne charge pas PySpark, `ingest` ne charge pas XGBoost.
    from fraud_detection.config import load_config

    cfg = load_config(args.config)

    if args.command == "ingest":
        from fraud_detection.lake.run import run_ingest

        run_ingest(cfg)

    elif args.command == "train":
        from fraud_detection.pipeline import run_training

        run_training(cfg)

    elif args.command == "export":
        import mlflow
        from mlflow import MlflowClient

        from fraud_detection.registry import export_champion

        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        metadata = export_champion(MlflowClient(), cfg["mlflow"]["registered_model_name"], args.output)
        print(
            f"Champion v{metadata['model_version']} exporté dans {args.output}/ "
            f"(seuil {metadata['threshold']})"
        )
