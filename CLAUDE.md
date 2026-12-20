# fraud-detection

Projet d'apprentissage MLOps (détection de fraude, XGBoost, MLflow, FastAPI, Docker, GitHub Actions).
L'utilisateur apprend : expliquer le *pourquoi* des choix, en français.

## Règle : tenir à jour docs/ARCHITECTURE.md

`docs/ARCHITECTURE.md` est le document de suivi des choix techniques et architecturaux.
À chaque changement qui touche un choix technique ou architectural (outil, dépendance,
format, modèle, features, métrique, règle de promotion, structure, Docker, CI/CD, sécurité…),
dans **le même commit / la même PR** que le changement :

1. mettre à jour la ou les sections concernées (état actuel, pas l'historique) ;
2. ajouter une entrée `Dxx` au journal des décisions (contexte, décision, alternatives,
   conséquences, date absolue, étape) — ne jamais supprimer une entrée : marquer
   *Remplacée par Dxx* ;
3. mettre à jour le tableau des limites connues ;
4. mettre à jour la date « Dernière mise à jour ».

Un changement sans choix technique (faute de frappe, refactor sans effet) n'a pas besoin d'entrée.

## Commandes

```bash
uv sync                                  # installer
uv run fraud-detection train             # entraîner (MLflow : sqlite:///mlflow.db)
uv run fraud-detection export            # exporter le champion dans model/
uv run pytest                            # tests (-m "not slow" pour les rapides)
uv run ruff check . && uv run ruff format --check . && uv run mypy src
./scripts/release_model.sh               # publier le champion en release GitHub (public : demander avant)
```

## Conventions

- Une branche et une PR par changement ; ne pas pousser directement sur `main`.
- Actions GitHub épinglées par SHA de commit, versions publiées depuis au moins 2 semaines.
- Le port 8000 de la machine est occupé par un autre conteneur (`fraud_api`) : tester sur 8001.
