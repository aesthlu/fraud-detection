# Architecture et choix techniques

Document vivant : il décrit **comment le projet est construit aujourd'hui** et **pourquoi**.
Toute décision technique ou architecturale (nouvel outil, changement de modèle, de format,
de règle, de workflow…) doit y être reportée dans la même PR que le changement :

1. mettre à jour la ou les sections concernées ci-dessous ;
2. ajouter une entrée au [journal des décisions](#journal-des-décisions) ;
3. mettre à jour les [limites connues](#limites-connues-et-dette-technique) si besoin.

Dernière mise à jour : 2026-12-19 — état après l'étape 5 (CD).

---

## 1. Vue d'ensemble

Projet d'apprentissage MLOps : détection de fraude sur des transactions par carte bancaire
(dataset Kaggle *Credit Card Fraud Detection*), avec un modèle XGBoost.

```
           ENTRAÎNEMENT (local)                       LIVRAISON (GitHub)                 SERVING
┌──────────────────────────────────────┐   ┌──────────────────────────────────┐   ┌────────────────┐
│ data/creditcard.csv                  │   │ release GitHub model-vN          │   │ image Docker   │
│   │ fraud-detection train            │   │   (model.tar.gz + métriques)     │   │ ghcr.io/...    │
│   ▼                                  │   │        │                         │   │                │
│ pipeline sklearn ──► run MLflow      │   │ configs/serving.yaml             │   │ API FastAPI    │
│   (features + XGBoost)  (mlflow.db)  │   │   model_release: model-vN        │   │  /health       │
│                     │                │   │        │ merge sur main          │   │  /predict      │
│                     ▼                │   │        ▼                         │   │  /predict/batch│
│ Model Registry : alias @champion ────┼──►│ workflow CD : build → test → push├──►│                │
│   scripts/release_model.sh           │   │                                  │   │                │
└──────────────────────────────────────┘   └──────────────────────────────────┘   └────────────────┘
                     CI (chaque PR / push) : ruff · mypy · pytest
```

Étapes de la feuille de route :

| Étape | Contenu | État |
|---|---|---|
| 0 | Projet installable (uv, imports, dépendances) | ✅ |
| 1 | Pipeline reproductible, MLflow, Model Registry | ✅ |
| 2 | Tests, lint, typage, pre-commit | ✅ |
| 3 | CI GitHub Actions | ✅ |
| 4 | API FastAPI + Docker | ✅ |
| 5 | CD : image publiée sur GHCR | ✅ |
| 6 | Monitoring (prédictions, dérive, Evidently + MLflow) | à faire |
| 7 | Orchestration (ré-entraînement planifié, promotion) | à faire |

## 2. Stack technique

| Domaine | Choix | Version |
|---|---|---|
| Langage | Python | 3.12 (`>=3.12,<3.14`) |
| Gestion d'environnement | uv (`pyproject.toml` + `uv.lock`) | 0.12.22 |
| Modèle | XGBoost (`xgboost` sur macOS, `xgboost-cpu` ailleurs) | 3.4.1 |
| Pipeline ML | scikit-learn + imbalanced-learn (`imblearn.pipeline.Pipeline`) | 1.9.1 / 0.14.2 |
| Suivi d'expériences, registry | MLflow, backend SQLite local | 3.17.2 |
| API | FastAPI + Uvicorn, validation Pydantic | 0.136 / 0.54 |
| Conteneur | Docker, base `python:3.12-slim` | — |
| Registre d'images | GitHub Container Registry (ghcr.io) | — |
| Tests | pytest (+ httpx2 pour le client de test) | 9.1 |
| Qualité | ruff (lint + format), mypy, pre-commit | 0.17 / 2.4 / 4.7 |
| CI/CD | GitHub Actions | — |

## 3. Structure du dépôt

```
configs/
  train.yaml            # tout ce qui influence l'entraînement (enregistré dans chaque run)
  serving.yaml          # release du modèle embarqué dans l'image publiée
src/fraud_detection/
  __init__.py           # CLI : fraud-detection train | export
  config.py             # chargement YAML, aplatissement pour mlflow.log_params
  ingestion.py          # lecture CSV, split temporel train/val/test
  features.py           # FeatureBuilder (transformer sklearn)
  train.py              # construction du pipeline (features → rééchantillonnage → XGBoost)
  evaluate.py           # métriques, coût métier, seuil, courbe PR
  pipeline.py           # orchestration d'un entraînement = un run MLflow
  registry.py           # promotion @champion, export du champion
  api.py                # API de scoring
scripts/release_model.sh  # publie le champion en release GitHub
tests/                  # 31 tests sur données synthétiques
Dockerfile, .dockerignore
.github/workflows/      # ci.yml, cd.yml
```

Non versionnés (`.gitignore`) : `data/`, `mlflow.db`, `mlruns/`, `model/`, `model.tar.gz`.

## 4. Données

- **Source** : `data/creditcard.csv` (284 807 transactions sur 2 jours, 0,17 % de fraudes).
  Colonnes : `Time` (secondes depuis la première transaction), `V1`…`V28` (composantes PCA
  anonymisées), `Amount`, `Class` (cible).
- **Pas dans Git** (144 Mo > limite GitHub de 100 Mo). Récupération manuelle depuis Kaggle.
  Traçabilité : l'empreinte MD5 du fichier est enregistrée dans chaque run (`tag data_md5`),
  et le jeu d'entraînement via `mlflow.log_input`.
- **Split temporel** (`ingestion.temporal_split`) : 60 % les plus anciens → train,
  20 % suivants → validation, 20 % les plus récents → test. Jamais de mélange aléatoire :
  en production, on prédit toujours le futur.

## 5. Features et modèle

- **Features** (`FeatureBuilder`, partie intégrante du pipeline enregistré) :
  - `hour` = heure de la journée dérivée de `Time` ;
  - `Amount_log` = `log1p(Amount)` ;
  - `V1`…`V28` telles quelles ;
  - `Time` et `Amount` bruts sont retirés.
- **Pipeline** : `FeatureBuilder` → (SMOTEENN si `resampling: smoteenn`) → `XGBClassifier`.
- **Déséquilibre des classes** : `resampling: none` + `scale_pos_weight` = ratio négatifs/positifs.
- **Hyperparamètres** : dans `configs/train.yaml` (`n_estimators: 300`, `max_depth: 6`,
  `learning_rate: 0.05`, `subsample`/`colsample_bytree: 0.8`, `random_state: 42`).
- **Seuil de décision** : minimise le **coût métier** sur la validation
  (fraude manquée = 100, fausse alerte = 1 ; grille de 0,001 à 0,99). Il est enregistré
  comme métrique du run et comme tag `threshold` de la version du modèle.

Champion actuel : **v3** — test : coût 1549, AP 0,789, ROC-AUC 0,977, rappel 81 %,
précision 29 %, seuil 0,015.

## 6. Suivi des expériences et Model Registry

- **Backend** : `sqlite:///mlflow.db` (local), artefacts dans `mlruns/`.
- **Un entraînement = un run** (`pipeline.run_training`) qui contient : la config complète
  aplatie, `data_md5`, tailles et taux de fraude des splits, `fit_seconds`, `threshold`,
  métriques `val_*` et `test_*`, la courbe PR, le modèle avec sa signature et un exemple d'entrée.
- **Sérialisation** : skops (format sûr, par défaut dans MLflow 3). Les classes autorisées
  au chargement sont listées dans `pipeline.TRUSTED_TYPES`.
- **Registry** : chaque run crée une version de `fraud-detection`. L'alias **`@champion`**
  désigne le modèle à servir.
- **Promotion** (`registry.promote_if_better`) : la nouvelle version devient champion si
  `test_business_cost` est **strictement inférieur** à celui du champion
  (`promotion_metric` et `promotion_mode: minimize` dans la config).

## 7. Serving

- **Export** (`fraud-detection export`) : copie `models:/fraud-detection@champion` dans `model/`
  avec `metadata.json` (version, run_id, seuil, métriques de test). L'API ne dépend pas de
  MLflow au démarrage : elle charge ce dossier (`MODEL_DIR`).
- **API** (`api.py`) :

  | Endpoint | Rôle |
  |---|---|
  | `GET /health` | métadonnées du modèle chargé (503 si non chargé) |
  | `POST /predict` | une transaction → `fraud_probability`, `is_fraud`, `threshold`, `model_version` |
  | `POST /predict/batch` | 1 à 1000 transactions |

  - Contrat d'entrée = colonnes du dataset sans `Class` (`Time`, `V1`…`V28`, `Amount`),
    validé par Pydantic (`Time ≥ 0`, `Amount ≥ 0`, tous les champs requis) → 422 sinon.
  - Le modèle est chargé une seule fois au démarrage (`lifespan`).
  - La décision applique le seuil métier côté serveur ; chaque réponse porte la version du modèle.

## 8. Conteneurisation

- `Dockerfile` : `python:3.12-slim` + `libgomp1` (requis par XGBoost) + uv.
- Ordre des couches pour le cache : dépendances (`uv sync --no-install-project`) → code → modèle.
- Cache de uv monté pendant le build (`--mount=type=cache`), jamais copié dans l'image.
- Utilisateur non-root (`app`, uid 1000), `HEALTHCHECK` sur `/health`, port 8000.
- `.dockerignore` exclut `data/`, `.venv`, `mlruns/`, `mlflow.db`, `tests/`, `.git`.
- Taille : **1,4 Go** (3,9 Go avant optimisation).

## 9. CI/CD

| Workflow | Déclencheur | Jobs |
|---|---|---|
| `ci.yml` | PR + push sur `main` | **Lint et typage** (ruff check, ruff format --check, mypy) · **Tests** (pytest, rapport JUnit en artefact) |
| `cd.yml` | PR + push sur `main` + manuel | **Image Docker** : télécharge la release de `serving.yaml` → build → test du conteneur → push sur ghcr.io (sur `main` uniquement) |

- `uv sync --locked` : échec si `uv.lock` n'est pas synchronisé avec `pyproject.toml`.
- Actions tierces **épinglées par SHA de commit**, versions publiées depuis au moins 2 semaines.
- Permissions minimales (`contents: read` ; `packages: write` seulement pour le job CD).
- Valeurs dynamiques passées par `env:` aux scripts (pas d'interpolation dans le shell).
- Test du conteneur avant publication : `/health` répond, **la version chargée correspond à
  `serving.yaml`**, `/predict` répond sur l'exemple d'entrée enregistré par MLflow.
- Tags de l'image : `sha-<commit>`, `latest` (main), `model-vN`. Architecture : `linux/amd64`.
- Image **publique** : `docker pull ghcr.io/aesthlu/fraud-detection:model-v3`
  (vérifié sans authentification ; tags publiés : `latest`, `model-v3`, `sha-9974cc5`).
- **Déployer un autre modèle** : `./scripts/release_model.sh` (publie la release `model-vN`
  et met à jour `configs/serving.yaml`), puis PR → merge.
- Flux Git : branche par changement → PR → CI verte → merge sur `main`.

## 10. Qualité et tests

- **31 tests** (`uv run pytest`, ~40 s ; `-m "not slow"` pour les tests unitaires, ~6 s).
- Données **synthétiques** générées dans `tests/conftest.py` (mêmes colonnes que le vrai
  dataset, signal facile) : aucun besoin du CSV, ni en local ni en CI.
- Couverture : features, split temporel (aucune fuite passé/futur), coût et seuil, règles de
  promotion, config, entraînement de bout en bout (`none` et `smoteenn`), reproductibilité,
  rechargement du champion, API (prédictions, seuil, validation des entrées).
- Isolation : chaque test MLflow utilise sa propre base SQLite dans `tmp_path`.
- pre-commit (à chaque commit) : fichiers > 1 Mo bloqués, YAML/TOML valides, ruff, mypy.
  ruff et mypy viennent de l'environnement uv (mêmes versions qu'en CI).

---

## Journal des décisions

Format : **contexte** (le problème), **décision**, **alternatives écartées**, **conséquences**.
Les entrées ne sont jamais supprimées : une décision remplacée est marquée *Remplacée par Dxx*.

### D01 — Python 3.12 au lieu de 3.14 · 2026-10-25 · étape 0
- **Contexte** : le projet ciblait Python 3.14 ; plusieurs bibliothèques ML n'avaient pas
  de wheels fiables pour cette version (risque d'échec en CI).
- **Décision** : `requires-python = ">=3.12,<3.14"`, `.python-version` = 3.12.
- **Conséquences** : installation fiable partout ; à réévaluer quand l'écosystème suivra.

### D02 — uv comme unique gestionnaire de dépendances · 2026-10-25 · étape 0
- **Décision** : `pyproject.toml` + `uv.lock` sont la seule source de vérité ;
  `requirements.txt` (doublon incomplet) supprimé.
- **Conséquences** : versions identiques en local, en CI et dans Docker (`uv sync --locked`).

### D03 — Données et artefacts hors de Git · 2026-10-25 · étape 0
- **Contexte** : `creditcard.csv` fait 144 Mo (> 100 Mo, refusé par GitHub).
- **Décision** : `data/`, `mlflow.db`, `mlruns/`, `model/` dans `.gitignore` ; empreinte MD5
  des données dans chaque run.
- **Alternatives** : DVC (reporté, voir limites).

### D04 — Configuration YAML enregistrée dans chaque run · 2026-10-25 · étape 1
- **Décision** : tout ce qui influence l'entraînement est dans `configs/train.yaml`,
  loggé en entier (`mlflow.log_params(flatten(cfg))`).
- **Conséquences** : n'importe quel run peut être rejoué à l'identique.

### D05 — Split temporel train / validation / test · 2026-10-25 · étape 1
- **Contexte** : le seuil était choisi sur le jeu de test (fuite) et le scaler appris sur
  tout le dataset.
- **Décision** : split temporel 60/20/20 ; seuil choisi sur la validation, performance
  mesurée sur le test.
- **Alternatives** : split aléatoire stratifié (écarté : le modèle verrait le futur).

### D06 — Jeu de features réduit et sans fuite · 2026-10-25 · étape 1
- **Contexte** : `tx_count_last_hour` comptait des lignes et non des secondes ; `Time` brut
  et `day` ne se retrouvent jamais dans le futur.
- **Décision** : garder `hour` et `Amount_log`, retirer `Time`, `Amount`, `day` et la vélocité.
- **Conséquences** : une vraie feature de vélocité demanderait un identifiant de carte,
  absent du dataset.

### D07 — Features intégrées au pipeline sérialisé · 2026-10-25 · étape 1
- **Décision** : `FeatureBuilder` est une étape du pipeline enregistré dans MLflow.
- **Conséquences** : le serving applique exactement les transformations de l'entraînement
  (pas de *training/serving skew*).

### D08 — Pas de mise à l'échelle des features · 2026-10-25 · étape 1
- **Décision** : StandardScaler supprimé.
- **Raison** : XGBoost (arbres) est insensible à l'échelle ; cela supprimait aussi une fuite.
- **Conséquences** : à réintroduire *dans le pipeline* si on teste un modèle linéaire.

### D09 — Pas de rééchantillonnage par défaut (mesuré) · 2026-10-25 · étape 1
- **Contexte** : le code d'origine utilisait SMOTEENN.
- **Décision** : `resampling: none` + `scale_pos_weight` ; SMOTEENN reste une option.
- **Mesure** (mêmes données) : coût de test 1549 sans contre 1738 avec SMOTEENN ;
  149 contre 538 fausses alertes ; 1,2 s contre 49 s d'entraînement ; AP identique (0,789).

### D10 — MLflow avec backend SQLite local · 2026-10-25 · étape 1
- **Décision** : `sqlite:///mlflow.db` (le Model Registry exige une base de données).
- **Alternatives** : serveur MLflow distant (DagsHub, Databricks) — reporté, demande un
  compte et des secrets.
- **Conséquences** : le registry n'est accessible que depuis ce poste (voir D21).

### D11 — Un seul run MLflow par entraînement · 2026-10-25 · étape 1
- **Contexte** : entraînement et évaluation créaient deux runs séparés.
- **Décision** : un run contient paramètres, données, métriques, figure et modèle.

### D12 — Registry avec alias `@champion` · 2026-10-25 · étape 1
- **Décision** : chaque entraînement enregistre une version ; le serving utilise toujours
  `@champion`. Promouvoir = déplacer l'alias.

### D13 — Promotion sur le coût métier · 2026-10-25 · étape 1
- **Contexte** : la promotion sur l'AP a choisi SMOTEENN pour 0,0001 d'écart (du bruit),
  alors que son coût était 12 % plus élevé.
- **Décision** : `promotion_metric: test_business_cost`, `promotion_mode: minimize`,
  amélioration stricte exigée. Champion remis manuellement sur v3.
- **Conséquences** : voir limites (pas de marge, pas de garde-fous, pas de ré-évaluation).

### D14 — Sérialisation skops avec types autorisés explicites · 2026-10-25 · étape 1
- **Contexte** : MLflow 3 sérialise avec skops et refuse les classes non déclarées.
- **Décision** : liste `TRUSTED_TYPES` dans `pipeline.py` (y compris SMOTE et ENN).
- **Conséquences** : toute nouvelle classe dans le pipeline doit y être ajoutée
  (un test de bout en bout le détecte).

### D15 — Tests sur données synthétiques · 2026-10-25 · étape 2
- **Décision** : `tests/conftest.py` génère 3000 transactions au format du vrai dataset ;
  les tests de bout en bout sont marqués `slow`.
- **Conséquences** : la CI tourne sans données ; les tests ne mesurent pas la qualité réelle
  du modèle, seulement le bon fonctionnement de la chaîne.

### D16 — ruff + mypy + pre-commit via l'environnement uv · 2026-10-25 · étape 2
- **Décision** : hooks pre-commit `local` qui appellent `uv run ruff` / `uv run mypy`.
- **Alternatives** : hooks distants (ruff-pre-commit) — écartés : versions qui divergent de `uv.lock`.
- **Règles ruff** : E, F, I, B, UP ; longueur de ligne 110.

### D17 — CI GitHub Actions durcie · 2026-10-25 · étape 3
- **Décision** : deux jobs parallèles (qualité, tests), `uv sync --locked`, actions épinglées
  par SHA, `permissions: contents: read`, `concurrency` avec annulation.
- **Conséquences** : mettre à jour une action = changer son SHA (vérifié avec `git ls-remote`).

### D18 — Flux par pull request · 2026-10-25 · étape 3
- **Décision** : chaque changement passe par une branche et une PR vérifiée par la CI.
- **Conséquences** : la protection de branche sur `main` n'est pas encore activée.

### D19 — Serving à partir d'un modèle exporté · 2026-10-25 · étape 4
- **Décision** : `fraud-detection export` produit `model/` + `metadata.json` ;
  l'API ne contacte pas MLflow.
- **Conséquences** : l'image contient exactement le modèle déployé (reproductible) ;
  changer de modèle = reconstruire l'image.

### D20 — API FastAPI avec seuil côté serveur · 2026-10-25 · étape 4
- **Décision** : validation Pydantic des entrées, seuil métier appliqué par l'API,
  `model_version` dans chaque réponse, endpoint batch limité à 1000 transactions.

### D21 — Image Docker allégée · 2026-10-25 · étape 4
- **Contexte** : première image à 3,9 Go.
- **Décision** : cache uv monté au build (−1,1 Go), suppression des dépendances inutilisées
  (shap, lightgbm, seaborn, joblib, scipy), `xgboost-cpu` hors macOS (−347 Mo de CUDA).
  Utilisateur non-root, healthcheck.
- **Résultat** : 1,4 Go.
- **Piste suivante** : séparer dépendances d'entraînement et de serving (MLflow complet,
  pyarrow, sqlalchemy inutiles à l'API).

### D22 — Modèle distribué par release GitHub (GitOps) · 2026-10-25 · étape 5
- **Contexte** : la CI n'a pas accès au registry local (D10).
- **Décision** : `scripts/release_model.sh` publie le champion en release `model-vN`
  (`--latest=false`) ; `configs/serving.yaml` indique la release à embarquer.
- **Alternatives** : serveur MLflow distant (compte, secrets) ; commiter `model/`
  (artefacts binaires dans l'historique).
- **Conséquences** : le modèle en production est versionné et relu dans Git ;
  retour arrière = annuler le commit de `serving.yaml`.

### D23 — Livraison continue sur GHCR · 2026-10-25 · étape 5
- **Décision** : build → test du conteneur → push, publication uniquement depuis `main`,
  authentification par `GITHUB_TOKEN`, tags `sha-*` / `latest` / `model-vN`, `linux/amd64`.
- **Alternatives** : déploiement continu vers un hébergeur — reporté (demande un compte).

---

## Limites connues et dette technique

| Sujet | Limite | Quand la traiter |
|---|---|---|
| Entrée de l'API | `Time` = secondes depuis le début du dataset, pas un horodatage réel | Avant un usage réel |
| Promotion | Pas de marge minimale, pas de seuils minimaux de rappel/précision, champion non ré-évalué sur le même test | Étape 7 |
| Évaluation | ~75 fraudes dans le test : les écarts faibles sont du bruit | Étape 7 |
| Coût métier | Ratio 100:1 = hypothèse ; il change le seuil et le classement des modèles | À valider |
| Registry | Local (`mlflow.db`) : non partagé, non sauvegardé | Si travail à plusieurs |
| Données | Non versionnées (MD5 seulement) | Optionnel (DVC) |
| Image | 1,4 Go ; MLflow complet embarqué ; `amd64` seulement (émulée sur Mac Apple Silicon) | Optionnel |
| `main` | Pas de protection de branche | Dès que possible |
| Tests API | Chaque test réentraîne un modèle (~3 s) | Si la suite devient lente |
