# Prévision J+1 de la consommation électrique française

[![ci-cd](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/ci-cd.yml)

Projet fil rouge Deep Learning (Ynov M2). Chaque jour à **minuit**, prévoir la consommation nationale
**heure par heure pour les 24 heures suivantes** (MW), à partir de l'historique et de la météo prévue.
Formulation détaillée : [docs/formulation.md](docs/formulation.md).

> **État :** baselines, SARIMAX, réseaux (GRU, CNN-1D, MLP, LSTM), AutoGluon Tabular, Chronos-3 et
> ensemble mesurés. Reste : AutoGluon TimeSeries, Timestral / TiRex-2 / T0 sur les 12 plis, modèle final
> ONNX. Voir [Reprendre le projet](#reprendre-le-projet).

## En 3 commandes

```bash
uv pip install -r requirements-ml.txt --override overrides-ml.txt --prerelease=if-necessary-or-explicit  # voir Installation
python scripts/run_baselines.py          # baselines + SARIMAX, suivis dans MLflow
uvicorn api.main:app --port 7860         # API (nécessite models/, produit par scripts/train_final.py)
```

## Protocole (commun à toutes les méthodes)

- **Test** : 12 plis, les 7 premiers jours de chaque mois de 2024 (2 016 heures), prévision à minuit,
  ré-entraînement sur tout ce qui précède chaque pli.
- **Développement** : 4 plis 2023 (février, mai, août, novembre). Tous les choix (hyperparamètres,
  variantes) se font ici ; 2024 ne sert qu'à la mesure finale.
- Métrique principale : **MAE en MW** ; aussi RMSE, MAPE, biais, erreur par heure, par jour et par pli.

## Résultats (test 2024, 12 plis, MAE en MW)

| Méthode | MAE | RMSE | MAPE |
|---|---|---|---|
| Naïve : dernière valeur | 4 310 | 5 205 | 9 % |
| Naïve : même heure J-7 | 2 644 | 3 652 | 5 % |
| Naïve : même heure la veille (référence) | 2 486 | 3 625 | 5 % |
| SARIMA (1,0,1)(1,1,1)24 | 2 126 | 3 132 | 4 % |
| SARIMAX + température, calendrier (retenu sur le dev) | **1 933** | 2 640 | 4 % |
| MLP fenêtré (réglage Optuna interrompu à 7 essais) | 768 | 1 047 | 1,54 % |
| Chronos-3-small / base / large, zéro-shot (fondation) | 750 / 710 / 768 | 1 316 / 1 226 / 1 374 | 1,52 / 1,43 / 1,54 % |
| AutoGluon 1.6.3 Tabular « best » (prévoit l'écart à la veille) | 687 | 995 | 1,38 % |
| LSTM lstm_h64_w168 (réglage du GRU repris, non réglé) | 764 | 1 058 | 1,55 % |
| GRU (Optuna, 16 essais) | 673 | 934 | 1,35 % |
| CNN-1D (Optuna, 16 essais) | 663 | 911 | 1,35 % |
| Ensemble automatique sur les 11 modèles (moyenne des 3 meilleurs sur le dev : GRU, CNN, AutoGluon) | 601 | 842 | |
| **Ensemble GRU + CNN-1D + AutoGluon + Chronos-3-base (moyenne simple, choisie sur le dev)** | **565** | 807 | 1,1 % |

Choix sur le dev 2023 (validation croisée sur 4 plis) : moyenne des 4 modèles 628 MW contre 693 MW pour
le meilleur seul (GRU). Leurs erreurs sont peu corrélées (Chronos-3 est fort en hiver, AutoGluon en été),
d'où le gain : l'ensemble automatique, qui ne prend que les 3 meilleurs pris un à un (tous des modèles
entraînés aux erreurs corrélées à 0,7), fait moins bien sur le dev (646 MW) comme sur le test (601 MW).
SARIMAX a des erreurs indépendantes mais est trop imprécis (1 940 MW) pour recevoir un poids. Chronos-3-large (1,5 milliard de paramètres) ne fait pas mieux que base, ni sur le dev
(906 contre 786 MW) ni sur le test.

Pistes testées et **non retenues sur le dev** : jeu de variables enrichi (vacances scolaires, température
pondérée par la population : GRU 844 contre 693 MW, CNN 890 contre 744 MW) ; correction par l'erreur de la
veille (±1 %, pas de gain fiable, `results/correction_veille.csv`) ; LSTM h64 w168 (825 MW sur le dev).

**En conditions réelles (température prévue la veille, `results/test_meteo_prevue/`)** :

| Méthode | MAE | RMSE | MAPE |
|---|---|---|---|
| Chronos-3-base | 825 | 1 372 | 1,7 % |
| CNN-1D | 724 | 1 013 | 1,4 % |
| GRU | 716 | 1 006 | 1,4 % |
| AutoGluon Tabular best | 706 | 1 017 | 1,4 % |
| **Ensemble GRU + CNN + AutoGluon + Chronos-3 (mêmes poids, choisis sur le dev)** | **624** | 906 | **1,2 %** |

Soit 6 à 16 % d'erreur en plus qu'avec la température observée : c'est le prix de la météo prévue. Repère
extérieur : la prévision J-1 officielle de RTE affiche environ 2,2 % de MAPE sur 2019-2026 (projet WattCast ;
périodes différentes, comparaison indicative). Le pli de janvier 2024 garde la température observée (trou
dans les archives de prévisions).

Contrôle : sur les plis du TP3 (janvier, mai, août 2024) on retrouve les chiffres du cours
(veille 2 877, J-7 3 774, dernière valeur 4 420 MW).

## Architecture du dépôt

| Dossier | Contenu |
|---|---|
| `src/conso/` | paquet : variables (`features`), protocole et métriques (`protocol`), baselines, fenêtrage, réseaux PyTorch (`nets`), AutoGluon (`automl`), modèles de fondation (`foundation`), ensembles (`ensemble`), entrepôt DuckDB (`warehouse`), surveillance et ré-entraînement (`retrain`), export ONNX, MLflow (`tracking`) |
| `scripts/` | expériences : `run_baselines`, `tune_nets` (Optuna), `run_nets`, `run_autogluon`, `run_foundation`, `run_autogluon_nightly`, `run_ensemble`, `reentrainer`, `train_final`, `export_model`, `publish_hf`, `pipeline_cpu.sh`, `pipeline_gpu.sh` |
| `api/` | FastAPI : `/health`, `/predict` (Pydantic, 422 sur entrée invalide), intervalle à 80 %, alertes de dérive |
| `notebooks/` | 01 exploration, 02 baselines, 03 réseaux, 04 AutoGluon et fondation, 05 comparaison (générés par `scripts/make_notebooks.py`) |
| `tests/` | données et protocole (anti-fuite), réseaux, équivalence ONNX, ensembles, DuckDB, surveillance, API |
| `airflow/` | Airflow 3.4 en Docker Compose : DAG quotidien de surveillance et de ré-entraînement |
| `results/` | prévisions brutes et scores de chaque méthode (`dev/`, `test/`) |
| `docs/` | formulation, veille modèles HF et AutoML |
| `Dockerfile`, `requirements-api.txt` | image d'inférence ONNX Runtime, **sans PyTorch** (566 Mo) |
| `docker/`, `requirements-ml.txt`, `overrides-ml.txt` | environnement et image d'entraînement uniques |
| `docs/pistes_amelioration.md` | recherche : pistes priorisées pour réduire l'erreur |
| `.github/workflows/ci-cd.yml` | lint + tests → build et test de l'image → export ONNX → publication Hugging Face |

## Installation : un seul environnement

Un seul environnement (et une seule image Docker) fait tourner **tout** : PyTorch, la dernière AutoGluon
(1.6.4, avec Chronos-2, T0, Toto-2 et les modèles tabulaires), Chronos-3, Timestral, TiRex-2, T0, MLflow,
DuckDB, les tests et les notebooks. AutoGluon annonce `chronos-forecasting<2.4` alors que Chronos-3 exige
la 3.0 ; AutoGluon n'utilise que des modules toujours présents en 3.0 (`chronos2`, `chronos_bolt`), donc
`overrides-ml.txt` force la 3.0. Vérifié : mêmes scores qu'en environnements séparés, 25 tests passés.

**En local (Windows, Linux ou macOS)**, avec [uv](https://docs.astral.sh/uv/) :

```bash
uv venv --python 3.12 .venv-ml
uv pip install --python .venv-ml torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130   # ou /whl/cpu
uv pip install --python .venv-ml -r requirements-ml.txt --override overrides-ml.txt --prerelease=if-necessary-or-explicit
uv pip install --python .venv-ml --no-deps -e .
```

**En Docker** (même fichier de dépendances ; GPU NVIDIA si présent, variante CPU possible) :

```bash
docker compose -f docker/compose.yml build
docker compose -f docker/compose.yml run --rm ml pytest -q
docker compose -f docker/compose.yml run --rm ml bash scripts/pipeline_gpu.sh
```

| Image | Contenu | Rôle |
|---|---|---|
| `docker/ml.Dockerfile` | environnement unique complet | entraînement, AutoGluon, modèles de fondation, tests |
| `airflow/Dockerfile` | Airflow 3.4 + le même environnement (PyTorch CPU) isolé | DAG de ré-entraînement |
| `Dockerfile` | ONNX Runtime seul, sans PyTorch (566 Mo) | API déployée sur Hugging Face |

Les anciens fichiers `requirements.txt`, `requirements-automl.txt`, `requirements-fondation.txt` et
`requirements-autogluon-nightly.txt` restent pour reproduire les premiers résultats (AutoGluon 1.6.3
stable) ; le premier sert aussi à la CI, plus légère.

## Améliorations testées (voir `docs/pistes_amelioration.md`)

| Piste | Code | Commande |
|---|---|---|
| Correction par l'erreur de la veille (idée des modèles adaptatifs d'EDF) : `p + a·e(J-1,h) + b·moyenne e(J-1)`, (a, b) réglés sur le dev | `src/conso/correction.py` | `python scripts/run_correction.py` |
| Vacances scolaires zones A, B, C (calendrier officiel, data.education.gouv.fr) et température pondérée par la population | `features.py` (`school_holidays`, `TEMP_EXTRA_COLS`), jeux `enrichi` / `enrichi+villes` | `python scripts/telecharger_vacances.py` puis `python scripts/run_nets.py --split dev --kinds gru --features enrichi` |
| **Météo réellement prévue** : température prévue la veille (archives Open-Meteo, modèle GFS, CC BY 4.0), recalée sur les 30 jours passés | `protocol.use_forecast_weather` | `python scripts/telecharger_meteo_prevue.py` puis `--meteo-prevue` sur `run_nets.py` / `run_foundation.py` |
| Ensemble imposé (ex. GRU + CNN + AutoGluon + Chronos-3) | `scripts/run_ensemble.py` | `python scripts/run_ensemble.py --candidats GRU CNN "AutoGluon Tabular best" chronos-3 --nom "GRU + CNN + AG + Chronos-3"` |

**Mesure finale** : le score annoncé du projet est la MAE sur les 12 plis de 2024 (2 016 heures), calculée
une seule fois, après que tous les choix ont été faits sur 2023. Sans météo prévue, ce score suppose une
température parfaitement connue pour le lendemain : il est optimiste. Les résultats « (météo prévue) »
(`results/test_meteo_prevue/`) sont les conditions réelles ; le pli de janvier 2024 y garde la température
observée (trou dans les archives de prévisions du 30/12/2023 au 19/01/2024).

## Ensembles de modèles

`python scripts/run_ensemble.py` combine les méthodes évaluées sur le dev et le test : moyenne ou médiane
des *k* meilleures, **sélection gloutonne** (celle d'AutoGluon : elle garde les modèles complémentaires,
dont les erreurs sont peu corrélées, plutôt que les seuls meilleurs) et poids optimisés. La stratégie
est choisie par validation croisée sur les 4 plis dev (ajustée sur 3, mesurée sur le 4e) ; si aucune ne
bat le meilleur modèle seul, aucun ensemble n'est retenu. Corrélation des erreurs dans
`results/dev/correlation_erreurs.csv`.

## Entrepôt de données (DuckDB) et ré-entraînement (Airflow)

Tout est gratuit, open source et tourne sur un PC : **DuckDB** (MIT) joue le rôle de Snowflake, en un
seul fichier `data/entrepot.duckdb` ; **Airflow 3.4** (Apache 2.0) tourne dans Docker.

| Schéma DuckDB | Tables |
|---|---|
| `brut` | `conso_horaire` : données chargées de façon incrémentale (date simulée possible) |
| `resultats` | `predictions` de toutes les méthodes ; vues `scores`, `mae_par_heure`, `mae_par_pli` |
| `suivi` | `controles` qualité, `derive`, `reentrainements` |

```bash
python -m conso.warehouse                                   # charge le CSV et results/, affiche le classement
python scripts/reentrainer.py --jusqu-au "2024-06-30 23:00" --rapide   # la chaîne sans Airflow
cd airflow && docker compose up -d --build                  # http://localhost:8080 (local, sans mot de passe)
docker compose exec airflow airflow dags test conso_reentrainement --conf '{"jusqu_au": "2024-06-30 23:00"}'
```

DAG `conso_reentrainement` (quotidien) : ingestion DuckDB → contrôles qualité (trous, doublons, plages)
→ surveillance de dérive (MAE du champion ONNX sur 7 jours contre la naïve et sa référence, part des
températures hors plage) → **branche** : ré-entraînement *challenger contre champion* sur les 14 derniers
jours (promu s'il bat la naïve et ne dégrade pas le champion de plus de 5 %, puis export ONNX) ou rien
→ rapport. Les tâches ML tournent dans un environnement Python isolé (PyTorch CPU) pour ne pas mélanger
leurs dépendances avec celles d'Airflow. Le champion géré par Airflow est dans `models_airflow/` ; ses
runs MLflow dans `airflow/mlflow-airflow.db`.

**Pourquoi pas Spark ?** 114 000 lignes (9,6 Mo) tiennent en mémoire : Spark serait plus lent que pandas
et n'apporterait rien ; DuckDB couvre le besoin SQL analytique.

## Suivi des expériences (MLflow)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000, expérience « conso-j1 »
```

Chaque run enregistre paramètres, MAE par pli, prévisions, figures, hash Git et empreinte SHA-256 des
données ; les réseaux ont un run enfant par pli avec leurs courbes d'apprentissage. Le modèle final est
enregistré sous `conso-j1`, alias `champion`.

## API

```bash
curl http://127.0.0.1:7860/health
curl -X POST http://127.0.0.1:7860/predict -H "Content-Type: application/json" --data @examples/requete_exemple.json
docker build -t conso-j1 . && docker run -p 7860:7860 conso-j1
```

`/predict` attend au moins `window + 72` heures d'historique (consommation, température) et la
température prévue des 24 heures suivantes ; il renvoie 24 prévisions avec un intervalle à 80 % et des
alertes si les entrées sortent du domaine d'entraînement.

## Reprendre le projet

Reste à faire, dans l'ordre :

1. **Calculs** : `bash scripts/pipeline_cpu.sh` et `bash scripts/pipeline_gpu.sh` (GPU conseillé ;
   plusieurs heures). Ils produisent `configs/*.json` (réglages choisis sur le dev) et `results/`.
2. **Modèle final** : `python scripts/train_final.py --kind <meilleur réseau sur le dev>` → `models/`
   (poids, ONNX, métadonnées), `examples/requete_exemple.json`, `tests/data/prediction_attendue.json`.
3. **Ensemble et entrepôt** : `python scripts/run_ensemble.py` puis `python -m conso.warehouse`.
4. **Tests** : `pytest -q` (les tests de l'API demandent l'étape 2).
5. **Notebooks** : `python scripts/make_notebooks.py` puis
   `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.
6. **Déploiement** : secret GitHub `HF_TOKEN` et variable `HF_USER`, puis push sur `main` ou tag `v1.0.0`.
7. Compléter ce README (tableau de résultats, choix du modèle, limites).

Règles du projet : aucun réglage sur 2024 ; toujours comparer à la naïve « veille » ; graines fixées ;
résultats bruts conservés dans `results/`.

## Données

`data/conso_france_horaire.csv` : consommation horaire France (RTE éCO2mix, 2012-2024), température
moyenne et de huit villes, jours fériés.
