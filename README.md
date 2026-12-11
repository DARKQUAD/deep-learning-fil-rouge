# Prévision J+1 de la consommation électrique française

[![ci-cd](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/ci-cd.yml)

Projet fil rouge Deep Learning (Ynov M2). Chaque jour à **minuit**, prévoir la consommation nationale
**heure par heure pour les 24 heures suivantes** (MW), à partir de l'historique et de la météo prévue.
Formulation détaillée : [docs/formulation.md](docs/formulation.md).

> **État : en cours.** Baselines et SARIMAX terminés ; réglage des réseaux, AutoGluon et modèles de
> fondation en cours de calcul. Voir [Reprendre le projet](#reprendre-le-projet).

## En 3 commandes

```bash
pip install -r requirements.txt          # PyTorch : voir « Installation » pour la version GPU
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
| MLP fenêtré, GRU, LSTM, CNN-1D | *en cours* | | |
| AutoGluon Tabular / TimeSeries | *en cours* | | |
| Chronos-3, Timestral (zéro-shot, référence) | *en cours* | | |

Contrôle : sur les plis du TP3 (janvier, mai, août 2024) on retrouve les chiffres du cours
(veille 2 877, J-7 3 774, dernière valeur 4 420 MW).

## Architecture du dépôt

| Dossier | Contenu |
|---|---|
| `src/conso/` | paquet : variables (`features`), protocole et métriques (`protocol`), baselines, fenêtrage, réseaux PyTorch (`nets`), AutoGluon (`automl`), modèles de fondation (`foundation`), export ONNX, MLflow (`tracking`) |
| `scripts/` | expériences : `run_baselines`, `tune_nets` (Optuna), `run_nets`, `run_autogluon`, `run_foundation`, `train_final`, `export_model`, `publish_hf`, `pipeline_cpu.sh`, `pipeline_gpu.sh` |
| `api/` | FastAPI : `/health`, `/predict` (Pydantic, 422 sur entrée invalide), intervalle à 80 %, alertes de dérive |
| `notebooks/` | 01 exploration, 02 baselines, 03 réseaux, 04 AutoGluon et fondation, 05 comparaison (générés par `scripts/make_notebooks.py`) |
| `tests/` | données et protocole (anti-fuite), réseaux, équivalence ONNX, API |
| `results/` | prévisions brutes et scores de chaque méthode (`dev/`, `test/`) |
| `docs/` | formulation, veille modèles HF et AutoML |
| `Dockerfile`, `requirements-api.txt` | image d'inférence ONNX Runtime, **sans PyTorch** (566 Mo) |
| `.github/workflows/ci-cd.yml` | lint + tests → build et test de l'image → export ONNX → publication Hugging Face |

## Installation

Trois environnements, car les versions récentes se contredisent :

| Environnement | Pour | Installation |
|---|---|---|
| `.venv` | tout le projet (PyTorch, AutoGluon 1.6.3 stable, MLflow, API, tests) | `pip install torch --index-url https://download.pytorch.org/whl/cu130` (ou `/cpu`), puis `pip install -r requirements.txt -r requirements-automl.txt` |
| `.venv-fm` | Chronos-3 et Timestral (exigent `chronos-forecasting>=3`, refusé par AutoGluon) | `pip install -r requirements-fondation.txt` puis `pip install --no-deps -e .` |
| `.venv-agnext` | AutoGluon nightly 1.6.4b20261210 (dernière version ; ajoute T0 et Toto-2, toujours sans Chronos-3) | `pip install -r requirements-autogluon-nightly.txt` puis `pip install --no-deps -e .` ; lancer `scripts/run_autogluon_nightly.py` |

Avec [uv](https://docs.astral.sh/uv/) : `uv venv --python 3.12 .venv` puis `uv pip install …`.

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
3. **Tests** : `pytest -q` (les tests de l'API demandent l'étape 2).
4. **Notebooks** : `python scripts/make_notebooks.py` puis
   `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.
5. **Déploiement** : secret GitHub `HF_TOKEN` et variable `HF_USER`, puis push sur `main` ou tag `v1.0.0`.
6. Compléter ce README (tableau de résultats, choix du modèle, limites).

Règles du projet : aucun réglage sur 2024 ; toujours comparer à la naïve « veille » ; graines fixées ;
résultats bruts conservés dans `results/`.

## Données

`data/conso_france_horaire.csv` : consommation horaire France (RTE éCO2mix, 2012-2024), température
moyenne et de huit villes, jours fériés.
