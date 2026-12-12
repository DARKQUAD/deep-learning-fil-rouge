# Prévision J+1 de la consommation électrique française

[![test-deploy](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/deploy.yml/badge.svg)](https://github.com/DARKQUAD/deep-learning-fil-rouge/actions/workflows/deploy.yml)

Projet fil rouge Deep Learning (Ynov M2, soutenance le 5 février 2027). Chaque jour à **minuit**, prévoir
la consommation nationale **heure par heure pour les 24 heures suivantes** (MW).

- **Service en ligne** : `https://ynov-<projet>-api.hf.space` (adresse à compléter dès que le Space est
  créé, voir [Déploiement](#déploiement-github-actions--hugging-face)).
- Formulation : [docs/formulation.md](docs/formulation.md).
- Conformité aux consignes (J3, J4, TP3, TP4) : [docs/CONFORMITE.md](docs/CONFORMITE.md).
- Surveillance et ré-entraînement : [docs/surveillance.md](docs/surveillance.md).

## Lancer en 3 commandes

```bash
docker build -t conso-api .
docker run -p 7860:7860 conso-api
curl localhost:7860/health          # {"status":"ok"}
```

Puis une prévision, avec une requête construite depuis les données (`scripts/faire_requete.py`) :

```bash
curl -s -X POST localhost:7860/predict -H "Content-Type: application/json" -d @examples/requete_2024-12-31.json
# {"forecast_mw": [66297.1, 62932.4, ...], "model_version": "892f93d"}
curl -s -X POST localhost:7860/predict -H "Content-Type: application/json" -d @examples/requete_2024-12-31_100_lignes.json
# 422 : {"detail": [{"loc": ["body", "history"], "msg": "List should have at least 168 items ..."}]}
```

## Le contrat du service

Le client envoie ce qu'il connaît à minuit ; le service renvoie les 24 prochaines heures et la version
du modèle. Ce contrat est le même pour la naïve et pour le réseau : changer de modèle ne change rien pour
le client.

| Champ | Forme | Contenu |
|---|---|---|
| `history` (entrée) | 168 lignes × 7 | les 7 derniers jours, heure par heure : consommation (MW), température (°C), sin et cos de l'heure, sin et cos du jour de la semaine, férié (0/1) |
| `future` (entrée) | 24 lignes × 6 | le lendemain : les mêmes variables sans la consommation (température prévue, calendrier) |
| `forecast_mw` (sortie) | 24 nombres | la prévision, heure par heure |
| `model_version` (sortie) | texte | le hash Git lu dans `models/meta.json` |

Encodage (heure de Paris) : `sin_h = sin(2π·h/24)`, `cos_h = cos(2π·h/24)`, `sin_j = sin(2π·j/7)`,
`cos_j = cos(2π·j/7)` avec j = 0 le lundi. Une forme incorrecte reçoit un **422 avec le champ fautif,
jamais un 500**. Le journal note la version au chargement puis la latence de chaque requête (3 ms).

## Le modèle déployé

**GRU au contrat** (7 variables, 168 h, 189 720 paramètres), choisi sur le dev 2023 parmi les trois
réseaux entraînés sur les seules variables du contrat (GRU 712, CNN-1D 723, LSTM 904 MW). Il est
réentraîné sur les 5 dernières années jusqu'au 31/12/2024, exporté en ONNX (écart avec PyTorch :
2,4·10⁻⁷), servi sans PyTorch (image de 427 Mo) et promu dans MLflow (`conso-j1@production`).

| | Dev 2023 (choix) | Test 2024 (mesure) |
|---|---|---|
| GRU au contrat, **déployé** | 712 | 766 |
| CNN-1D au contrat | 723 | 687 |
| LSTM au contrat | 904 | 711 |

Au test, le CNN aurait fait mieux, mais le choix se fait sur le dev et n'est pas révisé après avoir vu
le test. Le meilleur ensemble (565 à 573 MW, voir plus bas) n'est pas servi : il demande AutoGluon et
Chronos-3, donc PyTorch et plusieurs Go, ce que le contrat (ONNX, image < 1 Go) exclut.

Fichiers : `models/model.onnx`, `models/meta.json` (mu, sigma, mu_f, sigma_f, variables, git_hash,
références de dérive), `models/README.md` (model card publiée sur le Hub), `models/model.pt`.

## Protocole (commun à toutes les méthodes)

- **Test** : 12 plis, les 7 premiers jours de chaque mois de 2024 (2 016 heures), prévision à minuit,
  ré-entraînement sur tout ce qui précède chaque pli.
- **Développement** : 4 plis 2023 (février, mai, août, novembre). **Tous les choix** (hyperparamètres,
  variables, modèle déployé, ensemble) se font ici ; 2024 ne sert qu'à la mesure finale.
- Métrique : **MAE en MW** ; aussi RMSE, MAPE, biais, erreur par heure, par jour et par pli.
- Contrôle : sur les plis du TP3 (janvier, mai, août 2024), on retrouve les chiffres du cours (veille
  2 877, J-7 3 774, dernière valeur 4 420 MW).

## Résultats (MAE en MW)

| Famille | Méthode | Dev 2023 | Test 2024 | MAPE test |
|---|---|---|---|---|
| Naïves | dernière valeur | | 4 310 | 9,4 % |
| | même heure J-7 | | 2 644 | 5,3 % |
| | même heure la veille (référence) | | 2 486 | 5,1 % |
| Statistiques | SARIMA (1,0,1)(1,1,1)24 | 2 277 | 2 126 | 4,3 % |
| | SARIMAX + température, calendrier | 1 940 | 1 933 | 4,0 % |
| | MSTL 24 h + 168 h (Nixtla statsforecast) | 1 288 | 1 283 | 2,6 % |
| Réseaux (les nôtres) | MLP fenêtré (Optuna interrompu à 7 essais) | 926 | 768 | 1,5 % |
| | LSTM h64 w168 (réglage du GRU repris) | 825 | 764 | 1,6 % |
| | **LSTM (Optuna, 20 essais)** | 786 | 705 | 1,4 % |
| | GRU (Optuna, 16 essais) | **693** | 673 | 1,4 % |
| | CNN-1D (Optuna, 16 essais) | 744 | **663** | 1,4 % |
| Réseaux (bibliothèques) | NHITS (Nixtla neuralforecast) | 861 | 820 | 1,7 % |
| | TiDE (Darts) | 766 | 729 | 1,5 % |
| AutoML | AutoGluon 1.6 Tabular « best » | 783 | 687 | 1,4 % |
| Fondation, zéro-shot | Chronos-3 small / base / large | 903 / 786 / 906 | 750 / 710 / 768 | 1,4 à 1,5 % |
| | TimesFM 3.0 (avec / sans covariables) | 972 / 1 229 | 925 / 1 162 | 1,9 / 2,3 % |
| | Moirai 1.1 base | 2 075 | 1 606 | 3,2 % |
| **Ensembles** | GRU + CNN + AutoGluon + Chronos-3-base, moyenne (choisi sur le dev) | 628 (VC) | **565** | 1,1 % |
| | sélection gloutonne sur tous les modèles (choisie sur le dev) | 609 (VC) | 573 | |

VC : validation croisée sur les 4 plis dev (choix sur 3 plis, mesure sur le 4e). Les modèles de
fondation ont pu voir les données publiques RTE 2024 pendant leur pré-entraînement : leur score 2024 est
indicatif.

**Lecture.** Les réseaux entraînés sur ces données (GRU, CNN, LSTM réglé) battent tous les modèles
pré-entraînés, y compris les plus récents (Chronos-3, TimesFM 3.0, Moirai) : ces derniers ne voient
qu'une partie de l'historique et lisent mal la température. SARIMAX ne suit pas le calendrier (le 1er mai,
il se trompe de 6 000 MW). Le meilleur score vient de la combinaison de modèles de familles différentes.

### Le meilleur LSTM

Recherche Optuna (TPE, élagage des essais médiocres, 20 essais, `configs/optuna_lstm.csv`) sur le taux
d'apprentissage, la taille (64 à 256), le dropout, le weight decay, le nombre de couches, la fenêtre (168
ou 336 h), l'historique (2 à 5 ans), la sortie résiduelle et le jeu de variables (contrat, complet,
complet + villes). Meilleur réglage : **1 couche de 256, dropout 0,29, lr 6·10⁻⁴, fenêtre 168 h, 5 ans,
sortie résiduelle, températures des 8 villes** : 786 MW sur le dev (825 pour le LSTM réglé à la main),
705 MW au test (764). Il reste derrière le GRU sur le dev (693) : à données égales, le GRU, plus simple,
apprend aussi bien avec moins de paramètres.

### Ensembles : les meilleurs seulement, ou tout le monde ?

`python scripts/analyse_ensembles.py` → `results/ensembles_meilleurs_ou_tous.csv`. 15 modèles, choix
jugés en validation croisée sur le dev :

| Stratégie | Dev (VC) | Test 2024 |
|---|---|---|
| le meilleur seul (GRU) | 806 | 673 |
| **tous les modèles**, moyenne simple | 835 | 776 |
| tous les modèles, médiane | 754 | 646 |
| tous sauf les faibles (MAE dev ≤ 1,5 × le meilleur) | 660 | 578 |
| les 2 / 3 / 4 / 5 / 6 meilleurs | 723 / 664 / 616 / 632 / 635 | 616 / 580 / 574 / 547 / 544 |
| **sélection gloutonne** (TiDE, CNN, NHITS, Chronos-3, GRU, SARIMAX) | **609** | 573 |

Réponse : **ni l'un ni l'autre**.

- Prendre tout le monde dégrade : SARIMA, Moirai et MSTL, 2 à 3 fois moins précis, tirent la moyenne vers
  le bas. La médiane résiste mieux, mais reste loin derrière.
- Ne prendre que le meilleur laisse du gain sur la table : deux modèles aux erreurs peu corrélées se
  compensent.
- Le bon ensemble réunit des modèles **assez bons et différents**. La sélection gloutonne (celle
  d'AutoGluon) les trouve : elle mélange des familles dont les erreurs sont peu corrélées (Chronos-3 avec
  les réseaux : 0,3 à 0,46 ; les réseaux entre eux : environ 0,7). Elle garde même SARIMAX à 8 %, pour
  ses erreurs indépendantes.

## La météo : relief, altitude et ce qu'on peut en tirer

Le relief, l'altitude ou la distance à la mer sont **fixes** : ils ne changent pas d'une heure à l'autre,
donc ils n'expliquent pas les variations d'une série nationale. Ils servent seulement à **pondérer** les
températures locales. Une température moyenne nationale pondérée par la population ou par le chauffage
électrique vaut mieux qu'une moyenne simple (la montagne compte peu d'habitants). C'est ce que fait déjà
la variable `temperature_c` construite à partir de 8 villes, et ce qu'essaie le jeu « enrichi » (pondéré
par la population). Ce jeu a été testé puis rejeté sur le dev : GRU 844 contre 693 MW.

Ce qui **varie** et pèse sur la consommation, à ajouter en priorité (archives gratuites d'Open-Meteo) :

| Variable | Effet sur la consommation |
|---|---|
| Température prévue, degrés-jours de chauffage (< 16 °C) et de climatisation (> 22 °C) | effet principal : environ 2 400 MW par °C en hiver |
| Inertie thermique (moyenne de la température sur 24 à 72 h) | les bâtiments réagissent avec retard ; déjà dans le jeu « complet » |
| Vent | refroidissement des bâtiments (température ressentie) ; production éolienne |
| Nébulosité, rayonnement solaire | éclairage, apports solaires, autoconsommation photovoltaïque invisible du réseau |
| Humidité, point de rosée | climatisation l'été |
| Précipitations, neige | légers effets sur l'activité et le chauffage |

La limite la plus importante reste la **prévision** météo elle-même. Nos scores supposent la
température du lendemain connue parfaitement. Avec la température réellement prévue la veille (archives
Open-Meteo, GFS), l'ensemble passe de 565 à 624 MW (`results/test_meteo_prevue/`).

## Pistes testées et non retenues (choix sur le dev)

- Jeu enrichi (vacances scolaires zones A/B/C, température pondérée par la population) : GRU 844 contre
  693, CNN 890 contre 744.
- Correction par l'erreur de la veille (idée des modèles adaptatifs d'EDF) : ±1 %, pas de gain fiable
  (`results/correction_veille.csv`).
- Chronos-3-large (1,5 milliard de paramètres) : pas mieux que base (906 contre 786).
- Moirai, TimesFM, MSTL : nettement derrière, voir le tableau.
- TimeGPT (Nixtla) : exclu, c'est une API payante à crédits ; seules les bibliothèques open source de
  Nixtla sont utilisées.

## Déploiement (GitHub Actions → Hugging Face)

`.github/workflows/deploy.yml` (« test-deploy »), à chaque push sur `main`, enchaîne quatre étapes. Un
test rouge arrête tout.

1. `pip install -r requirements.txt pytest httpx huggingface_hub` puis `pytest tests/`.
2. Construction de l'image Docker et appel de `/health`.
3. `python src/push_hub.py $HF_MODEL_REPO` : `models/` et la model card vers le dépôt de modèle.
4. `python src/push_hub.py --space $HF_SPACE_REPO` : les fichiers du service (Dockerfile,
   requirements.txt, `src/inference.py`, `api/`, `models/`) et un README à en-tête YAML (`sdk: docker`,
   `app_port: 7860`) vers le Space.

Le gabarit du cours pousse tout le dépôt vers le Space (`git push --force`). Ce dépôt contient des
fichiers binaires (figures, `mlflow.db`) que Hugging Face refuse hors stockage Xet/LFS : `push_hub.py`
n'envoie donc que le nécessaire, pour le même résultat.

À faire une fois, avec le compte étudiant :

1. Créer le Space Docker `ynov/<projet>-api` en choisissant **Ynov comme owner** (CPU basic gratuit).
2. Créer le dépôt de modèle `<compte>/<projet>-model`.
3. Créer un jeton avec le droit write.
4. GitHub → Settings → Secrets and variables → Actions : secret `HF_TOKEN` ; variables `HF_MODEL_REPO`
   et `HF_SPACE_REPO`.
5. Autoriser le push du workflow, puis pousser :

```bash
gh auth refresh -h github.com -s workflow
git push
```

Le tag de la version livrée : `git tag v0.1 && git push --tags`. `git show v0.1:models/meta.json`
affiche le hash que renvoie le service. Le tag `v1.0.0` sera posé au rendu du 4 février.

## Suivi des expériences (MLflow)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000, expérience « conso-j1 »
```

- Chaque méthode a un run : paramètres, MAE globale et par pli, prévisions, figures, hash Git et
  empreinte SHA-256 des données.
- Les réseaux ont en plus un run enfant par pli, avec la perte et la MAE de validation à chaque epoch.
- Les essais Optuna sont des runs imbriqués ; les échecs restent visibles en statut FAILED.
- Le modèle servi est `conso-j1@production`. Son run porte `model.onnx`, `meta.json`, la model card, la
  courbe d'apprentissage, la prévision du 1er mai 2024 et le code (`api/`, `src/`).

## Surveillance et ré-entraînement

Résumé de [docs/surveillance.md](docs/surveillance.md) :

- PSI de la température et de la consommation des 7 derniers jours, comparé au même mois des années
  d'entraînement (seuil 0,25) ;
- part des températures hors de la plage d'entraînement (seuil 5 %) ;
- MAE glissante sur 7 jours, comparée à la référence (× 1,25) et à la naïve.

En cas d'alerte, et chaque semaine, un *challenger* est réentraîné. Il n'est promu que s'il bat la naïve
et ne dégrade pas le champion de plus de 5 % sur 14 jours jamais vus. Le DAG Airflow 3.4
(`airflow/`) automatise la chaîne, et l'entrepôt DuckDB (`data/entrepot.duckdb`) garde les contrôles, la
dérive et les ré-entraînements.

```bash
python -m conso.warehouse                                              # charge le CSV et results/
python scripts/reentrainer.py --jusqu-au "2024-06-30 23:00" --rapide   # la chaîne sans Airflow
cd airflow && docker compose up -d --build                             # http://localhost:8080
```

## Architecture du dépôt

| Chemin | Contenu |
|---|---|
| `src/inference.py` | le calcul du service, en fonctions sans variable globale (`predire_naive`, `predire_onnx`) |
| `src/push_hub.py` | publication sur Hugging Face (dépôt de modèle, Space) |
| `src/conso/` | paquet d'entraînement : variables, protocole, baselines, fenêtrage, réseaux PyTorch, AutoGluon, modèles de fondation, TimesFM / Moirai / Nixtla / Darts (`zoo`), ensembles, export ONNX, MLflow, DuckDB, surveillance |
| `api/` | FastAPI : `main.py` (`/health`, `/predict`, journal), `schemas.py` (Pydantic) |
| `models/` | `model.onnx`, `meta.json`, `README.md` (model card), `model.pt` |
| `tests/` | `test_api.py` (le contrat, sans PyTorch, joué par le workflow) ; `entrainement/` (anti-fuite, réseaux, équivalence ONNX, ensembles, PSI, DuckDB) |
| `notebooks/` | 01 exploration, 02 baselines et SARIMAX, 03 réseaux (le TP3 aux 12 plis), 04 AutoGluon et fondation, 05 comparaison ; exécutés de haut en bas |
| `scripts/` | `run_baselines`, `tune_nets` (Optuna), `run_nets`, `run_autogluon`, `run_foundation`, `run_zoo`, `run_ensemble`, `analyse_ensembles`, `train_final`, `faire_requete`, `reentrainer`, `suivi` (état des calculs en cours) |
| `results/` | prévisions brutes et scores de chaque méthode (`dev/`, `test/`, `test_meteo_prevue/`) |
| `configs/` | réglages choisis sur le dev et historiques Optuna |
| `docs/` | formulation, conformité, surveillance, pistes d'amélioration, veille modèles |
| `Dockerfile`, `.dockerignore`, `requirements.txt` | image du service : `python:3.11-slim`, ONNX Runtime, versions figées `==` |
| `.github/workflows/deploy.yml` | tests → image → Hub → Space |
| `airflow/`, `docker/` | ré-entraînement planifié, image d'entraînement |

## Installation pour l'entraînement

| Fichier | Environnement | Pour |
|---|---|---|
| `requirements.txt` | service seul (Python 3.11) | API, tests du contrat, workflow |
| `requirements-dev.txt` | `.venv` | réseaux, SARIMAX, MLflow, Optuna, tous les tests, notebooks |
| `requirements-ml.txt` + `overrides-ml.txt` | `.venv-ml` ou `docker/ml.Dockerfile` | tout, dont AutoGluon 1.6.4 et Chronos-3 |
| `requirements-zoo.txt` | `.venv-zoo` (Python 3.12) | TimesFM 3.0, Nixtla (statsforecast, neuralforecast), Darts |
| `requirements-moirai.txt` | `.venv-moirai` (Python 3.11) | Moirai (uni2ts impose NumPy 1.26, incompatible avec le reste) |

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130   # ou /whl/cpu
uv pip install --python .venv -r requirements-dev.txt
uv pip install --python .venv --no-deps -e .
pytest -q                                    # 44 tests
```

Reproduire, dans l'ordre :

```bash
python scripts/run_baselines.py                       # naïves et SARIMAX
python scripts/tune_nets.py --kinds gru cnn lstm      # Optuna sur le dev
python scripts/run_nets.py --split test --kinds gru cnn lstm mlp
python scripts/run_nets.py --split dev --kinds gru cnn lstm --features contrat
python scripts/train_final.py --kind gru              # modèle déployé (choix sur le dev)
python scripts/analyse_ensembles.py
```

Licences : tout est gratuit et open source (MIT, Apache 2.0), sauf les poids de Moirai (Salesforce,
CC BY-NC 4.0 : usage non commercial). Les données Open-Meteo sont sous CC BY 4.0.

## Données

`data/conso_france_horaire.csv` : consommation horaire France (RTE éCO2mix, 2012-2024), température
moyenne et de huit villes, jours fériés ; fichier figé, versionné dans Git, empreinte SHA-256 dans chaque
run MLflow. Autres sources : `data/meteo_prevue_j1.csv` (températures prévues la veille, Open-Meteo) et
`src/conso/donnees/vacances_scolaires.csv` (data.education.gouv.fr).
