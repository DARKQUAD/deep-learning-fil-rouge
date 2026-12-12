# Conformité aux consignes du projet fil rouge

Sources relues : J3 (fiche récap, « Pour le projet »), J4 (slides de mise en production, atelier projet du
11/12/2026, fiche récap), TP3, TP4 et gabarit `pyproject.toml.txt`. Statuts : **Fait** (preuve vue),
**Partiel** (ce qui manque est dit), **À faire par vous** (demande vos comptes GitHub et Hugging Face),
**Absent**.

## Grille (100 points)

| ID | Exigence (source) | Où dans le projet | Preuve | Statut |
|---|---|---|---|---|
| G1 | Formuler (10 pts) : fiche de formulation (J4 p.18, atelier p.1) | `docs/formulation.md` | question, données, ce qui est connu à minuit, protocole, limites | Fait |
| G2 | Données et baselines (15 pts) : décomposition, ADF, naïves avant tout réseau ; baselines sur les 12 plis 2024 (J3 p.6, atelier p.5) | `notebooks/01_exploration.ipynb`, `02_baselines_sarimax.ipynb`, `scripts/run_baselines.py`, `results/test/` | naïves veille / J-7 / dernière valeur et SARIMAX sur 12 plis ; plis du TP3 retrouvés (2 877, 3 774, 4 420 MW) | Fait |
| G3 | Toutes les méthodes sur les mêmes plis, une MAE par méthode dans un seul tableau (J3 p.6) | `src/conso/protocol.py`, `notebooks/05_comparaison.ipynb`, README « Résultats » | un seul protocole `evaluate()` ; tableau unique | Fait |
| G4 | Au moins trois réseaux : MLP fenêtré, LSTM (ou GRU), CNN-1D ; fenêtrage (batch, w, features), normalisation train seul, clipping, early stopping (J3 p.6, J4 p.17) | `src/conso/nets.py`, `src/conso/windows.py` | MLP, GRU, LSTM, CNN-1D ; `Scaler.fit` sur le train du pli ; `clip_grad_norm_` ; early stopping sur les 14 derniers jours du train du pli (le cours en suggère 7 ; 14 pour tous les réseaux, pour une validation moins bruitée) | Fait |
| G5 | Recherche d'hyperparamètres (hasard ou bayésien plutôt que grille) (J4 p.17) | `scripts/tune_nets.py` (Optuna TPE, élagage) | `configs/optuna_*.csv` | Fait |
| G6 | MLflow (10 pts) : toutes les expériences, échecs compris ; log_params, log_metrics à chaque epoch, figures, code ; modèle promu alias `@production` (J4 p.58-60, atelier p.4-5) | `src/conso/tracking.py`, `scripts/train_final.py`, `mlflow.db` | runs par méthode et par pli, historique par epoch, figures ; runs en échec en statut FAILED ; registre `conso-j1@production` | Fait |
| G7 | Export ONNX + `meta.json` (mu, sigma, mu_f, sigma_f, features, window, horizon, git_hash, exported_at) ; test d'équivalence (J4 p.27-30) | `scripts/train_final.py`, `src/conso/export.py`, `models/meta.json` | `check_equivalence` (atol 1e-4) à l'export ; `tests/entrainement/test_equivalence_onnx.py` | Fait |
| G8 | API : `/health` → `{"status": "ok"}`, `/predict` (history 168×7, future 24×6) → `forecast_mw` (24) + `model_version` ; 422 jamais 500 ; journal version + latence (atelier p.1-2) | `api/main.py`, `api/schemas.py`, `src/inference.py` | `tests/test_api.py` (11 tests) ; `curl` sur le conteneur | Fait |
| G9 | `src/inference.py` en fonctions sans variable globale, `predire_naive(history)` (atelier p.2) | `src/inference.py` | `test_naive_meme_heure_la_veille` | Fait |
| G10 | Dockerfile `python:3.11-slim`, port 7860, sans PyTorch, image < 1 Go ; `.dockerignore` ; `requirements.txt` figé `==` (atelier p.3) | `Dockerfile`, `.dockerignore`, `requirements.txt` | image de 425 Mo, `/health` et `/predict` répondent dans le conteneur | Fait |
| G11 | Workflow `.github/workflows/deploy.yml` : pytest → `push_hub.py` → Space ; `fetch-depth: 0`, httpx (atelier p.3) | `.github/workflows/deploy.yml`, `src/push_hub.py` | fichier présent ; non encore exécuté sur GitHub | Partiel : voir M1 |
| G12 | Space Docker `ynov/<projet>-api` (owner Ynov, CPU basic gratuit) et dépôt de modèle `<compte>/<projet>-model` avec model card (atelier p.1-3) | `src/push_hub.py`, `models/README.md` | model card générée ; README du Space à en-tête YAML généré | À faire par vous : voir M1 |
| G13 | README : adresse du service, badge du workflow, « lancer en 3 commandes » (atelier p.4) | `README.md` | badge `deploy.yml`, 3 commandes Docker ; adresse à compléter après création du Space | Partiel : voir M1 |
| G14 | Tag de la version livrée `v0.1` ; `git show v0.1:models/meta.json` = hash renvoyé ; `v1.0.0` le 4 février (atelier p.4) | dépôt Git | tag `v0.1` posé sur le commit du modèle déployé | Fait (v1.0.0 au rendu) |
| G15 | Notebooks exécutables de haut en bas, le TP3 aux 12 plis (atelier p.1, J4 p.36) | `notebooks/0*.ipynb` (générés par `scripts/make_notebooks.py`) | exécutés par `jupyter nbconvert --execute` | Fait |
| G16 | Qualité du dépôt (10 pts) : structure, tests, versions épinglées, README en trois commandes (J4 p.36) | arborescence de l'atelier respectée | `pytest` vert, `ruff` propre | Fait |
| G17 | Surveillance : dérive des entrées (PSI), MAE glissante sur 7 jours, seuil d'alerte ; stratégie de ré-entraînement écrite (J4 p.120-127) | `docs/surveillance.md`, `src/conso/retrain.py`, DAG Airflow | `test_psi_stable_pour_la_meme_distribution_et_alerte_si_decalee` | Fait |
| G18 | Données versionnées : un fichier figé (DVC si elles changent) (J4 p.61) | `data/conso_france_horaire.csv` dans Git, empreinte SHA-256 dans chaque run MLflow | tag `data_sha256` | Fait |
| G19 | Revue croisée : lancer le projet depuis le seul README et obtenir un 422 propre (J4 p.44) | README « Lancer en 3 commandes », `examples/requete_2024-12-31_100_lignes.json` | `curl` → HTTP 422 avec le champ `history` | Fait |
| G20 | Soutenance (10 pts), dépôt final jeudi 4 février 23 h 59 | - | - | À venir |

## Bilan

- Fait : 15 ; Partiel : 2 (G11, G13) ; À faire par vous : 1 (G12) ; À venir : 1 (G20) ; Fait au rendu : G14.

## Les manques principaux

- **M1 : le déploiement sur Hugging Face demande vos comptes.**
  1. Créer le Space Docker `ynov/<projet>-api` avec Ynov comme owner, et le dépôt de modèle
     `<compte>/<projet>-model`.
  2. Créer un jeton HF avec le droit write.
  3. Dans GitHub, Settings → Secrets : `HF_TOKEN` ; dans Variables : `HF_MODEL_REPO` et `HF_SPACE_REPO`.
  4. Autoriser la publication du workflow : `gh auth refresh -h github.com -s workflow`, puis `git push`.
  5. Ajouter l'adresse `https://ynov-<projet>-api.hf.space` dans le README.
- **M2 : badge vert.** Le premier run du workflow sur GitHub n'a pas encore eu lieu (bloqué par M1).
- **M3 : soutenance.** Le support reste à préparer à partir du README et de MLflow.

## Écart assumé avec le gabarit

Le gabarit pousse le dépôt entier vers le Space (`git push --force ... HEAD:main`). Ici, `src/push_hub.py
--space` n'envoie que les fichiers du service, car Hugging Face refuse les fichiers binaires (figures,
`mlflow.db`) hors stockage Xet/LFS : le gabarit échouerait sur ce dépôt. Le résultat côté Space est le
même (Dockerfile, requirements, api/, src/inference.py, models/, README à en-tête YAML).
