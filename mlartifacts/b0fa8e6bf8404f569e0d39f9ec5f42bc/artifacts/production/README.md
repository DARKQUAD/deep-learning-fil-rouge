---
license: mit
library_name: onnx
pipeline_tag: time-series-forecasting
tags: [time-series, forecasting, electricity, onnx, france]
---

# cnn_contrat+temp : prévision J+1 de la consommation électrique française

Version du code : `b5903a8` (exporté le 2026-12-12T14:56:39).

## Usage

À minuit, le modèle prévoit les 24 heures suivantes (MW). Entrées :

- `past` (1, 168, 7) : les 7 derniers jours, colonnes `conso_mw, temp, sin_h, cos_h, sin_j, cos_j, ferie` ;
- `fut` (1, 24, 6) : le lendemain, mêmes colonnes sans la consommation.

Les deux sont normalisés avec `mu`/`sigma` et `mu_f`/`sigma_f` de `meta.json` (statistiques du train,
jamais recalculées sur la requête) ; la sortie `y` (1, 24) se dénormalise avec `mu[0]`, `sigma[0]`.
Le service FastAPI du dépôt fait ces calculs (`src/inference.py`) et accepte du JSON brut.

## Données

Consommation horaire France (RTE éCO2mix), température moyenne nationale, calendrier et jours fériés,
de 2015 à fin 2024. Entraîné sur les 5 dernières années jusqu'au
2024-12-31, les 14 derniers jours servant à l'early stopping.

## Métrique

MAE (MW) en walk-forward : prévision à minuit des 24 heures, 7 premiers jours de chaque mois.

| Évaluation | MAE | RMSE | MAPE |
|---|---|---|---|
| Dev : 4 plis 2023 (choix du modèle) | 697.1 | 874.6 | 1.5 % |
| Test : 12 plis 2024 (mesure finale) | 672.2 | 976.9 | 1.4 % |

Repère : la naïve « même heure la veille » fait environ 2 900 MW de MAE.

## Limites

- Le modèle ne voit que la température moyenne nationale : un écart de prévision météo se reporte
  directement sur la consommation (environ 2 400 MW par °C l'hiver).
- Le calendrier se limite au jour de la semaine et aux fériés : ponts, vacances scolaires et fêtes de
  fin d'année sont appris de façon approximative.
- Les tests 2024 utilisent la température observée ; en conditions réelles (température prévue),
  l'erreur augmente d'environ 10 %.
- Hors de la plage vue à l'entraînement (froid extrême, crise comme 2022), la prévision se dégrade :
  surveiller la MAE glissante sur 7 jours.

Run MLflow : `b0fa8e6bf8404f569e0d39f9ec5f42bc` ; registre `conso-j1@production`.
