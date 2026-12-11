# Formulation du problème

## Question métier

Chaque jour à **minuit**, prévoir la **consommation électrique nationale française heure par heure
pour les 24 heures qui suivent** (J+1, 24 valeurs en MW). C'est la prévision dont un gestionnaire de
réseau ou un fournisseur a besoin pour planifier la production et ses achats sur le marché de la veille.

## Données

`data/conso_france_horaire.csv` : 113 976 heures (2012-01-01 → 2024-12-31), fuseau Europe/Paris.

| Colonne | Rôle |
|---|---|
| `consommation_mw` | **cible** (France métropolitaine, RTE éCO2mix) |
| `temperature_c` + 8 villes | température ; supposée **prévue parfaitement** pour les 24 h à venir (hypothèse du cours, voir limites) |
| `jour_ferie`, heure, jour | calendrier |

Audit (notebook 01) : aucune valeur manquante, aucun doublon, aucun trou ; les jours de changement d'heure
ont 23 ou 25 heures ; les fériés recalculés avec `holidays.France` coïncident exactement avec `jour_ferie`
(ce qui permet à l'API de les recalculer sans les demander).

## Ce qui est connu à minuit

| Information | Disponible ? | Utilisée comme |
|---|---|---|
| Consommation jusqu'à 23 h la veille | oui | fenêtre passée (168 ou 336 h) |
| Consommation du jour à prévoir | **non** | cible uniquement (masquée en évaluation) |
| Calendrier du jour (heure, jour, férié, pont, veille/lendemain de férié) | oui | covariables futures |
| Température des 24 h (prévision météo) | oui, par hypothèse | covariables futures : température, degrés-jours (chauffage < 16 °C, clim. > 22 °C), moyennes glissantes 24 h et 72 h |

Le masquage est **testé** (`tests/test_donnees_protocole.py`) : un modèle « tricheur » qui lit la cible
du jour obtient des valeurs non finies et l'évaluation lève une erreur.

## Protocole d'évaluation (commun à tous les modèles)

- **Test** : 12 plis, les **7 premiers jours de chaque mois de 2024** (12 × 7 × 24 = **2 016 heures**).
  Pour chaque pli, chaque jour est prévu à minuit avec les seules données antérieures ; le modèle est
  ré-entraîné sur tout ce qui précède le début du pli (walk-forward).
- **Développement** : 4 plis en 2023 (février, mai, août, novembre). **Tous les choix** (SARIMAX retenu,
  hyperparamètres Optuna, variantes AutoGluon, choix du réseau déployé) sont faits sur ces plis ; 2024
  ne sert qu'à la mesure finale.
- **Métrique principale** : MAE en MW (lisible métier) ; on rapporte aussi RMSE, MAPE, biais, et l'erreur
  par heure, par jour de semaine et par pli.
- **Références** : naïve « dernière valeur », naïve « même heure J-7 », naïve **« même heure la veille »**
  (la référence à battre), SARIMA puis SARIMAX.
- Reproductibilité : graines fixées, empreinte SHA-256 du fichier de données et hash Git enregistrés dans
  chaque run MLflow ; résultats bruts (`results/<split>/*.csv`) conservés.

## Formulations des modèles

| Famille | Entrée | Sortie |
|---|---|---|
| Réseaux (MLP fenêtré, GRU, LSTM, CNN-1D) | fenêtre passée (W × [conso, covariables]) + covariables des 24 h futures | 24 valeurs d'un coup (multi-sortie directe) ; option « résiduelle » : le réseau prédit l'écart à la veille |
| SARIMAX | 21 jours d'historique, exogènes température + calendrier | 24 pas |
| AutoGluon Tabular | une ligne par heure à prévoir : retards ≥ 24 h, statistiques de la veille, calendrier, température | valeur ou écart à la veille |
| AutoGluon TimeSeries | série + covariables connues | 24 pas (Chronos-2, TFT, modèles tabulaires, ensemble) |
| Modèles de fondation (référence) | contexte 2 048 h + covariables | 24 pas, zéro-shot, sans entraînement |

## Limites assumées

- Température future supposée parfaite : en production, l'erreur de prévision météo s'ajoute.
- Pas de vacances scolaires ni d'événements (grèves, crises) dans les données.
- Ruptures de régime (Covid 2020, sobriété hiver 2022-2023) : elles justifient le ré-entraînement
  glissant et la surveillance de dérive dans l'API.
- Les modèles de fondation ont pu voir les données publiques 2024 pendant leur pré-entraînement : leur
  score sur 2024 est donné à titre indicatif.
