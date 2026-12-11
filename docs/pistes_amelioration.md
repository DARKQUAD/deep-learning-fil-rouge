# Pistes pour améliorer fortement la prévision (recherche du 11/12/2026)

Règle inchangée : chaque piste est choisie et réglée sur les **plis dev 2023** ; 2024 ne sert qu'à la
mesure finale. Les gains annoncés viennent de la littérature ou de nos premiers essais : ils sont à
confirmer sur notre protocole.

## 1. Où en est-on

| Méthode (dev 2023, 4 plis) | MAE |
|---|---|
| Naïve veille | 2 809 MW |
| SARIMAX température + calendrier | 1 940 MW |
| AutoGluon Tabular best (écart à la veille) | 783 MW (pli de février : 1 083 MW) |
| GRU réglé par Optuna | **693 MW** |
| Chronos-3-small zéro-shot, pli de février seul | 712 MW (contre 1 083 pour AutoGluon sur ce pli) |
| T0 zéro-shot, pli de février seul | 813 MW |

Repères extérieurs (à comparer avec prudence) : la prévision J-1 officielle de RTE affiche environ
2,2 % de MAPE sur 2019-2026 d'après le projet WattCast ; un LightGBM public atteint 0,89 GW de MAE (1,7 %)
sur 2024-2025. **Notre MAPE (~1,6 %) suppose une température parfaitement prévue**, ce que RTE n'a pas :
la comparaison n'est pas équitable (voir piste 3c).

## 2. Plan priorisé

| # | Piste | Gain attendu | Coût | Gratuit et local |
|---|---|---|---|---|
| 1 | **Ensemble hétérogène** (GRU + AutoGluon + Chronos-3 + T0), choisi par validation croisée sur le dev | fort : leurs erreurs sont peu corrélées (Chronos-3 excelle sur février, où AutoGluon peine). EnergyBench classe premiers les ensembles médians de modèles de fondation avec covariables | déjà codé (`run_ensemble.py`) | oui |
| 2 | **Correction en ligne des erreurs récentes** : à minuit, l'erreur de la veille est connue ; filtre de Kalman ou régression des résidus (J-1, J-7), agrégation en ligne d'experts (méthode EDF, Obst, de Vilmarest et Goude) | fort lors des ruptures (sobriété, vagues de froid) ; c'est l'outil principal d'EDF | faible (quelques heures) | oui |
| 3a | **Vacances scolaires** (zones A, B, C, calendrier data.gouv), jours spéciaux (24 et 31 décembre, ponts du 15 août) | fort en août et à Noël, où nos erreurs sont maximales | faible | oui (données ouvertes) |
| 3b | **Température mieux construite** : moyenne pondérée par la population ou la consommation des 8 villes, lissages exponentiels (inertie des bâtiments, demi-vies 12 à 96 h) | moyen | faible | oui |
| 3c | **Météo réellement prévue** et ensoleillement (autoconsommation photovoltaïque à midi, éclairage) via l'API Historical Forecast d'Open-Meteo (archives des prévisions depuis 2021, gratuite pour un usage non commercial, sans clé) | rend le résultat honnête (on retire l'hypothèse de météo parfaite) ; l'ensoleillement aide de mai à août | moyen | oui (attribution CC BY 4.0) |
| 4 | **Moyenne de 3 graines** du meilleur réseau | 2 à 5 % en général | nul (déjà calculées sur le test) | oui |
| 5 | **TabPFN-TS** (modèle de fondation tabulaire) : en tête de fev-bench sur les tâches avec covariables d'après ses auteurs | à tester | faible (zéro-shot) | oui en local (poids à télécharger, licence à accepter) |
| 6 | **Fine-tuning de Chronos-2** dans AutoGluon (LoRA) | modeste : 3 à 6 % selon une étude, parfois négatif sur les charges agrégées (FETS) | moyen (GPU) | oui |
| 7 | Hybride **GAM + réseau** (le GAM capte température et calendrier, le réseau les résidus) | moyen ; le GAM est l'outil de référence d'EDF | moyen | oui |
| 8 | Modèles plus gros : Chronos-3-base et large (1,5 milliard de paramètres, tient sur 8 Go) | faible : EnergyBench trouve que la taille compte bien moins que les covariables | nul | oui |

## 3. Peut-on utiliser Hugging Face gratuitement pour de plus gros modèles ?

Sans dépenser de crédit, **non, et ce n'est pas utile** :

- **ZeroGPU** (compte gratuit) : environ 5 minutes de GPU par jour, avec en plus une limite de lancements
  signalée sur le forum. Un backtest de 12 plis prend des dizaines de minutes : c'est inutilisable.
- **Inference Providers** et **Jobs** : ils consomment des crédits ou sont payants, donc exclus.
- **Spaces CPU gratuits** (2 vCPU, 16 Go) : plus lents que ta machine.
- **Ta RTX 5050 (8 Go) suffit déjà** pour les plus gros modèles utiles : Chronos-3-large (1,5 milliard de
  paramètres) passe en bf16. Les modèles plus gros (TimesFM, Moirai) ont des licences non commerciales
  et n'apportent pas plus d'après EnergyBench.

Hors Hugging Face, Kaggle et Colab offrent du GPU gratuit sans carte bancaire, mais avec un quota d'heures
par semaine : c'est un équivalent de crédit, donc exclu par ta règle.

## 4. Un seul environnement pour tout

Vérifié le 11/12/2026 : la dernière AutoGluon (nightly 1.6.4b20261210) annonce `chronos-forecasting<2.4`,
mais n'utilise que des modules toujours présents dans la 3.0 (`chronos2`, `chronos_bolt`). En forçant la
3.0 (`overrides-ml.txt`), **un seul environnement** fait tourner AutoGluon (Chronos-2, T0, Toto-2,
tabulaires), Chronos-3, Timestral, TiRex-2 et T0, avec exactement les mêmes scores qu'en environnements
séparés. Ce même fichier sert à l'image Docker d'entraînement (`docker/ml.Dockerfile`) et à Airflow.

## Sources

- EnergyBench : <https://arxiv.org/abs/2611.07784>
- WattCast, prévision J-1 France comparée à RTE : <https://github.com/medouaishamdi/wattcast>
- LightGBM France J+1 : <https://github.com/rumi17Git/France-Power-Forecast-using-LightGBM>
- Méthodes adaptatives (Kalman, GAM) pendant le confinement, France : <https://arxiv.org/abs/2009.06527>
- Agrégation de modèles adaptatifs : <https://www.nature.com/articles/s41598-023-42488-1>
- Prévision probabiliste adaptative (GAM + Kalman) : <https://arxiv.org/abs/2301.10090>
- Jours fériés et ponts en France : <https://arxiv.org/abs/1803.09590>
- Modèles GNN et de fondation sur la charge française : <https://arxiv.org/abs/2507.03690>, <https://arxiv.org/abs/2609.24609>
- Adaptation LoRA de modèles de fondation pour la charge : <https://arxiv.org/abs/2610.28200>
- FETS (fine-tuning de Chronos-2 sur l'énergie) : <https://arxiv.org/abs/2604.22328>
- TabPFN-TS : <https://arxiv.org/abs/2501.02945> ; t0 : <https://arxiv.org/abs/2609.24559>
- Open-Meteo, API Historical Forecast : <https://open-meteo.com/en/docs/historical-forecast-api>
- Quotas ZeroGPU : <https://lanmao.ai/o/huggingface-zerogpu-free-daily-gpu/>
