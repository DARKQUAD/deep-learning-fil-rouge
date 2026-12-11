# Veille : modèles Hugging Face et équivalents d'AutoGluon pour la prévision J+1

*Recherche du 11/12/2026 (Hub Hugging Face et web). Les chiffres de benchmark viennent des cartes des
modèles, écrites par leurs auteurs : ils restent à vérifier sur **notre** protocole (12 plis 2024, MAE en MW).*

## 1. Ce qu'il nous faut

| Critère | Pourquoi |
|---|---|
| **Covariables connues à l'avance** (température prévue, calendrier, fériés) | Indispensable pour la conso : sur EnergyBench (benchmark live des marchés européens, nov. 2026), les covariables réduisent l'erreur des modèles de fondation de 37 à 51 %. |
| Horizon 24 pas horaires, contexte ≥ 168 h (idéalement plusieurs semaines) | Protocole du projet. |
| Licence compatible avec un service public sur un Space HF | Le jury appelle le service. |
| Taille raisonnable sur CPU | Space gratuit = CPU ; la grille demande une image allégée (ONNX, sans PyTorch). |
| Intégration simple (AutoGluon, ONNX) | Moins de code à maintenir et à expliquer. |

## 2. Modèles de fondation trouvés sur le Hub (tâche `time-series-forecasting`)

| Modèle | Taille | Covariables futures | Licence | Remarque pour le projet |
|---|---|---|---|---|
| [amazon/chronos-3](https://huggingface.co/amazon/chronos-3-small) (tiny → large) | 25 M → 1,5 G | oui | Apache-2.0 | Sorti le 04/12/2026. D'après sa carte, meilleur zéro-shot sur fev-bench, GIFT-Eval et TIME, et même `tiny` dépasse Chronos-2. Contexte 32 768 pas, 103 quantiles. **Pas encore de fine-tuning**, **pas encore dans les presets d'AutoGluon 1.6.3** (vérifié dans le paquet installé) : s'utilise via `chronos-forecasting>=3.0`. |
| [autogluon/chronos-2](https://huggingface.co/autogluon/chronos-2) et [chronos-2-small](https://huggingface.co/autogluon/chronos-2-small) | 120 M / 28 M | oui | Apache-2.0 | **Déjà intégré à AutoGluon 1.6.3** (zéro-shot + fine-tuning), c'est ce que lance `scripts/run_autogluon.py`. |
| [OpenSTEF/chronos-2-onnx](https://huggingface.co/OpenSTEF/chronos-2-onnx) | 120 M | oui | Apache-2.0 | Export **ONNX** de Chronos-2 fait pour l'énergie (écart max 1e-5 avec PyTorch en fp32, variante int8). Seule option trouvée pour servir un modèle de fondation **sans PyTorch**, donc compatible avec notre image ONNX. Publié le 07/12/2026, encore très peu utilisé : à tester avant d'y croire. |
| [mistralai/Timestral](https://huggingface.co/mistralai/Timestral-28M) (5M, 28M, 123M, 209M) | 5 M → 209 M | oui (passées et futures, numériques ou catégorielles) | MIT modifiée : interdite aux entreprises > 20 M$ de CA mensuel | En tête des trois benchmarks selon sa carte (GIFT-Eval MASE 0,658). Licence sans problème pour un projet d'école. Le 28M est un bon compromis CPU. |
| [theforecastingcompany/t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma) | 256 M | oui (calendrier, fériés, météo prévue) | Apache-2.0 | Sa carte montre justement une prévision de la **demande électrique française** (données Enedis) avec jours fériés. |
| [NX-AI/TiRex-2](https://huggingface.co/NX-AI/TiRex-2) | — | oui | Apache-2.0 | Architecture **récurrente (xLSTM)** : bon pont avec la partie LSTM du cours. Selon son article (NeurIPS 2026), devant Chronos-2 avec covariables passées seules, derrière quand il y a des covariables futures (notre cas). |
| [ibm-granite/granite-timeseries-ttm-r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) | 1 → 35 M | oui (exogènes) | Apache-2.0 | Très rapide sur CPU (~180 séries/s annoncées), fine-tuning avec peu de données. Bon candidat si le Space doit rester léger. |
| [google/timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch) | — | — | **non commerciale** | À éviter pour le service public. |
| [Salesforce/moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small) | — | — | **CC-BY-NC**, recherche | Idem. |
| [h2oai/timeh2o-v1](https://huggingface.co/h2oai/timeh2o-v1) | — | ? | accès restreint | Carte non lisible sans demande d'accès. |

Les modèles « électricité » spécialisés du Hub (Autoformer, GridTST…) datent de 2023 et sont entraînés sur
ElectricityLoadDiagrams (370 clients portugais) : aucun n'est adapté à la consommation nationale française.

### Deux mises en garde

1. **Contamination possible.** Les données RTE éCO2mix 2012-2024 sont publiques ; un modèle pré-entraîné en
   2026 a pu voir 2024 dans son corpus (les cartes listent GIFT-Eval Pretrain, chronos_datasets, etc.).
   Son score sur nos plis 2024 peut donc être optimiste ; EnergyBench et Meyer et al. pointent ce risque.
   À écrire dans le rapport, et à vérifier dans la liste des jeux de pré-entraînement avant de conclure.
2. **Pas un des « trois réseaux ».** La grille demande trois familles **entraînées et diagnostiquées par nous**
   (MLP, GRU/LSTM, CNN-1D) ; le jury « préférera un GRU bien compris à un Transformer copié ». Un modèle de
   fondation sert de **référence zéro-shot** dans le tableau (ce que vaut l'état de l'art sans entraînement),
   pas de quatrième réseau.

## 3. Équivalents d'AutoGluon

| Outil | Ce qu'il fait | Proximité avec notre besoin |
|---|---|---|
| **Nixtla** : [StatsForecast](https://github.com/Nixtla/statsforecast), [MLForecast](https://github.com/Nixtla/mlforecast), [NeuralForecast](https://github.com/Nixtla/neuralforecast) | Statistique rapide (AutoARIMA, AutoETS, MSTL), LightGBM avec retards et exogènes, réseaux `Auto*` (AutoNHITS, AutoTFT, AutoLSTM) réglés par Optuna ou Ray ; exogènes futures, passées et statiques. | **Le plus proche**, et plus pédagogique qu'AutoGluon : on voit chaque brique. MLForecast reproduit notre formulation tabulaire ; `AutoLSTM` est directement comparable à notre GRU réglé par Optuna. |
| [FLAML](https://microsoft.github.io/FLAML/docs/Examples/AutoML-Time%20series%20forecast) (Microsoft) | AutoML à budget de temps ; tâche `ts_forecast` qui transforme le problème en régression supervisée, plus Prophet, ARIMA, SARIMAX, Holt-Winters. | Équivalent léger d'AutoGluon **Tabular** ; rapide sur CPU. |
| [Darts](https://unit8co.github.io/darts/) (Unit8) | API unique pour statistique, ML et réseaux ; covariables passées et futures ; `historical_forecasts` pour le walk-forward ; travaux 2026 sur le zéro-shot. | Pas un AutoML complet (pas de sélection automatique), mais très bon pour le backtest. |
| [sktime](https://www.sktime.net/) | Cadre type scikit-learn pour les séries, AutoETS/AutoARIMA, recherche d'hyperparamètres temporelle. | Comparé à AutoGluon dans un benchmark de 2024. |
| AutoTS | AutoML de séries (génétique), multivarié. | Cité comme l'autre AutoML de référence dans TSGym (2025). |
| [OpenSTEF](https://lfenergy.org/projects/openstef/) (LF Energy, v4.x) | Prévision court terme **dédiée à l'énergie** : pipelines, modèles compatibles scikit-learn, ensemble méta-appris (v4), checkpoints ONNX de modèles de fondation. | **Équivalent métier** ; listé sur le [portail open source de RTE](https://opensource.rte-france.com/projects/openstef). Bon argument de soutenance (« ce que fait l'industrie »). |
| H2O AutoML, Azure AutoML, Oracle AutoMLx | AutoML génériques ou cloud. | Moins adaptés : cloud ou séries traitées comme du tabulaire. |

## 4. Recommandation

1. **Garder AutoGluon** comme AutoML principal (installé, Chronos-2 intégré, deux formulations déjà codées).
2. **Ajouter une ligne « modèles de fondation zéro-shot »** au tableau, sur le même protocole et les mêmes
   covariables : Chronos-2 (via AutoGluon), **Chronos-3-small** et **Timestral-28M**. Coût faible (pas
   d'entraînement), et la question du jury « que vaut l'état de l'art ? » est réglée.
3. **Un second AutoML pour contrôler AutoGluon** : Nixtla (MLForecast + NeuralForecast `AutoLSTM`/`AutoNHITS`)
   est le meilleur choix ; FLAML si l'on veut seulement un contrôle rapide de la partie tabulaire.
4. **Déploiement** : rester sur le réseau maison en ONNX (léger, expliqué) ; si un modèle de fondation gagne
   nettement, `OpenSTEF/chronos-2-onnx` permet de le servir sans PyTorch.
5. Mentionner OpenSTEF et EnergyBench dans la partie « limites et suite » de la soutenance.

### Où en sont nos chiffres (MAE en MW)

| Méthode | Dev 2023 (4 plis) | Test 2024 (12 plis) |
|---|---|---|
| Naïve : même heure la veille | 2 809 | 2 486 |
| SARIMA (1,0,1)(1,1,1)24 | 2 277 | 2 126 |
| SARIMAX + température et calendrier (retenu sur le dev) | 1 940 | 1 933 |

Les réseaux et AutoGluon sont à relancer (calculs interrompus le 19/11).

## Sources

- Cartes des modèles sur le Hub : liens dans le tableau §2.
- EnergyBench, benchmark live des prévisions day-ahead européennes : <https://arxiv.org/abs/2611.07784>
- fev-bench : <https://arxiv.org/abs/2509.26468> ; TiRex-2 : <https://arxiv.org/abs/2607.01204>
- Benchmark AutoML séries temporelles : <https://arxiv.org/abs/2407.16445> ; TSGym : <https://arxiv.org/abs/2509.17063>
- NeuralForecast (exogènes, modèles Auto) : <https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/01_overview>
- FLAML séries temporelles : <https://microsoft.github.io/FLAML/docs/Examples/AutoML-Time%20series%20forecast>
- OpenSTEF : <https://lfenergy.org/projects/openstef/>, <https://pypi.org/project/openstef/>
- Darts, notes de version : <https://unit8co.github.io/darts/release_notes/RELEASE_NOTES.html>
