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
# {"forecast_mw": [64895.6, 61842.3, ...], "model_version": "b5903a8"}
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
jamais un 500**. Le journal note la version au chargement puis la latence de chaque requête (1 à 3 ms).

À partir de la seule température reçue, le service calcule lui-même les variables que le modèle
déployé a apprises : degrés-jours de chauffage (< 16 °C) et de climatisation (> 22 °C), moyennes de la
température sur 24 h et 72 h (inertie des bâtiments). Le contrat ne change donc pas pour le client.

## Le modèle déployé

**CNN-1D « contrat + température »** : les 7 variables du contrat, plus les 4 variables que le service
déduit de la température. 111 800 paramètres, fenêtre de 168 h. Il a été choisi sur le dev 2023 parmi
tous les réseaux que le contrat permet de servir. Il est réentraîné sur les 5 dernières années jusqu'au
31/12/2024 et exporté en ONNX (écart avec PyTorch : 2,4·10⁻⁷). Il est servi sans PyTorch (image de
426 Mo) et promu dans MLflow sous `conso-j1@production` (version 2 ; la version 1 était le GRU au contrat).

| Réseau, entrées | Dev 2023 (choix) | Test 2024 (mesure) | Servable avec le contrat ? |
|---|---|---|---|
| **CNN-1D, contrat + température dérivée (déployé)** | **697** | **672** | oui, le service calcule les dérivées |
| GRU, contrat + température dérivée | 801 | | oui |
| GRU, contrat seul (déployé avant, version 1) | 712 | 766 | oui |
| CNN-1D, contrat seul | 723 | 687 | oui |
| LSTM, contrat seul | 904 | 711 | oui |
| GRU, contrat + 8 villes | 811 | | non : il faudrait élargir le contrat |
| CNN-1D, contrat + 8 villes | 754 | | non |

Une approximation subsiste côté service. Les 71 premières heures de l'historique n'ont pas 72 heures de
passé ; leur moyenne sur 72 h porte donc sur les heures disponibles, alors qu'à l'entraînement elle
voyait tout le passé. Dès la 72e heure, les valeurs sont identiques (`tests/entrainement/test_inference.py`).
Mesuré sur les 84 jours des plis de test 2024 avec le modèle de production, cet écart vaut 65 MW en moyenne par
prévision et ajoute environ 12 MW de MAE (641 contre 629). La correction est listée dans les axes
d'amélioration.

Le meilleur ensemble (565 à 573 MW, voir plus bas) n'est pas servi : il demande AutoGluon et Chronos-3,
donc PyTorch et plusieurs Go, ce que le contrat (ONNX, image < 1 Go) exclut.

Fichiers : `models/model.onnx`, `models/meta.json` (variables du contrat, colonnes internes, mu, sigma,
mu_f, sigma_f, git_hash, références de dérive), `models/README.md` (model card publiée sur le Hub),
`models/model.pt`.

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
| | NHITS + températures des 8 villes | 806 | 834 | 1,7 % |
| | TiDE (Darts) | 766 | 729 | 1,5 % |
| | TiDE + températures des 8 villes | 777 | | |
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

## Mêmes entrées pour tous, ou le meilleur de chacun ?

Deux choses différentes sont communes à tous les modèles :

- **Le protocole** (mêmes plis, prévision à minuit, cible masquée, même métrique). C'est une consigne
  (J3 : « toutes les méthodes sur les mêmes plis walk-forward et le même horizon ») et c'est ce qui rend
  le tableau comparable. Il ne change jamais.
- **Les entrées.** Aucune consigne ne les impose, sauf pour le **modèle servi** : le contrat J4 fixe ce
  que le client envoie (168 × 7 et 24 × 6). Ailleurs, chaque modèle peut recevoir ce qui lui convient le
  mieux.

Ce qui a été fait :

- Pour nos réseaux, le jeu de variables est **un hyperparamètre réglé par Optuna sur le dev**. Le GRU a
  choisi le jeu « complet », le CNN et le LSTM « complet + 8 villes ».
- Pour les modèles de bibliothèque (TiDE, NHITS, TimesFM), une première passe a utilisé le même jeu pour
  tous, par simplicité. Une seconde passe leur a donné les températures des 8 villes.
- Pour le modèle servi, on a cherché la meilleure combinaison **compatible avec le contrat**. Le service
  déduit lui-même de la température reçue tout ce qui peut l'être.

Ce que ça donne : le « lieu » (températures par ville) n'aide pas systématiquement.

| Modèle | Entrées de base (dev) | + 8 villes (dev) | Effet |
|---|---|---|---|
| CNN-1D (Optuna) | | 744 | Optuna a préféré les villes |
| LSTM (Optuna) | 841 (meilleur essai sans villes) | 786 | gain |
| GRU au contrat | 712 | 811 | perte |
| CNN au contrat + température | 697 | 754 | perte |
| TiDE | 766 | 777 | perte |
| NHITS | 861 | 806 | gain sur le dev, perte au test (820 → 834) |

Huit températures supplémentaires, très corrélées entre elles, ajoutent surtout du bruit et du
sur-apprentissage. Une moyenne bien pondérée en résume l'essentiel. Ce qui aide nettement, en revanche,
c'est de **dériver la température** : degrés-jours de chauffage et de climatisation, moyennes sur 24 et
72 h (CNN au contrat : 723 → 697 sur le dev, 687 → 672 au test).

## Le cheminement : tous les essais, dans l'ordre

Chaque étape répond à une question ; chaque décision est prise sur le dev 2023 (MAE en MW, dev / test).

| # | Question | Essai | Dev / test | Décision |
|---|---|---|---|---|
| 1 | Quelle est la barre à battre ? | naïves : dernière valeur, J-7, veille | 2 809 / 2 486 (veille) | la veille devient la référence |
| 2 | Un modèle statistique suffit-il ? | SARIMA, SARIMAX + température, + calendrier, ordre (2,0,1) | 1 940 / 1 933 (meilleur) | SARIMAX temp. + calendrier ; il rate les fériés (1er mai : 6 000 MW d'erreur) |
| 3 | Le deep learning apporte-t-il quelque chose ? | MLP fenêtré, GRU, CNN-1D, LSTM ; normalisation sur le train, clipping, early stopping | GRU 693 / 673, CNN 744 / 663 | oui, l'erreur est divisée par 3 par rapport à SARIMAX |
| 4 | Quels réglages ? | Optuna (TPE + élagage) : lr, taille, dropout, fenêtre, historique, variables, sortie résiduelle | voir `configs/` | prévoir l'écart à la veille (sortie résiduelle) stabilise tout |
| 5 | Que vaut l'AutoML ? | AutoGluon Tabular medium / best, niveau ou écart à la veille | 783 / 687 (best, écart) | bon, mais derrière nos réseaux |
| 6 | Et les modèles pré-entraînés ? | Chronos-3 small / base / large, TimesFM 3.0, Moirai 1.1 | Chronos-3-base 786 / 710 | intéressants en ensemble, faibles seuls |
| 7 | Les bibliothèques de séries temporelles ? | Nixtla (MSTL, NHITS), Darts (TiDE) | TiDE 766 / 729 | TiDE est le meilleur modèle « clé en main » |
| 8 | Combiner les modèles ? | moyenne, médiane, top-k, sélection gloutonne, poids optimisés ; choix par validation croisée | 628 / 565 | gros gain : les familles se complètent |
| 9 | Meilleurs seulement ou tout le monde ? | 15 modèles, 12 stratégies | glouton 609 / 573 ; tous 835 / 776 | ni l'un ni l'autre : des modèles assez bons et différents |
| 10 | Plus d'information calendaire ? | vacances scolaires A/B/C, température pondérée par la population | GRU 844 contre 693 | rejeté |
| 11 | Corriger avec l'erreur de la veille (idée d'EDF) ? | `p + a·e(J-1,h) + b·moyenne e(J-1)` | ±1 % | rejeté |
| 12 | Et en conditions réelles ? | température prévue la veille (Open-Meteo, GFS), recalée sur 30 jours | ensemble 624 au test | +10 % d'erreur : le coût de la météo prévue |
| 13 | Le meilleur LSTM ? | Optuna, 20 essais | 786 / 705 (contre 825 / 764 à la main) | gain réel, mais toujours derrière le GRU |
| 14 | Que servir avec le contrat J4 (7 variables) ? | GRU, CNN, LSTM au contrat | GRU 712 / 766 | GRU déployé (version 1) |
| 15 | Peut-on tirer plus de la température sans changer le contrat ? | degrés-jours et moyennes 24/72 h calculés par le service | CNN 697 / 672 | **CNN déployé (version 2)** |
| 16 | Et le lieu (8 villes) ? | réseaux au contrat, TiDE, NHITS | voir le tableau ci-dessus | rejeté pour le modèle servi |

Modèles préparés mais non évalués sur les 12 plis : Timestral, TiRex-2 et T0 (environnement prêt,
temps de calcul). TimeGPT (Nixtla) est exclu : c'est une API payante à crédits.

## Axes d'amélioration

Par gain attendu, du plus sûr au plus spéculatif :

1. **Servir un ensemble.** Moyennes de modèles mesurées sur le dev (MAE) :
   - réseaux déjà servables avec le contrat : CNN contrat+temp + GRU contrat = 672, contre 697 pour le
     CNN seul ; ajouter le CNN contrat donne 671 ;
   - avec TiDE et NHITS : 616 (CNN contrat+temp + GRU contrat + TiDE + NHITS). Leurs erreurs sont
     peu corrélées à celles de nos réseaux (0,4 à 0,65, contre 0,75 à 0,87 entre nos réseaux), d'où le
     gain. Mais ils utilisent le jour de l'année, les ponts et la fin d'année, que le contrat ne transmet
     pas (pas de date). Il faudrait les réentraîner avec les seules variables du contrat, puis les
     exporter en ONNX.
   Ces scores choisissent la meilleure combinaison parmi 127 sur le dev lui-même : ils sont un peu
   optimistes, et seule la combinaison retenue serait mesurée au test.
2. **Supprimer l'approximation des moyennes glissantes** (environ 12 MW) : soit allonger l'historique
   de température du contrat (240 h), soit n'utiliser les moyennes que sur les 24 h à prévoir.
3. **La météo prévue à l'entraînement** : apprendre sur des températures prévues plutôt qu'observées,
   pour que le modèle connaisse l'erreur de prévision qu'il subira en service.
4. **Plus de variables météo** : vent, nébulosité, rayonnement, humidité (voir la section suivante).
5. **Plusieurs graines et une moyenne** pour chaque réseau : le dev est bruité (le LSTM au contrat passe
   de 904 sur le dev à 711 au test).
6. **Réglage Optuna du CNN au contrat + température**, qui reprend aujourd'hui le réglage du CNN complet.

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
pytest -q                                    # 45 tests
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
