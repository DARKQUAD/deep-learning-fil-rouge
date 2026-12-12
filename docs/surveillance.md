# Surveillance et ré-entraînement du modèle servi

Le service ne lève aucune erreur quand le monde change : un capteur de température décalé ou une crise
comme celle de l'hiver 2022 donnent toujours 24 nombres, simplement faux. Seule la comparaison des
prévisions à la réalité le montre. Trois dérives, trois mesures :

| Dérive | Ce qu'on mesure | Quand on le sait | Seuil d'alerte |
|---|---|---|---|
| **Entrées** (feature drift) | PSI de la température et de la consommation des 7 derniers jours, comparées aux **mêmes mois** des années d'entraînement (déciles stockés dans `models/meta.json`, clé `reference_psi`) | tout de suite | PSI > 0,25 (0,1 à 0,25 : à surveiller) |
| **Domaine** | part des températures hors de la plage vue à l'entraînement (quantiles 0,5 % et 99,5 %, clé `plages_entrainement`) | tout de suite | plus de 5 % des heures |
| **Performance** (concept drift) | MAE glissante sur 7 jours du modèle servi, comparée à sa MAE de référence et à la naïve « même heure la veille » | le lendemain | MAE > 1,25 × référence, ou modèle moins bon que la naïve |

Pourquoi comparer au même mois : une semaine de janvier comparée à l'année entière donne un PSI
supérieur à 0,25 chaque hiver, sans aucune dérive. Le cours le rappelle aussi : les seuils d'usage
supposent des tirages indépendants, alors que 168 heures consécutives sont très corrélées. Les seuils
sont donc des conventions de départ, à régler sur l'historique.

## Décision

Code : `src/conso/retrain.py` (`surveiller`, `reentrainer`, `psi`). Le DAG Airflow
`airflow/dags/conso_reentrainement.py` les enchaîne chaque jour : ingestion DuckDB, contrôles qualité,
surveillance, puis une branche.

1. **Rien** si aucune alerte.
2. **Ré-entraîner** si une alerte se déclenche, et dans tous les cas une fois par semaine (données
   jusqu'au dimanche soir).
3. **Challenger contre champion** : même famille et même réglage, entraîné sur tout ce qui précède les
   14 derniers jours, puis mesuré sur ces 14 jours (jamais vus). Il est **promu** seulement s'il bat la
   naïve et ne dégrade pas le champion de plus de 5 % sur ces mêmes jours.
4. **Promotion** : ré-entraînement sur tout l'historique, export ONNX, test d'équivalence (atol 1e-4),
   nouveau `meta.json` (nouveau hash Git, nouvelles références de dérive), run MLflow, puis push sur
   `main` : le workflow teste, publie le modèle sur le Hub et redéploie le Space.

## Ce que voit l'exploitant

- Le journal du service : la version chargée au démarrage (`modèle chargé model=... version=...`) puis
  la latence de chaque requête (`predict ... latence_ms=...`).
- MLflow : un run par surveillance et par ré-entraînement (MAE du champion, du challenger et de la naïve,
  PSI, décision).
- DuckDB : schéma `suivi` (`controles`, `derive`, `reentrainements`).

## Limites

- La MAE n'est connue que le lendemain : une dérive brutale coûte au moins un jour d'erreur.
- Sur une date passée simulée, le champion a pu voir les jours de validation, ce qui l'avantage face au
  challenger : la règle de promotion est donc prudente.
- Le PSI de la consommation réagit aussi aux changements de comportement voulus (sobriété de 2022-2023) :
  dans ce cas, un ré-entraînement est justement la bonne réponse.
