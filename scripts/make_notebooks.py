"""Génère les notebooks d'analyse (notebooks/*.ipynb) ; ils se relancent ensuite de haut en bas.

Les notebooks lisent les résultats bruts produits par les scripts (``results/``, ``configs/``) : les
calculs longs (SARIMAX, Optuna, AutoGluon) restent dans les scripts, suivis dans MLflow.

    python scripts/make_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """\
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from conso.features import load_raw, load_frame, TARGET
from conso.protocol import load_all, score_table

%matplotlib inline
pd.set_option("display.precision", 1)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RES = ROOT / "results"
"""


def nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    book.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells
    ]
    return book


EXPLORATION = [
    (
        "md",
        "# 01 — Exploration et audit des données\n\nConsommation électrique horaire France (RTE éCO2mix, "
        "2012-2024), température moyenne et de huit villes, jours fériés. Objectif : vérifier la qualité du "
        "fichier et repérer les régularités que les modèles devront capter.",
    ),
    ("code", SETUP),
    ("code", "raw = load_raw()\nprint(raw.shape)\nraw.head()"),
    ("md", "## Audit\nValeurs manquantes, doublons, trous, changements d'heure, fériés."),
    (
        "code",
        """\
idx = raw.index
audit = {
    "lignes": len(raw),
    "début": idx.min(), "fin": idx.max(),
    "valeurs manquantes": int(raw.isna().sum().sum()),
    "horodatages dupliqués": int(idx.duplicated().sum()),
    "trous (> 1 h)": int((np.diff(idx.asi8) != 3_600 * 10**9).sum()),
}
heures_par_jour = pd.Series(1, index=idx).groupby(idx.date).sum()
audit["jours à 23 h / 25 h (changement d'heure)"] = (int((heures_par_jour == 23).sum()), int((heures_par_jour == 25).sum()))
pd.Series(audit, dtype=object)""",
    ),
    (
        "code",
        """\
from conso.features import french_holidays
ferie_lib = pd.Series(french_holidays(idx).astype(bool), index=idx)
print("désaccords holidays.France / colonne jour_ferie :", int((ferie_lib != raw["jour_ferie"].astype(bool)).sum()))""",
    ),
    (
        "md",
        "Aucune valeur manquante ni trou ; les fériés recalculés coïncident avec la colonne : l'API pourra "
        "les recalculer sans les demander.",
    ),
    ("md", "## Tendance et saisonnalités"),
    (
        "code",
        """\
fig, ax = plt.subplots(2, 1, figsize=(12, 6))
raw[TARGET].resample("W").mean().plot(ax=ax[0], title="Moyenne hebdomadaire (MW)")
raw[TARGET].loc["2024-01-08":"2024-01-21"].plot(ax=ax[1], title="Deux semaines de janvier 2024")
plt.tight_layout()""",
    ),
    (
        "code",
        """\
d = raw.assign(heure=idx.hour, saison=np.select([idx.month.isin([12, 1, 2]), idx.month.isin([6, 7, 8])], ["hiver", "été"], "mi-saison"))
d.groupby(["heure", "saison"])[TARGET].mean().unstack().plot(figsize=(8, 4), title="Profil journalier moyen (MW)")""",
    ),
    (
        "code",
        """\
jours = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
prof = raw.groupby(idx.dayofweek)[TARGET].mean()
prof.index = jours
prof.plot.bar(figsize=(6, 3), title="Consommation moyenne par jour de semaine (MW)")""",
    ),
    (
        "md",
        "## Effet de la température\nRelation en « crosse de hockey » : forte hausse sous ~16 °C (chauffage), "
        "légère hausse au-dessus de ~22 °C (climatisation). D'où les degrés-jours HDD/CDD.",
    ),
    (
        "code",
        """\
jour = raw.resample("D").agg({TARGET: "mean", "temperature_c": "mean"})
ax = jour.plot.scatter("temperature_c", TARGET, s=3, alpha=0.4, figsize=(6, 4), title="Moyenne journalière")
ax.axvline(16, color="red", ls="--"); ax.axvline(22, color="orange", ls="--")""",
    ),
    ("md", "## Jours fériés et autocorrélation"),
    (
        "code",
        """\
jf = raw.assign(ferie=raw["jour_ferie"].astype(bool), ouvre=idx.dayofweek < 5)
ratio = jf[jf.ouvre].groupby("ferie")[TARGET].mean()
print(f"Un férié en semaine consomme {100 * (1 - ratio[True] / ratio[False]):.1f} % de moins qu'un jour ouvré")""",
    ),
    (
        "code",
        """\
from statsmodels.graphics.tsaplots import plot_acf
fig, ax = plt.subplots(figsize=(10, 3))
plot_acf(raw[TARGET].loc["2023"], lags=24 * 8, ax=ax)
ax.set_title("Autocorrélation (2023) : pics à 24 h et 168 h")""",
    ),
    (
        "md",
        "## Ruptures de régime\nCovid (printemps 2020) et sobriété (hiver 2022-2023) : la consommation de 2023-2024 "
        "est plus basse à température égale. Les modèles sont donc ré-entraînés à chaque pli et la fenêtre "
        "d'historique utilisée est un hyperparamètre (2, 3 ou 5 ans).",
    ),
    (
        "code",
        """\
an = raw.groupby(idx.year).agg(conso=(TARGET, "mean"), temp=("temperature_c", "mean"))
an.plot(secondary_y="temp", figsize=(8, 3), title="Moyenne annuelle")""",
    ),
]

BASELINES = [
    (
        "md",
        "# 02 — Baselines et SARIMAX\n\nProtocole commun : 12 plis 2024 (7 premiers jours de chaque mois, 2 016 h), "
        "prévision à minuit des 24 heures suivantes. Les choix (variante SARIMAX) sont faits sur 4 plis 2023.",
    ),
    ("code", SETUP),
    (
        "code",
        """\
from conso.baselines import NaiveLast, NaiveSeasonal
from conso.protocol import evaluate, make_folds, test_folds
frame = load_frame()""",
    ),
    ("md", "## Contrôle : on retrouve les chiffres du TP3 (plis janvier, mai, août 2024)"),
    (
        "code",
        """\
tp3 = make_folds(frame.index, 2024, [1, 5, 8])
naives = [lambda _: NaiveLast(), lambda _: NaiveSeasonal(24), lambda _: NaiveSeasonal(168)]
score_table([evaluate(m, frame, tp3, verbose=False) for m in naives])""",
    ),
    (
        "md",
        "Valeurs du cours : veille 2 877, J-7 3 774, dernière valeur 4 420 MW. Le protocole est identique.",
    ),
    ("md", "## Les 12 plis 2024"),
    (
        "code",
        """\
naive_test = [evaluate(m, frame, test_folds(frame.index), verbose=False) for m in naives]
score_table(naive_test)""",
    ),
    (
        "md",
        "## SARIMA / SARIMAX\nAjustés par `scripts/run_baselines.py` (plusieurs minutes par pli) ; on relit leurs "
        "prévisions. Choix de la variante sur le dev 2023 :",
    ),
    (
        "code",
        """\
choix = json.loads((RES / "dev" / "choix_sarimax.json").read_text(encoding="utf-8"))
print("retenu :", choix["retenu"])
pd.Series(choix["mae_dev"], name="MAE dev 2023 (MW)").sort_values()""",
    ),
    (
        "code",
        """\
base = [e for e in load_all(RES / "test") if e.name.startswith(("Naïve", "SARIMA"))]
table = score_table(base)
table["gain vs veille (%)"] = 100 * (1 - table["MAE"] / table.loc["Naïve : même heure la veille", "MAE"])
table""",
    ),
    (
        "code",
        """\
pd.concat([e.scores_by_fold() for e in base], axis=1).plot.bar(figsize=(12, 4), title="MAE par pli (MW)")""",
    ),
    (
        "code",
        """\
from conso import plots
best = min(base, key=lambda e: e.scores["MAE"])
plots.forecast_vs_actual(best)""",
    ),
    (
        "md",
        "**Lecture.** La naïve « veille » est forte (forte persistance journalière) mais rate les lundis et les "
        "fériés ; SARIMAX avec température et calendrier corrige une partie de ces erreurs. C'est la référence "
        "à battre par les réseaux.",
    ),
]

RESEAUX = [
    (
        "md",
        "# 03 — Réseaux de neurones (MLP fenêtré, GRU, LSTM, CNN-1D)\n\nTous partagent la même tête : résumé de la "
        "fenêtre passée + covariables des 24 h futures → 24 sorties. Réglage Optuna sur les plis dev 2023, "
        "puis évaluation sur 2024 (graine 0, puis graines 1 et 2 pour la variance).",
    ),
    ("code", SETUP),
    ("md", "## Réglage des hyperparamètres (Optuna, plis dev 2023)"),
    (
        "code",
        """\
configs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "configs").glob("*.json"))
           if p.stem in ("mlp", "gru", "lstm", "cnn")}
pd.DataFrame({k: {"MAE dev": v["dev_MAE"], "essais": v["n_essais"], "élagués": v["n_elagues"], **v["params"]}
              for k, v in configs.items()}).T""",
    ),
    (
        "code",
        """\
tuned = [k for k in configs if (ROOT / "configs" / f"optuna_{k}.csv").exists()]  # MLP : réglage interrompu
fig, axes = plt.subplots(1, len(tuned), figsize=(4 * len(tuned), 3), sharey=True)
for ax, k in zip(np.atleast_1d(axes), tuned):
    t = pd.read_csv(ROOT / "configs" / f"optuna_{k}.csv")
    t = t[t["state"] == "COMPLETE"]
    ax.plot(t["number"], t["value"], "o", alpha=0.5); ax.plot(t["number"], t["value"].cummin(), "r-")
    ax.set_title(k); ax.set_xlabel("essai")
np.atleast_1d(axes)[0].set_ylabel("MAE dev (MW)")""",
    ),
    ("md", "## Résultats sur les 12 plis 2024"),
    (
        "code",
        """\
labels = ("MLP fenêtré", "GRU", "LSTM", "CNN-1D")
nets = [e for e in load_all(RES / "test") if e.name in labels]
ref = [e for e in load_all(RES / "test") if e.name in ("Naïve : même heure la veille",) or e.name.startswith("SARIMAX")]
table = score_table(nets + ref)
from conso.protocol import slug
meta = {e.name: json.loads((RES / "test" / f"{slug(e.name)}.json").read_text(encoding="utf-8")) for e in nets}
table["paramètres"] = pd.Series({k: v.get("n_params") for k, v in meta.items()})
table""",
    ),
    ("md", "## Variance selon la graine"),
    (
        "code",
        """\
seeds = load_all(RES / "test" / "graines")
rows = []
for e in nets:
    runs = [e] + [s for s in seeds if s.name.startswith(e.name + " (graine")]
    maes = [r.scores["MAE"] for r in runs]
    rows.append({"réseau": e.name, "n graines": len(maes), "MAE moyenne": np.mean(maes), "écart-type": np.std(maes, ddof=1) if len(maes) > 1 else np.nan,
                 "min": np.min(maes), "max": np.max(maes)})
pd.DataFrame(rows).set_index("réseau").sort_values("MAE moyenne")""",
    ),
    ("md", "## Courbes d'apprentissage (dernier pli, décembre 2024)"),
    (
        "code",
        """\
fig, axes = plt.subplots(1, 4, figsize=(16, 3), sharey=True)
for ax, lab in zip(axes, labels):
    p = RES / "test" / f"historique_{lab.replace(' ', '_')}.csv"
    if not p.exists():
        continue
    h = pd.read_csv(p)
    h = h[h["pli"] == h["pli"].iloc[-1]]
    ax.plot(h["train_loss_mw"].to_numpy(), label="train"); ax.plot(h["dev_mae_mw"].to_numpy(), label="validation (14 derniers jours)")
    ax.set_title(lab); ax.set_xlabel("epoch")
axes[0].set_ylabel("MAE (MW)"); axes[0].legend()""",
    ),
    (
        "md",
        "La perte d'entraînement est mesurée avec dropout, d'où un écart avec la validation ; l'arrêt précoce "
        "garde l'epoch de meilleure validation.",
    ),
    ("md", "## Ablation (meilleur réseau sur le dev)"),
    (
        "code",
        """\
abl = load_all(RES / "test" / "ablation")
if abl:
    best = min(nets, key=lambda e: configs[{v: k for k, v in zip(("mlp", "gru", "lstm", "cnn"), labels)}[e.name]]["dev_MAE"])
    t = score_table([best] + abl)[["MAE", "RMSE"]]
    t["écart vs complet (MW)"] = t["MAE"] - best.scores["MAE"]
    display(t)""",
    ),
    (
        "md",
        "**Lecture.** L'ablation mesure ce que chaque bloc d'information apporte : la température et le calendrier "
        "du lendemain sont les plus importants ; la sortie résiduelle (prédire l'écart à la veille) stabilise "
        "l'apprentissage.",
    ),
]

AUTOML = [
    (
        "md",
        "# 04 — AutoGluon et modèles de fondation\n\nD'abord nos propres modèles (notebooks 02-03), puis AutoGluon "
        "sur le même protocole, et enfin des modèles de fondation pré-entraînés utilisés sans entraînement "
        "(Chronos-3, Timestral) comme référence de l'état de l'art.",
    ),
    ("code", SETUP),
    ("md", "## Choix des variantes AutoGluon sur le dev 2023"),
    (
        "code",
        """\
ag = json.loads((ROOT / "configs" / "autogluon.json").read_text(encoding="utf-8"))
print("retenu Tabular :", ag.get("retenu_tabular"), "| retenu TimeSeries :", ag.get("retenu_timeseries"))
pd.Series(ag["mae_dev"], name="MAE dev 2023 (MW)").sort_values()""",
    ),
    ("md", "## Classements internes d'AutoGluon (dernier pli test)"),
    (
        "code",
        """\
for p in sorted((RES / "test" / "autogluon").glob("*.csv")):
    print(p.stem); display(pd.read_csv(p).head(8))""",
    ),
    ("md", "## Modèles de fondation en zéro-shot"),
    (
        "code",
        """\
fm_dev = [e for e in load_all(RES / "dev") if "zéro-shot" in e.name]
fm_test = [e for e in load_all(RES / "test") if "zéro-shot" in e.name]
pd.concat({"dev 2023": score_table(fm_dev)["MAE"], "test 2024": score_table(fm_test)["MAE"]}, axis=1).sort_values("test 2024")""",
    ),
    (
        "md",
        "Avec et sans covariables : l'apport de la température prévue et du calendrier est massif, comme dans "
        "EnergyBench. **Mise en garde :** ces modèles ont pu voir les données publiques RTE 2024 pendant leur "
        "pré-entraînement ; leur score 2024 est indicatif.",
    ),
    (
        "code",
        """\
test = load_all(RES / "test")
ag_test = [e for e in test if e.name.startswith("AutoGluon")]
score_table(ag_test + fm_test)""",
    ),
]

COMPARAISON = [
    (
        "md",
        "# 05 — Comparaison finale et analyse d'erreurs\n\nToutes les méthodes sur les mêmes 12 plis 2024 "
        "(2 016 heures). Le modèle déployé est choisi sur le dev 2023, pas sur ce tableau.",
    ),
    ("code", SETUP),
    (
        "code",
        """\
test = [e for e in load_all(RES / "test")]
table = score_table(test)
veille = table.loc["Naïve : même heure la veille", "MAE"]
table["gain vs veille (%)"] = 100 * (1 - table["MAE"] / veille)
table[["MAE", "RMSE", "MAPE", "biais", "gain vs veille (%)", "durée fit (s)"]]""",
    ),
    (
        "code",
        """\
ax = table["MAE"].sort_values().plot.barh(figsize=(8, 0.35 * len(table) + 1), title="MAE test 2024 (MW)")
ax.invert_yaxis()""",
    ),
    (
        "md",
        "## Ensembles choisis sans regarder le test\nProduits par `scripts/run_ensemble.py` : moyenne ou médiane des *k* "
        "meilleurs, sélection gloutonne (celle d'AutoGluon, qui garde les modèles **complémentaires**) et poids "
        "optimisés. La stratégie est choisie par validation croisée sur les 4 plis dev 2023 (ajustée sur 3, "
        "mesurée sur le 4e), puis appliquée une seule fois à 2024.",
    ),
    (
        "code",
        """\
cv = pd.read_csv(RES / "dev" / "ensembles_validation_croisee.csv", index_col=0)
cv""",
    ),
    (
        "code",
        """\
corr = pd.read_csv(RES / "dev" / "correlation_erreurs.csv", index_col=0)
fig, ax = plt.subplots(figsize=(0.45 * len(corr) + 3, 0.45 * len(corr) + 2))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7); ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
fig.colorbar(im, ax=ax, label="corrélation des erreurs (dev)")
ax.set_title("Deux modèles peu corrélés se complètent")""",
    ),
    (
        "code",
        """\
p = RES / "dev" / "ensemble_retenu.json"
if p.exists():
    ens = json.loads(p.read_text(encoding="utf-8"))
    print("stratégie retenue :", ens["strategie"])
    display(pd.Series(ens["poids"], name="poids").sort_values(ascending=False))
else:
    print("aucun ensemble ne bat le meilleur modèle seul en validation croisée")""",
    ),
    (
        "code",
        """\
dev = {e.name: e for e in load_all(RES / "dev")}
tst = {e.name: e for e in test}
rank = sorted([n for n in dev if n in tst and not n.startswith("Naïve")], key=lambda n: dev[n].scores["MAE"])""",
    ),
    ("md", "## Où se trompe le meilleur modèle ?"),
    (
        "code",
        """\
from conso import plots
best = tst[rank[0]]
print("meilleur sur le dev :", best.name, f"— MAE test {best.scores['MAE']:.0f} MW")
display(plots.error_by_hour(best)); display(plots.error_by_day(best))""",
    ),
    (
        "code",
        """\
from conso.features import french_holidays
days = pd.DatetimeIndex(best.index[::24])
err = pd.Series(np.abs(best.y_pred - best.y_true).mean(axis=1), index=days.strftime("%Y-%m-%d"))
fer = french_holidays(days).astype(bool)
kind = np.where(fer, "férié", np.where(days.dayofweek >= 5, "week-end", np.where(days.dayofweek == 0, "lundi", "autre jour ouvré")))
display(err.groupby(kind).agg(["mean", "count"]).rename(columns={"mean": "MAE (MW)", "count": "jours"}))
err.sort_values(ascending=False).head(8).rename("MAE du jour (MW)")""",
    ),
    ("code", "plots.forecast_vs_actual(best, '2024-05')"),
    ("md", "## Intervalles de prévision du modèle déployé"),
    (
        "code",
        """\
mp = ROOT / "models" / "metadata.json"
if mp.exists():
    m = json.loads(mp.read_text(encoding="utf-8"))
    print(m["nom"], "| MAE test", round(m["metriques_test_2024"]["MAE"]), "MW | couverture de l'intervalle à 80 % sur 2024 :", m.get("couverture_test_2024"))""",
    ),
    (
        "md",
        "## Conclusion\nVoir le README : tableau final, choix du modèle déployé, limites (température supposée "
        "parfaite, fériés et ponts, ruptures de régime) et pistes.",
    ),
]


def main() -> None:
    NB.mkdir(exist_ok=True)
    for name, cells in {
        "01_exploration": EXPLORATION,
        "02_baselines_sarimax": BASELINES,
        "03_reseaux": RESEAUX,
        "04_autogluon_fondation": AUTOML,
        "05_comparaison": COMPARAISON,
    }.items():
        nbf.write(nb(cells), NB / f"{name}.ipynb")
        print("écrit", name)


if __name__ == "__main__":
    main()
