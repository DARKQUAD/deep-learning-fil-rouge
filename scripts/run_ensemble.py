"""Ensembles de modèles : stratégie choisie par validation croisée sur le dev 2023, une mesure sur 2024.

À lancer quand toutes les méthodes ont des prévisions dans ``results/dev`` et ``results/test`` :

    python scripts/run_ensemble.py                                   # tous les candidats
    python scripts/run_ensemble.py --candidats GRU CNN "AutoGluon Tabular best" chronos-3-large \
        --nom "GRU + CNN + AutoGluon + Chronos-3"                    # une combinaison imposée

Avec ``--candidats``, la meilleure stratégie de combinaison (hors « meilleur modèle seul ») est
toujours enregistrée, et le tableau de validation croisée dit si elle bat le meilleur modèle seul.
Les prévisions dev de l'ensemble sont aussi enregistrées (poids ajustés sur ce même dev : à ne
servir qu'à régler la correction de la veille, pas à juger l'ensemble).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from conso import tracking
from conso.ensemble import STRATEGIES, aligned, cross_validate, error_correlation
from conso.protocol import Evaluation, load_all, score_table, slug

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXCLUDE = ("Naïve", "ensemble", "Ensemble")


def pick(names: list[str], patterns: list[str]) -> list[str]:
    """Pour chaque motif, la méthode dont le nom commence par lui (insensible à la casse)."""
    chosen = []
    for pat in patterns:
        hits = [n for n in names if n.lower().startswith(pat.lower())]
        if not hits:
            raise SystemExit(f"aucune méthode ne commence par « {pat} » parmi : {names}")
        chosen.append(min(hits, key=len))
    return sorted(set(chosen))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidats", nargs="+", help="débuts de noms des méthodes à combiner")
    parser.add_argument("--nom", help="nom de l'ensemble (sinon « Ensemble (<stratégie>) »)")
    parser.add_argument(
        "--meteo-prevue",
        action="store_true",
        help="mêmes choix (dev à météo observée), mesurés sur results/test_meteo_prevue",
    )
    args = parser.parse_args()
    dev = {e.name: e for e in load_all(OUT / "dev") if not e.name.startswith(EXCLUDE)}
    test_dir = OUT / ("test_meteo_prevue" if args.meteo_prevue else "test")
    suffix = " (météo prévue)"
    test = {
        e.name.removesuffix(suffix): dataclasses.replace(e, name=e.name.removesuffix(suffix))
        for e in load_all(test_dir)
        if not e.name.startswith(EXCLUDE) and "correction veille" not in e.name
    }
    names = sorted(set(dev) & set(test))
    if args.candidats:
        names = pick(names, args.candidats)
    print("candidats :", names)
    if len(names) < 2:
        raise SystemExit("il faut au moins deux méthodes évaluées sur le dev et sur le test")
    p_dev, y_dev, folds = aligned([dev[n] for n in names])
    p_test, y_test, _ = aligned([test[n] for n in names])

    corr = error_correlation(p_dev, y_dev)
    corr.to_csv(OUT / "dev" / "correlation_erreurs.csv")
    cv = cross_validate(p_dev, y_dev, np.repeat(folds, 24).reshape(y_dev.shape))
    cv.to_csv(OUT / "dev" / "ensembles_validation_croisee.csv")
    print(cv.round(1))

    best = cv.index[0]
    if best == "meilleur modèle seul":
        print("aucun ensemble ne bat le meilleur modèle seul en validation croisée")
        if not args.candidats:
            return
        best = next(i for i in cv.index if i != "meilleur modèle seul")
    comb = STRATEGIES[best](p_dev, y_dev)  # ajusté sur tout le dev
    ref, ref_dev = test[names[0]], dev[names[0]]
    label = f"Ensemble {args.nom} ({best})" if args.nom else f"Ensemble ({best})"
    label += suffix if args.meteo_prevue else ""
    ev = Evaluation(label, ref.index, y_test, comb.apply(p_test), ref.fold_names)
    ev_dev = Evaluation(label, ref_dev.index, y_dev, comb.apply(p_dev), ref_dev.fold_names)
    ev_dev.extra = {"attention": "poids ajustés sur ce même dev (score optimiste)", "candidats": names}
    if not args.meteo_prevue:
        ev_dev.save(OUT / "dev")
    ev.extra = {"strategie": best, "poids": comb.weights, "mediane": comb.median, "candidats": names}
    ev.save(test_dir)
    (OUT / "dev" / f"ensemble_retenu{'_' + slug(args.nom) if args.nom else ''}.json").write_text(
        json.dumps({"strategie": best, "poids": comb.weights}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with tracking.run(ev.name, tags={"split": "test", "famille": "ensemble"}):
        mlflow = tracking.setup()
        mlflow.log_params({"strategie": best, "n_candidats": len(names)})
        mlflow.log_dict(comb.weights, "poids.json")
        tracking.log_evaluation(ev, figures=True)
    print("poids :", {k: round(v, 3) for k, v in comb.weights.items()})
    print(score_table([ev] + [test[n] for n in comb.weights]).round(1).to_string())


if __name__ == "__main__":
    main()
