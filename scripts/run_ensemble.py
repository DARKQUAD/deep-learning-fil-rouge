"""Ensembles de modèles : stratégie choisie par validation croisée sur le dev 2023, une mesure sur 2024.

À lancer quand toutes les méthodes ont des prévisions dans ``results/dev`` et ``results/test`` :

    python scripts/run_ensemble.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from conso import tracking
from conso.ensemble import STRATEGIES, aligned, cross_validate, error_correlation
from conso.protocol import Evaluation, load_all, score_table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXCLUDE = ("Naïve", "ensemble", "Ensemble")


def main() -> None:
    dev = {e.name: e for e in load_all(OUT / "dev") if not e.name.startswith(EXCLUDE)}
    test = {e.name: e for e in load_all(OUT / "test") if not e.name.startswith(EXCLUDE)}
    names = sorted(set(dev) & set(test))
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
        print("aucun ensemble ne bat le meilleur modèle seul en validation croisée : pas d'ensemble retenu")
        return
    comb = STRATEGIES[best](p_dev, y_dev)  # ajusté sur tout le dev
    ref = test[names[0]]
    ev = Evaluation(f"Ensemble ({best})", ref.index, y_test, comb.apply(p_test), ref.fold_names)
    ev.extra = {"strategie": best, "poids": comb.weights, "mediane": comb.median, "candidats": names}
    ev.save(OUT / "test")
    (OUT / "dev" / "ensemble_retenu.json").write_text(
        json.dumps({"strategie": best, "poids": comb.weights}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with tracking.run(ev.name, tags={"split": "test", "famille": "ensemble"}):
        mlflow = tracking.setup()
        mlflow.log_params({"strategie": best, "n_candidats": len(names)})
        mlflow.log_dict(comb.weights, "poids.json")
        tracking.log_evaluation(ev, figures=True)
    print("poids :", {k: round(v, 3) for k, v in comb.weights.items()})
    print(score_table([ev] + [test[n] for n in comb.weights]).round(1))


if __name__ == "__main__":
    main()
