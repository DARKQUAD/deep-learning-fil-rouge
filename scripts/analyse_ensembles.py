"""Faut-il moyenner les meilleurs modèles seulement, ou tout le monde ?

Toutes les méthodes évaluées sur le dev 2023 et le test 2024 (hors naïves, ensembles et variantes d'un
même réseau) sont combinées de plusieurs façons. Chaque stratégie est jugée par validation croisée sur
les 4 plis dev (choix des modèles sur 3 plis, mesure sur le 4e), puis mesurée une fois sur 2024.

    python scripts/analyse_ensembles.py      # -> results/ensembles_meilleurs_ou_tous.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from conso.ensemble import Combination, _mae, aligned, greedy, top_k
from conso.protocol import load_all

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXCLURE = ("Naïve", "Ensemble", "ensemble")
VARIANTES = ("[", "enrichi", "sans covariables", "h64", "graine", "météo prévue", "correction")


def tous(preds: dict, y: np.ndarray) -> Combination:
    return Combination("tous", {n: 1 / len(preds) for n in preds})


def tous_sauf_faibles(preds: dict, y: np.ndarray, ratio: float = 1.5) -> Combination:
    best = min(_mae(p, y) for p in preds.values())
    keep = [n for n, p in preds.items() if _mae(p, y) <= ratio * best]
    return Combination("tous sauf faibles", {n: 1 / len(keep) for n in keep})


def mediane_tous(preds: dict, y: np.ndarray) -> Combination:
    return Combination("médiane de tous", {n: 1 / len(preds) for n in preds}, median=True)


def main() -> None:
    keep = lambda e: not e.name.startswith(EXCLURE) and not any(v in e.name for v in VARIANTES)  # noqa: E731
    dev = {e.name: e for e in load_all(OUT / "dev") if keep(e)}
    test = {e.name: e for e in load_all(OUT / "test") if keep(e)}
    names = sorted(set(dev) & set(test))
    p_dev, y_dev, folds = aligned([dev[n] for n in names])
    p_test, y_test, _ = aligned([test[n] for n in names])
    folds = np.repeat(folds, 24).reshape(y_dev.shape)
    n = len(names)
    strategies = {
        f"tous les modèles ({n}), moyenne simple": tous,
        f"tous les modèles ({n}), médiane": mediane_tous,
        "tous sauf les faibles (MAE dev ≤ 1,5 × le meilleur)": tous_sauf_faibles,
        **{f"les {k} meilleurs sur le dev": (lambda p, y, k=k: top_k(p, y, k)) for k in range(1, 9)},
        "sélection gloutonne (complémentarité)": greedy,
    }
    rows = []
    for label, fit in strategies.items():
        errs = []
        for f in np.unique(folds):
            tr, va = folds != f, folds == f
            comb = fit({m: p[tr] for m, p in p_dev.items()}, y_dev[tr])
            errs.append(np.abs(comb.apply({m: p[va] for m, p in p_dev.items()}) - y_dev[va]).ravel())
        comb = fit(p_dev, y_dev)  # choix sur tout le dev, une seule mesure sur 2024
        rows.append(
            {
                "stratégie": label,
                "MAE dev (validation croisée)": round(float(np.concatenate(errs).mean())),
                "MAE test 2024": round(_mae(comb.apply(p_test), y_test)),
                "modèles (choix sur tout le dev)": ", ".join(
                    f"{m} ({w:.0%})" if len(set(comb.weights.values())) > 1 else m
                    for m, w in sorted(comb.weights.items(), key=lambda kv: -kv[1])
                ),
            }
        )
    table = pd.DataFrame(rows).set_index("stratégie")
    table.to_csv(OUT / "ensembles_meilleurs_ou_tous.csv")
    singles = pd.DataFrame({"MAE dev": {m: round(_mae(p, y_dev)) for m, p in p_dev.items()}}).sort_values(
        "MAE dev"
    )
    print(singles.to_string())
    with pd.option_context("display.max_colwidth", 90, "display.width", 250):
        print(table.to_string())


if __name__ == "__main__":
    main()
