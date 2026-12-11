"""Baselines naïves et SARIMA(X) sur les plis dev (2023) puis test (2024), suivies dans MLflow.

Choix de la variante SARIMAX : sur les plis dev uniquement (MAE), puis une seule évaluation sur 2024.

    python scripts/run_baselines.py
"""

from __future__ import annotations

import json
from pathlib import Path

from conso import tracking
from conso.baselines import NaiveLast, NaiveSeasonal, SarimaxForecaster
from conso.features import load_frame
from conso.protocol import dev_folds, evaluate, score_table, test_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

SARIMAX_CANDIDATES = {
    "SARIMA (1,0,1)(1,1,1)24": dict(order=(1, 0, 1), seasonal=(1, 1, 1, 24), exog_cols=[]),
    "SARIMAX (1,0,1)(1,1,1)24 + température": dict(
        order=(1, 0, 1), seasonal=(1, 1, 1, 24), exog_cols=["temperature_c"]
    ),
    "SARIMAX (1,0,1)(1,1,1)24 + temp., calendrier": dict(
        order=(1, 0, 1),
        seasonal=(1, 1, 1, 24),
        exog_cols=["temperature_c", "hdd", "weekend", "ferie", "lendemain_ferie"],
    ),
    "SARIMAX (2,0,1)(1,1,1)24 + temp., calendrier": dict(
        order=(2, 0, 1),
        seasonal=(1, 1, 1, 24),
        exog_cols=["temperature_c", "hdd", "weekend", "ferie", "lendemain_ferie"],
    ),
}


def main() -> None:
    frame = load_frame()
    folds = {"dev": dev_folds(frame.index), "test": test_folds(frame.index)}
    naives = [NaiveLast, lambda: NaiveSeasonal(24), lambda: NaiveSeasonal(168)]

    # 1) Dev : naïves + toutes les variantes SARIMAX ; choix de la variante sur la MAE dev.
    dev_evals = [evaluate(lambda _, m=m: m(), frame, folds["dev"], verbose=False) for m in naives]
    for name, kw in SARIMAX_CANDIDATES.items():
        ev = evaluate(lambda _, kw=kw, name=name: SarimaxForecaster(name=name, **kw), frame, folds["dev"])
        dev_evals.append(ev)
        with tracking.run(name, tags={"split": "dev", "famille": "statistique"}):
            tracking.setup().log_params({k: str(v) for k, v in kw.items()})
            tracking.log_evaluation(ev, figures=False)
    for ev in dev_evals:
        ev.save(OUT / "dev")
    table = score_table(dev_evals)
    print(table.round(1))
    sarimax_dev = table[table.index.str.startswith("SARIMA")]
    best = sarimax_dev["MAE"].idxmin()
    (OUT / "dev").mkdir(parents=True, exist_ok=True)
    choix = {"retenu": best, "mae_dev": sarimax_dev["MAE"].to_dict()}
    (OUT / "dev" / "choix_sarimax.json").write_text(
        json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("SARIMAX retenu sur le dev :", best)

    # 2) Test (12 plis 2024) : naïves, SARIMA simple (référence du cours) et la variante retenue.
    chosen = {"SARIMA (1,0,1)(1,1,1)24", "SARIMAX (1,0,1)(1,1,1)24 + température", best}
    test_models = [(m().name, lambda _, m=m: m()) for m in naives]
    test_models += [
        (n, lambda _, n=n: SarimaxForecaster(name=n, **SARIMAX_CANDIDATES[n])) for n in sorted(chosen)
    ]
    test_evals = []
    for name, factory in test_models:
        ev = evaluate(factory, frame, folds["test"], verbose=name.startswith("SARIMA"))
        ev.save(OUT / "test")
        test_evals.append(ev)
        with tracking.run(
            name, tags={"split": "test", "famille": "baseline" if "Naïve" in name else "statistique"}
        ):
            tracking.log_evaluation(ev)
    print(score_table(test_evals).round(1))


if __name__ == "__main__":
    main()
