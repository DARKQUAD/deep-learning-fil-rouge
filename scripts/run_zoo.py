"""TimesFM, Moirai, Nixtla (NHITS, MSTL) et Darts (TiDE) sur les plis dev puis test.

.venv-zoo/Scripts/python scripts/run_zoo.py --models timesfm nhits mstl tide
.venv-moirai/Scripts/python scripts/run_zoo.py --models moirai-base
"""

from __future__ import annotations

import argparse
from pathlib import Path

from conso import tracking
from conso.features import load_frame
from conso.protocol import dev_folds, evaluate, score_table, test_folds
from conso.zoo import MoiraiZeroShot, MSTLForecaster, NHITSForecaster, TiDEForecaster, TimesFMZeroShot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODELS = {
    "timesfm": (lambda: TimesFMZeroShot(), "fondation"),
    "timesfm-sans-cov": (lambda: TimesFMZeroShot(covariates=False), "fondation"),
    "moirai-small": (lambda: MoiraiZeroShot("Salesforce/moirai-1.1-R-small"), "fondation"),
    "moirai-base": (lambda: MoiraiZeroShot("Salesforce/moirai-1.1-R-base"), "fondation"),
    "nhits": (NHITSForecaster, "nixtla"),
    "mstl": (MSTLForecaster, "nixtla"),
    "tide": (TiDEForecaster, "darts"),
    "nhits-villes": (lambda: NHITSForecaster(villes=True), "nixtla"),
    "tide-villes": (lambda: TiDEForecaster(villes=True), "darts"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["timesfm", "nhits", "mstl", "tide"])
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    args = parser.parse_args()
    frame = load_frame()
    for split in args.splits:
        folds = dev_folds(frame.index) if split == "dev" else test_folds(frame.index)
        evals = []
        for key in args.models:
            make, family = MODELS[key]
            name = make().name
            try:  # un échec (mémoire, téléchargement…) reste dans MLflow comme run FAILED
                with tracking.run(name, tags={"split": split, "famille": family}):
                    ev = evaluate(lambda _, make=make: make(), frame, folds)
                    ev.save(OUT / split)
                    tracking.log_evaluation(ev, figures=split == "test")
            except Exception as exc:
                print(f"ÉCHEC {key} ({split}) : {type(exc).__name__}: {exc}", flush=True)
                continue
            evals.append(ev)
        if evals:
            print(score_table(evals).round(1).to_string(), flush=True)


if __name__ == "__main__":
    main()
