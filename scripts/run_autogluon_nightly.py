"""AutoGluon nightly (1.6.4, décembre 2026) : même variante TimeSeries + les nouveaux modèles T0 et Toto-2.

À lancer avec l'environnement séparé ``.venv-agnext`` (voir requirements-autogluon-nightly.txt) :

    .venv-agnext/Scripts/python scripts/run_autogluon_nightly.py --gpus 1

Règle fixée avant la mesure : une seule variante, évaluée sur les plis dev 2023 puis sur les 12 plis
2024, sans aucun choix fait sur le test. Elle se compare à la variante TimeSeries d'AutoGluon 1.6.3
(même budget de temps, mêmes covariables).

Chronos-3 n'est pas encore dans AutoGluon (même la nightly exige ``chronos-forecasting<2.4``) : il est
évalué à part par ``scripts/run_foundation.py``.
"""

from __future__ import annotations

import argparse

import autogluon.timeseries as agts
from run_autogluon import run

from conso.automl import AGTimeSeriesForecaster
from conso.features import load_frame
from conso.protocol import dev_folds, score_table, test_folds

NAME = f"AutoGluon {agts.__version__} TimeSeries (Chronos-2, T0, Toto-2, TFT, tabulaires)"
VARIANTS = {
    NAME: dict(
        kind="ts",
        time_limit=400,
        hyperparameters={
            **AGTimeSeriesForecaster.DEFAULT_HP,
            "T0": {},  # theforecastingcompany/t0-gamma, covariables connues
            "Toto2": {},  # Datadog/Toto-2.0-22m
        },
    )
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    args = parser.parse_args()
    frame = load_frame()
    for split in args.splits:
        folds = dev_folds(frame.index) if split == "dev" else test_folds(frame.index)
        evals = run([NAME], VARIANTS, folds, split, frame, args.gpus)
        print(score_table(evals).round(1))


if __name__ == "__main__":
    main()
