"""Modèles de fondation en zéro-shot (Chronos-3, Timestral, TiRex-2, T0), plis dev puis test, MLflow.

À lancer avec l'environnement séparé ``.venv-fm`` (Chronos-3 est incompatible avec AutoGluon 1.6.3) :

    .venv-fm/Scripts/python scripts/run_foundation.py

Règle fixée avant la mesure : contexte de 2 048 heures (12 semaines) pour tous, covariables
identiques à nos réseaux (température, degrés-jours, calendrier), médiane des quantiles. Aucun
réglage n'est fait sur le test ; tous les modèles évalués sont rapportés.

Mise en garde : les données RTE 2012-2024 sont publiques et ont pu entrer dans le corpus de
pré-entraînement de ces modèles (publiés en 2026) ; leur score sur 2024 peut être optimiste.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from conso import tracking
from conso.features import load_frame
from conso.foundation import Chronos3ZeroShot, T0ZeroShot, TimestralZeroShot, TiRex2ZeroShot
from conso.protocol import dev_folds, evaluate, load_weather_forecast, score_table, test_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

MODELS = {
    "chronos-3-tiny": lambda: Chronos3ZeroShot("amazon/chronos-3-tiny"),
    "chronos-3-small": lambda: Chronos3ZeroShot("amazon/chronos-3-small"),
    "chronos-3-base": lambda: Chronos3ZeroShot("amazon/chronos-3-base"),
    "chronos-3-small sans covariables": lambda: Chronos3ZeroShot(
        "amazon/chronos-3-small", use_covariates=False
    ),
    "timestral-28m": lambda: TimestralZeroShot("mistralai/Timestral-28M"),
    "timestral-123m": lambda: TimestralZeroShot("mistralai/Timestral-123M"),
    "timestral-209m": lambda: TimestralZeroShot("mistralai/Timestral-209M"),
    "tirex-2": lambda: TiRex2ZeroShot(),
    "t0-gamma": lambda: T0ZeroShot(),
    "chronos-3-large": lambda: Chronos3ZeroShot("amazon/chronos-3-large"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    parser.add_argument(
        "--meteo-prevue", action="store_true", help="température prévue la veille au lieu d'observée"
    )
    args = parser.parse_args()
    frame = load_frame()
    weather = load_weather_forecast() if args.meteo_prevue else None
    for split in args.splits:
        folds = dev_folds(frame.index) if split == "dev" else test_folds(frame.index)
        evals = []
        for key in args.models:
            model = MODELS[key]()
            try:
                ev = evaluate(lambda _, model=model: model, frame, folds, weather=weather)
                if weather is not None:
                    ev.name += " (météo prévue)"
            except Exception as exc:  # manque de mémoire GPU, téléchargement… : on rapporte et on continue
                print(f"ÉCHEC {key} ({split}) : {type(exc).__name__}: {exc}")
                continue
            ev.extra = {
                "model_id": model.model_id,
                "context_hours": model.context_hours,
                "covariables": model.use_covariates,
            }
            ev.save(OUT / (split + ("_meteo_prevue" if weather is not None else "")))
            evals.append(ev)
            with tracking.run(ev.name, tags={"split": split, "famille": "fondation", "zero_shot": "oui"}):
                tracking.setup().log_params(ev.extra)
                tracking.log_evaluation(ev, figures=split == "test")
        print(score_table(evals).round(1))


if __name__ == "__main__":
    main()
