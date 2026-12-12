"""AutoGluon (Tabular direct et TimeSeries) dans le protocole commun, suivi dans MLflow.

Étape 1 (``--split dev``) : variantes comparées sur les plis dev 2023 ; le choix est écrit dans
``configs/autogluon.json``. Étape 2 (``--split test``) : la variante retenue sur les 12 plis 2024.

    python scripts/run_autogluon.py --split dev
    python scripts/run_autogluon.py --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from conso import tracking
from conso.automl import AGTabularForecaster, AGTimeSeriesForecaster
from conso.features import load_frame
from conso.protocol import dev_folds, evaluate, load_weather_forecast, score_table, test_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CONFIG = ROOT / "configs" / "autogluon.json"

DEV_VARIANTS = {
    "AutoGluon Tabular medium (niveau)": dict(
        kind="tab", presets="medium_quality", cible="niveau", time_limit=180
    ),
    "AutoGluon Tabular medium (écart veille)": dict(
        kind="tab", presets="medium_quality", cible="ecart_veille", time_limit=180
    ),
    "AutoGluon Tabular best (écart veille)": dict(
        kind="tab", presets="best_quality", cible="ecart_veille", time_limit=300
    ),
    "AutoGluon TimeSeries (Chronos-2, TFT, tabulaires)": dict(kind="ts", time_limit=400),
}


def make(cfg: dict, name: str, num_gpus: int):
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "tab":
        return lambda _: AGTabularForecaster(name=name, num_gpus=num_gpus, **cfg)
    return lambda _: AGTimeSeriesForecaster(name=name, **cfg)


def run(names: list[str], variants: dict, folds, split: str, frame, num_gpus: int, weather=None):
    evals = []
    for name in names:
        boards = []

        def keep(fold, model, boards=boards):
            lb = model.leaderboard.copy()
            lb.insert(0, "pli", fold.name)
            boards.append(lb)

        ev = evaluate(make(variants[name], name, num_gpus), frame, folds, on_fold=keep, weather=weather)
        if weather is not None:
            ev.name += " (météo prévue)"
            split = "test_meteo_prevue"
        ev.save(OUT / split)
        evals.append(ev)
        board = pd.concat(boards)
        (OUT / split / "autogluon").mkdir(parents=True, exist_ok=True)
        board.to_csv(OUT / split / "autogluon" / f"leaderboard_{ev.name.replace(' ', '_')}.csv", index=False)
        with tracking.run(name, tags={"split": split, "famille": "automl"}):
            mlflow = tracking.setup()
            mlflow.log_params({k: v for k, v in variants[name].items()})
            tracking.log_evaluation(ev, figures=split == "test")
            mlflow.log_table(board.astype(str), artifact_file="leaderboard.json")
    return evals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--only", nargs="*", help="sous-ensemble de variantes (dev)")
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument(
        "--family",
        choices=["tab", "ts", "all"],
        default="all",
        help="test : variante(s) retenue(s) à évaluer",
    )
    parser.add_argument("--meteo-prevue", action="store_true", help="test : température prévue la veille")
    args = parser.parse_args()
    frame = load_frame()
    if args.split == "dev":
        names = args.only or list(DEV_VARIANTS)
        evals = run(names, DEV_VARIANTS, dev_folds(frame.index), "dev", frame, args.gpus)
        table = score_table(evals)
        print(table.round(1))
        previous = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {"mae_dev": {}}
        previous["mae_dev"].update(table["MAE"].to_dict())
        tab = {k: v for k, v in previous["mae_dev"].items() if "Tabular" in k}
        ts = {k: v for k, v in previous["mae_dev"].items() if "TimeSeries" in k}
        previous["retenu_tabular"] = min(tab, key=tab.get) if tab else None
        previous["retenu_timeseries"] = min(ts, key=ts.get) if ts else None
        CONFIG.parent.mkdir(exist_ok=True)
        CONFIG.write_text(json.dumps(previous, indent=2, ensure_ascii=False), encoding="utf-8")
        print("retenus sur le dev :", previous["retenu_tabular"], "|", previous["retenu_timeseries"])
    else:
        choice = json.loads(CONFIG.read_text(encoding="utf-8"))
        wanted = {"tab": ["retenu_tabular"], "ts": ["retenu_timeseries"]}.get(
            args.family, ["retenu_tabular", "retenu_timeseries"]
        )
        names = [choice[k] for k in wanted if choice.get(k)]
        weather = load_weather_forecast() if args.meteo_prevue else None
        evals = run(names, DEV_VARIANTS, test_folds(frame.index), "test", frame, args.gpus, weather)
        print(score_table(evals).round(1))


if __name__ == "__main__":
    main()
