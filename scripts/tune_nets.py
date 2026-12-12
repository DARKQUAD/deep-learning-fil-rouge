"""Recherche d'hyperparamètres (Optuna, TPE) des réseaux, sur les plis dev 2023 seulement.

Chaque essai = un run MLflow imbriqué sous ``optuna-<famille>`` (hyperparamètres + MAE dev).
Le meilleur réglage de chaque famille est écrit dans ``configs/<famille>.json`` ; le test 2024 n'est
jamais regardé ici.

    python scripts/tune_nets.py --kinds mlp gru lstm cnn --trials 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna

from conso import tracking
from conso.features import TARGET, H, load_frame
from conso.nets import NetConfig, NetForecaster
from conso.protocol import dev_folds, masked_upto

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


FEATURE_CHOICES = ["complet", "complet+villes"]


def suggest(trial: optuna.Trial, kind: str) -> NetConfig:
    cfg = NetConfig(
        kind=kind,
        lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        hidden=trial.suggest_categorical("hidden", [64, 128, 256]),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        residuel=trial.suggest_categorical("residuel", [True, False]),
        features=trial.suggest_categorical("features", FEATURE_CHOICES),
        window=trial.suggest_categorical("window", [168, 336]),
        years=trial.suggest_categorical("years", [2.0, 3.0, 5.0]),
    )
    if kind in ("gru", "lstm"):
        cfg.layers = trial.suggest_int("layers", 1, 2)
    if kind == "cnn":
        cfg.channels = trial.suggest_categorical("channels", [32, 64, 128])
        cfg.kernel = trial.suggest_categorical("kernel", [3, 5])
    return cfg


def dev_mae(cfg: NetConfig, frame, folds, trial: optuna.Trial | None = None) -> tuple[float, dict]:
    """MAE (MW) sur les heures des plis dev ; élagage Optuna après chaque pli."""
    errs, by_fold = [], {}
    y = frame[TARGET].to_numpy()
    for k, fold in enumerate(folds):
        model = NetForecaster(cfg)
        model.fit(frame.iloc[: fold.train_end].copy())
        for s in fold.day_starts:
            errs.append(np.abs(model.predict(masked_upto(frame, s), s) - y[s : s + H]))
        by_fold[fold.name] = float(np.mean(errs[-len(fold.day_starts) :]))
        if trial is not None:
            trial.report(float(np.mean(errs)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(errs)), by_fold


def tune(kind: str, n_trials: int, frame, folds) -> dict:
    mlflow = tracking.setup()
    with tracking.run(f"optuna-{kind}", tags={"split": "dev", "famille": "reseau", "kind": kind}):

        def objective(trial: optuna.Trial) -> float:
            cfg = suggest(trial, kind)
            with tracking.run(
                f"{kind}-essai-{trial.number:02d}", nested=True, tags={"split": "dev", "kind": kind}
            ):
                mlflow.log_params(cfg.to_params())
                try:
                    mae, by_fold = dev_mae(cfg, frame, folds, trial)
                except optuna.TrialPruned:
                    mlflow.set_tag("etat", "élagué")
                    raise
                mlflow.log_metric("dev_MAE", mae)
                for f, v in by_fold.items():
                    mlflow.log_metric(f"dev_MAE_{f}", v)
            print(f"[{kind}] essai {trial.number:2d} : MAE dev {mae:6.0f} MW  {trial.params}", flush=True)
            return mae

        sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=6)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1)
        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        # Premier essai : le réglage par défaut (référence de la recherche).
        study.enqueue_trial(
            {
                "lr": 1e-3,
                "hidden": 128,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "residuel": True,
                "features": FEATURE_CHOICES[0],
                "window": 168,
                "years": 3.0,
                **({"layers": 1} if kind in ("gru", "lstm") else {}),
                **({"channels": 64, "kernel": 3} if kind == "cnn" else {}),
            }
        )
        study.optimize(objective, n_trials=n_trials)
        best = study.best_trial
        mlflow.log_metric("best_dev_MAE", best.value)
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        trials = study.trials_dataframe()
        CONFIGS.mkdir(exist_ok=True)
        trials.to_csv(CONFIGS / f"optuna_{kind}.csv", index=False)
        result = {
            "kind": kind,
            "dev_MAE": best.value,
            "n_essais": len(study.trials),
            "n_elagues": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "params": best.params,
        }
        (CONFIGS / f"{kind}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[{kind}] meilleur : {best.value:.0f} MW {best.params}", flush=True)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", nargs="+", default=["gru", "cnn", "mlp", "lstm"])
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--features", nargs="+", help="jeux de variables proposés à Optuna")
    args = parser.parse_args()
    if args.features:
        FEATURE_CHOICES[:] = args.features
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    frame = load_frame()
    folds = dev_folds(frame.index)
    for kind in args.kinds:
        tune(kind, args.trials, frame, folds)


if __name__ == "__main__":
    main()
