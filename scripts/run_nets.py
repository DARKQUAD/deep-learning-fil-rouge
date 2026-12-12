"""Évalue les réseaux réglés (configs/<famille>.json) sur les plis dev puis test, suivi MLflow.

- ``--split dev`` : prévisions dev du meilleur réglage (pour les intervalles et l'ensemble) ;
- ``--split test`` : les 12 plis 2024, graine 0, puis graines 1 et 2 pour mesurer la variance ;
- ``--ablation gru`` : ablation sur les 12 plis (sans température, sans calendrier, fenêtre 24 h,
  sans covariables futures, sans sortie résiduelle).

    python scripts/run_nets.py --split dev
    python scripts/run_nets.py --split test --seeds 0 1 2
    python scripts/run_nets.py --ablation gru
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
from pathlib import Path

import pandas as pd

from conso import plots, tracking
from conso.features import load_frame
from conso.nets import NetConfig, NetForecaster
from conso.protocol import dev_folds, evaluate, load_weather_forecast, score_table, test_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CONFIGS = ROOT / "configs"


def best_config(kind: str, seed: int = 0) -> NetConfig:
    params = json.loads((CONFIGS / f"{kind}.json").read_text(encoding="utf-8"))["params"]
    return NetConfig(kind=kind, seed=seed, **params)


def run_one(
    cfg: NetConfig, name: str, frame, folds, split: str, out_dir: Path, tags: dict | None = None, weather=None
):
    """Un run MLflow parent (évaluation) avec un run enfant par pli (courbes d'apprentissage)."""
    mlflow = tracking.setup()
    with tracking.run(
        name, tags={"split": split, "famille": "reseau", "kind": cfg.kind, **(tags or {})}
    ) as parent:
        mlflow.log_params(cfg.to_params())
        histories = []

        def on_fold(fold, model: NetForecaster):
            h = model.histories[-1]
            histories.append(h.assign(pli=fold.name))
            with tracking.run(f"{name} | {fold.name}", nested=True, tags={"split": split, "pli": fold.name}):
                tracking.log_history(h[["train_loss_mw", "dev_mae_mw"]])
                mlflow.log_metrics(
                    {
                        "best_dev_mae": h.attrs["best_dev_mae"],
                        "best_epoch": h.attrs["best_epoch"],
                        "train_seconds": h.attrs["seconds"],
                        "n_params": h.attrs["n_params"],
                    }
                )

        ev = evaluate(lambda _: NetForecaster(cfg, name=name), frame, folds, on_fold=on_fold, weather=weather)
        hist = pd.concat(histories)
        ev.extra = {
            "n_params": int(histories[-1].attrs["n_params"]),
            "config": cfg.to_params(),
            "mlflow_run_id": parent.info.run_id,
        }
        ev.save(out_dir)
        hist.to_csv(out_dir / f"historique_{name.replace(' ', '_').replace('/', '-')}.csv")
        mlflow.log_metric("n_params", ev.extra["n_params"])
        tracking.log_evaluation(ev, figures=True)
        with tempfile.TemporaryDirectory() as tmp:
            last = histories[-1]
            fig = plots.learning_curves(last, f"{name} — pli {last['pli'].iloc[0]}")
            fig.savefig(Path(tmp) / "courbes_apprentissage.png", dpi=110, bbox_inches="tight")
            plots.close(fig)
            mlflow.log_artifact(str(Path(tmp) / "courbes_apprentissage.png"), artifact_path="figures")
    return ev


ABLATIONS = {
    "sans température": dict(features="sans_temperature"),
    "sans calendrier": dict(features="sans_calendrier"),
    "fenêtre 24 h": dict(window=24),
    "sans covariables du lendemain": dict(use_future=False),
    "sans sortie résiduelle": dict(residuel=False),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--kinds", nargs="+", default=["mlp", "gru", "lstm", "cnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--ablation", help="famille sur laquelle faire l'ablation (test)")
    parser.add_argument("--features", help="remplace le jeu de variables réglé (ex. enrichi, enrichi+villes)")
    parser.add_argument(
        "--meteo-prevue", action="store_true", help="température prévue la veille au lieu d'observée"
    )
    args = parser.parse_args()
    frame = load_frame()
    weather = load_weather_forecast() if args.meteo_prevue else None
    suffix = (f" [{args.features}]" if args.features else "") + (
        " (météo prévue)" if args.meteo_prevue else ""
    )
    evals = []
    if args.split:
        folds = dev_folds(frame.index) if args.split == "dev" else test_folds(frame.index)
        for kind in args.kinds:
            if not (CONFIGS / f"{kind}.json").exists():
                print(f"pas de réglage pour {kind}, ignoré")
                continue
            for seed in args.seeds:
                cfg = best_config(kind, seed)
                if args.features:
                    cfg = dataclasses.replace(cfg, features=args.features)
                if args.features == "contrat":  # le contrat du service fixe la fenêtre à 168 h
                    cfg = dataclasses.replace(cfg, window=168)
                label = NetForecaster.LABELS[kind] + suffix
                name = label if seed == 0 else f"{label} (graine {seed})"
                out = OUT / (args.split + ("_meteo_prevue" if args.meteo_prevue else ""))
                out = out if seed == 0 else out / "graines"
                tags = {
                    "seed": str(seed),
                    "features": cfg.features,
                    "meteo": "prevue" if weather is not None else "observee",
                }
                evals.append(run_one(cfg, name, frame, folds, args.split, out, tags, weather))
    if args.ablation:
        base = best_config(args.ablation)
        label = NetForecaster.LABELS[args.ablation]
        for what, change in ABLATIONS.items():
            cfg = dataclasses.replace(base, **change)
            if cfg == base:
                continue
            evals.append(
                run_one(
                    cfg,
                    f"{label} {what}",
                    frame,
                    test_folds(frame.index),
                    "test",
                    OUT / "test" / "ablation",
                    {"ablation": what},
                )
            )
    print(score_table(evals).round(1))


if __name__ == "__main__":
    main()
