"""Entraîne le modèle de production sur tout l'historique, l'exporte en ONNX et le promeut dans MLflow.

Le réglage vient de ``configs/<famille>.json`` (choisi sur le dev). Le modèle de production est
entraîné sur les ``years`` dernières années jusqu'au 31/12/2024 (les 14 derniers jours servent à
l'early stopping). Sorties dans ``models/`` : ``model.pt`` (poids), ``model.onnx``, ``metadata.json``.

    python scripts/train_final.py --kind gru
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from conso import plots, tracking
from conso.examples import request_from_frame
from conso.export import check_equivalence, export_onnx, write_metadata
from conso.features import TARGET, build_frame, load_frame, load_raw
from conso.nets import NetConfig, NetForecaster, train_net
from conso.protocol import load_evaluation, slug
from conso.windows import build_day_inputs, unscale_target

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REGISTERED = "conso-j1"
EXAMPLE_DAY = "2024-12-31"  # dernier jour du fichier : la prévision peut être comparée au réel


def interval_from_dev(name: str, level: float = 0.8) -> dict | None:
    """Intervalle empirique par heure : quantiles des résidus du même réglage sur les plis dev 2023."""
    path = ROOT / "results" / "dev" / f"{slug(name)}.csv"
    if not path.exists():
        return None
    ev = load_evaluation(path)
    res = ev.y_true - ev.y_pred  # (jours, 24)
    a = (1 - level) / 2
    return {
        "niveau": level,
        "source": "résidus des plis dev 2023",
        "bas": np.quantile(res, a, axis=0).round(1).tolist(),
        "haut": np.quantile(res, 1 - a, axis=0).round(1).tolist(),
    }


def coverage_on_test(name: str, interval: dict) -> float | None:
    path = ROOT / "results" / "test" / f"{slug(name)}.csv"
    if not path.exists() or interval is None:
        return None
    ev = load_evaluation(path)
    lo, hi = ev.y_pred + np.array(interval["bas"]), ev.y_pred + np.array(interval["haut"])
    return float(((ev.y_true >= lo) & (ev.y_true <= hi)).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", default="gru")
    args = parser.parse_args()
    choice = json.loads((ROOT / "configs" / f"{args.kind}.json").read_text(encoding="utf-8"))
    cfg = NetConfig(kind=args.kind, **choice["params"])
    name = NetForecaster.LABELS[args.kind]
    frame = load_frame()
    mlflow = tracking.setup()
    git = tracking.git_hash()
    with tracking.run(
        f"{name} | production", tags={"split": "production", "promu": "oui", "kind": args.kind}
    ) as r:
        mlflow.log_params(cfg.to_params())
        model, scaler, hist = train_net(frame, cfg, verbose=True)
        tracking.log_history(hist[["train_loss_mw", "dev_mae_mw"]])
        fig = plots.learning_curves(hist, f"{name} — production")
        MODELS.mkdir(exist_ok=True)
        fig.savefig(MODELS / "courbes_apprentissage.png", dpi=110, bbox_inches="tight")
        plots.close(fig)

        spec = cfg.spec()
        torch.save({"state_dict": model.cpu().state_dict(), "config": cfg.to_params()}, MODELS / "model.pt")
        onnx_path = export_onnx(model, spec, MODELS / "model.onnx")
        diff = check_equivalence(model, onnx_path, spec)
        print(f"équivalence ONNX : écart max {diff:.2e} (échelle normalisée)")

        test_scores = json.loads(
            (ROOT / "results" / "test" / f"{slug(name)}.json").read_text(encoding="utf-8")
        )
        interval = interval_from_dev(name)
        cover = coverage_on_test(name, interval)
        y = frame[TARGET].iloc[-int(cfg.years * 365.25 * 24) :]
        t = frame["temperature_c"].iloc[-int(cfg.years * 365.25 * 24) :]
        meta_extra = dict(
            nom=name,
            version="1.0.0",
            git_hash=git,
            git_hash_entrainement=git,
            mlflow_run_id=r.info.run_id,
            entraine_jusqu_au=str(frame.index[-1]),
            n_params=int(hist.attrs["n_params"]),
            metriques_test_2024={k: test_scores[k] for k in ("MAE", "RMSE", "MAPE")},
            intervalle=interval,
            couverture_test_2024=cover,
            plages_entrainement={
                TARGET: [float(y.quantile(0.005)), float(y.quantile(0.995))],
                "temperature_c": [float(t.quantile(0.005)), float(t.quantile(0.995))],
            },
            ecart_onnx_pytorch=diff,
        )
        write_metadata(MODELS / "metadata.json", cfg, spec, scaler, **meta_extra)
        mlflow.log_metrics(
            {
                "MAE_test_2024": test_scores["MAE"],
                "ecart_onnx": diff,
                "best_dev_mae": hist.attrs["best_dev_mae"],
            }
        )
        if cover is not None:
            mlflow.log_metric("couverture_intervalle_80_test", cover)
        for f in ("model.onnx", "metadata.json", "courbes_apprentissage.png"):
            mlflow.log_artifact(str(MODELS / f), artifact_path="production")
        info = mlflow.pytorch.log_model(
            model.cpu(), name="model", registered_model_name=REGISTERED, pip_requirements=["torch"]
        )
        client = mlflow.MlflowClient()
        version = info.registered_model_version
        client.set_registered_model_alias(REGISTERED, "champion", version)
        client.set_model_version_tag(REGISTERED, version, "git_hash", git)
        # Requête d'exemple (README) et prévision attendue du modèle PyTorch : test d'inférence connue.
        raw = load_raw()
        req = request_from_frame(raw, EXAMPLE_DAY, spec.window + 72)
        (ROOT / "examples").mkdir(exist_ok=True)
        (ROOT / "examples" / "requete_exemple.json").write_text(json.dumps(req, indent=1), encoding="utf-8")
        sub = build_frame(
            raw.loc[: pd.Timestamp(EXAMPLE_DAY, tz=raw.index.tz) + pd.Timedelta(hours=23)].iloc[
                -(spec.window + 72 + 24) :
            ]
        )
        past, fut = build_day_inputs(sub, spec.window + 72, spec, scaler)
        with torch.no_grad():
            y_ref = unscale_target(
                model.cpu()(torch.from_numpy(past), torch.from_numpy(fut)).numpy()[0], scaler
            )
        start = len(sub) - 24
        expected = {
            "jour": EXAMPLE_DAY,
            "prevision_pytorch_mw": [round(float(v), 2) for v in y_ref],
            "reel_mw": [float(v) for v in sub[TARGET].iloc[start:]],
        }
        (ROOT / "tests" / "data").mkdir(parents=True, exist_ok=True)
        (ROOT / "tests" / "data" / "prediction_attendue.json").write_text(
            json.dumps(expected, indent=1), encoding="utf-8"
        )
        print(pd.Series(meta_extra).drop(["intervalle", "plages_entrainement"]).to_string())
        print(f"run promu : {r.info.run_id}, modèle {REGISTERED} v{version} (alias champion)")


if __name__ == "__main__":
    main()
