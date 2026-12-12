"""Entraîne le modèle à déployer sur tout l'historique, l'exporte en ONNX et le promeut dans MLflow.

Le modèle déployé respecte le contrat du service (atelier J4) : 168 h x 7 variables en entrée
(consommation, température, sin/cos de l'heure, sin/cos du jour de la semaine, férié), 24 h x 6 pour
le lendemain. Son réglage vient de ``configs/<famille>.json`` (choisi sur les plis dev 2023) avec le jeu
de variables « contrat » ou « contrat+temp » (les 7 variables, plus degrés-jours et moyennes glissantes
de température, que le service déduit lui-même de la température reçue).
Il est entraîné sur les ``years`` dernières années jusqu'au 31/12/2024 ; les 14
derniers jours servent à l'early stopping.

Sorties dans ``models/`` : ``model.onnx``, ``model.pt``, ``meta.json`` (l'étiquette lue par l'API),
``README.md`` (model card). Dans ``tests/data/`` : la requête du 1er mai 2024 et la prévision PyTorch
attendue (le test du service la rejoue à 1 MW près). Dans MLflow : le run, le modèle enregistré
``conso-j1`` et l'alias ``@production``.

    python scripts/train_final.py --kind gru
    python scripts/train_final.py --naive      # la baseline : meta.json seul, sans ONNX
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TESTDATA = ROOT / "tests" / "data"
REGISTERED = "conso-j1"
ALIAS = "production"
CONTRACT_FEATURES = ["conso_mw", "temp", "sin_h", "cos_h", "sin_j", "cos_j", "ferie"]
JOUR_TEST = "2024-05-01"  # jour férié : le cas le plus dur, rejoué par tests/test_api.py
ENCODAGE = {
    "heure": "heure locale (Europe/Paris), 0 à 23",
    "sin_h": "sin(2*pi*heure/24)",
    "cos_h": "cos(2*pi*heure/24)",
    "sin_j": "sin(2*pi*jour/7), jour = 0 le lundi",
    "cos_j": "cos(2*pi*jour/7)",
    "ferie": "1 si jour férié en France métropolitaine, sinon 0",
    "temp": "température moyenne France (°C) ; pour le lendemain, la prévision météo",
}


def git_short_hash() -> str:
    """``git rev-parse --short HEAD`` au moment de l'export (jamais écrit à la main)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def request_for_day(frame: pd.DataFrame, day: str, past_cols: list[str], future_cols: list[str]) -> dict:
    s = frame.index.get_loc(pd.Timestamp(day, tz=frame.index.tz))
    return {
        "history": frame[past_cols].iloc[s - 168 : s].astype(float).round(6).values.tolist(),
        "future": frame[future_cols].iloc[s : s + 24].astype(float).round(6).values.tolist(),
    }, s


def base_meta(model: str) -> dict:
    return {
        "model": model,
        "window": 168,
        "horizon": 24,
        "features": CONTRACT_FEATURES,
        "encodage": ENCODAGE,
        "git_hash": git_short_hash(),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_naive() -> None:
    MODELS.mkdir(exist_ok=True)
    meta = base_meta("naive_veille") | {"onnx": None}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def scores(name: str, split: str) -> dict | None:
    from conso.protocol import slug

    p = ROOT / "results" / split / f"{slug(name)}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: round(float(d[k]), 1) for k in ("MAE", "RMSE", "MAPE") if k in d}


def model_card(meta: dict) -> str:
    dev, test = meta.get("dev_2023") or {}, meta.get("test_2024") or {}

    def row(label: str, d: dict) -> str:
        return f"| {label} | {d.get('MAE', '-')} | {d.get('RMSE', '-')} | {d.get('MAPE', '-')} % |"

    return f"""---
license: mit
library_name: onnx
pipeline_tag: time-series-forecasting
tags: [time-series, forecasting, electricity, onnx, france]
---

# {meta["model"]} : prévision J+1 de la consommation électrique française

Version du code : `{meta["git_hash"]}` (exporté le {meta["exported_at"]}).

## Usage

À minuit, le modèle prévoit les 24 heures suivantes (MW). Entrées :

- `past` (1, 168, 7) : les 7 derniers jours, colonnes `{", ".join(meta["features"])}` ;
- `fut` (1, 24, 6) : le lendemain, mêmes colonnes sans la consommation.

Les deux sont normalisés avec `mu`/`sigma` et `mu_f`/`sigma_f` de `meta.json` (statistiques du train,
jamais recalculées sur la requête) ; la sortie `y` (1, 24) se dénormalise avec `mu[0]`, `sigma[0]`.
Le service FastAPI du dépôt fait ces calculs (`src/inference.py`) et accepte du JSON brut.

## Données

Consommation horaire France (RTE éCO2mix), température moyenne nationale, calendrier et jours fériés,
de 2015 à fin 2024. Entraîné sur les {meta["config"]["years"]:g} dernières années jusqu'au
{meta["entraine_jusqu_au"][:10]}, les 14 derniers jours servant à l'early stopping.

## Métrique

MAE (MW) en walk-forward : prévision à minuit des 24 heures, 7 premiers jours de chaque mois.

| Évaluation | MAE | RMSE | MAPE |
|---|---|---|---|
{row("Dev : 4 plis 2023 (choix du modèle)", dev)}
{row("Test : 12 plis 2024 (mesure finale)", test)}

Repère : la naïve « même heure la veille » fait environ 2 900 MW de MAE.

## Limites

- Le modèle ne voit que la température moyenne nationale : un écart de prévision météo se reporte
  directement sur la consommation (environ 2 400 MW par °C l'hiver).
- Le calendrier se limite au jour de la semaine et aux fériés : ponts, vacances scolaires et fêtes de
  fin d'année sont appris de façon approximative.
- Les tests 2024 utilisent la température observée ; en conditions réelles (température prévue),
  l'erreur augmente d'environ 10 %.
- Hors de la plage vue à l'entraînement (froid extrême, crise comme 2022), la prévision se dégrade :
  surveiller la MAE glissante sur 7 jours.

Run MLflow : `{meta.get("mlflow_run_id")}` ; registre `{REGISTERED}@{ALIAS}`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", default="gru", choices=["gru", "lstm", "cnn", "mlp"])
    parser.add_argument("--features", default="contrat", choices=["contrat", "contrat+temp"])
    parser.add_argument("--naive", action="store_true", help="exporte la baseline (meta.json seul)")
    args = parser.parse_args()
    if args.naive:
        write_naive()
        return

    import torch

    from conso import plots, tracking
    from conso.export import check_equivalence, export_onnx, reference_by_month, write_metadata
    from conso.features import TARGET, load_frame
    from conso.nets import NetConfig, NetForecaster, count_params, train_net
    from conso.windows import FEATURE_SETS

    params = json.loads((ROOT / "configs" / f"{args.kind}.json").read_text(encoding="utf-8"))["params"]
    cfg = dataclasses.replace(NetConfig(kind=args.kind, **params), features=args.features, window=168)
    name = NetForecaster.LABELS[args.kind] + f" [{args.features}]"
    frame = load_frame()
    spec = cfg.spec()
    mlflow = tracking.setup()
    with tracking.run(f"{name} | production", tags={"split": "production", "kind": args.kind}) as r:
        mlflow.log_params(cfg.to_params())
        model, scaler, hist = train_net(frame, cfg, verbose=True)
        tracking.log_history(hist[["train_loss_mw", "dev_mae_mw"]])
        MODELS.mkdir(exist_ok=True)
        fig = plots.learning_curves(hist, f"{name} — production")
        fig.savefig(MODELS / "courbes_apprentissage.png", dpi=110, bbox_inches="tight")
        plots.close(fig)

        model = model.cpu().eval()
        torch.save({"state_dict": model.state_dict(), "config": cfg.to_params()}, MODELS / "model.pt")
        onnx_path = export_onnx(model, spec, MODELS / "model.onnx")
        diff = check_equivalence(model, onnx_path, spec)  # lève une erreur au-delà de 1e-4
        print(f"équivalence ONNX : écart max {diff:.2e} (échelle normalisée)")

        n_years = int(cfg.years * 365.25 * 24)
        recent = frame.iloc[-n_years:]
        meta = write_metadata(
            MODELS / "meta.json",
            cfg,
            spec,
            scaler,
            model_name=f"{args.kind}_{args.features}",
            git_hash=git_short_hash(),
            encodage=ENCODAGE,
            n_params=count_params(model),
            entraine_jusqu_au=str(frame.index[-1]),
            dev_2023=scores(name, "dev"),
            test_2024=scores(name, "test"),
            ecart_onnx_pytorch=diff,
            plages_entrainement={
                c: [float(recent[c].quantile(q)) for q in (0.005, 0.995)] for c in (TARGET, "temperature_c")
            },
            reference_psi={c: reference_by_month(recent[c]) for c in (TARGET, "temperature_c")},
            mlflow_run_id=r.info.run_id,
            registre=f"{REGISTERED}@{ALIAS}",
        )
        (MODELS / "README.md").write_text(model_card(meta), encoding="utf-8")

        # Requête du 1er mai 2024 et prévision PyTorch attendue : le test du service la rejoue.
        contrat = FEATURE_SETS["contrat"]  # la requête suit toujours le contrat (7 et 6 colonnes)
        req, s = request_for_day(frame, JOUR_TEST, [TARGET, *contrat], contrat)
        sys.path.insert(0, str(ROOT / "src"))
        from inference import normaliser

        past, fut = normaliser(req["history"], req["future"], meta)
        with torch.no_grad():
            y = model(torch.from_numpy(past), torch.from_numpy(fut)).numpy()[0]
        y_mw = y.astype(np.float64) * meta["sigma"][0] + meta["mu"][0]
        real = frame[TARGET].iloc[s : s + 24].to_numpy(dtype=float)
        TESTDATA.mkdir(parents=True, exist_ok=True)
        (TESTDATA / "requete_1er_mai_2024.json").write_text(json.dumps(req), encoding="utf-8")
        (TESTDATA / "prevision_1er_mai_2024.json").write_text(
            json.dumps(
                {
                    "jour": JOUR_TEST,
                    "git_hash": meta["git_hash"],
                    "prevision_pytorch_mw": y_mw.round(3).tolist(),
                    "reel_mw": real.tolist(),
                    "note": "modèle de production entraîné jusqu'à fin 2024 : test de non-régression du "
                    "service, pas une mesure de performance",
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(range(24), real / 1000, "k-", label="réel")
        ax.plot(range(24), y_mw / 1000, "C1--", label=name)
        ax.set(xlabel="heure", ylabel="GW", title=f"{JOUR_TEST} (férié)")
        ax.legend()
        fig.savefig(MODELS / "prevision_1er_mai_2024.png", dpi=110, bbox_inches="tight")
        plots.close(fig)

        mlflow.log_metrics({"ecart_onnx": diff, "best_dev_mae": hist.attrs["best_dev_mae"]})
        if meta["test_2024"]:
            mlflow.log_metric("MAE_test_2024", meta["test_2024"]["MAE"])
        figures = ("courbes_apprentissage.png", "prevision_1er_mai_2024.png")
        for f in ("model.onnx", "meta.json", "README.md", *figures):
            mlflow.log_artifact(str(MODELS / f), artifact_path="production")
        for d in ("api", "src"):
            mlflow.log_artifacts(str(ROOT / d), artifact_path=f"code/{d}")
        info = mlflow.pytorch.log_model(
            model,
            name="model",
            registered_model_name=REGISTERED,
            pip_requirements=["torch"],
            serialization_format="pickle",
        )
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(REGISTERED, ALIAS, info.registered_model_version)
        client.set_model_version_tag(REGISTERED, info.registered_model_version, "git_hash", meta["git_hash"])
        mlflow.set_tags({"promu": "oui", "git_hash": meta["git_hash"]})
        print(json.dumps({k: meta[k] for k in ("model", "git_hash", "n_params", "dev_2023", "test_2024")}))
        print(f"run {r.info.run_id} ; {REGISTERED} v{info.registered_model_version} @{ALIAS}")


if __name__ == "__main__":
    main()
