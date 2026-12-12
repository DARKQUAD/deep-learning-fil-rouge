"""Surveillance du modèle en service et ré-entraînement « challenger contre champion ».

Utilisé par le DAG Airflow (``airflow/dags/conso_reentrainement.py``) et par ``scripts/reentrainer.py``.

1. **Dérive** : sur les ``jours`` derniers jours connus, MAE du champion (ONNX) comparée à la naïve
   « veille » et à sa MAE de référence (test 2024) ; part des températures hors de la plage vue à
   l'entraînement.
2. **Décision** : ré-entraîner si on le force, si le PSI de la température ou de la consommation
   (semaine comparée au même mois des années d'entraînement) dépasse 0,25, si la MAE du champion
   dépasse 1,25 × sa référence, s'il ne bat plus la naïve, si plus de 5 % des températures sont
   hors plage, ou chaque lundi.
3. **Challenger** : même famille et même réglage, entraîné sur tout ce qui précède les
   ``jours_validation`` derniers jours, puis mesuré sur ces jours (jamais vus). Il est **promu** s'il
   bat la naïve et ne dégrade pas le champion de plus de 5 % sur ces mêmes jours ; il est alors
   ré-entraîné sur tout l'historique, exporté en ONNX et remplace le champion.

Limite : quand on simule une date passée, le champion a pu être entraîné sur les jours de validation,
ce qui l'avantage ; la règle de promotion est donc prudente.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import NaiveSeasonal
from .features import TARGET, H
from .protocol import Fold, Forecaster, evaluate
from .windows import InputSpec, Scaler, build_day_inputs, unscale_target

ROOT = Path(__file__).resolve().parents[2]
SEUIL_DEGRADATION = 1.25
SEUIL_HORS_PLAGE = 0.05
TOLERANCE_PROMOTION = 1.05
SEUIL_PSI = 0.25  # < 0,1 stable ; 0,1 à 0,25 dérive modérée ; > 0,25 dérive forte


def psi(reference: dict, values: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index des ``values`` récentes par rapport aux déciles d'entraînement."""
    edges = np.asarray(reference["bords"], dtype=float)
    expected = np.asarray(reference["parts"], dtype=float)
    values = np.asarray(values, dtype=float)
    counts, _ = np.histogram(np.clip(values[np.isfinite(values)], edges[0], edges[-1]), bins=edges)
    actual = counts / max(counts.sum(), 1)
    e, a = np.clip(expected, eps, None), np.clip(actual, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def models_dir() -> Path:
    return Path(os.environ.get("CONSO_MODELS_DIR", ROOT / "models_airflow"))


class OnnxForecaster(Forecaster):
    """Le modèle servi (ONNX + métadonnées), branché dans le protocole commun."""

    def __init__(self, model_dir: str | Path, name: str = "champion (ONNX)"):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        s, sc = self.meta["spec"], self.meta["scaler"]
        self.spec = InputSpec(window=s["window"], covariates=s["covariates"], use_future=s["use_future"])
        self.scaler = Scaler(sc["columns"], sc["mean"], sc["std"])
        self.name = name

    def fit(self, train: pd.DataFrame) -> None:  # déjà entraîné
        pass

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        past, fut = build_day_inputs(frame, start, self.spec, self.scaler)
        out = self.session.run(["y"], {"past": past, "fut": fut})[0][0]
        return unscale_target(out, self.scaler).astype(np.float64)


def recent_fold(frame: pd.DataFrame, days: int) -> Fold:
    """Les ``days`` derniers jours complets de ``frame`` (minuit à minuit, heure de Paris)."""
    midnights = np.flatnonzero(frame.index.hour == 0)
    complete = [int(m) for m in midnights if m + H <= len(frame)]
    starts = complete[-days:]
    ts = frame.index[starts[0]]
    return Fold(ts.year, ts.month, starts[0], starts)


def _mae(model: Forecaster, frame: pd.DataFrame, fold: Fold) -> float:
    return float(evaluate(lambda _: model, frame, [fold], verbose=False).scores["MAE"])


def surveiller(frame: pd.DataFrame, model_dir: Path, days: int = 7, force: bool = False) -> dict:
    """Mesures de dérive et décision ``reentrainer`` / ``rien``."""
    fold = recent_fold(frame, days)
    veille = _mae(NaiveSeasonal(24), frame, fold)
    out = {"jusqu_au": str(frame.index[-1]), "jours": days, "mae_veille": veille, "raisons": []}
    if not (model_dir / "model.onnx").exists():
        out.update(mae_champion=None, mae_reference=None, part_hors_plage=None, decision="reentrainer")
        out["raisons"].append("aucun champion")
        return out
    champ = OnnxForecaster(model_dir)
    mae = _mae(champ, frame, fold)
    ref = champ.meta.get("mae_reference") or (champ.meta.get("test_2024") or {}).get("MAE")
    lo, hi = champ.meta.get("plages_entrainement", {}).get("temperature_c", [-np.inf, np.inf])
    t = frame["temperature_c"].iloc[fold.train_end :]
    hors = float(((t < lo) | (t > hi)).mean())
    reasons = out["raisons"]
    if force:
        reasons.append("forcé")
    if ref and mae > SEUIL_DEGRADATION * ref:
        reasons.append(f"MAE {mae:.0f} > {SEUIL_DEGRADATION} × référence {ref:.0f}")
    if mae >= veille:
        reasons.append("ne bat plus la naïve veille")
    if hors > SEUIL_HORS_PLAGE:
        reasons.append(f"{hors:.0%} des températures hors plage d'entraînement")
    month = str(frame.index[-1].month)
    psis = {
        c: psi(ref_c[month], frame[c].iloc[fold.train_end :].to_numpy())
        for c, ref_c in champ.meta.get("reference_psi", {}).items()
        if month in ref_c
    }
    for c, v in psis.items():
        if v > SEUIL_PSI:
            reasons.append(f"PSI {c} = {v:.2f} > {SEUIL_PSI}")
    if frame.index[-1].dayofweek == 6:  # données jusqu'au dimanche soir : ré-entraînement hebdomadaire
        reasons.append("ré-entraînement hebdomadaire")
    out.update(mae_champion=mae, mae_reference=ref, part_hors_plage=hors, psi=psis)
    out["decision"] = "reentrainer" if reasons else "rien"
    return out


def _config(kind: str | None, model_dir: Path, rapide: bool):
    from .nets import NetConfig

    meta_path = model_dir / "meta.json"
    if kind is None and meta_path.exists():
        params = json.loads(meta_path.read_text(encoding="utf-8"))["config"]
        cfg = NetConfig(**params)
    else:
        kind = kind or "gru"
        tuned = ROOT / "configs" / f"{kind}.json"
        params = json.loads(tuned.read_text(encoding="utf-8"))["params"] if tuned.exists() else {}
        cfg = NetConfig(kind=kind, **params)
    if rapide:  # démonstration du DAG sur CPU en quelques minutes
        cfg = dataclasses.replace(cfg, epochs=3, years=1.0, patience=2)
    return cfg


def reentrainer(
    frame: pd.DataFrame,
    model_dir: Path,
    kind: str | None = None,
    jours_validation: int = 14,
    rapide: bool = False,
) -> dict:
    """Challenger contre champion sur les derniers jours ; promotion et export ONNX si meilleur."""
    import torch

    from . import tracking
    from .export import check_equivalence, export_onnx, reference_by_month, write_metadata
    from .nets import NetForecaster, train_net

    cfg = _config(kind, model_dir, rapide)
    fold = recent_fold(frame, jours_validation)
    challenger = NetForecaster(cfg, name=f"challenger {cfg.kind}")
    mae_cand = _mae(challenger, frame, fold)
    mae_veille = _mae(NaiveSeasonal(24), frame, fold)
    has_champ = (model_dir / "model.onnx").exists()
    mae_champ = _mae(OnnxForecaster(model_dir), frame, fold) if has_champ else None
    promu = mae_cand < mae_veille and (mae_champ is None or mae_cand <= TOLERANCE_PROMOTION * mae_champ)
    result = {
        "famille": cfg.kind,
        "jusqu_au": str(frame.index[-1]),
        "jours_validation": jours_validation,
        "mae_candidat": mae_cand,
        "mae_champion": mae_champ,
        "mae_veille": mae_veille,
        "promu": bool(promu),
        "rapide": rapide,
    }
    mlflow = tracking.setup()
    with tracking.run(f"ré-entraînement {cfg.kind}", tags={"split": "production", "airflow": "oui"}) as r:
        mlflow.log_params({**cfg.to_params(), "jours_validation": jours_validation, "rapide": rapide})
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
        mlflow.set_tag("promu", str(promu))
        result["mlflow_run_id"] = r.info.run_id
        if not promu:
            return result
        # Promotion : ré-entraînement sur tout l'historique, export ONNX dans un dossier temporaire,
        # puis remplacement du champion (l'API ne voit jamais un dossier à moitié écrit).
        model, scaler, hist = train_net(frame, cfg)
        spec = cfg.spec()
        old = json.loads((model_dir / "meta.json").read_text(encoding="utf-8")) if has_champ else {}
        tmp = Path(tempfile.mkdtemp(prefix="champion_"))
        torch.save({"state_dict": model.cpu().state_dict(), "config": cfg.to_params()}, tmp / "model.pt")
        onnx_path = export_onnx(model, spec, tmp / "model.onnx")
        diff = check_equivalence(model, onnx_path, spec)
        recent = frame.iloc[-int(cfg.years * 365.25 * 24) :]
        write_metadata(
            tmp / "meta.json",
            cfg,
            spec,
            scaler,
            model_name=old.get("model", f"{cfg.kind}_{cfg.features}"),
            git_hash=tracking.git_hash(),
            mlflow_run_id=r.info.run_id,
            entraine_jusqu_au=str(frame.index[-1]),
            n_params=int(hist.attrs["n_params"]),
            mae_reference=mae_cand,
            test_2024=old.get("test_2024"),
            plages_entrainement={
                c: [float(recent[c].quantile(q)) for q in (0.005, 0.995)] for c in (TARGET, "temperature_c")
            },
            reference_psi={c: reference_by_month(recent[c]) for c in (TARGET, "temperature_c")},
            ecart_onnx_pytorch=diff,
            source="ré-entraînement Airflow",
        )
        for f in ("model.onnx", "meta.json"):
            mlflow.log_artifact(str(tmp / f), artifact_path="champion")
        if model_dir.exists():
            shutil.rmtree(model_dir)
        shutil.copytree(tmp, model_dir)
        shutil.rmtree(tmp, ignore_errors=True)
        result["ecart_onnx_pytorch"] = diff
    return result
