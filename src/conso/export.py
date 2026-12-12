"""Export ONNX d'un réseau entraîné, métadonnées et test d'équivalence avec PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .nets import Forecast24, NetConfig
from .windows import InputSpec, Scaler

OPSET = 18


def export_onnx(model: Forecast24, spec: InputSpec, path: str | Path) -> Path:
    """Exporte ``model`` (entrées ``past`` (B, W, Fp) et ``fut`` (B, 24, Ff)) avec un batch dynamique."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    past = torch.zeros(2, spec.window, len(spec.past_cols))
    fut = torch.zeros(2, 24, len(spec.future_cols))
    batch = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(
        model,
        (past, fut),
        str(path),
        input_names=["past", "fut"],
        output_names=["y"],
        opset_version=OPSET,
        dynamo=True,
        dynamic_shapes={"past": {0: batch}, "fut": {0: batch}},
        external_data=False,
    )
    return path


def check_equivalence(
    model: Forecast24, onnx_path: str | Path, spec: InputSpec, n: int = 16, seed: int = 0, atol: float = 1e-4
) -> float:
    """Écart maximal (échelle normalisée) entre PyTorch et ONNX Runtime sur des entrées aléatoires."""
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    past = rng.standard_normal((n, spec.window, len(spec.past_cols))).astype(np.float32)
    fut = rng.standard_normal((n, 24, len(spec.future_cols))).astype(np.float32)
    model = model.cpu().eval()
    with torch.no_grad():
        ref = model(torch.from_numpy(past), torch.from_numpy(fut)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(["y"], {"past": past, "fut": fut})[0]
    diff = float(np.max(np.abs(out - ref)))
    if diff > atol:
        raise AssertionError(f"ONNX et PyTorch diffèrent : écart max {diff:.2e} > {atol:.0e}")
    return diff


CONTRACT_FEATURES = ["conso_mw", "temp", "sin_h", "cos_h", "sin_j", "cos_j", "ferie"]
PSI_BINS = 10


def reference_distribution(values: np.ndarray, bins: int = PSI_BINS) -> dict:
    """Déciles d'entraînement d'une variable : la référence du PSI calculé en service."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    return {"bords": edges.round(4).tolist(), "parts": (counts / counts.sum()).round(6).tolist()}


def reference_by_month(series) -> dict:
    """Déciles d'entraînement mois par mois : le PSI d'une semaine se compare à la même saison.

    Comparer une semaine d'hiver à la distribution de l'année entière donnerait une « dérive » chaque
    semaine ; le cours recommande de comparer à la même saison.
    """
    return {
        str(m): reference_distribution(series[series.index.month == m].to_numpy())
        for m in sorted(set(series.index.month))
    }


def write_metadata(
    path: str | Path,
    cfg: NetConfig,
    spec: InputSpec,
    scaler: Scaler,
    model_name: str,
    git_hash: str,
    **extra,
) -> dict:
    """``meta.json`` : l'étiquette lue par l'API (contrat J4) et par la surveillance.

    ``mu``/``sigma`` (7 valeurs, dans l'ordre de ``features``) et ``mu_f``/``sigma_f`` (6 valeurs, le
    lendemain) sont les statistiques du train, relues par l'API pour normaliser.
    """
    from datetime import datetime

    from .windows import FEATURE_SETS

    pos = [scaler.columns.index(c) for c in spec.past_cols]
    mu, sd = np.asarray(scaler.mean)[pos], np.asarray(scaler.std)[pos]
    # Jeux servis par le contrat : leurs colonnes internes se déduisent des 7 variables reçues.
    contract = list(spec.covariates) in (FEATURE_SETS["contrat"], FEATURE_SETS["contrat+temp"])
    meta = {
        "model": model_name,
        "window": spec.window,
        "horizon": 24,
        "features": CONTRACT_FEATURES if contract else spec.past_cols,
        "onnx": "model.onnx",
        "mu": mu.round(6).tolist(),
        "sigma": sd.round(6).tolist(),
        "mu_f": mu[1:].round(6).tolist(),
        "sigma_f": sd[1:].round(6).tolist(),
        "git_hash": git_hash,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "colonnes_internes": spec.past_cols,
        "config": cfg.to_params(),
        "spec": spec.to_dict(),
        "scaler": {"columns": scaler.columns, "mean": scaler.mean, "std": scaler.std},
        **extra,
    }
    path = Path(path)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
