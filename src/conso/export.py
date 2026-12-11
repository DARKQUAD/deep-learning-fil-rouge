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


def write_metadata(path: str | Path, cfg: NetConfig, spec: InputSpec, scaler: Scaler, **extra) -> Path:
    """Métadonnées lues par l'API : normalisation, variables, horizon, versions."""
    meta = {
        "horizon": 24,
        "config": cfg.to_params(),
        "spec": spec.to_dict(),
        "past_cols": spec.past_cols,
        "future_cols": spec.future_cols,
        "scaler": {"columns": scaler.columns, "mean": scaler.mean, "std": scaler.std},
        "history_hours_required": spec.window + 72,  # +72 h pour la moyenne glissante de température
        **extra,
    }
    path = Path(path)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
