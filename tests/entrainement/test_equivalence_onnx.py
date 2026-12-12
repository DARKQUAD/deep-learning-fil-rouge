"""Le modèle servi (ONNX) et le modèle entraîné (PyTorch) donnent la même prévision (atol 1e-4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

MODELS = Path(__file__).resolve().parents[2] / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "model.pt").exists(), reason="pas de modèle exporté")


def test_onnx_egale_pytorch():
    from conso.nets import Forecast24, NetConfig

    meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    ckpt = torch.load(MODELS / "model.pt", map_location="cpu")
    cfg = NetConfig(**ckpt["config"])
    model = Forecast24(cfg, len(meta["mu"]), len(meta["mu_f"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    rng = np.random.default_rng(0)
    past = rng.standard_normal((8, 168, len(meta["mu"]))).astype(np.float32)
    fut = rng.standard_normal((8, 24, len(meta["mu_f"]))).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(past), torch.from_numpy(fut)).numpy()
    sess = ort.InferenceSession(str(MODELS / "model.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(["y"], {"past": past, "fut": fut})[0]
    np.testing.assert_allclose(out, ref, atol=1e-4)
