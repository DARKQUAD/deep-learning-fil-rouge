"""Ré-exporte le modèle promu en ONNX depuis ses poids (models/model.pt) et vérifie l'équivalence.

Étape « export » du workflow CI/CD : le fichier ONNX servi est toujours régénéré depuis les poids
versionnés, puis comparé à PyTorch (entrées aléatoires et requête d'exemple).

    python scripts/export_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from conso.export import check_equivalence, export_onnx
from conso.features import build_frame, load_raw
from conso.nets import Forecast24, NetConfig
from conso.windows import InputSpec, Scaler, build_day_inputs, unscale_target

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def main() -> None:
    meta = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    ckpt = torch.load(MODELS / "model.pt", map_location="cpu", weights_only=True)
    cfg = NetConfig(**ckpt["config"])
    spec = InputSpec(**meta["spec"])
    model = Forecast24(cfg, len(spec.past_cols), len(spec.future_cols))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    path = export_onnx(model, spec, MODELS / "model.onnx")
    diff = check_equivalence(model, path, spec)
    print(f"ONNX régénéré : {path.name}, écart max PyTorch/ONNX {diff:.2e}")

    # Inférence connue : la requête d'exemple doit redonner la prévision attendue.
    expected = json.loads((ROOT / "tests" / "data" / "prediction_attendue.json").read_text(encoding="utf-8"))
    sc = meta["scaler"]
    scaler = Scaler(sc["columns"], sc["mean"], sc["std"])
    raw = load_raw()
    end = raw.index.get_indexer([raw.index[raw.index.strftime("%Y-%m-%d") == expected["jour"]][0]])[0]
    sub = build_frame(raw.iloc[end - meta["history_hours_required"] : end + 24])
    past, fut = build_day_inputs(sub, meta["history_hours_required"], spec, scaler)
    with torch.no_grad():
        y = unscale_target(model(torch.from_numpy(past), torch.from_numpy(fut)).numpy()[0], scaler)
    gap = float(np.max(np.abs(y - np.array(expected["prevision_pytorch_mw"]))))
    if gap > 1.0:
        raise SystemExit(f"la prévision d'exemple a changé de {gap:.1f} MW : poids et test incohérents")
    print(f"inférence connue OK (écart {gap:.3f} MW)")


if __name__ == "__main__":
    main()
