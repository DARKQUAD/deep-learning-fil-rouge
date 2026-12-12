"""Réseaux : formes, champ réceptif, sortie résiduelle, export ONNX équivalent (ignorés sans PyTorch)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from conso.export import check_equivalence, export_onnx  # noqa: E402
from conso.nets import Forecast24, NetConfig, count_params  # noqa: E402


@pytest.mark.parametrize("kind", ["mlp", "gru", "lstm", "cnn"])
def test_formes_de_sortie(kind):
    cfg = NetConfig(kind=kind, hidden=16, channels=8)
    spec = cfg.spec()
    model = Forecast24(cfg, len(spec.past_cols), len(spec.future_cols))
    out = model(torch.zeros(3, cfg.window, len(spec.past_cols)), torch.zeros(3, 24, len(spec.future_cols)))
    assert out.shape == (3, 24)
    assert count_params(model) > 0


def test_cnn_couvre_toute_la_fenetre():
    cfg = NetConfig(kind="cnn", window=168, kernel=3)
    spec = cfg.spec()
    assert Forecast24(cfg, len(spec.past_cols), len(spec.future_cols)).receptive_field >= 168


def test_sortie_residuelle_part_de_la_veille():
    cfg = NetConfig(kind="mlp", hidden=8, residuel=True)
    spec = cfg.spec()
    model = Forecast24(cfg, len(spec.past_cols), len(spec.future_cols))
    for p in model.head[-1].parameters():
        torch.nn.init.zeros_(p)  # tête nulle : la sortie doit être exactement la veille
    past = torch.randn(2, cfg.window, len(spec.past_cols))
    out = model(past, torch.zeros(2, 24, len(spec.future_cols)))
    assert torch.allclose(out, past[:, -24:, 0])


@pytest.mark.parametrize("kind", ["gru", "cnn"])
def test_export_onnx_equivalent(tmp_path, kind):
    cfg = NetConfig(kind=kind, hidden=16, channels=8)
    spec = cfg.spec()
    model = Forecast24(cfg, len(spec.past_cols), len(spec.future_cols)).eval()
    path = export_onnx(model, spec, tmp_path / "m.onnx")
    assert check_equivalence(model, path, spec) < 1e-4
