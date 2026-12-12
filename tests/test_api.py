"""Le contrat du service : /health, /predict (24 nombres et une version), entrée mal formée -> 422."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import MODELS, app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # le contexte déclenche le chargement du modèle (lifespan)
        yield c


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))


def requete(n_history: int = 168, n_future: int = 24) -> dict:
    """Requête plausible : une semaine sinusoïdale autour de 55 GW, 10 °C, calendrier encodé."""
    t = np.arange(n_history + n_future)
    h, d = t % 24, (t // 24) % 7
    cal = np.c_[
        np.full(len(t), 10.0),
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 7),
        np.cos(2 * np.pi * d / 7),
        np.zeros(len(t)),
    ]
    conso = 55_000 + 8_000 * np.sin(2 * np.pi * (h - 6) / 24)
    return {
        "history": np.c_[conso[:n_history], cal[:n_history]].tolist(),
        "future": cal[n_history:].tolist(),
    }


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_renvoie_24_nombres_et_la_version(client, meta):
    r = client.post("/predict", json=requete())
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["forecast_mw"]) == 24
    assert all(isinstance(v, float) for v in body["forecast_mw"])
    assert body["model_version"] == meta["git_hash"]


def test_des_zeros_suffisent_pour_verifier_que_le_service_repond(client):
    r = client.post(
        "/predict", json={"history": np.zeros((168, 7)).tolist(), "future": np.zeros((24, 6)).tolist()}
    )
    assert r.status_code == 200
    assert len(r.json()["forecast_mw"]) == 24


@pytest.mark.parametrize(
    "corps, champ",
    [
        (requete(n_history=100), "history"),  # 100 lignes au lieu de 168
        (requete(n_future=23), "future"),
        ({**requete(), "history": [row[:6] for row in requete()["history"]]}, "history"),  # 6 colonnes
        ({**requete(), "future": [row + [0.0] for row in requete()["future"]]}, "future"),  # 7 colonnes
        ({"history": requete()["history"]}, "future"),  # champ manquant
        ({**requete(), "history": [["abc"] * 7] * 168}, "history"),  # pas des nombres
        ({**requete(), "extra": 1}, "extra"),  # champ inconnu
    ],
)
def test_entree_mal_formee_422_avec_le_champ_fautif(client, corps, champ):
    r = client.post("/predict", json=corps)
    assert r.status_code == 422
    assert any(champ in map(str, e["loc"]) for e in r.json()["detail"])


def test_naive_meme_heure_la_veille():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from inference import predire_naive

    req = requete()
    assert predire_naive(req["history"]) == pytest.approx([row[0] for row in req["history"][-24:]])


@pytest.mark.skipif(
    not (DATA / "prevision_1er_mai_2024.json").exists(), reason="pas de prévision enregistrée"
)
def test_prevision_du_1er_mai_2024_a_1_mw_pres(client, meta):
    """Le service (ONNX) rejoue la prévision PyTorch enregistrée à l'export : même modèle, même calcul."""
    attendu = json.loads((DATA / "prevision_1er_mai_2024.json").read_text(encoding="utf-8"))
    if attendu["git_hash"] != meta["git_hash"] or meta.get("onnx") is None:
        pytest.skip("la prévision enregistrée ne correspond pas au modèle servi")
    req = json.loads((DATA / "requete_1er_mai_2024.json").read_text(encoding="utf-8"))
    r = client.post("/predict", json=req)
    assert r.status_code == 200
    np.testing.assert_allclose(r.json()["forecast_mw"], attendu["prevision_pytorch_mw"], atol=1.0)
