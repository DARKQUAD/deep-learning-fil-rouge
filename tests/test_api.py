"""API : santé, inférence connue (ONNX = PyTorch sur la requête d'exemple), entrées mal formées."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

ROOT = Path(__file__).resolve().parents[1]
REQUEST = json.loads((ROOT / "examples" / "requete_exemple.json").read_text())
EXPECTED = json.loads((ROOT / "tests" / "data" / "prediction_attendue.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["statut"] == "ok"
    assert body["modele"]["version"] and body["modele"]["git_hash"]


def test_inference_connue(client):
    """La prévision de l'API (ONNX Runtime) reproduit celle du modèle PyTorch d'origine."""
    r = client.post("/predict", json=REQUEST)
    assert r.status_code == 200, r.text
    body = r.json()
    preds = [h["consommation_mw"] for h in body["previsions"]]
    assert len(preds) == 24
    assert body["debut"].startswith(EXPECTED["jour"])
    assert max(abs(a - b) for a, b in zip(preds, EXPECTED["prevision_pytorch_mw"], strict=True)) < 1.0
    assert body["modele"]["git_hash"]


def test_intervalle_encadre_la_prevision(client):
    body = client.post("/predict", json=REQUEST).json()
    for h in body["previsions"]:
        if h["borne_basse_mw"] is not None:
            assert h["borne_basse_mw"] <= h["consommation_mw"] <= h["borne_haute_mw"]


def bad(mutate) -> dict:
    req = copy.deepcopy(REQUEST)
    mutate(req)
    return req


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["previsions_meteo"].pop(), "24"),  # 23 heures au lieu de 24
        (lambda r: r["historique"][0].pop("consommation_mw"), "consommation_mw"),
        (lambda r: r["historique"][5].update(consommation_mw=-3), "consommation_mw"),
        (lambda r: r["previsions_meteo"][0].update(temperature_c=80), "temperature_c"),
        (lambda r: r["previsions_meteo"][0].update(datetime="2024-12-31T00:00:00"), "fuseau"),
        (lambda r: r.update(historique=r["historique"][-48:]), "historique trop court"),
        (lambda r: r["historique"].pop(100), "sans trou"),
        (lambda r: r.update(inconnu=1), "inconnu"),
    ],
)
def test_entrees_mal_formees_422(client, mutate, message):
    r = client.post("/predict", json=bad(mutate))
    assert r.status_code == 422
    assert message in r.text
