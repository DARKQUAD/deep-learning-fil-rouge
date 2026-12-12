"""Le calcul du service, en fonctions sans variable globale (NumPy et ONNX Runtime seulement).

Contrat (atelier J4) :

- ``history`` : 168 lignes x 7, une par heure des 7 derniers jours, dans l'ordre de
  ``meta["features"]`` : consommation (MW), température (°C), sin et cos de l'heure, sin et cos du jour
  de la semaine, férié (0/1) ;
- ``future`` : 24 lignes x 6, les heures du lendemain, mêmes variables sans la consommation ;
- sortie : 24 valeurs en MW.

Encodage attendu (heure de Paris) : ``sin_h = sin(2π·heure/24)``, ``cos_h = cos(2π·heure/24)``,
``sin_j = sin(2π·jour/7)``, ``cos_j = cos(2π·jour/7)`` avec jour = 0 le lundi, ``ferie`` = 1 un jour
férié français.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WINDOW, HORIZON, N_FEATURES = 168, 24, 7
HDD_BASE, CDD_BASE = 16.0, 22.0  # mêmes seuils que l'entraînement (conso.features)
CONTRAT = ["consommation_mw", "temperature_c", "h_sin", "h_cos", "dow_sin", "dow_cos", "ferie"]


def moyenne_glissante(x: np.ndarray, n: int) -> np.ndarray:
    """Moyenne des ``n`` dernières heures (heure courante comprise), comme ``rolling(n, min_periods=1)``."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - n, 0)
    return (c[i] - c[lo]) / (i - lo)


def colonnes(history, future) -> dict[str, np.ndarray]:
    """Les 192 heures (168 passées + 24 à prévoir), par variable, et les variables déduites de la
    température : degrés-jours de chauffage (< 16 °C) et de climatisation (> 22 °C), moyennes sur 24 h et
    72 h (inertie des bâtiments). Les 71 premières heures n'ont pas 72 h de passé : leur moyenne porte sur
    les heures disponibles (écart mesuré, négligeable : voir tests/entrainement/test_inference.py)."""
    h = np.asarray(history, dtype="float64")
    f = np.asarray(future, dtype="float64")
    cols = {name: np.concatenate([h[:, i], f[:, i - 1]]) for i, name in enumerate(CONTRAT) if i > 0}
    cols["consommation_mw"] = np.concatenate([h[:, 0], np.full(len(f), np.nan)])
    t = cols["temperature_c"]
    cols["hdd"] = np.maximum(HDD_BASE - t, 0.0)
    cols["cdd"] = np.maximum(t - CDD_BASE, 0.0)
    cols["temp_moy24"] = moyenne_glissante(t, 24)
    cols["temp_moy72"] = moyenne_glissante(t, 72)
    return cols


def lire_meta(dossier: str | Path) -> dict:
    """Lit ``meta.json`` (l'étiquette du modèle) dans ``dossier``."""
    return json.loads((Path(dossier) / "meta.json").read_text(encoding="utf-8"))


def charger_session(dossier: str | Path, meta: dict):
    """Ouvre ``model.onnx`` si le modèle en a un (la naïve n'en a pas) ; renvoie ``None`` sinon."""
    if meta.get("onnx") is None:
        return None
    import onnxruntime as ort

    return ort.InferenceSession(str(Path(dossier) / meta["onnx"]), providers=["CPUExecutionProvider"])


def predire_naive(history) -> list[float]:
    """« Même heure la veille » : les 24 dernières consommations de l'historique."""
    h = np.asarray(history, dtype="float32")
    return h[-HORIZON:, 0].tolist()


def normaliser(history, future, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Entrées ``(1, 168, n)`` et ``(1, 24, n - 1)`` du réseau, normalisées avec ``mu``/``sigma`` du train.

    ``meta["colonnes_internes"]`` donne les colonnes vues par le réseau (les 7 du contrat, éventuellement
    suivies de variables déduites de la température) ; ``mu``/``sigma`` sont dans cet ordre.
    """
    names = meta.get("colonnes_internes", CONTRAT)
    cols = colonnes(history, future)
    x = np.stack([cols[n] for n in names], axis=1)
    h = (x[:WINDOW] - meta["mu"]) / meta["sigma"]
    f = (x[WINDOW:, 1:] - meta["mu_f"]) / meta["sigma_f"]
    return h.astype("float32")[None], f.astype("float32")[None]


def predire_onnx(session, meta: dict, history, future) -> list[float]:
    """Prévision du réseau exporté : normalise, appelle ONNX Runtime, dénormalise (MW)."""
    past, fut = normaliser(history, future, meta)
    y = session.run(["y"], {"past": past, "fut": fut})[0][0]
    return (y.astype("float64") * meta["sigma"][0] + meta["mu"][0]).tolist()


def predire(session, meta: dict, history, future) -> list[float]:
    """Point d'entrée unique : le même contrat pour la naïve et pour le réseau."""
    if session is None:
        return predire_naive(history)
    return predire_onnx(session, meta, history, future)
