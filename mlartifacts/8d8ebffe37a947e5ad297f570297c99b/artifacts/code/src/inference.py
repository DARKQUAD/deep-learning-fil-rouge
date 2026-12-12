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
    """Entrées du réseau ``(1, 168, 7)`` et ``(1, 24, 6)``, normalisées avec les ``mu``/``sigma`` du train."""
    h = (np.asarray(history, dtype="float64") - meta["mu"]) / meta["sigma"]
    f = (np.asarray(future, dtype="float64") - meta["mu_f"]) / meta["sigma_f"]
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
