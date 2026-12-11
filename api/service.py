"""Logique d'inférence, sans HTTP : variables, normalisation, ONNX Runtime, intervalles, dérive.

Les variables sont calculées par le même code que pour l'entraînement (``conso.features`` et
``conso.windows``), d'où l'équivalence testée entre l'API et le modèle d'origine.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from conso.features import CITY_COLS, TARGET, TZ, build_frame
from conso.windows import InputSpec, Scaler, build_day_inputs, unscale_target

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))


class InputError(ValueError):
    """Entrée bien typée mais inutilisable (trou dans l'historique, ville manquante...) : 422."""


@dataclass
class Prediction:
    start: pd.Timestamp
    index: pd.DatetimeIndex
    values: np.ndarray
    low: np.ndarray | None
    high: np.ndarray | None
    alerts: list[str]


class Forecaster:
    """Modèle ONNX + métadonnées chargés une fois au démarrage de l'API."""

    def __init__(self, model_dir: str | Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        s = self.meta["spec"]
        self.spec = InputSpec(window=s["window"], covariates=s["covariates"], use_future=s["use_future"])
        sc = self.meta["scaler"]
        self.scaler = Scaler(sc["columns"], sc["mean"], sc["std"])
        self.history_required = int(self.meta["history_hours_required"])
        self.needs_cities = any(c in CITY_COLS for c in self.spec.covariates)

        build = model_dir / "build_info.json"  # écrit par le workflow CI/CD au déploiement
        self.build = json.loads(build.read_text(encoding="utf-8")) if build.exists() else {}

    @property
    def info(self) -> dict:
        """Version servie : hash du commit déployé (CI), sinon celui de l'entraînement."""
        m = self.meta
        git = os.environ.get("GIT_SHA") or self.build.get("git_sha") or m.get("git_hash", "inconnu")
        return {
            "nom": m.get("nom", m["config"]["kind"]),
            "version": self.build.get("version", m.get("version", "?")),
            "git_hash": git[:7],
            "mlflow_run_id": m.get("mlflow_run_id"),
            "entraine_jusqu_au": m.get("entraine_jusqu_au"),
        }

    def _raw_frame(self, historique: list[dict], previsions: list[dict]) -> pd.DataFrame:
        rows = [{**h} for h in historique] + [{**p, TARGET: np.nan} for p in previsions]
        df = pd.DataFrame(rows)
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop("datetime"), utc=True))
        steps = np.diff(idx.to_numpy()) / np.timedelta64(1, "h")  # en heures, quelle que soit l'unité
        if len(steps) and not np.all(steps == 1):
            k = int(np.flatnonzero(steps != 1)[0])
            raise InputError(f"les heures doivent se suivre sans trou ni doublon (rupture après {idx[k]})")
        if self.needs_cities:
            missing = [c for c in CITY_COLS if c not in df or df[c].isna().any()]
            if missing:
                raise InputError(f"ce modèle utilise la température des huit villes ; manquant : {missing}")
        df.index = idx.tz_convert(TZ)
        for c in CITY_COLS:
            df[c] = df.get(c, np.nan)
        return df

    def predict(self, historique: list[dict], previsions: list[dict]) -> Prediction:
        if len(historique) < self.history_required:
            raise InputError(
                f"historique trop court : {len(historique)} h reçues, {self.history_required} h "
                f"nécessaires (fenêtre de {self.spec.window} h + 72 h pour les moyennes de température)"
            )
        raw = self._raw_frame(historique, previsions)
        frame = build_frame(raw)
        start = len(historique)
        past, fut = build_day_inputs(frame, start, self.spec, self.scaler)
        y = self.session.run(["y"], {"past": past, "fut": fut})[0][0].astype(np.float64)
        values = unscale_target(y, self.scaler)
        low = high = None
        q = self.meta.get("intervalle")
        if q:
            low, high = values + np.asarray(q["bas"]), values + np.asarray(q["haut"])
        return Prediction(
            frame.index[start], frame.index[start:], values, low, high, self.drift_alerts(raw, start)
        )

    def drift_alerts(self, raw: pd.DataFrame, start: int) -> list[str]:
        """Dérive des entrées : valeurs hors de la plage vue à l'entraînement (quantiles 0,5 % - 99,5 %)."""
        alerts = []
        ref = self.meta.get("plages_entrainement", {})
        checks = {TARGET: raw[TARGET].iloc[:start], "temperature_c": raw["temperature_c"]}
        for col, values in checks.items():
            if col in ref:
                lo, hi = ref[col]
                share = float(((values < lo) | (values > hi)).mean())
                if share > 0.05:
                    alerts.append(
                        f"{col} : {share:.0%} des heures hors de la plage d'entraînement [{lo:.0f}, {hi:.0f}]"
                    )
        return alerts
