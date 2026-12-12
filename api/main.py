"""API du service : ``/health`` et ``/predict`` (les 24 prochaines heures et la version du modèle).

Le modèle (``models/meta.json`` et, pour un réseau, ``models/model.onnx``) est chargé une fois au
démarrage ; le journal note la version chargée puis la latence de chaque requête.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference import charger_session, lire_meta, predire  # noqa: E402

from .schemas import Health, PredictRequest, PredictResponse  # noqa: E402

MODELS = Path(os.environ.get("CONSO_MODELS_DIR", ROOT / "models"))
log = logging.getLogger("conso.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    meta = lire_meta(MODELS)
    app.state.meta = meta
    app.state.session = charger_session(MODELS, meta)
    log.info("modèle chargé model=%s version=%s", meta["model"], meta["git_hash"])
    yield


app = FastAPI(
    title="Prévision J+1 de la consommation électrique française",
    description="À minuit, les 24 prochaines heures (MW), à partir des 7 derniers jours et du lendemain.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "documentation": "/docs", "routes": ["/health", "/predict"]}


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    meta = request.app.state.meta
    forecast = predire(request.app.state.session, meta, req.history, req.future)
    log.info("predict model=%s latence_ms=%.1f", meta["model"], 1000 * (time.perf_counter() - t0))
    return PredictResponse(forecast_mw=[round(v, 1) for v in forecast], model_version=meta["git_hash"])
