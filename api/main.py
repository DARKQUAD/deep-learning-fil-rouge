"""API d'inférence : ``/health`` et ``/predict`` (prévision des 24 prochaines heures)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from .schemas import Health, HourForecast, ModelInfo, PredictRequest, PredictResponse
from .service import Forecaster, InputError


@lru_cache(maxsize=1)
def get_forecaster() -> Forecaster:
    return Forecaster()


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_forecaster()  # charge le modèle au démarrage : une erreur de modèle empêche le service de démarrer
    yield


app = FastAPI(
    title="Prévision J+1 de la consommation électrique française",
    description=(
        "Prévision horaire des 24 prochaines heures (MW) à partir de l'historique et de la météo prévue."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


ModelDep = Annotated[Forecaster, Depends(get_forecaster)]


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "documentation": "/docs", "routes": ["/health", "/predict"]}


@app.get("/health", response_model=Health)
def health(model: ModelDep) -> Health:
    # Vérifie vraiment le modèle : une inférence sur des zéros doit renvoyer 24 valeurs finies.
    import numpy as np

    past = np.zeros((1, model.spec.window, len(model.spec.past_cols)), dtype=np.float32)
    fut = np.zeros((1, 24, len(model.spec.future_cols)), dtype=np.float32)
    out = model.session.run(["y"], {"past": past, "fut": fut})[0]
    if out.shape != (1, 24) or not np.isfinite(out).all():
        raise HTTPException(status_code=503, detail="le modèle ne répond pas correctement")
    return Health(statut="ok", modele=ModelInfo(**model.info))


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, model: ModelDep) -> PredictResponse:
    try:
        p = model.predict(
            [h.model_dump() for h in req.historique], [m.model_dump() for m in req.previsions_meteo]
        )
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rows = [
        HourForecast(
            datetime=ts.to_pydatetime(),
            consommation_mw=round(float(v), 1),
            borne_basse_mw=None if p.low is None else round(float(p.low[i]), 1),
            borne_haute_mw=None if p.high is None else round(float(p.high[i]), 1),
        )
        for i, (ts, v) in enumerate(zip(p.index, p.values, strict=True))
    ]
    return PredictResponse(
        debut=p.start.to_pydatetime(),
        previsions=rows,
        modele=ModelInfo(**model.info),
        alertes_derive=p.alerts,
    )
