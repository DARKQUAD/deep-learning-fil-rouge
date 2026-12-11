"""Schémas Pydantic de l'API (entrées validées, erreurs 422 explicites)."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field, field_validator

TEMP_BOUNDS = dict(ge=-30.0, le=50.0)


class Meteo(BaseModel):
    """Température d'une heure (moyenne nationale, et par ville si le modèle l'utilise)."""

    model_config = ConfigDict(extra="forbid")

    datetime: dt.datetime = Field(description="ISO 8601 avec fuseau, ex. 2024-12-31T23:00:00+01:00")
    temperature_c: float = Field(**TEMP_BOUNDS, description="Température moyenne France (°C)")
    temp_paris: float | None = Field(None, **TEMP_BOUNDS)
    temp_lyon: float | None = Field(None, **TEMP_BOUNDS)
    temp_marseille: float | None = Field(None, **TEMP_BOUNDS)
    temp_lille: float | None = Field(None, **TEMP_BOUNDS)
    temp_bordeaux: float | None = Field(None, **TEMP_BOUNDS)
    temp_nantes: float | None = Field(None, **TEMP_BOUNDS)
    temp_strasbourg: float | None = Field(None, **TEMP_BOUNDS)
    temp_toulouse: float | None = Field(None, **TEMP_BOUNDS)

    @field_validator("datetime")
    @classmethod
    def with_timezone(cls, v: dt.datetime) -> dt.datetime:
        if v.tzinfo is None:
            raise ValueError("l'horodatage doit préciser son fuseau (ex. +01:00)")
        return v


class Observation(Meteo):
    """Une heure passée : météo observée et consommation réalisée."""

    consommation_mw: float = Field(gt=10_000, lt=150_000, description="Consommation réalisée (MW)")


class PredictRequest(BaseModel):
    """Historique horaire continu, puis la météo prévue des 24 heures à prévoir."""

    model_config = ConfigDict(extra="forbid")

    historique: list[Observation] = Field(min_length=1, max_length=24 * 60)
    previsions_meteo: list[Meteo] = Field(min_length=24, max_length=24)


class HourForecast(BaseModel):
    datetime: dt.datetime
    consommation_mw: float
    borne_basse_mw: float | None = None
    borne_haute_mw: float | None = None


class ModelInfo(BaseModel):
    nom: str
    version: str
    git_hash: str
    mlflow_run_id: str | None = None
    entraine_jusqu_au: str | None = None


class PredictResponse(BaseModel):
    debut: dt.datetime
    previsions: list[HourForecast]
    modele: ModelInfo
    alertes_derive: list[str] = []


class Health(BaseModel):
    statut: str
    modele: ModelInfo
