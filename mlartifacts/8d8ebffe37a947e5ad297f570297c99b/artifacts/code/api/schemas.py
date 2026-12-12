"""Schémas Pydantic du contrat : une forme incorrecte reçoit un 422 avec le champ fautif, jamais un 500."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

Ligne7 = Annotated[list[float], Field(min_length=7, max_length=7)]
Ligne6 = Annotated[list[float], Field(min_length=6, max_length=6)]


def _finies(rows: list[list[float]]) -> list[list[float]]:
    for i, row in enumerate(rows):
        if not all(math.isfinite(v) for v in row):
            raise ValueError(f"ligne {i} : valeur non finie (NaN ou infini)")
    return rows


class PredictRequest(BaseModel):
    """Ce que le client connaît à minuit."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "description": (
                "history : 168 h x [consommation MW, température °C, sin_h, cos_h, sin_j, cos_j, férié] ; "
                "future : 24 h x les 6 mêmes variables sans la consommation."
            )
        },
    )

    history: list[Ligne7] = Field(min_length=168, max_length=168, description="168 lignes x 7")
    future: list[Ligne6] = Field(min_length=24, max_length=24, description="24 lignes x 6")

    _check_history = field_validator("history")(_finies)
    _check_future = field_validator("future")(_finies)


class PredictResponse(BaseModel):
    forecast_mw: list[float] = Field(min_length=24, max_length=24, description="24 valeurs (MW)")
    model_version: str = Field(description="hash Git lu dans models/meta.json")


class Health(BaseModel):
    status: str
