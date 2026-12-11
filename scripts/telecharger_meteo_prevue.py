"""Télécharge la température PRÉVUE la veille pour les 8 villes (archives Open-Meteo, sans clé).

Notre protocole suppose sinon une température parfaitement connue pour les 24 h à prévoir, ce qui
avantage le modèle. Ici, pour chaque heure, on prend la valeur prévue par le run du modèle GFS d'un jour
plus tôt (variable ``temperature_2m_previous_day1`` de la « Previous Runs API »), soit ce que l'on
connaissait vraiment à minuit. Archive disponible de fin 2022 à aujourd'hui, avec un trou du 30/12/2023 au
19/01/2024 (le pli de janvier 2024 garde alors la température observée, signalé dans les résultats).

Données Open-Meteo sous licence CC BY 4.0 (https://open-meteo.com), usage non commercial gratuit.
Sortie : ``data/meteo_prevue_j1.csv`` (datetime UTC, temperature_c, temp_<ville>).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

from conso.features import CITIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "meteo_prevue_j1.csv"
COORDS = {
    "paris": (48.8566, 2.3522), "lyon": (45.7640, 4.8357), "marseille": (43.2965, 5.3698),
    "lille": (50.6292, 3.0573), "bordeaux": (44.8378, -0.5792), "nantes": (47.2184, -1.5536),
    "strasbourg": (48.5734, 7.7521), "toulouse": (43.6047, 1.4442),
}  # fmt: skip
URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
    "&hourly=temperature_2m_previous_day1&models=gfs_seamless&timezone=UTC"
    "&start_date={start}&end_date={end}"
)


def fetch(city: str, start: str, end: str) -> pd.Series:
    lat, lon = COORDS[city]
    url = URL.format(lat=lat, lon=lon, start=start, end=end)
    req = urllib.request.Request(url, headers={"User-Agent": "conso"})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - URL fixe en https
        h = json.load(r)["hourly"]
    idx = pd.DatetimeIndex(pd.to_datetime(h["time"]).tz_localize("UTC"), name="datetime")
    return pd.Series(h["temperature_2m_previous_day1"], index=idx, name=f"temp_{city}", dtype=float)


def main(start: str = "2022-12-01", end: str = "2024-12-31") -> None:
    df = pd.concat([fetch(c, start, end) for c in CITIES], axis=1)
    df.insert(0, "temperature_c", df.mean(axis=1, skipna=False))
    df.round(2).to_csv(OUT)
    print(f"{len(df)} heures, {df['temperature_c'].isna().sum()} manquantes : {OUT}")


if __name__ == "__main__":
    main()
