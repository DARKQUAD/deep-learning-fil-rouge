"""Télécharge le calendrier scolaire officiel et en garde les vacances des zones A, B et C.

Source : data.education.gouv.fr, jeu « fr-en-calendrier-scolaire » (Licence Ouverte Etalab 2.0).
Couverture utile : de la Toussaint 2017 à 2029 ; avant, les colonnes de vacances valent NaN.
Sortie : ``src/conso/donnees/vacances_scolaires.csv`` (zone, nom, debut, fin), dates de Paris :
``debut`` est le premier jour sans classe, ``fin`` le jour de la reprise (exclu).
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "fr-en-calendrier-scolaire/exports/csv?delimiter=%3B"
)
OUT = Path(__file__).resolve().parents[1] / "src" / "conso" / "donnees" / "vacances_scolaires.csv"


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "conso-fil-rouge"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - URL fixe en https
        raw = pd.read_csv(io.BytesIO(r.read()), sep=";", encoding="utf-8-sig")
    df = raw[raw["zones"].isin(["Zone A", "Zone B", "Zone C"]) & (raw["population"] != "Enseignants")]
    out = pd.DataFrame(
        {
            "zone": df["zones"].str[-1],
            "nom": df["description"],
            "debut": pd.to_datetime(df["start_date"], utc=True).dt.tz_convert("Europe/Paris").dt.date,
            "fin": pd.to_datetime(df["end_date"], utc=True).dt.tz_convert("Europe/Paris").dt.date,
        }
    )
    # Le pont de l'Ascension est publié comme une seule date : un jour sans classe (le vendredi).
    one_day = out["fin"] <= out["debut"]
    out.loc[one_day, "fin"] = (pd.to_datetime(out.loc[one_day, "debut"]) + pd.DateOffset(days=1)).dt.date
    out = out.drop_duplicates().sort_values(["debut", "zone"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} périodes, {out['debut'].min()} → {out['fin'].max()} : {OUT}")


if __name__ == "__main__":
    main()
