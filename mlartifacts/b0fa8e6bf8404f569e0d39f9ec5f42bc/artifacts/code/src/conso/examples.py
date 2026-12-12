"""Construction d'une requête ``/predict`` à partir du fichier de données (exemple du README, tests)."""

from __future__ import annotations

import pandas as pd

from .features import CITY_COLS, TARGET, H


def request_from_frame(raw: pd.DataFrame, day: str, history_hours: int) -> dict:
    """Requête pour prévoir la journée ``day`` (AAAA-MM-JJ) avec ``history_hours`` heures d'historique."""
    start = raw.index.get_indexer([pd.Timestamp(day, tz=raw.index.tz)])[0]
    if start < history_hours:
        raise ValueError("pas assez d'historique avant cette journée")
    cols = ["temperature_c", *CITY_COLS]

    def rows(a: int, b: int, with_target: bool) -> list[dict]:
        part = raw.iloc[a:b]
        out = []
        for ts, r in part.iterrows():
            d = {"datetime": ts.isoformat(), **{c: round(float(r[c]), 2) for c in cols}}
            if with_target:
                d[TARGET] = float(r[TARGET])
            out.append(d)
        return out

    return {
        "historique": rows(start - history_hours, start, True),
        "previsions_meteo": rows(start, start + H, False),
    }
