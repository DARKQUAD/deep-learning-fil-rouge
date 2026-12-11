"""Formulation tabulaire « directe » : une ligne par heure à prévoir, variables connues à minuit.

Pour la journée qui commence à ``s`` et l'heure ``h`` (t = s + h), les retards de consommation
utilisés sont tous antérieurs à ``s`` (t - 24 < s pour h < 24) : la veille, l'avant-veille, J-7,
J-14, la moyenne des sept derniers jours à la même heure, et le résumé de la veille. La température
et le calendrier de l'heure t sont connus à l'avance (hypothèse du protocole).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .features import CALENDAR_COLS, CITY_COLS, TARGET, TEMP_COLS, H

MAX_LAG = 336


def midnight_starts(frame: pd.DataFrame, begin: int, end: int) -> np.ndarray:
    """Positions des minuits dont les 24 heures tiennent dans [begin, end) avec assez d'historique."""
    pos = np.flatnonzero(frame.index.hour == 0)
    return pos[(pos >= max(begin, MAX_LAG)) & (pos + H <= end)]


def direct_features(frame: pd.DataFrame, starts: Sequence[int]) -> pd.DataFrame:
    """Tableau (len(starts) * 24 lignes) des variables connues à minuit pour chaque heure à prévoir."""
    starts = np.asarray(starts, dtype=int)
    t = (starts[:, None] + np.arange(H)[None, :]).ravel()
    s = np.repeat(starts, H)
    y = frame[TARGET].to_numpy(np.float64)
    temp = frame["temperature_c"].to_numpy(np.float64)
    out: dict[str, np.ndarray] = {"heure": np.tile(np.arange(H), len(starts))}
    for c in TEMP_COLS + CITY_COLS + CALENDAR_COLS:
        if c in frame:
            out[c] = frame[c].to_numpy(np.float64)[t]
    idx = frame.index
    out["jour_semaine"] = idx.dayofweek.to_numpy()[t]
    out["mois"] = idx.month.to_numpy()[t]
    out["jour_annee"] = idx.dayofyear.to_numpy()[t]
    for lag in (24, 48, 168, 336):
        out[f"lag{lag}"] = y[t - lag]
    out["moy7j_meme_heure"] = np.mean([y[t - 24 * k] for k in range(1, 8)], axis=0)
    prev_day = np.stack([y[s - k] for k in range(1, 25)])
    out["derniere_valeur"] = y[s - 1]
    out["moy_veille"] = prev_day.mean(axis=0)
    out["max_veille"] = prev_day.max(axis=0)
    out["min_veille"] = prev_day.min(axis=0)
    out["temp_veille_meme_heure"] = temp[t - 24]
    out["delta_temp_24h"] = temp[t] - temp[t - 24]
    out["delta_temp_168h"] = temp[t] - temp[t - 168]
    ferie = frame["ferie"].to_numpy(np.float64)
    out["ferie_j7"] = ferie[t - 168]
    df = pd.DataFrame(out)
    if np.isnan(df.to_numpy(np.float64)).any():
        raise ValueError("variable manquante : la consommation des heures à prévoir a-t-elle fui ?")
    return df


def direct_target(frame: pd.DataFrame, starts: Sequence[int]) -> np.ndarray:
    t = (np.asarray(starts, dtype=int)[:, None] + np.arange(H)[None, :]).ravel()
    return frame[TARGET].to_numpy(np.float64)[t]
