"""Chargement des données et variables explicatives.

Ce module ne dépend que de NumPy, pandas et ``holidays`` : il est partagé par l'entraînement et par
l'API (image sans PyTorch). Toutes les variables sont soit passées (consommation), soit connues à
minuit pour les 24 heures à prévoir (calendrier, température prévue, supposée parfaite comme dans
le protocole du cours).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

TZ = "Europe/Paris"
TARGET = "consommation_mw"
H = 24  # horizon : 24 heures, prévision faite à minuit
CITIES = ["paris", "lyon", "marseille", "lille", "bordeaux", "nantes", "strasbourg", "toulouse"]
CITY_COLS = [f"temp_{c}" for c in CITIES]
RAW_TEMP_COLS = ["temperature_c", *CITY_COLS]

CALENDAR_COLS = [
    "h_sin",
    "h_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "weekend",
    "ferie",
    "veille_ferie",
    "lendemain_ferie",
    "pont",
    "fin_annee",
]
TEMP_COLS = ["temperature_c", "hdd", "cdd", "temp_moy24", "temp_moy72"]

# Variables ajoutées après la première série de résultats (jeu « enrichi ») : les listes ci-dessus restent
# inchangées pour que les résultats déjà calculés restent reproductibles.
# Poids des 8 villes ≈ population de leur aire d'attraction (Insee 2020, en millions) : la consommation
# suit les gens, pas la moyenne simple des stations.
CITY_WEIGHTS = {
    "paris": 13.1, "lyon": 2.3, "marseille": 1.9, "lille": 1.5,
    "bordeaux": 1.4, "nantes": 1.0, "strasbourg": 0.8, "toulouse": 1.5,
}  # fmt: skip
TEMP_EXTRA_COLS = ["temp_pond", "hdd_pond", "cdd_pond", "temp_pond_moy24", "temp_pond_moy72"]
VACANCES_COLS = ["vac_a", "vac_b", "vac_c", "vacances"]
VACANCES_PATH = Path(__file__).resolve().parent / "donnees" / "vacances_scolaires.csv"

# Seuils des degrés-jours (°C) : chauffage sous 16 °C, climatisation au-dessus de 22 °C.
HDD_BASE, CDD_BASE = 16.0, 22.0


def default_data_path() -> Path:
    """Chemin du fichier du projet, à partir de la racine du dépôt."""
    return Path(__file__).resolve().parents[2] / "data" / "conso_france_horaire.csv"


def file_sha256(path: str | Path) -> str:
    """Empreinte du fichier de données, enregistrée comme version des données dans MLflow."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Lit le CSV et l'indexe en heure locale de Paris (les jours de changement d'heure ont 23 ou 25 h)."""
    df = pd.read_csv(path or default_data_path())
    df.index = pd.DatetimeIndex(pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(TZ), name="datetime")
    return df.drop(columns="datetime")


def french_holidays(index: pd.DatetimeIndex) -> np.ndarray:
    """Jour férié (0/1) recalculé depuis la date : identique à la colonne ``jour_ferie`` du fichier."""
    years = range(index.year.min() - 1, index.year.max() + 2)
    fr = holidays.France(years=years)
    return np.fromiter((d in fr for d in index.date), dtype=np.float32, count=len(index))


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendrier encodé : cycles en sinus/cosinus, week-end, fériés, veilles, lendemains, ponts."""
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()  # 0 = lundi
    doy = index.dayofyear.to_numpy()
    days = pd.DatetimeIndex(index.normalize())
    fr = holidays.France(years=range(index.year.min() - 1, index.year.max() + 2))

    def is_holiday(shift_days: int) -> np.ndarray:
        shifted = days + pd.Timedelta(days=shift_days)
        return np.fromiter((d in fr for d in shifted.date), dtype=np.float32, count=len(index))

    ferie, veille, lendemain = is_holiday(0), is_holiday(1), is_holiday(-1)
    # Pont : lundi avant un mardi férié, vendredi après un jeudi férié.
    pont = (((dow == 0) & (veille == 1)) | ((dow == 4) & (lendemain == 1))).astype(np.float32)
    month, dom = index.month.to_numpy(), index.day.to_numpy()
    fin_annee = (((month == 12) & (dom >= 24)) | ((month == 1) & (dom <= 2))).astype(np.float32)
    out = pd.DataFrame(
        {
            "h_sin": np.sin(2 * np.pi * hour / 24),
            "h_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "weekend": (dow >= 5).astype(np.float32),
            "ferie": ferie,
            "veille_ferie": veille,
            "lendemain_ferie": lendemain,
            "pont": pont,
            "fin_annee": fin_annee,
        },
        index=index,
    )
    return out.astype(np.float32)


def temperature_features(temp: pd.DataFrame) -> pd.DataFrame:
    """Température moyenne, degrés-jours et moyennes glissantes (inertie thermique des bâtiments).

    Les moyennes glissantes (24 h et 72 h) n'utilisent que les heures passées et l'heure courante : à
    minuit, la température des 24 heures à prévoir est supposée connue (prévision météo), donc aucune
    fuite. Fenêtres finies plutôt que lissage exponentiel : l'API obtient exactement les mêmes valeurs
    dès qu'elle reçoit au moins 72 heures de plus que la fenêtre du modèle.
    """
    t = temp["temperature_c"].astype(float)
    out = pd.DataFrame(index=temp.index)
    out["temperature_c"] = t
    out["hdd"] = np.maximum(HDD_BASE - t, 0.0)
    out["cdd"] = np.maximum(t - CDD_BASE, 0.0)
    out["temp_moy24"] = t.rolling(24, min_periods=1).mean()
    out["temp_moy72"] = t.rolling(72, min_periods=1).mean()
    for c in CITY_COLS:
        if c in temp:
            out[c] = temp[c].astype(float)
    if all(c in temp for c in CITY_COLS):
        w = np.array([CITY_WEIGHTS[c] for c in CITIES]) / sum(CITY_WEIGHTS.values())
        tp = temp[CITY_COLS].astype(float) @ w
        out["temp_pond"] = tp
        out["hdd_pond"] = np.maximum(HDD_BASE - tp, 0.0)
        out["cdd_pond"] = np.maximum(tp - CDD_BASE, 0.0)
        out["temp_pond_moy24"] = tp.rolling(24, min_periods=1).mean()
        out["temp_pond_moy72"] = tp.rolling(72, min_periods=1).mean()
    return out.astype(np.float32)


def school_holidays(index: pd.DatetimeIndex, path: str | Path = VACANCES_PATH) -> pd.DataFrame:
    """Vacances scolaires par zone (0/1) et part des zones en vacances, NaN hors de la période publiée.

    Calendrier officiel (data.education.gouv.fr), voir ``scripts/telecharger_vacances.py``.
    """
    days = pd.DatetimeIndex(index.normalize()).tz_localize(None)
    out = pd.DataFrame(index=index, columns=VACANCES_COLS, dtype=np.float32)
    path = Path(path)
    if not path.exists():
        return out
    cal = pd.read_csv(path, parse_dates=["debut", "fin"])
    covered = (days >= cal["debut"].min()) & (days < cal["fin"].max())
    for zone in "abc":
        flag = np.zeros(len(index), dtype=bool)
        for row in cal[cal["zone"] == zone.upper()].itertuples():
            flag |= (days >= row.debut) & (days < row.fin)
        out[f"vac_{zone}"] = np.where(covered, flag, np.nan)
    out["vacances"] = out[["vac_a", "vac_b", "vac_c"]].mean(axis=1, skipna=False)
    return out.astype(np.float32)


def build_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Tableau complet : cible, températures dérivées et calendrier, indexé en heure locale."""
    frame = pd.concat(
        [
            raw[[TARGET]].astype(np.float32),
            temperature_features(raw),
            calendar_features(raw.index),
            school_holidays(raw.index),
        ],
        axis=1,
    )
    return frame


def load_frame(path: str | Path | None = None) -> pd.DataFrame:
    """Raccourci : lecture du CSV puis construction des variables."""
    return build_frame(load_raw(path))
