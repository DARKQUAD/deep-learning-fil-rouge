"""Correction de la veille, vacances scolaires, température pondérée et météo prévue : pas de fuite."""

from __future__ import annotations

import numpy as np
import pandas as pd

from conso import correction
from conso.features import CITY_COLS, TZ, VACANCES_COLS, school_holidays
from conso.protocol import Evaluation, masked_upto, use_forecast_weather


def _evaluation(n_days: int = 6, folds=("a", "a", "a", "b", "b", "b")) -> Evaluation:
    idx = pd.date_range("2024-03-04", periods=24 * n_days, freq="h", tz=TZ)
    y = np.full((n_days, 24), 50_000.0)
    pred = y - 1_000.0  # erreur constante : la veille prédit parfaitement l'erreur du jour
    return Evaluation("m", idx, y, pred, list(folds))


def test_correction_utilise_seulement_la_veille_du_meme_pli():
    ev = _evaluation()
    err = correction.previous_errors(ev)
    assert np.isnan(err[0]).all() and np.isnan(err[3]).all()  # premiers jours des plis : pas de veille
    assert np.allclose(err[[1, 2, 4, 5]], 1_000.0)
    fixed = correction.Correction(a=1.0, b=0.0).apply(ev)
    assert np.allclose(fixed[[1, 2, 4, 5]], 50_000.0)  # corrigés
    assert np.allclose(fixed[[0, 3]], 49_000.0)  # laissés tels quels


def test_correction_ignore_une_veille_non_contigue():
    ev = _evaluation(n_days=2, folds=("a", "a"))
    idx = ev.index[:24].append(ev.index[24:] + pd.Timedelta(days=2))  # jour 2 : deux jours plus tard
    ev = Evaluation("m", idx, ev.y_true, ev.y_pred, ev.fold_names)
    assert np.isnan(correction.previous_errors(ev)[1]).all()


def test_reglage_de_la_correction_sur_le_dev():
    corr, table = correction.fit(_evaluation())
    assert np.isclose(corr.a + corr.b, 1.0) and table["MAE"].iloc[0] < 1_000.0


def test_vacances_scolaires_officielles():
    idx = pd.date_range("2023-02-01", "2023-03-15", freq="h", tz=TZ)
    vac = school_holidays(idx)
    assert list(vac.columns) == VACANCES_COLS
    # Hiver 2023 : zone A du 4 au 19 février inclus, zone C du 18 février au 5 mars inclus.
    assert vac.loc["2023-02-06 10:00", "vac_a"] == 1 and vac.loc["2023-02-20 10:00", "vac_a"] == 0
    assert vac.loc["2023-03-05 10:00", "vac_c"] == 1 and vac.loc["2023-03-06 10:00", "vac_c"] == 0
    old = school_holidays(pd.date_range("2015-01-01", periods=48, freq="h", tz=TZ))
    assert old.isna().all().all()  # avant la période publiée : inconnu, pas « pas de vacances »


def test_meteo_prevue_ne_touche_que_les_heures_a_prevoir():
    idx = pd.date_range("2024-02-01", periods=24 * 40, freq="h", tz=TZ)
    frame = pd.DataFrame({c: 10.0 for c in ["consommation_mw", "temperature_c", *CITY_COLS]}, index=idx)
    weather = pd.DataFrame({c: 12.0 for c in ["temperature_c", *CITY_COLS]}, index=idx.tz_convert("UTC"))
    start = 24 * 35
    out = masked_upto(frame, start, weather)
    assert np.allclose(out["temperature_c"].iloc[:start], 10.0)  # passé : températures observées
    # Biais estimé sur les 30 jours passés (+2 °C) puis retiré : la prévision recalée vaut 10 °C.
    assert np.allclose(out["temperature_c"].iloc[start:], 10.0)
    assert out["consommation_mw"].iloc[start:].isna().all()
    weather.iloc[start + 3, 0] = np.nan  # prévision incomplète : on garde l'observé
    assert not use_forecast_weather(frame.iloc[: start + 24].copy(), start, weather)
