"""Données, variables et protocole : formes, absence de fuite, baselines connues."""

from __future__ import annotations

import numpy as np
import pytest

from conso.baselines import NaiveLast, NaiveSeasonal
from conso.features import TARGET, H, calendar_features, french_holidays
from conso.protocol import Forecaster, dev_folds, evaluate, make_folds, masked_upto, metrics
from conso.protocol import test_folds as plis_test
from conso.tabular import direct_features, midnight_starts


def test_fichier_complet(raw):
    assert raw.shape[0] == 113_976
    assert raw.isna().sum().sum() == 0
    assert raw.index.is_monotonic_increasing and raw.index.is_unique


def test_feries_recalcules_identiques_au_fichier(raw):
    assert np.array_equal(french_holidays(raw.index), raw["jour_ferie"].to_numpy())


def test_calendrier_sans_valeur_manquante(raw):
    cal = calendar_features(raw.index[:1000])
    assert cal.notna().all().all()
    assert set(np.unique(cal["pont"])) <= {0.0, 1.0}


def test_douze_plis_2016_heures(frame):
    folds = plis_test(frame.index)
    assert len(folds) == 12
    assert sum(len(f.day_starts) * H for f in folds) == 2016
    for f in folds:
        assert frame.index[f.train_end].strftime("%d %H:%M") == "01 00:00"
        assert all(frame.index[s].hour == 0 for s in f.day_starts)


def test_plis_dev_avant_le_test(frame):
    assert max(f.day_starts[-1] for f in dev_folds(frame.index)) < plis_test(frame.index)[0].train_end


def test_masquage_de_la_cible(frame):
    s = plis_test(frame.index)[0].day_starts[0]
    m = masked_upto(frame, s)
    assert len(m) == s + H
    assert m[TARGET].iloc[s:].isna().all()
    assert m[TARGET].iloc[:s].notna().all()
    assert m["temperature_c"].iloc[s:].notna().all()  # covariables connues à l'avance


def test_baselines_chiffres_du_tp3(frame):
    """Les trois baselines sur les plis du TP3 (janvier, mai, août) : chiffres du cours."""
    folds = make_folds(frame.index, 2024, [1, 5, 8])
    maes = {
        lag: evaluate(lambda _, lag=lag: NaiveSeasonal(lag), frame, folds, verbose=False).scores["MAE"]
        for lag in (24, 168)
    }
    last = evaluate(lambda _: NaiveLast(), frame, folds, verbose=False).scores["MAE"]
    assert maes[24] == pytest.approx(2877, abs=1)
    assert maes[168] == pytest.approx(3774, abs=1)
    assert last == pytest.approx(4420, abs=1)


class Tricheur(Forecaster):
    """Essaie de lire la consommation à prévoir : doit échouer."""

    def predict(self, frame, start):
        return frame[TARGET].to_numpy()[start : start + H]


def test_le_protocole_empeche_la_triche(frame):
    folds = make_folds(frame.index, 2024, [3])
    with pytest.raises(ValueError, match="non finie"):
        evaluate(lambda _: Tricheur(), frame, folds, verbose=False)


def test_variables_directes_sans_fuite(frame):
    s = int(plis_test(frame.index)[5].day_starts[2])
    a = direct_features(masked_upto(frame, s), [s])
    b = direct_features(frame.iloc[: s + H], [s])
    assert a.equals(b)
    assert len(a) == H


def test_minuits_d_entrainement(frame):
    starts = midnight_starts(frame, 0, 24 * 400)
    assert (frame.index[starts].hour == 0).all()
    assert starts.min() >= 336


def test_metriques():
    m = metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert m["MAE"] == 10 and m["RMSE"] == 10 and m["biais"] == 0
    assert m["MAPE"] == pytest.approx(7.5)
