"""Ensembles, entrepôt DuckDB et surveillance : la logique utilisée par Airflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conso import retrain
from conso import warehouse as wh
from conso.ensemble import aligned, cross_validate, greedy, optimized, top_k
from conso.features import TARGET, H
from conso.protocol import Evaluation


def _evals(noises: dict[str, np.ndarray], seed: int = 0) -> list[Evaluation]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-02-01", periods=8 * H, freq="h", tz="Europe/Paris")
    y = 50_000 + 1_000 * rng.standard_normal((8, H))
    folds = ["2023-02"] * 2 + ["2023-05"] * 2 + ["2023-08"] * 2 + ["2023-11"] * 2
    return [Evaluation(n, idx, y, y + e, folds) for n, e in noises.items()]


def test_ensembles_complementaires():
    rng = np.random.default_rng(1)
    common = 300 * rng.standard_normal((8, H))
    evs = _evals(
        {
            "a": common + 400 * rng.standard_normal((8, H)),
            "a_bis": common + 400 * rng.standard_normal((8, H)),  # même erreur commune que « a »
            "b": -common + 400 * rng.standard_normal((8, H)),  # erreur opposée : complémentaire
        }
    )
    preds, y, folds = aligned(evs)
    single = min(np.abs(p - y).mean() for p in preds.values())
    for comb in (greedy(preds, y), optimized(preds, y)):
        assert abs(sum(comb.weights.values()) - 1) < 1e-6
        assert np.abs(comb.apply(preds) - y).mean() < single
    assert "b" in greedy(preds, y).weights  # la sélection gloutonne garde le modèle complémentaire
    cv = cross_validate(preds, y, np.repeat(folds, H).reshape(y.shape))
    assert "meilleur modèle seul" in cv.index


def test_top_k_poids_normalises_meme_si_peu_de_candidats():
    evs = _evals({"a": np.zeros((8, H)), "b": np.ones((8, H))})
    preds, y, _ = aligned(evs)
    comb = top_k(preds, y, 5)
    assert sum(comb.weights.values()) == pytest.approx(1.0)


def test_alignement_refuse_des_heures_differentes():
    a, b = _evals({"a": np.zeros((8, H)), "b": np.zeros((8, H))})
    b.index = b.index + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="aligné"):
        aligned([a, b])


def test_entrepot_incremental_et_identique_au_csv(tmp_path, frame):
    con = wh.connect(tmp_path / "test.duckdb")
    assert wh.ingest_csv(con, until="2013-12-31 23:00") > 0
    assert wh.ingest_csv(con, until="2013-12-31 23:00") == 0  # relancer ne duplique rien
    added = wh.ingest_csv(con, until="2014-01-07 23:00")
    assert added == 7 * 24
    checks = wh.quality_checks(con)
    assert all(ok for _, ok in checks.values()), checks
    db = wh.load_frame_db(con)
    ref = frame.loc[: db.index[-1]]
    assert db.index.equals(ref.index)
    np.testing.assert_allclose(db.to_numpy(), ref.to_numpy(), rtol=1e-6)


def test_controle_qualite_detecte_un_trou(tmp_path):
    con = wh.connect(tmp_path / "trou.duckdb")
    wh.ingest_csv(con, until="2013-03-31 23:00")
    con.execute(
        "DELETE FROM brut.conso_horaire WHERE datetime = "
        "(SELECT max(datetime) - INTERVAL 5 HOUR FROM brut.conso_horaire)"
    )
    assert wh.quality_checks(con)["trous_ou_doublons"][1] is False


def test_surveillance_sans_champion_demande_un_entrainement(frame, tmp_path):
    sub = frame.loc[:"2024-03-10 23:00"]
    fold = retrain.recent_fold(sub, 7)
    assert len(fold.day_starts) == 7
    assert all(sub.index[s].hour == 0 for s in fold.day_starts)
    assert fold.day_starts[-1] + H == len(sub)
    d = retrain.surveiller(sub, tmp_path / "pas_de_modele")
    assert d["decision"] == "reentrainer" and d["raisons"] == ["aucun champion"]
    assert d["mae_veille"] > 0 and np.isfinite(d["mae_veille"])
    assert sub[TARGET].notna().all()


def test_psi_stable_pour_la_meme_distribution_et_alerte_si_decalee():
    from conso.export import reference_distribution

    rng = np.random.default_rng(0)
    ref = reference_distribution(rng.normal(10, 5, 20_000))
    assert retrain.psi(ref, rng.normal(10, 5, 5_000)) < 0.1
    assert retrain.psi(ref, rng.normal(14, 5, 5_000)) > 0.25  # +4 °C : alerte
