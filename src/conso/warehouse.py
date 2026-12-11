"""Entrepôt analytique local (DuckDB) : l'équivalent gratuit et embarqué de Snowflake pour ce projet.

Un seul fichier (``data/entrepot.duckdb`` par défaut, variable ``CONSO_DB`` pour le changer), trois
schémas :

- ``brut``     : données telles que reçues (``conso_horaire``), chargées de façon incrémentale ;
- ``resultats`` : résultats de toutes les méthodes (``predictions``, ``scores``) et vues d'analyse ;
- ``suivi``    : contrôles qualité, dérive et ré-entraînements lancés par Airflow.

    python -m conso.warehouse            # charge le CSV et les résultats, affiche le classement
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .features import RAW_TEMP_COLS, TARGET, TZ, build_frame, default_data_path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS brut;
CREATE SCHEMA IF NOT EXISTS resultats;
CREATE SCHEMA IF NOT EXISTS suivi;
CREATE TABLE IF NOT EXISTS brut.conso_horaire (
    datetime TIMESTAMPTZ PRIMARY KEY, consommation_mw DOUBLE, temperature_c DOUBLE,
    temp_paris DOUBLE, temp_lyon DOUBLE, temp_marseille DOUBLE, temp_lille DOUBLE, temp_bordeaux DOUBLE,
    temp_nantes DOUBLE, temp_strasbourg DOUBLE, temp_toulouse DOUBLE, jour_ferie INTEGER,
    charge_le TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS resultats.predictions (
    methode VARCHAR, split VARCHAR, pli VARCHAR, datetime TIMESTAMPTZ, y_true DOUBLE, y_pred DOUBLE,
    PRIMARY KEY (methode, split, datetime)
);
CREATE TABLE IF NOT EXISTS suivi.controles (
    execute_le TIMESTAMPTZ, jusqu_au TIMESTAMPTZ, controle VARCHAR, valeur DOUBLE, ok BOOLEAN
);
CREATE TABLE IF NOT EXISTS suivi.derive (
    execute_le TIMESTAMPTZ, jusqu_au TIMESTAMPTZ, jours INTEGER, mae_champion DOUBLE, mae_veille DOUBLE,
    mae_reference DOUBLE, part_hors_plage DOUBLE, decision VARCHAR
);
CREATE TABLE IF NOT EXISTS suivi.reentrainements (
    execute_le TIMESTAMPTZ, jusqu_au TIMESTAMPTZ, famille VARCHAR, mae_candidat DOUBLE, mae_champion DOUBLE,
    mae_veille DOUBLE, promu BOOLEAN, mlflow_run_id VARCHAR, details JSON
);
CREATE OR REPLACE VIEW resultats.scores AS
SELECT methode, split, count(*) AS heures, avg(abs(y_pred - y_true)) AS mae,
       sqrt(avg(power(y_pred - y_true, 2))) AS rmse, 100 * avg(abs(y_pred - y_true) / y_true) AS mape,
       avg(y_pred - y_true) AS biais
FROM resultats.predictions GROUP BY ALL;
CREATE OR REPLACE VIEW resultats.mae_par_heure AS
SELECT methode, split, hour(datetime AT TIME ZONE 'Europe/Paris') AS heure, avg(abs(y_pred - y_true)) AS mae
FROM resultats.predictions GROUP BY ALL;
CREATE OR REPLACE VIEW resultats.mae_par_pli AS
SELECT methode, split, pli, avg(abs(y_pred - y_true)) AS mae FROM resultats.predictions GROUP BY ALL;
"""

RAW_COLS = [TARGET, *RAW_TEMP_COLS, "jour_ferie"]


def db_path() -> Path:
    return Path(os.environ.get("CONSO_DB", ROOT / "data" / "entrepot.duckdb"))


def connect(path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path or db_path()))
    con.execute("SET TimeZone = 'UTC'")
    con.execute(SCHEMA)
    return con


def _now() -> datetime:
    return datetime.now(UTC)


def ingest_csv(con, csv: str | Path | None = None, until: str | pd.Timestamp | None = None) -> int:
    """Ajoute les heures du CSV postérieures à la dernière heure chargée (jusqu'à ``until`` inclus).

    ``until`` simule l'arrivée quotidienne des données : on ne charge que ce qui était connu ce jour-là.
    Renvoie le nombre de lignes ajoutées ; relancer ne duplique rien.
    """
    raw = pd.read_csv(csv or default_data_path())
    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
    if until is not None:
        raw = raw[raw["datetime"] <= pd.Timestamp(until, tz=TZ).tz_convert("UTC")]
    last = con.execute("SELECT max(datetime) FROM brut.conso_horaire").fetchall()[0][0]
    if last is not None:
        raw = raw[raw["datetime"] > pd.Timestamp(last).tz_convert("UTC")]
    new = raw[["datetime", *RAW_COLS]].assign(charge_le=_now())
    if len(new):
        con.register("nouvelles", new)
        con.execute("INSERT INTO brut.conso_horaire SELECT * FROM nouvelles")
        con.unregister("nouvelles")
    return len(new)


def load_raw_db(con, until: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Données brutes depuis l'entrepôt, indexées en heure de Paris (même forme que ``load_raw``)."""
    sql = "SELECT * EXCLUDE (charge_le) FROM brut.conso_horaire"
    params: list = []
    if until is not None:
        sql += " WHERE datetime <= ?"
        params.append(pd.Timestamp(until, tz=TZ).tz_convert("UTC").to_pydatetime())
    df = con.execute(sql + " ORDER BY datetime", params).df()
    df.index = pd.DatetimeIndex(
        pd.to_datetime(df.pop("datetime"), utc=True).dt.tz_convert(TZ), name="datetime"
    ).as_unit("ns")  # même unité que load_raw (DuckDB renvoie des microsecondes)
    return df


def load_frame_db(con, until=None) -> pd.DataFrame:
    return build_frame(load_raw_db(con, until))


def quality_checks(con, until=None) -> dict[str, tuple[float, bool]]:
    """Contrôles enregistrés dans ``suivi.controles`` ; renvoie {contrôle: (valeur, ok)}."""
    raw = load_raw_db(con, until)
    utc = raw.index.tz_convert("UTC")
    steps = np.diff(utc.to_numpy()) / np.timedelta64(1, "h")
    y = raw[TARGET]
    checks = {
        "lignes": (float(len(raw)), len(raw) > 24 * 400),
        "valeurs_manquantes": (
            float(raw[RAW_COLS].isna().sum().sum()),
            raw[RAW_COLS].isna().sum().sum() == 0,
        ),
        "trous_ou_doublons": (float((steps != 1).sum()), bool((steps == 1).all())),
        "conso_hors_10_150_GW": (
            float(((y < 10_000) | (y > 150_000)).sum()),
            bool(y.between(10_000, 150_000).all()),
        ),
        "temperature_hors_-30_50": (
            float((~raw["temperature_c"].between(-30, 50)).sum()),
            bool(raw["temperature_c"].between(-30, 50).all()),
        ),
    }
    end = raw.index[-1].to_pydatetime()
    rows = [(_now(), end, k, float(v), bool(ok)) for k, (v, ok) in checks.items()]
    con.executemany("INSERT INTO suivi.controles VALUES (?, ?, ?, ?, ?)", rows)
    return checks


def load_results(con, results_dir: str | Path | None = None) -> int:
    """Charge toutes les prévisions sauvegardées dans ``results/`` (dev, test, graines, ablation)."""
    from .protocol import load_all

    base = Path(results_dir or ROOT / "results")
    n = 0
    for d in sorted({p.parent for p in base.rglob("*.json")}):
        split = d.relative_to(base).as_posix()
        for ev in load_all(d):
            df = ev.to_frame()
            df = pd.DataFrame(
                {
                    "methode": ev.name,
                    "split": split,
                    "pli": df["pli"],
                    "datetime": pd.to_datetime(df["datetime"], utc=True),
                    "y_true": df["y_true"],
                    "y_pred": df["y_pred"],
                }
            )
            con.execute("DELETE FROM resultats.predictions WHERE methode = ? AND split = ?", [ev.name, split])
            con.register("res", df)
            con.execute("INSERT INTO resultats.predictions SELECT * FROM res")
            con.unregister("res")
            n += 1
    return n


def log_drift(con, until, days: int, mae_champion, mae_veille, mae_ref, out_of_range, decision: str) -> None:
    con.execute(
        "INSERT INTO suivi.derive VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            _now(),
            pd.Timestamp(until).to_pydatetime(),
            days,
            mae_champion,
            mae_veille,
            mae_ref,
            out_of_range,
            decision,
        ],
    )


def log_retrain(con, until, kind, mae_cand, mae_champ, mae_veille, promoted, run_id, details: dict) -> None:
    con.execute(
        "INSERT INTO suivi.reentrainements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            _now(),
            pd.Timestamp(until).to_pydatetime(),
            kind,
            mae_cand,
            mae_champ,
            mae_veille,
            promoted,
            run_id,
            json.dumps(details, ensure_ascii=False),
        ],
    )


def main() -> None:
    con = connect()
    print("lignes ajoutées :", ingest_csv(con))
    print("évaluations chargées :", load_results(con))
    print(
        con.execute(
            "SELECT methode, round(mae) AS mae, round(rmse) AS rmse, round(mape, 2) AS mape "
            "FROM resultats.scores WHERE split = 'test' ORDER BY mae"
        )
        .df()
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
