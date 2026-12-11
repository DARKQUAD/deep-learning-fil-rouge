"""Même chaîne que le DAG Airflow, sans Airflow : ingestion DuckDB → qualité → dérive → ré-entraînement.

python scripts/reentrainer.py --jusqu-au "2024-06-30 23:00" --rapide
python scripts/reentrainer.py --force
"""

from __future__ import annotations

import argparse
import json

from conso import retrain
from conso import warehouse as wh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jusqu-au", default=None, help="date simulée (heure de Paris) ; défaut : tout")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rapide", action="store_true", help="3 epochs, 1 an : démonstration sur CPU")
    parser.add_argument("--famille", default=None, help="mlp, gru, lstm, cnn (défaut : celle du champion)")
    args = parser.parse_args()

    con = wh.connect()
    print("lignes ajoutées :", wh.ingest_csv(con, until=args.jusqu_au))
    checks = wh.quality_checks(con, args.jusqu_au)
    bad = [k for k, (_, ok) in checks.items() if not ok]
    if bad:
        raise SystemExit(f"contrôles qualité en échec : {bad}")
    frame = wh.load_frame_db(con, args.jusqu_au)
    model_dir = retrain.models_dir()
    d = retrain.surveiller(frame, model_dir, force=args.force)
    wh.log_drift(
        con,
        frame.index[-1],
        d["jours"],
        d["mae_champion"],
        d["mae_veille"],
        d["mae_reference"],
        d["part_hors_plage"],
        d["decision"],
    )
    print(json.dumps(d, indent=1, ensure_ascii=False, default=str))
    if d["decision"] == "reentrainer":
        r = retrain.reentrainer(frame, model_dir, args.famille, rapide=args.rapide)
        wh.log_retrain(
            con,
            frame.index[-1],
            r["famille"],
            r["mae_candidat"],
            r["mae_champion"],
            r["mae_veille"],
            r["promu"],
            r["mlflow_run_id"],
            r,
        )
        print(json.dumps(r, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
