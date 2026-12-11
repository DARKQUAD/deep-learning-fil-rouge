"""DAG quotidien : ingestion DuckDB → contrôles qualité → dérive → ré-entraînement si besoin → rapport.

Chaque tâche ML s'exécute dans l'environnement isolé ``CONSO_VENV_ML`` (PyTorch CPU, DuckDB, ONNX
Runtime, MLflow). Le paramètre ``jusqu_au`` simule la date du jour (les données s'arrêtent fin 2024) :
déclencher le DAG avec ``2024-03-03 23:00`` puis ``2024-03-10 23:00``… rejoue l'arrivée des données.
"""

from __future__ import annotations

import os
from datetime import datetime

from airflow.sdk import Param, dag, task

VENV = os.environ.get("CONSO_VENV_ML", "/home/airflow/venv-ml/bin/python")
PARAMS = {
    "jusqu_au": Param("2024-12-29 23:00", type="string", description="date simulée, heure de Paris"),
    "forcer": Param(False, type="boolean", description="ré-entraîner même sans dérive"),
    "rapide": Param(True, type="boolean", description="3 epochs, 1 an d'historique (démonstration CPU)"),
    "famille": Param("", type="string", description="mlp, gru, lstm, cnn ; vide = celle du champion"),
}


@dag(
    dag_id="conso_reentrainement",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    render_template_as_native_obj=True,  # les paramètres booléens restent des booléens
    params=PARAMS,
    tags=["conso-j1", "mlops"],
    doc_md=__doc__,
)
def conso_reentrainement():
    @task.external_python(python=VENV, expect_airflow=False)
    def ingerer(jusqu_au: str) -> int:
        from conso import warehouse as wh

        return wh.ingest_csv(wh.connect(), until=jusqu_au)

    @task.external_python(python=VENV, expect_airflow=False)
    def controler_qualite(jusqu_au: str) -> dict:
        from conso import warehouse as wh

        checks = wh.quality_checks(wh.connect(), jusqu_au)
        bad = [k for k, (_, ok) in checks.items() if not ok]
        if bad:
            raise ValueError(f"contrôles qualité en échec : {bad}")
        return {k: v for k, (v, _) in checks.items()}

    @task.branch_external_python(python=VENV, expect_airflow=False)
    def surveiller_derive(jusqu_au: str, forcer: bool) -> str:
        from conso import retrain
        from conso import warehouse as wh

        con = wh.connect()
        frame = wh.load_frame_db(con, jusqu_au)
        d = retrain.surveiller(frame, retrain.models_dir(), force=forcer)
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
        print(d)
        return "reentrainer" if d["decision"] == "reentrainer" else "rapport"

    @task.external_python(python=VENV, expect_airflow=False)
    def reentrainer(jusqu_au: str, rapide: bool, famille: str) -> dict:
        from conso import retrain
        from conso import warehouse as wh

        con = wh.connect()
        frame = wh.load_frame_db(con, jusqu_au)
        r = retrain.reentrainer(frame, retrain.models_dir(), famille or None, rapide=rapide)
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
        return {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v) for k, v in r.items()}

    @task.external_python(python=VENV, expect_airflow=False, trigger_rule="none_failed_min_one_success")
    def rapport() -> str:
        from conso import warehouse as wh

        con = wh.connect()
        derive = con.execute(
            "SELECT jusqu_au, round(mae_champion) AS champion, round(mae_veille) AS veille, decision "
            "FROM suivi.derive ORDER BY execute_le DESC LIMIT 5"
        ).df()
        reent = con.execute(
            "SELECT jusqu_au, famille, round(mae_candidat) AS candidat, "
            "round(mae_champion) AS champion, promu "
            "FROM suivi.reentrainements ORDER BY execute_le DESC LIMIT 5"
        ).df()
        txt = f"Dérive :\n{derive.to_string()}\n\nRé-entraînements :\n{reent.to_string()}"
        print(txt)
        return txt

    jusqu_au, forcer = "{{ params.jusqu_au }}", "{{ params.forcer }}"
    n = ingerer(jusqu_au)
    q = controler_qualite(jusqu_au)
    branche = surveiller_derive(jusqu_au, forcer)
    r = reentrainer(jusqu_au, "{{ params.rapide }}", "{{ params.famille }}")
    fin = rapport()
    n >> q >> branche >> [r, fin]
    r >> fin


conso_reentrainement()
