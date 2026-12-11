"""Suivi des expériences dans MLflow (base SQLite locale à la racine du dépôt)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from .features import default_data_path, file_sha256

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "conso-j1"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def git_hash() -> str:
    """Hash Git court du dépôt (``inconnu`` hors dépôt), avec ``-dirty`` si des fichiers suivis ont changé."""
    try:
        h = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "inconnu"


def setup(experiment: str = EXPERIMENT):
    """Configure MLflow : ``mlflow.db`` pour les runs, ``mlartifacts/`` pour les fichiers."""
    import mlflow

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    )
    if mlflow.get_experiment_by_name(experiment) is None:
        artifacts = Path(os.environ.get("CONSO_MLFLOW_ARTIFACTS", ROOT / "mlartifacts"))
        mlflow.create_experiment(experiment, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(experiment)
    return mlflow


@contextmanager
def run(name: str, tags: dict | None = None, nested: bool = False):
    """Ouvre un run avec les tags de traçabilité (hash Git, version des données)."""
    mlflow = setup()
    base_tags = {"git_hash": git_hash(), "data_sha256": file_sha256(default_data_path())}
    with mlflow.start_run(run_name=name, nested=nested, tags={**base_tags, **(tags or {})}) as r:
        yield r


def log_evaluation(ev, prefix: str = "", figures: bool = True) -> None:
    """Métriques globales et par pli, prévisions brutes et figures d'une :class:`Evaluation`."""
    import mlflow

    from . import plots

    for k, v in ev.scores.items():
        mlflow.log_metric(f"{prefix}{k}", v)
    for fold, mae in ev.scores_by_fold().items():
        mlflow.log_metric(f"{prefix}MAE_{fold}", float(mae))
    mlflow.log_metric(f"{prefix}fit_seconds", ev.fit_seconds)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "predictions.csv"
        ev.to_frame().to_csv(path, index=False)
        mlflow.log_artifact(str(path))
        if figures:
            for fname, fig in plots.evaluation_figures(ev).items():
                fpath = Path(tmp) / f"{fname}.png"
                fig.savefig(fpath, dpi=110, bbox_inches="tight")
                mlflow.log_artifact(str(fpath), artifact_path="figures")
                plots.close(fig)


def log_history(history: pd.DataFrame, prefix: str = "") -> None:
    """Courbes d'apprentissage : une métrique par epoch (loss train, MAE dev)."""
    import mlflow

    for epoch, row in history.iterrows():
        for col, val in row.items():
            mlflow.log_metric(f"{prefix}{col}", float(val), step=int(epoch))
