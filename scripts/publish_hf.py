"""Publie le modèle (Hub) et redéploie l'API (Space Docker) sur Hugging Face.

Appelé par le workflow CI/CD après les tests ; le jeton vient du secret GitHub ``HF_TOKEN``
(variable d'environnement), jamais du code.

    HF_TOKEN=... python scripts/publish_hf.py --user <compte_hf> --git-sha <sha> --version v1.0.0
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SPACE_FILES = [
    "Dockerfile",
    "requirements-api.txt",
    "pyproject.toml",
    "models/model.onnx",
    "models/metadata.json",
    "models/build_info.json",
]
SPACE_DIRS = ["src", "api"]


def model_card(meta: dict, user: str, space: str) -> str:
    m = meta.get("metriques_test_2024", {})
    cover = meta.get("couverture_test_2024")
    return f"""---
license: mit
library_name: onnx
pipeline_tag: time-series-forecasting
tags: [time-series, forecasting, electricity, onnx, france]
---

# Prévision J+1 de la consommation électrique française ({meta.get("nom")})

Réseau **{meta.get("nom")}** ({meta.get("n_params")} paramètres) qui prévoit, à minuit, les 24 heures de
consommation nationale (MW) à partir des {meta["spec"]["window"]} heures passées et de la météo prévue.
Service en ligne : https://huggingface.co/spaces/{user}/{space}

## Données
Consommation horaire France métropolitaine (RTE éCO2mix, 2012-2024), température moyenne et de huit
villes, calendrier (fériés recalculés avec `holidays`). Entraîné jusqu'au {meta.get("entraine_jusqu_au")}.

## Évaluation (protocole commun du cours)
Douze plis mensuels 2024 (7 premiers jours, 2 016 heures), prévision à minuit, entraînement sur tout ce
qui précède chaque pli. MAE **{m.get("MAE", float("nan")):.0f} MW**,
RMSE {m.get("RMSE", float("nan")):.0f} MW,
MAPE {m.get("MAPE", float("nan")):.2f} %. Intervalle à 80 % (résidus des plis dev 2023) : couverture
mesurée sur 2024 = {cover if cover is None else f"{cover:.0%}"}.

## Usage
`POST /predict` avec au moins {meta["history_hours_required"]} heures d'historique (consommation,
température) et la température prévue des 24 heures suivantes ; voir `examples/requete_exemple.json`
dans le dépôt GitHub.

## Limites
- Température des 24 h supposée connue (prévision météo parfaite dans l'évaluation).
- Jours fériés et ponts restent les jours les plus mal prévus ; vacances scolaires absentes des données.
- Ruptures de régime (2020, hiver 2022-2023) : ré-entraîner régulièrement et surveiller la dérive.

Version : {meta.get("version")} · hash Git d'entraînement : {meta.get("git_hash_entrainement")} · run MLflow :
{meta.get("mlflow_run_id")}
"""


def space_readme(user: str, model_repo: str) -> str:
    return f"""---
title: Prévision conso électrique J+1
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

API de prévision J+1 (24 h) de la consommation électrique française. Routes : `/health`, `/predict`,
documentation interactive sur `/docs`. Modèle : https://huggingface.co/{user}/{model_repo}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--model-repo", default="conso-j1")
    parser.add_argument("--space", default="conso-j1-api")
    parser.add_argument("--git-sha", default=os.environ.get("GITHUB_SHA", "local"))
    parser.add_argument("--version", default="dev")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN absent : à définir comme secret GitHub, jamais dans le code")

    build = {"git_sha": args.git_sha, "version": args.version, "deploye_le": datetime.now(UTC).isoformat()}
    (MODELS / "build_info.json").write_text(json.dumps(build, indent=2), encoding="utf-8")
    meta = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    api = HfApi(token=token)

    model_id = f"{args.user}/{args.model_repo}"
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.create_commit(
        model_id,
        repo_type="model",
        commit_message=f"modèle {args.version} ({args.git_sha[:7]})",
        operations=[
            CommitOperationAdd("model.onnx", str(MODELS / "model.onnx")),
            CommitOperationAdd("metadata.json", str(MODELS / "metadata.json")),
            CommitOperationAdd("build_info.json", str(MODELS / "build_info.json")),
            CommitOperationAdd("README.md", model_card(meta, args.user, args.space).encode("utf-8")),
        ],
    )

    space_id = f"{args.user}/{args.space}"
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    ops = [CommitOperationAdd(f, str(ROOT / f)) for f in SPACE_FILES]
    for d in SPACE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            ops.append(CommitOperationAdd(p.relative_to(ROOT).as_posix(), str(p)))
    ops.append(CommitOperationAdd("README.md", space_readme(args.user, args.model_repo).encode("utf-8")))
    api.create_commit(
        space_id,
        repo_type="space",
        operations=ops,
        commit_message=f"déploiement {args.version} ({args.git_sha[:7]})",
    )
    host = f"{args.user}-{args.space}".lower().replace("_", "-")
    print(f"modèle : https://huggingface.co/{model_id}")
    print(f"service : https://{host}.hf.space")


if __name__ == "__main__":
    main()
