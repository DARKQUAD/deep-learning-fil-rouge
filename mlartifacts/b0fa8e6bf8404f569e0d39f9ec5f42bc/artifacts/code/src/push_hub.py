"""Publication sur Hugging Face : le modèle (dépôt de modèle) et le service (Space Docker).

Le jeton vient de la variable d'environnement ``HF_TOKEN`` (secret GitHub), jamais d'un fichier.

    python src/push_hub.py <compte>/<projet>-model             # models/ -> dépôt de modèle (model card)
    python src/push_hub.py --space ynov/<projet>-api           # fichiers du service -> Space Docker

Pour le Space, seuls les fichiers dont l'image a besoin sont envoyés (``Dockerfile``,
``requirements.txt``, ``src/inference.py``, ``api/``, ``models/``) avec un README à en-tête YAML : un
``git push`` du dépôt entier serait refusé par Hugging Face, qui n'accepte pas les fichiers binaires
(figures, ``mlflow.db``) hors stockage Xet/LFS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SPACE_FILES = ["Dockerfile", "requirements.txt", "src/inference.py"]
SPACE_DIRS = ["api", "models"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "model.pt", "*.png")


def space_readme(meta: dict, space: str) -> str:
    title = space.split("/")[-1]
    return f"""---
title: {title}
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# {title}

Prévision J+1 de la consommation électrique française : à minuit, les 24 prochaines heures (MW).

- `GET /health` : `{{"status": "ok"}}`
- `POST /predict` : `{{"history": 168 x 7, "future": 24 x 6}}` -> `{{"forecast_mw": [24 nombres],
  "model_version": "{meta["git_hash"]}"}}`
- Documentation interactive : `/docs`

Modèle servi : `{meta["model"]}` (version du code `{meta["git_hash"]}`).
"""


def push_model(api, repo_id: str) -> None:
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(MODELS),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["model.pt", "__pycache__/*"],
        commit_message="Modèle publié par le workflow",
    )
    print(f"modèle publié : https://huggingface.co/{repo_id}")


def push_space(api, repo_id: str) -> None:
    meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in SPACE_FILES:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, tmp / f)
        for d in SPACE_DIRS:
            shutil.copytree(ROOT / d, tmp / d, ignore=IGNORE)
        (tmp / "README.md").write_text(space_readme(meta, repo_id), encoding="utf-8")
        api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(
            folder_path=str(tmp),
            repo_id=repo_id,
            repo_type="space",
            delete_patterns=["*"],  # le Space reflète exactement le commit déployé
            commit_message=f"Déploiement {meta['git_hash']}",
        )
    print(f"service publié : https://huggingface.co/spaces/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_repo", nargs="?", help="<compte>/<projet>-model")
    parser.add_argument("--space", help="ynov/<projet>-api")
    args = parser.parse_args()
    if not (args.model_repo or args.space):
        parser.error("donner un dépôt de modèle et/ou --space")
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    if args.model_repo:
        push_model(api, args.model_repo)
    if args.space:
        push_space(api, args.space)


if __name__ == "__main__":
    main()
