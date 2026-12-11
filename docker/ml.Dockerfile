# Image d'entraînement UNIQUE : PyTorch (CUDA 13.0 par défaut), dernière AutoGluon, Chronos-3, Timestral,
# TiRex-2, T0, MLflow, DuckDB. Mêmes fichiers de dépendances que l'environnement local et qu'Airflow.
#   docker compose -f docker/compose.yml run --rm ml pytest -q
#   docker compose -f docker/compose.yml run --rm ml bash scripts/pipeline_gpu.sh
# Variante CPU : --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 TORCHDYNAMO_DISABLE=1 \
    UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /projet
COPY requirements-api.txt requirements-ml.txt overrides-ml.txt ./
RUN uv pip install torch==2.13.0 --index-url ${TORCH_INDEX}
RUN uv pip install -r requirements-ml.txt --override overrides-ml.txt --prerelease=if-necessary-or-explicit

# Le code est copié pour que l'image fonctionne seule ; en développement, compose monte le dépôt par-dessus.
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --no-deps -e .
CMD ["python", "-c", "import torch, autogluon.timeseries as t; print('torch', torch.__version__, 'GPU', torch.cuda.is_available(), '| AutoGluon', t.__version__)"]
