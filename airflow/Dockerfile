# Airflow 3.4 (Apache 2.0, gratuit). Les tâches ML tournent dans un environnement Python isolé construit
# avec les MÊMES fichiers de dépendances que l'environnement local et l'image d'entraînement
# (requirements-ml.txt + overrides-ml.txt), en PyTorch CPU : une seule AutoGluon pour tout le projet.
FROM apache/airflow:slim-3.4.0-python3.12

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
COPY requirements-api.txt requirements-ml.txt overrides-ml.txt /tmp/req/
ENV UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300
RUN uv venv --python /usr/local/bin/python /home/airflow/venv-ml \
 && VIRTUAL_ENV=/home/airflow/venv-ml uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN cd /tmp/req && VIRTUAL_ENV=/home/airflow/venv-ml uv pip install -r requirements-ml.txt \
      --override overrides-ml.txt --prerelease=if-necessary-or-explicit pendulum
