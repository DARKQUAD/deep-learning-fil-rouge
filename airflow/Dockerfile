# Airflow 3.4 (Apache 2.0, gratuit) + environnement Python isolé pour les tâches ML (PyTorch CPU,
# DuckDB, ONNX Runtime, MLflow) : les dépendances d'Airflow et celles du projet ne se mélangent pas.
FROM apache/airflow:slim-3.4.0-python3.12

RUN python -m venv /home/airflow/venv-ml \
 && /home/airflow/venv-ml/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && /home/airflow/venv-ml/bin/pip install --no-cache-dir \
      "numpy>=2" "pandas>=2.2,<3" "holidays>=0.50" "duckdb==2.0.1" "onnx>=1.17" onnxscript \
      "onnxruntime>=1.20" "mlflow==3.18.0" matplotlib scipy

# Airflow sonde pendulum dans l'environnement des tâches : on l'installe pour des journaux propres.
RUN /home/airflow/venv-ml/bin/pip install --no-cache-dir pendulum
