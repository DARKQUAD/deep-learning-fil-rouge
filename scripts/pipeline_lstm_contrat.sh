#!/usr/bin/env bash
# Meilleur LSTM (Optuna, 20 essais, jeux « contrat », « complet », « complet+villes »), puis réseaux au
# contrat du service (7 variables) pour choisir sur le dev le modèle à déployer.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "optuna lstm" $PY scripts/tune_nets.py --kinds lstm --trials 20 --features contrat complet complet+villes
step "LSTM dev"    $PY scripts/run_nets.py --split dev --kinds lstm
step "LSTM test"   $PY scripts/run_nets.py --split test --kinds lstm
step "contrat dev"  $PY scripts/run_nets.py --split dev --kinds gru cnn lstm --features contrat
step "contrat test" $PY scripts/run_nets.py --split test --kinds gru cnn lstm --features contrat
echo "== fin $(date)"
