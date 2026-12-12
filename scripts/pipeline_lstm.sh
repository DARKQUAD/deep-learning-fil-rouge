#!/usr/bin/env bash
# LSTM lstm_h64_w168 (réglage du GRU repris) : dev puis test.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "LSTM dev"  $PY scripts/run_nets.py --split dev --kinds lstm
step "LSTM test" $PY scripts/run_nets.py --split test --kinds lstm
echo "== fin $(date)"
