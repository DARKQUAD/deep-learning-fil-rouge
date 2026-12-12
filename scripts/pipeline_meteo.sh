#!/usr/bin/env bash
# Conditions réelles pour l'ensemble : AutoGluon Tabular (CPU) et Chronos-3-base (GPU) avec météo prévue.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
ML=.venv-agnext/Scripts/python.exe; [ -x "$ML" ] || ML=$PY
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "chronos-3-base météo prévue" $ML scripts/run_foundation.py --models chronos-3-base --splits test --meteo-prevue
step "AutoGluon Tabular météo prévue" $PY scripts/run_autogluon.py --split test --family tab --meteo-prevue
echo "== fin $(date)"
