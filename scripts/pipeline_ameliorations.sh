#!/usr/bin/env bash
# File GPU : réseaux sur le test, Chronos-3 (small, base, large), jeu de variables enrichi (dev),
# puis mesure en conditions réelles (température prévue la veille). Une étape en échec n'arrête pas la suite.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
ML=.venv-agnext/Scripts/python.exe; [ -x "$ML" ] || ML=$PY
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "réseaux test"        $PY scripts/run_nets.py --split test --kinds gru cnn mlp
step "chronos-3"           $ML scripts/run_foundation.py --models chronos-3-small chronos-3-base chronos-3-large
step "GRU enrichi dev"     $PY scripts/run_nets.py --split dev --kinds gru --features enrichi
step "CNN enrichi dev"     $PY scripts/run_nets.py --split dev --kinds cnn --features enrichi+villes
step "réseaux météo prévue" $PY scripts/run_nets.py --split test --kinds gru cnn --meteo-prevue
step "chronos-3 météo prévue" $ML scripts/run_foundation.py --models chronos-3-small chronos-3-large --splits test --meteo-prevue
echo "== fin $(date)"
