#!/usr/bin/env bash
# Chaque modèle avec ses meilleures entrées : contrat + température dérivée, contrat + villes (réseaux),
# TiDE et NHITS avec les températures des 8 villes. Dev d'abord ; le test seulement pour ce qui progresse.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
Z=.venv-zoo/Scripts/python.exe; [ -x "$Z" ] || Z=.venv-zoo/bin/python
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "contrat+temp dev"   $PY scripts/run_nets.py --split dev --kinds gru cnn --features contrat+temp
step "contrat+villes dev" $PY scripts/run_nets.py --split dev --kinds gru cnn --features contrat+villes
step "zoo villes dev"     $Z scripts/run_zoo.py --models tide-villes nhits-villes --splits dev
echo "== fin $(date)"
