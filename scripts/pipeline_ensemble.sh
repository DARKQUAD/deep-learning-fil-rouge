#!/usr/bin/env bash
# File GPU courte : réseaux réglés (dev + test), Chronos-3 small/base/large (dev + test), puis ensemble.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
ML=.venv-agnext/Scripts/python.exe; [ -x "$ML" ] || ML=$PY
echo "== réseaux dev $(date)";  $PY scripts/run_nets.py --split dev --kinds gru cnn mlp
echo "== réseaux test $(date)"; $PY scripts/run_nets.py --split test --kinds gru cnn mlp --seeds 0
echo "== chronos-3 $(date)";    $ML scripts/run_foundation.py --models chronos-3-small chronos-3-base chronos-3-large
echo "== fin $(date)"
