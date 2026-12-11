#!/usr/bin/env bash
# File CPU : baselines puis AutoGluon Tabular (dev puis test). Journal dans logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
echo "== baselines $(date)";  $PY scripts/run_baselines.py
echo "== AG tabular dev $(date)"
$PY scripts/run_autogluon.py --split dev --only "AutoGluon Tabular medium (niveau)" \
    "AutoGluon Tabular medium (écart veille)" "AutoGluon Tabular best (écart veille)"
echo "== AG tabular test $(date)"; $PY scripts/run_autogluon.py --split test --family tab
echo "== fin $(date)"
