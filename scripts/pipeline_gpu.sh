#!/usr/bin/env bash
# File GPU : réglage Optuna des réseaux (dev), évaluation dev/test, ablation, modèles de fondation,
# AutoGluon TimeSeries. Journal dans logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
FM=.venv-fm/Scripts/python.exe; [ -x "$FM" ] || FM=.venv-fm/bin/python
echo "== optuna $(date)";        $PY scripts/tune_nets.py --kinds gru cnn mlp lstm --trials 16
echo "== réseaux dev $(date)";   $PY scripts/run_nets.py --split dev
echo "== réseaux test $(date)";  $PY scripts/run_nets.py --split test --seeds 0 1 2
BEST=$($PY -c "import json,glob;c=[json.load(open(f,encoding='utf-8')) for f in glob.glob('configs/*.json') if 'dev_MAE' in open(f,encoding='utf-8').read()];print(min(c,key=lambda d:d['dev_MAE'])['kind'])")
echo "== ablation $BEST $(date)"; $PY scripts/run_nets.py --ablation "$BEST"
echo "== fondation $(date)";     $FM scripts/run_foundation.py
echo "== AG timeseries dev $(date)"
$PY scripts/run_autogluon.py --split dev --gpus 1 --only "AutoGluon TimeSeries (Chronos-2, TFT, tabulaires)"
echo "== AG timeseries test $(date)"; $PY scripts/run_autogluon.py --split test --family ts --gpus 1
echo "== fin $(date)"
