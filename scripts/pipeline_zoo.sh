#!/usr/bin/env bash
# TimesFM 3.0, MSTL et NHITS (Nixtla), TiDE (Darts) dans .venv-zoo ; Moirai dans .venv-moirai (CPU).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
Z=.venv-zoo/Scripts/python.exe; [ -x "$Z" ] || Z=.venv-zoo/bin/python
M=.venv-moirai/Scripts/python.exe; [ -x "$M" ] || M=.venv-moirai/bin/python
step() { echo "== $1 $(date)"; shift; "$@" || echo "ÉCHEC (code $?) : $*"; }
step "TimesFM et MSTL" $Z scripts/run_zoo.py --models timesfm timesfm-sans-cov mstl
step "Moirai base"     $M scripts/run_zoo.py --models moirai-base
step "NHITS"           $Z scripts/run_zoo.py --models nhits
step "TiDE"            $Z scripts/run_zoo.py --models tide
echo "== fin $(date)"
