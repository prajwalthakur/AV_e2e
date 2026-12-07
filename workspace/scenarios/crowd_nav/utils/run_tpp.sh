#!/usr/bin/env bash
# Run Trajectron++ (adaptive-prediction) in the current Python, isolated from the project's
# own trajdata-main: the old trajdata and trajectron come first on PYTHONPATH, plus the
# four extra packages in .venvs/tpp_extra (orjson, ncls, pathos, pyquaternion).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
AP="$ROOT/adaptive-prediction"
export PYTHONPATH="$ROOT/.venvs/tpp_extra:$AP/src:$AP/unified-av-data-loader/src:$ROOT"
exec python -W ignore "$ROOT/scenarios/crowd_nav/utils/predict_tpp.py" "$@"
