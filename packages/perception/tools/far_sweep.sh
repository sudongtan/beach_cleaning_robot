#!/usr/bin/env bash
# C3 Phase 2: run far_detect.py + far_eval.py for named variants on one set (tune or judge).
#   packages/perception/tools/far_sweep.sh tune "s_full640_cg:--size s --prompts config+generic" ...
# Predictions -> results/c3c4/preds/<set>/<name>.json (renders dir), numbers -> results/c3c4_eval/<set>/<name>.json.
set -euo pipefail
cd "$(dirname "$0")/../../.."
set_name=$1; shift
VENV=${BEACH_PERCEPTION_PYTHON:-$HOME/venvs/beach_perception/bin/python}
mkdir -p results/c3c4/preds/$set_name results/c3c4_eval/$set_name
for spec in "$@"; do
  name=${spec%%:*}; args=${spec#*:}
  py=$VENV; [[ $args == *classical* ]] && py=python3
  echo "== $name ($args) $(date -u +%T)"
  nice -n 19 $py packages/perception/tools/far_detect.py --dataset results/c3c4/$set_name $args \
    --json results/c3c4/preds/$set_name/$name.json
  python3 packages/perception/tools/far_eval.py --preds results/c3c4/preds/$set_name/$name.json \
    --json results/c3c4_eval/$set_name/$name.json
done
