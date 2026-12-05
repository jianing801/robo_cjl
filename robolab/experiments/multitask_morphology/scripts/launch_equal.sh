#!/usr/bin/env bash
set -euo pipefail
# Explicit inputs; no asset/model/measurement regeneration or automatic cleanup.
: "${BO_OUTPUT:?Set BO_OUTPUT to this experiment output directory}"
: "${BO_COMMON:?Set BO_COMMON to the equal-weight reference/result directory}"
: "${BO_ROOT:?Set BO_ROOT to the existing shared 2500-structure bank}"
: "${BO_PANEL:?Set BO_PANEL to the verified original 50-structure panel}"
: "${BO_REFERENCE:?Set BO_REFERENCE to the verified original-RPO PPO200 reference}"
: "${BO_PYTHON:?Set BO_PYTHON to the simulator environment Python}"
: "${BO_REFERENCE_PYTHON:?Set BO_REFERENCE_PYTHON to the reference environment Python}"
repo="${BO_CODE:-$(cd -- "$(dirname -- "$0")/../../../.." && pwd -P)}"
entry="$repo/robolab/experiments/multitask_morphology"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo:$repo/robolab:$repo/rsl_rl:$entry:$entry/shared_policy${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${BO_TEACHER_ENTRY:-}" ]]; then
    export PYTHONPATH="$PYTHONPATH:$BO_TEACHER_ENTRY/engine:$BO_TEACHER_ENTRY/amp_engine"
fi
mkdir -p "$BO_OUTPUT"
w="$(cd -- "$BO_OUTPUT" && pwd -P)"
: "${BO_GPU:=0}"
[[ ! -e "$w/USER_PAUSED" && ! -e "$BO_PANEL/USER_PAUSED" ]]
[[ -s "$BO_PANEL/measurements_completed.json" && -s "$BO_REFERENCE/reference_identity.json" ]]
[[ -z "$(git -C "$repo" status --porcelain)" ]]
args=(--common "$BO_COMMON" --output "$w" --root "$BO_ROOT" --panel "$BO_PANEL" --reference "$BO_REFERENCE"
      --reference-python "$BO_REFERENCE_PYTHON" --gpu "$BO_GPU")
exec >>"$w/equal.log" 2>&1
exec 9>>"$w/equal_launch.lock"
flock -n 9 || exit 75
exec "$BO_PYTHON" -B -u "$entry/task_weight_experiment.py" --mode equal "${args[@]}"
