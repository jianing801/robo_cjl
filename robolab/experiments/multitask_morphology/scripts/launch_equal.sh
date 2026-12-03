#!/usr/bin/env bash
set -euo pipefail
w="$(cd -- "$(dirname -- "$0")" && pwd -P)"
b=/root/sj-tmp
exec >>"$w/equal.log" 2>&1
exec 9>>"$w/equal_launch.lock"
flock -n 9 || exit 75
root=/data/chenjiale/robo_cjl/robolab/logs/multitask_full2500_physical_migrated
teacher="$b/shared-native-teacher-runtime-20261127/robolab/experiments/multitask_morphology"
py="$b/envs/robo_cjl/bin/python"
export PATH="$b/envs/robo_cjl/bin:$PATH" PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$w/tmp" XDG_CACHE_HOME="$w/native_cache" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_LIBRARY_PATH
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$w/warp_cache"
use_repo() {
    repo="$1"
    entry="$repo/robolab/experiments/multitask_morphology"
    export PYTHONPATH="$repo:$repo/robolab:$repo/rsl_rl:$entry:$entry/shared_policy:$teacher/engine:$teacher/amp_engine"
    [[ -z "$(git -C "$repo" status --porcelain)" ]]
    cd "$repo"
}
check_pause() {
    [[ ! -e "$w/USER_PAUSED" && ! -e "$w/panel/USER_PAUSED" && ! -e "$w/search_equal/USER_PAUSED" ]]
}
# The original launcher is allowed to finish its current panel, but the old
# search marker deliberately prevents it from freezing or launching old weights.
attempt=0
while [[ ! -s "$w/panel/measurements_completed.json" ]]; do
    check_pause
    if flock -n "$w/launch.lock" true; then
        ((attempt+=1))
        if (( attempt > 3 )); then echo HEADING_PANEL_RECOVERY_EXHAUSTED; exit 1; fi
        echo "HEADING_PANEL_RECOVERY $attempt"
        use_repo "$w/code"
        "$py" -B -u "$entry/bo_joint.py" initialize --root "$root" --shared-continuation "$root/shared_policy_round5" --round5-reference "$w/reference" --conditions "$entry/configs/bo_conditions_heading_200hz.json" --reuse-finetuned-panel "$b/bo_round5_native_all_fixed_std_ppo200_20261127/panel" --output "$w/panel" --updates 200 --gpu 0 || true
    else
        sleep 30
    fi
done
while ! flock -n "$w/launch.lock" true; do check_pause; sleep 5; done
use_repo "$w/code_weight"
for attempt in 1 2 3; do
    check_pause
    if "$py" -B -u "$entry/heading_weight_experiment.py" --mode equal --common "$w" --output "$w" --root "$root" --reference-python "$b/envs/amp_hhtools/bin/python" --gpu 0 --cleanup-legacy; then exit 0; fi
    check_pause
    echo "HEADING_EQUAL_RETRY $attempt"
    sleep 30
done
exit 1
