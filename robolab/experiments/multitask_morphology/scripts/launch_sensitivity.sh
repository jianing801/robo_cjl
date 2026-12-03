#!/usr/bin/env bash
set -euo pipefail
w="$(cd -- "$(dirname -- "$0")" && pwd -P)"
b=/root/sj-tmp
common="$b/bo_heading_price005_60767_20261204"
exec >>"$w/sensitivity.log" 2>&1
exec 9>>"$w/sensitivity_launch.lock"
flock -n 9 || exit 75
root=/data/chenjiale/robo_cjl/robolab/logs/multitask_full2500_physical_migrated
repo="$w/code"
entry="$repo/robolab/experiments/multitask_morphology"
teacher="$b/shared-native-teacher-runtime-20261127/robolab/experiments/multitask_morphology"
py="$b/envs/robo_cjl/bin/python"
export PATH="$b/envs/robo_cjl/bin:$PATH" PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$w/tmp" XDG_CACHE_HOME="$w/native_cache" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_LIBRARY_PATH
export PYTHONPATH="$repo:$repo/robolab:$repo/rsl_rl:$entry:$entry/shared_policy:$teacher/engine:$teacher/amp_engine"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$w/warp_cache"
[[ -z "$(git -C "$repo" status --porcelain)" ]]
cd "$repo"
check_pause() {
    [[ ! -e "$w/USER_PAUSED" ]]
    if find "$w/groups" -name USER_PAUSED -print -quit 2>/dev/null | grep -q .; then return 1; fi
}
check_pause
transfer=("$py" -B -u "$entry/heading_weight_transfer.py" )
options=(--common "$common" --key "$w/.sync_key" --known-hosts "$w/.known_hosts")
success=0
for attempt in 1 2 3; do
    check_pause
    if "${transfer[@]}" pull-panel "${options[@]}" --output "$w/sync_marker"; then success=1; break; fi
    echo "HEADING_PANEL_SYNC_RETRY $attempt"; sleep 30
done
[[ "$success" == 1 ]]
# Collect the equal group's first ten new observations as soon as they exist,
# even if the sensitivity run lasts longer than the source instance's lease.
("${transfer[@]}" pull-balanced "${options[@]}" --output "$w/balanced_60.json") &
balanced_pid=$!
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
success=0
for attempt in 1 2 3; do
    check_pause
    if "$py" -B -u "$entry/heading_weight_experiment.py" --mode sensitivity --common "$common" --output "$w" --root "$root" --reference-python "$b/envs/amp_hhtools/bin/python" --gpu 0 --cleanup-legacy; then success=1; break; fi
    check_pause
    echo "HEADING_SENSITIVITY_RETRY $attempt"; sleep 30
done
[[ "$success" == 1 ]]
wait "$balanced_pid" || true
"${transfer[@]}" pull-balanced "${options[@]}" --output "$w/balanced_60.json"
"$py" -B -u "$entry/heading_weight_report.py" --common "$common" --root "$w" --balanced "$w/balanced_60.json"
