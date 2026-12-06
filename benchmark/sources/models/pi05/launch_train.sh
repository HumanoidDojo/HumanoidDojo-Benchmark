#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
export PATH="$project_dir/.tools/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
ffmpeg_lib="$(cd "$project_dir/../../deps/a800_n1.7_20261105/ffmpeg6/lib" && pwd)"
export LD_LIBRARY_PATH="$ffmpeg_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

group="${1:-all}"
mode="${2:-}"
if [[ "${3:-}" || ( "$mode" != "" && "$mode" != "--dry-run" ) ]]; then
    echo "Usage: $0 [all|h01_h08|h09_h10|office] [--dry-run]" >&2
    exit 2
fi

gpus=4
repo_id="apartment_${group}_50hz"
case "$group" in
    all)
        "$project_dir/launch_train.sh" h01_h08 "$mode" &
        first=$!
        "$project_dir/launch_train.sh" h09_h10 "$mode" &
        second=$!
        trap 'kill -TERM "$first" "$second" 2>/dev/null || true; wait || true; exit 143' TERM INT
        status=0
        wait "$first" || status=$?
        wait "$second" || status=$?
        exit "$status"
        ;;
    h01_h08) gpu_ids=0,1,2,3 ;;
    h09_h10) gpu_ids=4,5,6,7 ;;
    office)
        gpu_ids=0,1,2,3,4,5,6,7
        gpus=8
        repo_id=office_o01_o10_50hz
        ;;
    *)
        echo "Unknown training group $group" >&2
        exit 2
        ;;
esac

recipe="pi05_$repo_id"
experiment=sonic_full_bs32_200k
batch_size=32
target_steps=200000
save_interval=10000
checkpoint_dir="$project_dir/../../alt/pi05/$recipe/$experiment"
launch_dir="$project_dir/runs/launch"
lab=(lab --config "$project_dir/env.local.yaml" train --model pi05
    --dataset "$project_dir/datasets/$repo_id" --config-name "$recipe"
    --task "$experiment" --gpus "$gpus" --gpu-ids "$gpu_ids"
    --set "batch-size=$batch_size" --set "num-train-steps=$target_steps"
    --set "save-interval=$save_interval" --set "keep-period=$save_interval"
    --set log-interval=20 --set no-wandb-enabled)

if [[ "$mode" == "--dry-run" ]]; then
    exec "${lab[@]}" --dry-run
fi

mkdir -p "$launch_dir" "$project_dir/../../alt/pi05"
exec 9>"$launch_dir/$group.lock"
if ! flock -n 9; then
    echo "$group already has a launcher" >&2
    exit 1
fi

checkpoint_exists() {
    local step_dir="$checkpoint_dir/$1"
    [[ -f "$step_dir/_CHECKPOINT_METADATA" && -d "$step_dir/params" && -d "$step_dir/train_state" ]]
}

verify_checkpoints() {
    local step
    for ((step = save_interval; step <= target_steps; step += save_interval)); do
        if ! checkpoint_exists "$step"; then
            echo "$group is missing finalized checkpoint $checkpoint_dir/$step" >&2
            return 1
        fi
    done
}

if checkpoint_exists "$target_steps"; then
    verify_checkpoints
    echo "$group has all $((target_steps / save_interval)) finalized checkpoints in $checkpoint_dir"
    exit 0
fi

resume=()
if [[ -d "$checkpoint_dir" ]]; then
    resume=(--set resume)
fi
attempt_log="$launch_dir/$group.bs$batch_size.$(date -u +%Y%m%dT%H%M%S%N).log"
printf '%s batch %s GPUs %s log %s\n' "$group" "$batch_size" "$gpu_ids" "$attempt_log"
"${lab[@]}" "${resume[@]}" >"$attempt_log" 2>&1 &
lab_pid=$!
trap 'kill -TERM "$lab_pid" 2>/dev/null || true; wait "$lab_pid" || true; exit 143' TERM INT

status=0
wait "$lab_pid" || status=$?

if [[ "$status" == 0 ]]; then
    verify_checkpoints
    echo "$group finished $target_steps updates at $checkpoint_dir/$target_steps"
else
    echo "$group exited with status $status. See $attempt_log." >&2
fi
exit "$status"
