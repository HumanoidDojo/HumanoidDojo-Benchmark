#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_IDS="${1:?set experiment recipe}"
export exp="${2:?set experiment name}"
OUTPUT_DIR="${3:?set output directory}"
TRAIN_SEED="${4:-292285}"
PSI_ROOT="${PSI_ROOT:-/gaozt-test1/guoerxin/guobench/models/Psi0}"
cd "$PSI_ROOT"
export PYTHONPATH="$PSI_ROOT/src:$PSI_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Offline runs do not read or require the shared W&B credential file.
export WANDB_MODE=offline
export WANDB_DIR="$OUTPUT_DIR"
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
# Preserve local W&B metrics without depending on the unavailable remote proxy.
export WANDB_INIT_TIMEOUT=180
export WANDB_HTTP_TIMEOUT=60
export CUDA_LAUNCH_BLOCKING=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# Eight A800 GPUs selected by the resource-checked submission launcher.
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
PSI_VENV="${PSI_VENV:-/gaozt-test1/guoerxin/guobench/models/Psi0/.venv-psi}"
export PATH="$PSI_VENV/bin:$PATH"
[[ -x "$PSI_VENV/bin/python" ]] || exit 1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

DATA_ROOT="$SCRIPT_DIR/data/psi0"
if [[ -n "${GUOBENCH_TASK_DATA_VIEW:-}" ]]; then
    DATA_ROOT="${GUOBENCH_TASK_DATA_VIEW%/*}"
fi
VAL_IDS="$TRAIN_IDS"
STATS="$DATA_ROOT/$TRAIN_IDS/meta/stats_psi0.json"
POOLED_TEXT_ENCODER_PATH="${POOLED_TEXT_ENCODER_PATH:-$PSI_ROOT/assets/clip-vit-large-patch14}"
for f in config.json model.safetensors tokenizer_config.json vocab.json merges.txt; do
    [[ -s "$POOLED_TEXT_ENCODER_PATH/$f" ]] || {
        echo "Missing local CLIP file: $POOLED_TEXT_ENCODER_PATH/$f; set POOLED_TEXT_ENCODER_PATH to the downloaded snapshot." >&2
        exit 1
    }
done
export task="$TRAIN_IDS"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
[[ "$GLOBAL_BATCH_SIZE" == 128 ]] || { echo "Fixed global batch128 is required" >&2; exit 2; }
BATCH_SIZE=$((GLOBAL_BATCH_SIZE/8))
MAX_STEPS="${TRAIN_STEPS:-40000}"
VALIDATION_STEPS=5000
if [[ "${BENCHMARK_ONLY:-no}" == yes ]]; then
    [[ "$MAX_STEPS" == 50 ]] || exit 2
    VALIDATION_STEPS=0
else
    [[ "$MAX_STEPS" == 40000 ]] || exit 2
fi
# Never inherit a resume request or a previous W&B identity.
unset RESUME_CKPT TS WANDB_RUN_ID WANDB_NAME
export WANDB_RESUME=never
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
NPROC_PER_NODE="${#GPU_IDS[@]}"
[[ "$NPROC_PER_NODE" == 8 ]] || { echo 'This submission requires eight A800 GPUs.' >&2; exit 1; }
ulimit -n 65535

# launch.py constructs and locks the selected view before starting the worker.
if [[ -z "${DRY_RUN:-}" ]]; then
    "$PSI_VENV/bin/python" -B "$SCRIPT_DIR/prepare_data.py" --group "$TRAIN_IDS" --check-only
fi

# Fixed official post-trained foundation: 50h UniFolM, SONIC 80D action space.
# This is neither an I01 checkpoint nor the later Psi-Dream task fine-tune.
INIT_DIR="$PSI_ROOT/psi0/postpre.sonic1.0.unifolm.2609092156.40k"
for f in config.json model.safetensors action_header.safetensors; do
    [[ -s "$INIT_DIR/$f" ]] || { echo "Missing $INIT_DIR/$f" >&2; exit 1; }
done

STATE_DROP_PROB="${STATE_DROP_PROB:-0.0}"
STATE_JITTER=0
STATE_JITTER_PROB=0.0
STATE_NOISE_STD="${STATE_NOISE_STD:-0.0}"
VIEW_AUG_MIN_SCALE="${VIEW_AUG_MIN_SCALE:-0.85}"
VIEW_AUG_PROB="${VIEW_AUG_PROB:-1.0}"
TASK_SAMPLE_WEIGHTS="${TASK_SAMPLE_WEIGHTS-}"
task_weight_args=()
if [[ -n "$TASK_SAMPLE_WEIGHTS" ]]; then
    read -r -a task_weights <<< "$TASK_SAMPLE_WEIGHTS"
    task_weight_args=(--data.task-sample-weights "${task_weights[@]}")
fi

echo "Experiment: $exp | GPUs: $CUDA_VISIBLE_DEVICES | steps: $MAX_STEPS | batch/GPU: $BATCH_SIZE"
echo "Warm start: $INIT_DIR"
echo "Statistics: $STATS"
echo "Local CLIP: $POOLED_TEXT_ENCODER_PATH"
echo "Output root: $OUTPUT_DIR"
args=(
    finetune_sonic_psi0_config
    "--seed=$TRAIN_SEED"
    "--exp=$exp"
    --train.name=finetune
    "--train.num-workers=${PSI_DATA_WORKERS:-4}"
    "--train.output_dir=$OUTPUT_DIR"
    --train.data_parallel=ddp
    --train.mixed_precision=bf16
    "--train.train_batch_size=$BATCH_SIZE"
    --train.max_checkpoints_to_keep=1
    --train.gradient_accumulation_steps=1
    --train.learning_rate=1e-4
    "--train.max_training_steps=$MAX_STEPS"
    --train.warmup_ratio=None
    --train.warmup_steps=1000
    "--train.checkpointing_steps=$MAX_STEPS"
    --train.preserve_checkpoint_every=40000
    "--train.validation_steps=$VALIDATION_STEPS"
    --train.val_num_batches=20
    --train.max_grad_norm=1.0
    --train.lr_scheduler_type=cosine
    --train.lr_scheduler_kwargs.weight_decay=1e-6
    --train.lr_scheduler_kwargs.betas 0.95 0.999
    --log.report_to=wandb
    --wandb.project=psi
    --wandb.resume=never
    "--data.root_dir=$DATA_ROOT"
    --data.train_repo_ids "$TRAIN_IDS"
    --data.val_repo_ids "$VAL_IDS"
    --data.transform.repack.action-keys action
    --data.transform.repack.state-keys states
    --data.transform.repack.image-keys observation.images.egocentric
    --data.transform.repack.dataset-name=sonic
    --data.transform.repack.pad-action-dim=80
    --data.transform.repack.pad-state-dim=45
    --data.transform.repack.instruction-key=task
    "--data.transform.repack.state-temporal-jitter=$STATE_JITTER"
    "--data.transform.repack.state-temporal-jitter-prob=$STATE_JITTER_PROB"
    "--data.transform.field.stat-path=$STATS"
    "--data.transform.field.state-noise-std=$STATE_NOISE_STD"
    --data.transform.field.stat-action-keys action
    --data.transform.field.stat-state-keys states
    --data.transform.field.action_norm_type=bounds
    --data.transform.field.no-use-norm-mask
    --data.transform.field.normalize-state
    --data.transform.field.pad-action-dim=80
    --data.transform.field.pad-state-dim=45
    --data.transform.model.img-aug
    --data.transform.model.gaussian-noise.mean=0
    --data.transform.model.gaussian-noise.std=3
    --data.transform.model.gaussian-noise.prob-skip=0.1
    --data.transform.model.no-view-aug
    "--data.transform.model.view-aug-min-scale=$VIEW_AUG_MIN_SCALE"
    "--data.transform.model.view-aug-prob=$VIEW_AUG_PROB"
    --data.transform.model.resize.size 240 320
    --data.transform.model.center_crop.size 240 320
    "${task_weight_args[@]}"
    "--model.model_name_or_path=$INIT_DIR"
    "--model.pretrained-action-header-path=$INIT_DIR"
    --model.noise-scheduler=flow
    --model.train-diffusion-steps=1000
    --model.eval-diffusion-steps=8
    --model.n_conditions=0
    --model.n_cams=1
    --model.action-chunk-size=30
    --model.action-dim=80
    --model.action-exec-horizon=30
    --model.observation-horizon=1
    --model.odim=45
    --model.dropout=0.0
    --model.state-feature-dropout=0.0
    --model.view_feature_dim=2048
    --model.no-tune-vlm
    --model.no-tune-mm-llm
    --model.no-tune-mm-vision
    --model.no-tune-mm-mlp
    --model.lang-backbone-lr=1e-6
    --model.vision-tower-lr=1e-5
    --model.mm-projector-lr=1e-4
    --model.no-gradient-checkpointing
    --model.no-use_film
    --model.qk-norm=rms_norm
    --model.combined-temb
    --model.num-blocks=12
    --model.vlm-layer-indices 3 5 8 10 12 14 17 19 21 23 26 28
    "--model.state-drop-prob=$STATE_DROP_PROB"
    --model.state-as-action-token
    --model.state-null-token
    --model.pooled-text-encoder=clip
    "--model.pooled-text-encoder-path=$POOLED_TEXT_ENCODER_PATH"
    --model.pooled-projection-dim=768
    "--model.pooled-cache-path=$OUTPUT_DIR/clip_pooled_cache.pt"
    --model.no-rtc
    --model.max-delay=8
)
if [[ -n "${DRY_RUN:-}" ]]; then
    printf 'DRY_RUN_ARGS:'; printf ' %q' "${args[@]}"; printf '\n'
    exit 0
fi
# The explicit launch.py --start action enforces preflight and resource checks.
[[ "${PREFLIGHT_VERIFIED:-}" == "yes" ]] || { echo "Use launch.py --group RECIPE --run-id RUN_ID --start after validation" >&2; exit 2; }
exec "$PSI_VENV/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    "$SCRIPT_DIR/joint_train.py" "${args[@]}"
