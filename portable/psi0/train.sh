#!/usr/bin/env bash
set -euo pipefail
# Container paths are supplied by run.py; no server path or host venv fallback.
HERE=/repo/portable/psi0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_LAUNCH_BLOCKING=0
export WANDB_INIT_TIMEOUT=180 WANDB_HTTP_TIMEOUT=60
ulimit -n 65535
TRAIN_SEED=292285
export exp=humanoiddojo_psi0_v4
export task=data
OUTPUT_DIR=/output/run
DATA_ROOT=/
TRAIN_IDS=data
VAL_IDS=data
STATS=/data/meta/stats_psi0.json
INIT_DIR=/weights
POOLED_TEXT_ENCODER_PATH=/clip
BATCH_SIZE=16
MAX_STEPS=${PSI_STEPS:?explicit step count required}
case "$MAX_STEPS" in 40000) VALIDATION_STEPS=5000;; 50) VALIDATION_STEPS=0;; *) exit 2;; esac
STATE_JITTER=0
STATE_JITTER_PROB=0.0
STATE_NOISE_STD=0.0
STATE_DROP_PROB=0.0
VIEW_AUG_MIN_SCALE=0.85
VIEW_AUG_PROB=1.0
PSI_DATA_WORKERS=4
task_weight_args=()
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
python -I -B "$HERE/train_entry.py" plan "${args[@]}"
case "${PSI_MODE:?explicit mode required}" in
  plan) exit 0;;
  validate-config|validate-data) exec python -I -B "$HERE/train_entry.py" "$PSI_MODE" "${args[@]}";;
  train)
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    # Explicit loopback avoids hostname/DNS discovery in --network none containers.
    export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
    exec python -I -B -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
      --master_addr=127.0.0.1 --master_port=29500 --no-python \
      bash "$HERE/worker.sh" "${args[@]}";;
  *) exit 2;;
esac
