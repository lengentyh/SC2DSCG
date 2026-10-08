#!/bin/bash
#SUBMIT profile=train   # site.env: PART_TRAIN / TIME_TRAIN (see submit.sh)
#SBATCH -J sc2dscg_train
#SBATCH --gres=gpu:4
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 24:00:00
# Partition, time limit and log paths come from site.env via ./submit.sh.
# --- site configuration -------------------------------------------------------
# Submitted via ./submit.sh, which supplies -p/-t/-o/-e from site.env. Works with
# a bare `sbatch` too, as long as it is run from the repository root.
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
# ------------------------------------------------------------------------------

# Train the model (README.md "Training"; periodic checkpoints every 33 epochs).
# As written: 4 GPUs x 64 per GPU. The shipped checkpoint was trained on one GPU
# with batch 256, i.e. the same effective batch:
#   ./submit.sh scripts/train.sbatch --gres=gpu:1 --ntasks-per-node=1 \
#     --export=ALL,RUN_NAME=my_run,EXTRA="data.datamodule.batch_size.train=256 data.datamodule.num_workers.train=4 data.datamodule.num_workers.val=4 +train.run_test=false"
# Resubmitting with the same RUN_NAME resumes from the run's last.ckpt
# (sc2dscg/run.py), so a long run is a sequence of jobs of TIME_TRAIN each.
#
# Overridable from the environment (`./submit.sh scripts/train.sbatch --export=ALL,RUN_NAME=...`):
#   RUN_NAME    run name and folder runs/<RUN_NAME>   (required)
#   DATA_ROOT   folder with {split}_ori.pt, {split}.csv and the tables
#               (default: conf/data/alex_2d.yaml, training_data/alex_2d_all80)
#   MAX_EPOCHS  stop after this many epochs (default: train_max_epochs of the data config)
#   EXTRA       further hydra overrides, space-separated (e.g. smoke-test limits)
. "$CONDA_SH"; conda activate "$ENV_MAIN"
set -u   # after activation: conda's hooks read unset variables
: "${RUN_NAME:?set RUN_NAME}"
cd "$SC2DSCG_ROOT"
export PROJECT_ROOT="$SC2DSCG_ROOT" HYDRA_JOBS="$SC2DSCG_ROOT/runs"
NGPU="${SLURM_NTASKS_PER_NODE:-4}"
args=(model=discrete_diffusion_w_site_symm_2d_kjoint data=alex_2d
      expname="$RUN_NAME" runname="$RUN_NAME"
      train.pl_trainer.devices="$NGPU"
      +train.pl_trainer.strategy=ddp_find_unused_parameters_true
      data.datamodule.batch_size.train=64
      data.eval_every_epoch=100000000
      train.monitor_metric=val_loss train.monitor_metric_mode=min
      +train.periodic_checkpoint.every_n_epochs=33
      +train.periodic_checkpoint.save_top_k=-1
      hydra.run.dir="$SC2DSCG_ROOT/runs/$RUN_NAME")
[ -n "${DATA_ROOT:-}" ] && args+=(data.root_path="$(realpath "$DATA_ROOT")")
[ -n "${MAX_EPOCHS:-}" ] && args+=(data.train_max_epochs="$MAX_EPOCHS")
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && args+=($EXTRA)
echo "host: $(hostname)  gpus: $NGPU  run: runs/$RUN_NAME"
# srun's default CPU binding can fall outside the job's allocation ("Unable to
# satisfy cpu bind request"); SLURM >= 22.05 also no longer passes --cpus-per-task on.
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
srun --cpu-bind=none python sc2dscg/run.py "${args[@]}"
