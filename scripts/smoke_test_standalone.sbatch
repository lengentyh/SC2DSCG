#!/bin/bash
#SBATCH -J sc2dscg_smoke
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
# Partition, time limit and log paths come from site.env via ./submit.sh.
# --- site configuration -------------------------------------------------------
# Submitted via ./submit.sh, which supplies -p/-t/-o/-e from site.env. Works with
# a bare `sbatch` too, as long as it is run from the repository root.
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"; : "${ENV_MLIP:=sc2dscg-mlip}"
# ------------------------------------------------------------------------------

# End-to-end smoke test of a fresh clone: generation, inpainting, post-hoc
# filters and metrics on a few structures, after the files in README "Files
# you must supply" are in place (checkpoint, lg_wyckoff_tables.pt, the CSVs
# and _ori.pt caches).

source "$CONDA_SH"
conda activate "$ENV_MAIN"

PROJECT_ROOT="$SC2DSCG_ROOT"
export PROJECT_ROOT
export HYDRA_JOBS="$PROJECT_ROOT/runs"
export WANDB_DIR="$PROJECT_ROOT/runs/wandb"
export WANDB_MODE=offline
cd "$PROJECT_ROOT"
mkdir -p runs/smoke
echo "host: $(hostname)  cwd: $(pwd)"

echo "=== 1) unconstrained generation smoke test ==="
python scripts/generation.py \
  --model_path "$PROJECT_ROOT/checkpoints/sc2dscg_ep329" --dataset alex_2d \
  --out_dir runs/smoke --num_batches_to_samples 1 --batch_size 2 --label smoke_gen \
  || { echo "GENERATION SMOKE FAILED"; exit 1; }
echo "GENERATION SMOKE OK"

echo "=== 2) constrained (inpainting) generation smoke test ==="
python scripts/constrained_generation.py \
  --model_path "$PROJECT_ROOT/checkpoints/sc2dscg_ep329" --out_dir runs/smoke \
  --lg_info_path training_data/alex_2d_all80/sg_info.pt \
  --motifs cuprate kagome --num_crystals 2 --batch_size 2 \
  --timesteps 5 --label smoke_constrained \
  || { echo "CONSTRAINED SMOKE FAILED"; exit 1; }
echo "CONSTRAINED SMOKE OK"

echo "=== 3) post-hoc filters ==="
python scripts/check_monolayer.py --pt_file runs/smoke/eval_gen_cuprate.pt --workers 4 \
  || { echo "MONOLAYER FILTER FAILED"; exit 1; }
echo "POST-FILTERS OK"

echo "=== 4) eval metrics (tier1-5) ==="
python eval/tier1_5_metrics.py --gen_pt "$PROJECT_ROOT/runs/smoke/eval_gen_smoke_gen.pt" --label smoke_eval --n_dist_samples 50 --skip_un \
  || { echo "TIER1-5 METRICS FAILED"; exit 1; }
echo "TIER1-5 METRICS OK"

echo "ALL SMOKE TESTS OK"
