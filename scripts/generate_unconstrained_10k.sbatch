#!/bin/bash
#SUBMIT profile=gen   # site.env: PART_GEN / TIME_GEN (see submit.sh)
#SBATCH -J sc2dscg_gen10k
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --array=1-4
# Partition, time limit and log paths come from site.env via ./submit.sh.
# --- site configuration -------------------------------------------------------
# Submitted via ./submit.sh, which supplies -p/-t/-o/-e from site.env. Works with
# a bare `sbatch` too, as long as it is run from the repository root.
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"; : "${ENV_MLIP:=sc2dscg-mlip}"
# ------------------------------------------------------------------------------

# Generate 10,000 unconstrained samples total from the checkpoint, split
# into 4 x 2500-sample array tasks (one GPU each) since scripts/generation.py is
# single-process/single-GPU only. Stage 1 of the unconstrained S.U.N. pipeline;
# scripts/unconstrained_10k_sun.sh chains this to the merge + screening stage.
#
# Overridable from the environment (`sbatch --export=ALL,CKPT_DIR=...`):
#   CKPT_DIR  checkpoint directory   (default checkpoints/sc2dscg_ep329)
#   LABEL     names the output .pt   (default unconstrained_10k)
#   OUT_DIR   where the parts go     (default runs/<LABEL>)
#   RESTRICT_LG  sample only these layer groups (default empty = the layer-group
#             prior in the checkpoint's sg_info.pt, which is nonzero only on
#             65 of the 67 eligible groups: LG 60 and 76 have no training
#             structures). Colon-separated numbers and
#             ranges, e.g. "49-61"; colons, not commas, because commas separate
#             sbatch --export entries. The restricted prior is renormalised over
#             the kept groups (generation.py::SampleDataset).
# Output goes to runs/, not into the checkpoint directory.

source "$CONDA_SH"
conda activate "$ENV_MAIN"

PROJECT_ROOT="$SC2DSCG_ROOT"
export PROJECT_ROOT
export HYDRA_JOBS="$PROJECT_ROOT/runs"
export WANDB_DIR="$PROJECT_ROOT/runs/wandb"
export WANDB_MODE=offline
cd "$PROJECT_ROOT"
mkdir -p runs

: "${CKPT_DIR:=$PROJECT_ROOT/checkpoints/sc2dscg_ep329}"
: "${LABEL:=unconstrained_10k}"
: "${OUT_DIR:=$PROJECT_ROOT/runs/$LABEL}"
: "${RESTRICT_LG:=}"
mkdir -p "$OUT_DIR"

# "3-7:19-80" -> "3 4 5 6 7 19 20 ... 80" for generation.py's nargs='+' flag.
RESTRICT_ARGS=""
if [ -n "$RESTRICT_LG" ]; then
  LG_LIST=""
  IFS=':' read -ra RESTRICT_TOKS <<< "$RESTRICT_LG"
  for tok in "${RESTRICT_TOKS[@]}"; do
    case "$tok" in
      *-*) for ((g=${tok%%-*}; g<=${tok##*-}; g++)); do LG_LIST="$LG_LIST $g"; done ;;
      *)   LG_LIST="$LG_LIST $tok" ;;
    esac
  done
  RESTRICT_ARGS="--restrict_spacegroups $LG_LIST"
fi

echo "host: $(hostname)  cwd: $(pwd)  task: $SLURM_ARRAY_TASK_ID"
echo "ckpt: $CKPT_DIR  out: $OUT_DIR"
echo "restrict_lg: ${RESTRICT_LG:-<none, checkpoint prior>}"

python scripts/generation.py \
  --model_path "$CKPT_DIR" --dataset alex_2d --out_dir "$OUT_DIR" \
  --num_batches_to_samples 10 --batch_size 250 \
  --label "${LABEL}_part${SLURM_ARRAY_TASK_ID}" \
  $RESTRICT_ARGS

echo "GENERATION DONE -> $OUT_DIR/eval_gen_${LABEL}_part${SLURM_ARRAY_TASK_ID}.pt"
