#!/bin/bash
#SUBMIT profile=gen   # site.env: PART_GEN / TIME_GEN (see submit.sh)
#SBATCH -J mpresence_gen
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=1-23
# Partition, time limit and log paths come from ./submit.sh (site.env).
#
# UNCONSTRAINED generation, 1000 samples per layer group, one array task per
# group. The groups are the union of the four motifs' compatible sets, computed
# at run time (motif_presence.py's MOTIFS), with NO duplication: cuprate /
# lieb_au / lieb_ag share one tetragonal set, generated once and reused by all
# three; kagome adds the hexagonal set: 8 + 15 = 23 groups. Keep
# --array=1-<n> equal to the count printed below.
#
# scripts/generation.py is single-GPU/single-process, so the parallelism is in
# the array (one task per group, as many running at once as the scheduler
# allows), not in multi-GPU runs.
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"

source "$CONDA_SH"
conda activate "$ENV_MAIN"

LGS=($(cd "$SC2DSCG_ROOT" && PROJECT_ROOT="$SC2DSCG_ROOT" python -c "
import sys; sys.path.insert(0, 'eval/motif_presence'); import motif_presence as mp
print(' '.join(map(str, sorted({g for m in mp.MOTIFS.values() for g in m['lgs']}))))" 2>/dev/null))
[ "${#LGS[@]}" -gt 0 ] || { echo "could not compute the layer groups" >&2; exit 1; }
[ "$SLURM_ARRAY_TASK_ID" -le "${#LGS[@]}" ] || { echo "task $SLURM_ARRAY_TASK_ID > ${#LGS[@]} groups, nothing to do"; exit 0; }
LG=${LGS[$((SLURM_ARRAY_TASK_ID - 1))]}

export PROJECT_ROOT="$SC2DSCG_ROOT"
export HYDRA_JOBS="$PROJECT_ROOT/runs"
export WANDB_DIR="$PROJECT_ROOT/runs/wandb"
export WANDB_MODE=offline
cd "$PROJECT_ROOT"

: "${CKPT_DIR:=$PROJECT_ROOT/checkpoints/sc2dscg_ep329}"
: "${OUT_DIR:=$PROJECT_ROOT/runs/motif_presence/gen}"
# Overridable for a smoke test (NBATCH x BSIZE samples; 4 x 250 = 1000 for real).
: "${NBATCH:=4}"
: "${BSIZE:=250}"
: "${LABEL_SUFFIX:=}"
mkdir -p "$OUT_DIR"

echo "host: $(hostname)  task ${SLURM_ARRAY_TASK_ID}/${#LGS[@]}  layer group: $LG"
echo "ckpt: $CKPT_DIR  out: $OUT_DIR"

# 4 x 250 = 1000 samples, drawn only from layer group $LG. The per-group
# num-representatives prior is that group's own training distribution
# (generation.py::SampleDataset), renormalised over the single kept group.
python scripts/generation.py \
  --model_path "$CKPT_DIR" --dataset alex_2d --out_dir "$OUT_DIR" \
  --num_batches_to_samples "$NBATCH" --batch_size "$BSIZE" \
  --restrict_spacegroups "$LG" \
  --label "lg${LG}${LABEL_SUFFIX}"

echo "DONE -> $OUT_DIR/eval_gen_lg${LG}${LABEL_SUFFIX}.pt"
