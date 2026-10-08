#!/bin/bash
#SBATCH -J sc2dscg_cache
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 08:00:00
# --- site configuration -------------------------------------------------------
# Submitted via ./submit.sh, which supplies -p/-t/-o/-e from site.env. Works with
# a bare `sbatch` too, as long as it is run from the repository root.
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
# ------------------------------------------------------------------------------

# Rebuild the Alex2D caches and tables from the split CSVs
# (training_data_prep/build_alex2d_cache.py), re-split them 70/15/15 without the
# excluded layer groups (training_data_prep/resplit_alex2d.py), then compute the
# free-z range table from the final train cache
# (scripts/build_full_train_wp_ranges.py). CPU only.
#
# Overridable from the environment (`./submit.sh ... --export=ALL,OUT_DIR=...`):
#   OUT_DIR      per-split caches            (default training_data/alex_2d_all80)
#   RESPLIT_DIR  67-group re-split                  (default training_data/alex_2d)
#   LIMIT        first N rows of each split (default 0 = all; smoke tests)
#   STEPS        any of "cache resplit freez" (default: all three, in this order)
#   BUILD_ARGS   extra build_alex2d_cache.py options for the cache step, e.g.
#                "--tables_only --marginals_all_groups --csv_dir DIR"
# Writes DONE on success, FAILED otherwise, into the last folder written.
. "$CONDA_SH"; conda activate "$ENV_MAIN"
set -u   # after activation: conda's hooks read unset variables
cd "$SC2DSCG_ROOT"
OUT_DIR="${OUT_DIR:-training_data/alex_2d_all80}"
RESPLIT_DIR="${RESPLIT_DIR:-training_data/alex_2d}"
STEPS="${STEPS:-cache resplit freez}"
FINAL="$OUT_DIR"; [[ " $STEPS " == *" resplit "* ]] && FINAL="$RESPLIT_DIR"
mkdir -p "$OUT_DIR" "$FINAL"; rm -f "$FINAL/DONE" "$FINAL/FAILED"
fail() { touch "$FINAL/FAILED"; exit 1; }
if [[ " $STEPS " == *" cache "* ]]; then
    python training_data_prep/build_alex2d_cache.py --out_dir "$OUT_DIR" \
        --workers "${SLURM_CPUS_PER_TASK:-1}" --limit "${LIMIT:-0}" ${BUILD_ARGS:-} || fail
fi
if [[ " $STEPS " == *" resplit "* ]]; then
    python training_data_prep/resplit_alex2d.py --in_dir "$OUT_DIR" --out_dir "$RESPLIT_DIR" || fail
fi
if [[ " $STEPS " == *" freez "* ]]; then
    python scripts/build_full_train_wp_ranges.py --train_path "$FINAL/train_ori.pt" \
        --out_path "$FINAL/wp_free_param_ranges_full_train.pt" || fail
fi
touch "$FINAL/DONE"
