#!/bin/bash
#SBATCH -J sc2dscg_cache_check
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 08:00:00
# Partition, time limit and log paths come from site.env via ./submit.sh.
# --- site configuration -------------------------------------------------------
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
# ------------------------------------------------------------------------------

# Check built caches (training_data_prep/check_alex2d_cache.py).
#   NEW  cache folder to check            (default training_data/alex_2d_all80)
#   OLD  optional cache to compare with   (default: none)
#   LIMIT  first N rows per split (default 0 = all)
. "$CONDA_SH"; conda activate "$ENV_MAIN"
set -u   # after activation: conda's hooks read unset variables
cd "$SC2DSCG_ROOT"
ASU_CLAMP_MARGIN=1e9 python training_data_prep/check_alex2d_cache.py \
    --new "${NEW:-training_data/alex_2d_all80}" ${OLD:+--old "$OLD"} --limit "${LIMIT:-0}"
