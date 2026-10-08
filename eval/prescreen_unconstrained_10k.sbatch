#!/bin/bash
#SUBMIT profile=eval   # site.env: PART_EVAL / TIME_EVAL (see submit.sh)
#SBATCH -J sc2dscg_sun10k
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
# Partition, time limit and log paths come from site.env via ./submit.sh.
# NOTE: site.env's TIME_GPU may be shorter than a full screen. Submit with
# an explicit override -- scripts/unconstrained_10k_sun.sh does this for you:
#   ./submit.sh eval/prescreen_unconstrained_10k.sbatch -p "$SUN_PART" -t 20:00:00
# (list ONLY partitions whose MaxTime allows 20 h -- SLURM rejects the job if
#  ANY listed partition caps below the requested limit.)
# --- site configuration -------------------------------------------------------
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"; : "${ENV_MLIP:=sc2dscg-mlip}"
# ------------------------------------------------------------------------------

# Stage 2 of the unconstrained S.U.N. pipeline: merge the 4 generation parts
# written by scripts/generate_unconstrained_10k.sbatch and run the full screen
# (validity -> geometry -> relax -> hull -> phonons -> dedup/novelty -> S.U.N.)
# via eval/prescreen.sh. If OUT_DIR/eval_gen_<LABEL>.pt already exists the merge is
# skipped, so the same job screens any generated set, e.g. a constrained campaign
# output (LABEL=t10k_kagome OUT_DIR=runs, through scripts/submit_screening.sh).
#
# Overridable from the environment (`sbatch --export=ALL,LABEL=...`):
#   LABEL       names every artifact          (default unconstrained_10k)
#   OUT_DIR     where the generation parts are (default runs/<LABEL>)
#   NPARTS      number of generation parts     (default 4)
#   STAB_LIMIT  structures carried into the stability stages (default 0 = ALL)
#   WORKERS     processes for validity+geometry (default 8)
#   GATE_PHONONS  1 = phonons only for E_hull passers (default 1)
#   STAGES      prescreen.sh stages to run      (default all, "1 2 3 4 5 6 7 8").
#               scripts/submit_screening.sh runs the GPU stages (2, 4) and the CPU
#               stages as separate jobs, so no GPU is held through the CPU stages;
#               submit the CPU-stage jobs with --gres=none on CPU partitions.
#
# STAB_LIMIT=0 (screen every valid structure) is the default: Stable and S.U.N.
# are then exact counts over the whole population and comparable with the
# constrained sets, which are screened the same way. STAB_LIMIT=1000 gives
# SLayerGen's capped protocol (a prefix slice of the valid structures), as used
# when comparing checkpoints (scripts/evaluate_checkpoint.sh).
#
# A full-population screen of 10,000 generated structures needs a wall limit
# well above a typical TIME_GPU (scripts/unconstrained_10k_sun.sh uses SUN_TIME,
# default 20 h). If a single job cannot hold it, run the GPU and CPU stages as
# separate jobs (scripts/submit_screening.sh), or shard with
# mlip_relax_energy.py / mlip_phonon.py --offset/--limit and reassemble with
# merge_mlip_shards.py. Validity, uniqueness and novelty are always computed on
# all 10,000.
#
# GATE_PHONONS=1 passes --gate_phonons to prescreen.sh. It changes no reported
# number (sun_metrics.py scores a missing phonon on an E_hull failure as
# not-stable, not undetermined) and limits the phonon stage to the E_hull
# passers. Set GATE_PHONONS=0 to compute phonons for everything.

source "$CONDA_SH"
conda activate "$ENV_MAIN" || exit 1   # merge + final summary; prescreen.sh
                                       # switches environments in its own subshell
PROJECT_ROOT="$SC2DSCG_ROOT"
export PROJECT_ROOT
export HYDRA_JOBS="$PROJECT_ROOT/runs"
export WANDB_MODE=offline
cd "$PROJECT_ROOT"

: "${LABEL:=unconstrained_10k}"
: "${OUT_DIR:=$PROJECT_ROOT/runs/$LABEL}"
: "${NPARTS:=4}"
: "${STAB_LIMIT:=0}"
: "${WORKERS:=8}"
: "${GATE_PHONONS:=1}"
: "${STAGES:=1 2 3 4 5 6 7 8}"

MERGED="$OUT_DIR/eval_gen_${LABEL}.pt"
echo "host: $(hostname)  label: $LABEL  merged: $MERGED"

if [ -s "$MERGED" ]; then
  echo "merged file already exists, skipping merge"
else
  PARTS=""
  for i in $(seq 1 "$NPARTS"); do
    p="$OUT_DIR/eval_gen_${LABEL}_part${i}.pt"
    [ -s "$p" ] || { echo "ERROR: missing generation part $p" >&2; exit 1; }
    PARTS="$PARTS $p"
  done
  # shellcheck disable=SC2086
  python scripts/merge_gen_pt.py --inputs $PARTS --out "$MERGED" || exit 1
fi

LIM_FLAG=""
[ "$STAB_LIMIT" -gt 0 ] && LIM_FLAG="--limit $STAB_LIMIT"
GATE_FLAG=""
[ "$GATE_PHONONS" -eq 1 ] && GATE_FLAG="--gate_phonons"
# shellcheck disable=SC2086
./eval/prescreen.sh --gen_pt "$MERGED" --label "$LABEL" --device cuda \
    --workers "$WORKERS" --stages "$STAGES" $LIM_FLAG $GATE_FLAG || exit 1

[[ " $STAGES " == *" 5 "* ]] || exit 0   # the summary needs stage 5's output
echo
echo "S.U.N. summary -> eval/runs/sun_metrics_${LABEL}.json"
python - "$PROJECT_ROOT/eval/runs/sun_metrics_${LABEL}.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  generated                {d['n_generated']:,}")
print(f"  valid                    {d['n_valid']:,}")
print(f"  stability determined     {d['n_evaluated_for_stability']:,}")
for k in ("Stable_Ehull_pct", "Stable_EhullGamma_pct",
          "SUN_structure_pct", "SUN_template_pct"):
    v = d[k]
    print(f"  {k:<24} {v['n_true']:,} / {v['n_determined']:,}"
          f"  = {v['rate_of_determined_pct']:.2f}%")
print(f"  UN_structure_rate_pct    {d['UN_structure_rate_pct']:.2f}  (of screened)")
PY
