#!/bin/bash
# =============================================================================
#  unconstrained_10k_sun.sh — S.U.N. rate of the UNCONSTRAINED model, end to end.
# =============================================================================
#
#  One command. Generates 10,000 unconstrained structures from the checkpoint
#  and screens them all the way to a S.U.N. rate:
#
#      ./scripts/unconstrained_10k_sun.sh
#
#  It submits two SLURM jobs and chains them with --dependency=afterok:
#
#    1. scripts/generate_unconstrained_10k.sbatch     4 x 2500 samples, one GPU each
#    2. eval/prescreen_unconstrained_10k.sbatch       merge + eval/prescreen.sh
#
#  Nothing else is needed; stage 2 prints the S.U.N. summary into its log and
#  leaves the numbers in eval/runs/sun_metrics_<LABEL>.json. Motif-constrained
#  sets use the same stage-2 machinery through scripts/submit_screening.sh.
#
#  ENVIRONMENT OVERRIDES
#    LABEL       names every artifact                    (default unconstrained_10k)
#    CKPT_DIR    checkpoint to sample                    (default checkpoints/sc2dscg_ep329)
#    STAB_LIMIT  structures carried into relax/phonons   (default 0 = ALL valid
#                structures; 1000 = SLayerGen's capped protocol, a prefix slice)
#    GATE_PHONONS  1 = phonons only for E_hull passers      (default 1; changes
#                no number, just skips provably-doomed work — see stage 2)
#    OUT_DIR     where the generated .pt files land       (default runs/<LABEL>)
#    RESTRICT_LG sample only these layer groups            (default empty = the
#                checkpoint's layer-group prior, nonzero only on 65 of the
#                67 eligible groups). Colon-separated numbers/ranges, e.g.
#                RESTRICT_LG=49-61. The prior is renormalised over the kept
#                groups, so the sample size stays 10,000.
#    SUN_PART    partition list for stage 2              (default: site.env)
#    SUN_TIME    wall limit for stage 2                  (default 20:00:00)
#
#  Both stage-2 defaults exist because site.env's TIME_GPU is typically far
#  too short for a full-population MLIP screen, and SLURM rejects a job
#  outright if its time limit exceeds the MaxTime of ANY partition in the
#  list. So SUN_PART must name only partitions whose MaxTime allows SUN_TIME
#  (~20 h): adding a short-queue partition as a "fallback" makes the whole
#  job ineligible rather than giving it a second chance. Set both in site.env.
# =============================================================================
set -eu

R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R"
[ -f "$R/site.env" ] || { echo "site.env not found. Run: cp site.env.template site.env" >&2; exit 1; }
# shellcheck disable=SC1091
. "$R/site.env"      # for SUN_PART / SUN_TIME (and PART_GPU as their fallback)

: "${LABEL:=unconstrained_10k}"
: "${CKPT_DIR:=$R/checkpoints/sc2dscg_ep329}"
: "${STAB_LIMIT:=0}"
: "${GATE_PHONONS:=1}"
: "${SUN_PART:=${PART_GPU:-gpu}}"
: "${SUN_TIME:=20:00:00}"
: "${OUT_DIR:=$R/runs/$LABEL}"
: "${RESTRICT_LG:=}"

[ -d "$CKPT_DIR" ] || { echo "no such checkpoint directory: $CKPT_DIR" >&2; exit 1; }

jobid() { awk '/Submitted batch job/ {print $NF}'; }

echo "label=$LABEL  ckpt=$CKPT_DIR  stability limit=$STAB_LIMIT"
echo "restrict_lg=${RESTRICT_LG:-<none, checkpoint prior>}"

GEN_ID=$(./submit.sh scripts/generate_unconstrained_10k.sbatch \
    --export="ALL,SC2DSCG_ROOT=$R,LABEL=$LABEL,CKPT_DIR=$CKPT_DIR,OUT_DIR=$OUT_DIR,RESTRICT_LG=$RESTRICT_LG" \
    | tee /dev/stderr | jobid)
[ -n "$GEN_ID" ] || { echo "generation job was not submitted" >&2; exit 1; }

SUN_ID=$(./submit.sh eval/prescreen_unconstrained_10k.sbatch \
    -p "$SUN_PART" -t "$SUN_TIME" --dependency="afterok:$GEN_ID" \
    --export="ALL,SC2DSCG_ROOT=$R,LABEL=$LABEL,OUT_DIR=$OUT_DIR,STAB_LIMIT=$STAB_LIMIT,GATE_PHONONS=$GATE_PHONONS" \
    | tee /dev/stderr | jobid)

echo
echo "generation  job $GEN_ID  (array 1-4)  -> $OUT_DIR"
echo "screening   job $SUN_ID  (afterok:$GEN_ID)"
echo "watch       squeue -j $GEN_ID,$SUN_ID"
echo "result      eval/runs/sun_metrics_$LABEL.json  and  eval/runs/funnel_full_$LABEL.json"
