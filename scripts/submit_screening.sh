#!/bin/bash
# =============================================================================
#  submit_screening.sh -- screen one generated set, with the GPU stages and the
#  CPU stages of eval/prescreen.sh in separate SLURM jobs.
# =============================================================================
#
#  Only relaxation (stage 2) and phonons (stage 4) use the GPU. Running every
#  stage in one GPU job holds the GPU idle through validity, the MP hull, S.U.N.,
#  the funnel and the CIF export. This submits a chain of
#  eval/prescreen_unconstrained_10k.sbatch jobs instead, each with --dependency=afterok
#  on the previous one (every stage skips itself when its output already exists):
#
#    GATE_PHONONS=0   CPU[1] -> GPU[2 4] -> CPU[3 5 6 7 8]
#    GATE_PHONONS=1   CPU[1] -> GPU[2] -> CPU[3] -> GPU[4] -> CPU[5 6 7 8]
#                     (phonons only for E_hull passers, so the hull must come first)
#
#  Gating changes no reported number; it trades a second GPU job for less phonon work.
#
#      LABEL=<label> OUT_DIR=runs/<label> STAB_LIMIT=1000 scripts/submit_screening.sh
#
#  ENVIRONMENT
#    LABEL, OUT_DIR  the generated set (eval_gen_<LABEL>.pt or its parts in OUT_DIR)  (required)
#    STAB_LIMIT      structures carried into relax/hull/phonons  (default 0 = all)
#    GATE_PHONONS    see above                                    (default 1)
#    AFTER           job id the first job waits for (afterok)     (optional)
#    GPU_PART / GPU_TIME  GPU jobs (default SCREEN_PART / SCREEN_TIME, else PART_EVAL / TIME_EVAL)
#    CPU_PART / CPU_TIME  CPU jobs (default PART_CPU / TIME_CPU from site.env)
#    SBATCH_EXTRA    extra sbatch arguments for the GPU jobs (e.g. GPU type, exclusions)
#    WORKERS         processes for the validity stage            (default 8)
#  Prints the job ids; the last line is "last <job id>".
# =============================================================================
set -eu
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R"
# shellcheck disable=SC1091
. "$R/site.env"
: "${LABEL:?set LABEL}"; : "${OUT_DIR:?set OUT_DIR}"
: "${STAB_LIMIT:=0}"; : "${GATE_PHONONS:=1}"; : "${AFTER:=}"; : "${WORKERS:=8}"
: "${GPU_PART:=${SCREEN_PART:-${PART_EVAL:-${PART_GPU:-gpu}}}}"
: "${GPU_TIME:=${SCREEN_TIME:-${TIME_EVAL:-${TIME_GPU:-02:00:00}}}}"
: "${CPU_PART:=${PART_CPU:-short}}"; : "${CPU_TIME:=${TIME_CPU:-08:00:00}}"
: "${SBATCH_EXTRA:=}"
S=eval/prescreen_unconstrained_10k.sbatch
env_for() { echo "ALL,SC2DSCG_ROOT=$R,LABEL=$LABEL,OUT_DIR=$OUT_DIR,STAB_LIMIT=$STAB_LIMIT,GATE_PHONONS=$GATE_PHONONS,WORKERS=$WORKERS,STAGES=$1"; }
dep() { [ -n "$1" ] && echo "--dependency=afterok:$1"; }
jobid() { awk '/Submitted batch job/ {print $NF}'; }
cpu() {   # stages, previous job
  # shellcheck disable=SC2046
  ./submit.sh "$S" --gres=none -p "$CPU_PART" -t "$CPU_TIME" -J sc2dscg_scr_cpu $(dep "$2") \
      --export="$(env_for "$1")" | jobid
}
gpu() {
  # shellcheck disable=SC2046,SC2086
  ./submit.sh "$S" $SBATCH_EXTRA -p "$GPU_PART" -t "$GPU_TIME" -J sc2dscg_scr_gpu $(dep "$2") \
      --export="$(env_for "$1")" | jobid
}
need() { [ -n "$1" ] || { echo "ERROR: submitting the $2 job failed; chain stopped" >&2; exit 1; }; }
j1=$(cpu "1" "$AFTER"); need "$j1" "stage-1"
if [ "$GATE_PHONONS" -eq 1 ]; then
  j2=$(gpu "2" "$j1"); need "$j2" "stage-2"
  j3=$(cpu "3" "$j2"); need "$j3" "stage-3"
  j4=$(gpu "4" "$j3"); need "$j4" "stage-4"
  j5=$(cpu "5 6 7 8" "$j4"); need "$j5" "stage-5-8"
  echo "screening chain $LABEL: cpu[1] $j1 -> gpu[2] $j2 -> cpu[3] $j3 -> gpu[4] $j4 -> cpu[5-8] $j5"
  last=$j5
else
  j2=$(gpu "2 4" "$j1"); need "$j2" "stage-2-4"
  j3=$(cpu "3 5 6 7 8" "$j2"); need "$j3" "stage-3-8"
  echo "screening chain $LABEL: cpu[1] $j1 -> gpu[2 4] $j2 -> cpu[3 5-8] $j3"
  last=$j3
fi
[ -n "$last" ] || { echo "ERROR: screening chain not fully submitted" >&2; exit 1; }
echo "last $last"
