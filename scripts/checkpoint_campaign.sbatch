#!/bin/bash
#SBATCH -J ckpt_campaign
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
# Partition, time limit and log paths come from site.env via ./submit.sh.
# --- site configuration -------------------------------------------------------
: "${SC2DSCG_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$SC2DSCG_ROOT/site.env" ] && . "$SC2DSCG_ROOT/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
# ------------------------------------------------------------------------------

# Unattended checkpoint choice for a training run, as SLURM jobs that submit their
# own follow-ups (no interactive session needed). See scripts/evaluate_checkpoint.sh
# for the method.
#
#   STAGE=windows  runs once training has ended (submit it with --dependency on a
#                  training job). If the run has not reached MAX_EPOCHS it re-submits
#                  itself after the next job in TRAIN_JOBS. Otherwise it cancels the
#                  training jobs still queued (nothing left to train), evaluates each
#                  window in WINDOWS with evaluate_checkpoint.sh, and submits
#                  STAGE=final after all screenings (SCREEN_IDS).
#   STAGE=final    compares the candidates in LABELS on Stable (E_hull + Gamma) from
#                  eval/runs/sun_metrics_<label>.json, writes
#                  runs/checkpoint_candidates/<run>_choice.json, and screens the chosen
#                  candidate's 10,000 structures in full (STAB_LIMIT=0) as <label>_full.
#
# Environment:
#   RUN          training run folder (hparams.yaml, .ckpt files)          (required)
#   STAGE        windows | final                                           (default windows)
#   WINDOWS      windows to evaluate, "LO HI LO HI ..."  (default "0 200 200 800 800 1400 1400 2000")
#   LABELS       candidates already evaluated, space-separated            (optional)
#   SCREEN_IDS   their screening job ids, colon-separated                 (optional)
#   TRAIN_JOBS   queued training job ids in chain order, colon-separated  (optional)
#   MAX_EPOCHS   training length                                          (default 2000)
#   PART_GEN     partition of the generation jobs (site.env; read by ./submit.sh)
#   SCREEN_PART, SCREEN_TIME, SBATCH_EXTRA, WANDB_RUN: as for evaluate_checkpoint.sh;
#   SBATCH_EXTRA is also applied to the full screening. WANDB_RUN
#   (ENTITY/PROJECT/RUN_ID) is needed unless hparams.yaml has logging.wandb.id.
#   FULL_SCREEN_TIME  limit of the full screening       (default SCREEN_TIME)
#   EXCLUDE_NODES     nodes to avoid, SPACE-separated (commas cannot pass through
#                     sbatch --export); added to SBATCH_EXTRA as --exclude=a,b,...
. "$CONDA_SH"; conda activate "$ENV_MAIN"
set -u   # after activation: conda's hooks read unset variables
cd "$SC2DSCG_ROOT"
: "${RUN:?set RUN}"
: "${STAGE:=windows}"
: "${WINDOWS:=0 200 200 800 800 1400 1400 2000}"
: "${LABELS:=}"
: "${SCREEN_IDS:=}"
: "${TRAIN_JOBS:=}"
: "${MAX_EPOCHS:=2000}"
: "${SCREEN_PART:=${SUN_PART:-${PART_GPU:-gpu}}}"
: "${SCREEN_TIME:=${SUN_TIME:-08:00:00}}"
: "${SBATCH_EXTRA:=}"
: "${FULL_SCREEN_TIME:=$SCREEN_TIME}"
: "${EXCLUDE_NODES:=}"
: "${WANDB_RUN:=}"
if [ -n "$EXCLUDE_NODES" ] && [[ "$SBATCH_EXTRA" != *--exclude=* ]]; then
  SBATCH_EXTRA="$SBATCH_EXTRA --exclude=$(echo $EXCLUDE_NODES | tr ' ' ',')"
fi
export PART_GEN SCREEN_PART SCREEN_TIME SBATCH_EXTRA FULL_SCREEN_TIME EXCLUDE_NODES WANDB_RUN
RUNNAME="$(basename "$RUN")"
self="scripts/checkpoint_campaign.sbatch"
pass="ALL,SC2DSCG_ROOT=$SC2DSCG_ROOT,RUN=$RUN,MAX_EPOCHS=$MAX_EPOCHS"
echo "stage=$STAGE run=$RUN windows='$WINDOWS' labels='$LABELS' screens=$SCREEN_IDS train_jobs=$TRAIN_JOBS"

if [ "$STAGE" = windows ]; then
  done_epochs=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'] + 1)" "$RUN/last.ckpt")
  echo "trained epochs: $done_epochs / $MAX_EPOCHS"
  if [ "$done_epochs" -lt "$MAX_EPOCHS" ]; then
    next="${TRAIN_JOBS%%:*}"
    [ -n "$next" ] || { echo "ERROR: training unfinished and no training job left" >&2; exit 1; }
    rest="${TRAIN_JOBS#"$next"}"; rest="${rest#:}"
    echo "training unfinished: waiting for job $next"
    ./submit.sh "$self" -t 01:00:00 --dependency="afterany:$next" \
        --export="$pass,STAGE=windows,WINDOWS=$WINDOWS,LABELS=$LABELS,SCREEN_IDS=$SCREEN_IDS,TRAIN_JOBS=$rest"
    exit 0
  fi
  # training finished: the queued follow-up jobs would only resume and exit
  [ -n "$TRAIN_JOBS" ] && scancel ${TRAIN_JOBS//:/ } && echo "cancelled finished-run follow-ups: $TRAIN_JOBS"
  set -- $WINDOWS
  while [ $# -ge 2 ]; do
    out=$(./scripts/evaluate_checkpoint.sh --run "$RUN" --window "$1" "$2" 2>&1) || { echo "$out"; exit 1; }
    echo "$out"
    lab=$(echo "$out" | sed -n 's/^label=\([^ ]*\).*/\1/p' | tail -1)
    sid=$(echo "$out" | sed -n 's/.*; screening \([0-9]*\) .*/\1/p' | tail -1)
    [ -n "$lab" ] && [ -n "$sid" ] || { echo "ERROR: window $1-$2 not submitted" >&2; exit 1; }
    LABELS="$LABELS $lab"; SCREEN_IDS="${SCREEN_IDS:+$SCREEN_IDS:}$sid"
    shift 2
  done
  ./submit.sh "$self" -t 01:00:00 --dependency="afterany:$SCREEN_IDS" \
      --export="$pass,STAGE=final,LABELS=$LABELS"
  exit 0
fi

# STAGE=final: best Stable (E_hull + Gamma), then the full-population screening
best=$(python - "$RUNNAME" $LABELS <<'PY'
import json, os, sys
run, labels = sys.argv[1], sys.argv[2:]
rows = []
for lab in labels:
    p = f"eval/runs/sun_metrics_{lab}.json"
    if not os.path.exists(p):
        print(f"missing {p}", file=sys.stderr)
        continue
    d = json.load(open(p))
    r = lambda k: d[k]["rate_of_determined_pct"]
    rows.append({"label": lab, "Stable_EhullGamma_pct": r("Stable_EhullGamma_pct"),
                 "Stable_Ehull_pct": r("Stable_Ehull_pct"), "SUN_structure_pct": r("SUN_structure_pct"),
                 "n_generated": d["n_generated"], "n_valid": d["n_valid"],
                 "valid_pct": 100.0 * d["n_valid"] / d["n_generated"],
                 "n_stability_determined": d["n_evaluated_for_stability"]})
if not rows:
    sys.exit("no candidate has results")
rows.sort(key=lambda x: -x["Stable_EhullGamma_pct"])
os.makedirs("runs/checkpoint_candidates", exist_ok=True)
json.dump({"criterion": "highest Stable_EhullGamma_pct (STAB_LIMIT subset)", "chosen": rows[0]["label"],
           "candidates": rows}, open(f"runs/checkpoint_candidates/{run}_choice.json", "w"), indent=1)
for x in rows:
    print(f"  {x['label']:45s} stable(E+G) {x['Stable_EhullGamma_pct']:6.2f}%  "
          f"E_hull {x['Stable_Ehull_pct']:6.2f}%  SUN {x['SUN_structure_pct']:6.2f}%  valid {x['valid_pct']:5.1f}%",
          file=sys.stderr)
print(rows[0]["label"])
PY
) || exit 1
echo "chosen: $best -> runs/checkpoint_candidates/${RUNNAME}_choice.json"
OUT_DIR="$SC2DSCG_ROOT/runs/$best"
[ -s "$OUT_DIR/eval_gen_${best}.pt" ] || { echo "ERROR: no merged generation for $best" >&2; exit 1; }
ln -sfn "eval_gen_${best}.pt" "$OUT_DIR/eval_gen_${best}_full.pt"   # reuse the same 10,000 structures
# GPU and CPU stages in separate jobs; with gated phonons the first GPU job only
# relaxes, which keeps it inside one wall limit
LABEL="${best}_full" OUT_DIR="$OUT_DIR" STAB_LIMIT=0 GATE_PHONONS=1 \
    GPU_PART="$SCREEN_PART" GPU_TIME="$FULL_SCREEN_TIME" SBATCH_EXTRA="$SBATCH_EXTRA" \
    ./scripts/submit_screening.sh || exit 1
echo "full screening of $best submitted -> eval/runs/sun_metrics_${best}_full.json"
