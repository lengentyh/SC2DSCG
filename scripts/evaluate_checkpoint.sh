#!/bin/bash
# =============================================================================
#  evaluate_checkpoint.sh -- stability evaluation of one checkpoint candidate.
# =============================================================================
#
#  The checkpoint of a run is chosen in two steps:
#  one candidate per training window by loss (scripts/select_checkpoint.py
#  --window), then the candidates are compared on stability (this script, once
#  per candidate; the best Stable (E_hull + Gamma) wins, with validity, JSD_G
#  and S.U.N. as supporting checks). The standard windows are
#  0-200, 200-800, 800-1400, 1400-2000.
#
#      scripts/evaluate_checkpoint.sh --run runs/<run>/<run> --window 200 800
#      scripts/evaluate_checkpoint.sh --ckpt_dir checkpoints/sc2dscg_ep329 --label sc2dscg_ep329
#
#  --run/--window picks the window's candidate and assembles a checkpoint folder
#  for it (runs/checkpoint_candidates/<label>/: a copy of the .ckpt plus
#  hparams.yaml and the two scalers). Then it submits, chained with
#  --dependency=afterok:
#    1. scripts/generate_unconstrained_10k.sbatch  (10,000 structures, 4 x 2,500)
#    2. scripts/submit_screening.sh: eval/prescreen.sh with its GPU stages
#       (relaxation, phonons) and its CPU stages in separate jobs
#  Results: eval/runs/sun_metrics_<label>.json, funnel_full_<label>.json.
#
#  ENVIRONMENT OVERRIDES
#    STAB_LIMIT    structures carried into relax/phonons (default 1000, the size
#                  used to choose checkpoints/sc2dscg_ep329)
#    GATE_PHONONS  1 = phonons only for E_hull passers (default 0: one GPU job for
#                  relaxation and phonons; gating changes no reported number)
#    SCREEN_PART / SCREEN_TIME  partition and limit for the GPU screening jobs
#                  (default: SUN_PART / SUN_TIME from site.env)
#    SBATCH_EXTRA  extra sbatch arguments for the GPU jobs, e.g. a GPU type or
#                  node exclusions (default empty)
#    WANDB_RUN     ENTITY/PROJECT/RUN_ID of the training run's W&B history, passed
#                  to select_checkpoint.py as --wandb_run (needed with --run unless
#                  hparams.yaml has logging.wandb.id)
#  select_checkpoint.py reads the run's online W&B history: run this where the
#  network is reachable, for a run logged with WANDB_MODE=online.
# =============================================================================
set -eu
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R"
[ -f "$R/site.env" ] || { echo "site.env not found. Run: cp site.env.template site.env" >&2; exit 1; }
# shellcheck disable=SC1091
. "$R/site.env"

RUN="" LO="" HI="" CKPT_DIR="" LABEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run) RUN="$2"; shift 2 ;;
    --window) LO="$2"; HI="$3"; shift 3 ;;
    --ckpt_dir) CKPT_DIR="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
: "${STAB_LIMIT:=1000}"
: "${GATE_PHONONS:=0}"
: "${SCREEN_PART:=${SUN_PART:-${PART_GPU:-gpu}}}"
: "${SCREEN_TIME:=${SUN_TIME:-08:00:00}}"
: "${SBATCH_EXTRA:=}"
: "${WANDB_RUN:=}"

if [ -n "$RUN" ]; then
  [ -n "$LO" ] && [ -n "$HI" ] || { echo "--run needs --window LO HI" >&2; exit 1; }
  RUN="$(cd "$RUN" && pwd)"
  set +u; . "$CONDA_SH"; conda activate "$ENV_MAIN"; set -u   # selection reads wandb: run on a node with network
  python scripts/select_checkpoint.py "$RUN" --window "$LO" "$HI" ${WANDB_RUN:+--wandb_run "$WANDB_RUN"}
  read -r CKPT EPOCH < <(python -c "import json,sys; c=json.load(open(sys.argv[1]))['chosen']; print(c['checkpoint'], c['epoch'])" \
                                "$RUN/checkpoint_selection_w${LO}-${HI}.json")
  : "${LABEL:=$(basename "$RUN")_w${LO}-${HI}_ep${EPOCH}}"
  CKPT_DIR="$R/runs/checkpoint_candidates/$LABEL"
  mkdir -p "$CKPT_DIR"
  # a copy, not a link: the best-val epoch=N file is replaced while training goes on
  cp "$RUN/$CKPT" "$CKPT_DIR/$CKPT"
  cp "$RUN/hparams.yaml" "$RUN/lattice_scaler.pt" "$RUN/prop_scaler.pt" "$CKPT_DIR/"
elif [ -n "$CKPT_DIR" ]; then
  [ -n "$LABEL" ] || { echo "--ckpt_dir needs --label" >&2; exit 1; }
  CKPT_DIR="$(cd "$CKPT_DIR" && pwd)"
else
  echo "usage: $0 --run RUN_DIR --window LO HI [--label L] | --ckpt_dir DIR --label L" >&2; exit 1
fi

OUT_DIR="$R/runs/$LABEL"
jobid() { awk '/Submitted batch job/ {print $NF}'; }
echo "label=$LABEL  ckpt_dir=$CKPT_DIR  stability limit=$STAB_LIMIT"
# shellcheck disable=SC2086
GEN_ID=$(./submit.sh scripts/generate_unconstrained_10k.sbatch $SBATCH_EXTRA \
    --export="ALL,SC2DSCG_ROOT=$R,LABEL=$LABEL,CKPT_DIR=$CKPT_DIR,OUT_DIR=$OUT_DIR" | tee /dev/stderr | jobid)
[ -n "$GEN_ID" ] || { echo "generation job was not submitted" >&2; exit 1; }
SCR=$(LABEL="$LABEL" OUT_DIR="$OUT_DIR" STAB_LIMIT="$STAB_LIMIT" GATE_PHONONS="$GATE_PHONONS" \
      AFTER="$GEN_ID" GPU_PART="$SCREEN_PART" GPU_TIME="$SCREEN_TIME" SBATCH_EXTRA="$SBATCH_EXTRA" \
      ./scripts/submit_screening.sh) || { echo "$SCR"; exit 1; }
echo "$SCR"
SUN_ID=$(echo "$SCR" | awk '/^last / {print $2}')
echo "generation $GEN_ID (array 1-4) -> $OUT_DIR ; screening $SUN_ID (afterok:$GEN_ID)"
echo "result: eval/runs/sun_metrics_$LABEL.json, eval/runs/funnel_full_$LABEL.json"
