#!/bin/bash
# Generate the standard layer-group figure set for every label matching a prefix.
#
# Motif-agnostic: labels are DISCOVERED from eval/runs/mp_hull_<prefix>*.json, so
# adding a motif needs no edit here. Each figure is skipped if it already exists,
# and skipped (not failed) when its inputs are not ready, so this can be re-run
# or left polling while a campaign finishes. Labels follow the constrained
# campaign's naming <PREFIX>_<motif> (scripts/constrained_campaign.sbatch,
# default prefix t10k).
#
#   ./eval/make_lg_figures.sh                          # every t10k_* label
#   ./eval/make_lg_figures.sh --prefix <prefix>_        # another campaign prefix
#   ./eval/make_lg_figures.sh --labels <label>          # just one
#   ./eval/make_lg_figures.sh --wait 480                # poll up to 480 cycles
#
# Figures per label, into --out_dir (default runs/figs):
#   <label>_sun.png              training vs S.U.N., by generated layer group
# The standard set records EVERY statistic by the layer group a structure
# measurably has AS GENERATED. A relaxed-binned figure is available on demand
# (--by relaxed) but is deliberately NOT in this set: mixing two recording
# conventions in one set makes the same layer group read differently between
# figures, which is a reliable source of confusion rather than insight.
#   <label>_sun_lg_kept.png      training vs S.U.N. vs S.U.N. that kept its LG
#   <label>_stable.png           training vs stable (E_hull + Gamma)
# Each with a .txt holding the numeric table. Without relaxed_symmetry_<label>.json
# the figures are binned by the conditioned group and named <...>_by_conditioned.
set -u
R="${SC2DSCG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$R/site.env" ] && . "$R/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
export PROJECT_ROOT="$R"; : "${HYDRA_JOBS:=$R/runs}"; export HYDRA_JOBS

PREFIX=t10k_; OUT="$R/runs/figs"; LABELS=""; WAIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)  PREFIX="$2"; shift 2 ;;
    --labels)  shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do LABELS="$LABELS $1"; shift; done ;;
    --out_dir) OUT="$2"; shift 2 ;;
    --wait)    WAIT="$2"; shift 2 ;;
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# shellcheck disable=SC1090
. "$CONDA_SH"; conda activate "$ENV_MAIN"
cd "$R"; mkdir -p "$OUT"
log() { echo "[figs $(date +%H:%M:%S)] $*"; }

discover() {
  if [ -n "$LABELS" ]; then echo $LABELS; return; fi
  ls "$R"/eval/runs/mp_hull_${PREFIX}*.json 2>/dev/null \
    | sed "s|.*/mp_hull_||; s|\.json$||" | sort -u
}

plot() {  # plot <out_basename> <title> <args...>
  local base="$1" title="$2"; shift 2
  [ -s "$OUT/$base.png" ] && return 0
  if python eval/plot_lg_distribution.py --out "$OUT/$base.png" --table \
        --title "$title" "$@" > "$OUT/$base.txt" 2>&1; then
    log "wrote $base.png"
  else
    rm -f "$OUT/$base.png"
    return 1
  fi
}

for _ in $(seq 0 "$WAIT"); do
  pending=0
  for L in $(discover); do
    M="${L#$PREFIX}"
    # `generated` -- the group a structure MEASURABLY HAS as generated -- is the
    # honest x-axis, because conditioning only sets a LOWER BOUND on symmetry and
    # can come out higher than requested. It needs
    # relaxed_symmetry_<label>.json; without that, fall back to `conditioned` and
    # SAY SO in the filename, so a figure's basis is never ambiguous.
    if [ -s "$R/eval/runs/relaxed_symmetry_${L}.json" ]; then BY=generated; SFX=""
    else BY=conditioned; SFX="_by_conditioned"; fi

    # --training_scope generation: the training bar is shown ONLY for layer
    # groups that were conditioned on. Under --by generated the axis also holds
    # groups the model produced but was never asked for, where a training share is not a like-for-like comparison.
    plot "${L}_sun${SFX}" "$M: training vs S.U.N." \
      --label "$L" --series training sun --by "$BY" \
      --training_scope generation --enrichment || pending=1
    plot "${L}_stable${SFX}" "$M: training vs stable (E\$_{hull}\$+Γ)" \
      --label "$L" --series training stable --by "$BY" \
      --training_scope generation --enrichment || pending=1
    plot "${L}_sun_lg_kept${SFX}" "$M: training vs S.U.N. vs S.U.N. that kept its layer group" \
      --label "$L" --series training sun sun_lg_kept --by "$BY" \
      --training_scope generation --denominator sun \
      --only_nonzero sun || pending=1
  done
  if [ "$pending" -eq 0 ]; then
    log "all figures present -- checking invariants"
    for L in $(discover); do
      python "$R/eval/check_lg_figures.py" --label "$L" --figs "$OUT" \
        2>&1 | sed 's/^/    /' || log "INVARIANT FAILURE for $L -- see above"
    done
    break
  fi
  [ "$WAIT" -eq 0 ] && { log "some inputs not ready yet (re-run later, or use --wait N)"; break; }
  sleep 300
done
ls -la "$OUT"/*.png 2>/dev/null | awk '{printf "  %s\n",$9}'
