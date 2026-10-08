#!/bin/bash
# The per-layer-group bar figure: training / S.U.N. / S.U.N.+LG (ML) /
# S.U.N.+LG (DFT), plus a fifth bar, S.U.N.+LG raised (DFT), when a DFT
# relaxation raised a layer group; per compatible layer group, each as a
# percentage of its own full population.
#
#   ./eval/make_lg_bars.sh <label> [<label> ...]
#   ./eval/make_lg_bars.sh --out_dir DIR <label> # output directory (default
#                                                # $OUT_DIR, else eval/figures)
#   ./eval/make_lg_bars.sh --no_raised <label>   # skip the 5th (raised) bar
#   ./eval/make_lg_bars.sh --pow <label>         # power-compressed axis
#   ./eval/make_lg_bars.sh --break <label>       # broken axis with a "≈"
#   ./eval/make_lg_bars.sh --log <label>         # log y
#   ./eval/make_lg_bars.sh --linear <label>      # plain linear y (default)
#
# <label> is a constrained-generation label: scripts/constrained_campaign.sbatch
# names them <PREFIX>_<motif> (e.g. t10k_cuprate) and the prescreen writes its
# artifacts under that label. Needs runs/eval_gen_<label>.pt and the label's
# eval/runs/ artifacts. Sources site.env when present and activates $ENV_MAIN
# (needs torch).
#
# Motif-agnostic: everything comes from <label>, and the layer groups are the
# label's own conditioning set (--layer_groups conditioned), so a new motif
# needs no edit here.
#
# THE DFT SERIES IS OPTIONAL and is included only when
# eval/runs/dft_lg_<label>.json exists. Produce it first with:
#     python eval/dft_lg_join.py --motif <DFT tag, e.g. lieb_au> --dft_label <extract label>
# A label with no DFT results yet gets a three-bar figure and a note, rather
# than an all-zero bar that would read as "DFT destroyed every structure".
#
# DENOMINATORS:
#   training            share of the training structures that sit in the motif's
#                       COMPATIBLE layer groups (not of all training data), so
#                       the series sums to 100%.
#   S.U.N.              share of ALL S.U.N. structures for that label; sums to 100%.
#   S.U.N.+LG raised    same denominator; the DFT outcome where relaxation
#                       found a SUPERGROUP. Only appears when it happened.
#   S.U.N.+LG (ML/DFT)  also share of ALL S.U.N. -- NOT of themselves, which
#                       makes them readable as survival rates per layer group.
# The two `+LG` series therefore sum to less than 100% by construction; that
# shortfall IS the attrition being shown.
#
# For "% of all training data" and "% of all generated" instead, swap
# --denominator sun for --absolute (see plot_lg_distribution.py --help).
#
# Y TOP is the nearest round number above the tallest bar (--ytight), and
# --legend_loc auto puts the legend over the half with the shorter bars.
#
# SUB-1% BARS get a minimum drawn height (--min_bar 0.01, i.e. 1% of the axis)
# so each one shows a stub in its series colour and a reader can tell which
# series a small number belongs to. THE STUB IS A PRESENCE MARKER, NOT A
# LENGTH. Every printed value stays exact, and an exact zero never gets a stub,
# so a stub always means "small but nonzero".
#
# THE Y AXIS is plain LINEAR with evenly spaced ticks; very small bars are
# hairlines, but every bar carries its number. Alternatives:
#   --pow    power-compressed single axis (--ypow 0.5); unequal tick spacing
#   --break  two linear panels with a gap and a "≈" marker
#   --log    log y; cannot show exact zeros
set -u
R="${SC2DSCG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$R/site.env" ] && . "$R/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"
PY="${PYTHON:-python}"
OUT="${OUT_DIR:-$R/eval/figures}"
YSCALE=""
NO_RAISED=0

ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no_raised) NO_RAISED=1; shift ;;
    --linear) YSCALE=""; shift ;;
    --pow)    YSCALE="--ypow 0.5"; shift ;;
    --log)    YSCALE="--logy"; shift ;;
    --break)  YSCALE="--break_axis"; shift ;;
    --out_dir) OUT="$2"; shift 2 ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[ ${#ARGS[@]} -gt 0 ] || { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 1; }

# shellcheck disable=SC1090
. "$CONDA_SH"; conda activate "$ENV_MAIN"

mkdir -p "$OUT"
for L in "${ARGS[@]}"; do
  GEN="$R/runs/eval_gen_${L}.pt"
  DFT="$R/eval/runs/dft_lg_${L}.json"
  [ -f "$GEN" ] || { echo "SKIP $L: no $GEN"; continue; }

  SERIES=(training sun sun_lg_kept)
  NAMES=(training "S.U.N." "S.U.N.+LG (ML)")
  EXTRA=()
  if [ -f "$DFT" ]; then
    SERIES+=(dft_lg_kept); NAMES+=("S.U.N.+LG (DFT)")
    EXTRA+=(--dft_symmetry "$DFT")
    # A DFT relaxation has three outcomes, not two: kept, LOST, or RAISED to a
    # supergroup. A raised structure is not "keeps LG", so it gets its own bar rather than being folded in or
    # silently dropped -- add the series only when such a record exists.
    if [ "$NO_RAISED" = "0" ] && grep -q '"increased"' "$DFT"; then
      SERIES+=(dft_lg_raised); NAMES+=("S.U.N.+LG raised (DFT)")
      echo "note: $L has DFT structures that RAISED their layer group; adding a 5th bar."
    elif [ "$NO_RAISED" = "1" ]; then
      echo "note: --no_raised given; the raised-layer-group structures of $L are"
      echo "      NOT drawn. Report them in the caption instead."
    fi
  else
    echo "note: $L has no $DFT -- plotting three bars, no DFT series."
    echo "      make it with: $PY eval/dft_lg_join.py --motif <DFT tag> --dft_label <label>"
  fi

  echo "=== $L ==="
  "$PY" "$R/eval/plot_lg_distribution.py" \
    --label "$L" --gen_pt "$GEN" \
    --series "${SERIES[@]}" --by conditioned --layer_groups conditioned \
    --denominator sun --legend_names "${NAMES[@]}" "${EXTRA[@]}" \
    --title "" --ylabel "" --ytick_percent --xlabel "Compatible layer group" \
    --labels all --value_precision sig2 --smart_labels --counts \
    --ytight --legend_loc auto --min_bar 0.01 $YSCALE --table \
    --out "$OUT/lg_bars_${L}.png" >"$OUT/.lg_bars_${L}.txt.tmp" 2>&1
  rc=$?
  cat "$OUT/.lg_bars_${L}.txt.tmp"
  if [ $rc -eq 0 ]; then
    mv -f "$OUT/.lg_bars_${L}.txt.tmp" "$OUT/lg_bars_${L}.txt"
  else
    # Do NOT leave the error text sitting in a .txt named like a data table.
    rm -f "$OUT/.lg_bars_${L}.txt.tmp"
    echo "FAILED for $L -- see the message above; $OUT/lg_bars_${L}.txt left untouched." >&2
  fi
done
