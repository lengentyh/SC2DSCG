#!/usr/bin/env bash
# Post-DFT screening, end to end -- stages 7b through 11 of scripts/dft/FILTERING.md.
#
# Takes the file extract_dft_results.py produced and gives you the surviving
# structures as CIFs, in paired unrelaxed/DFT-relaxed form.
#
#   ./eval/run_post_dft.sh <tag>:<dft_label> [<tag>:<dft_label> ...]
#   e.g. ./eval/run_post_dft.sh --input-set saved_data_for_DFT/saved_data_before_DFT_<input_set> \
#            cuprate:<dft_label_cuprate> kagome:<dft_label_kagome>
#
# Options:
#   --input-set DIR   the saved_data_before_DFT_* set that was submitted
#   --skip-verify     do not verify the submitted geometry (stage 7b)
#
# The DFT input set is OPTIONAL. Without it you still get stages 8, 9, 10b and
# every *_relaxed.cif; you lose only the unrelaxed-vs-relaxed comparison --
# stage 10's verdicts become unverified and *_initial.cif is not written.
#
# Each argument is <tag>:<dft_label>, where <dft_label> is what you passed to
# extract_dft_results.py --label, so it reads eval/data/dft_results_<dft_label>.json.gz,
# and <tag> is the motif tag used in the DFT job names (cuprate, lieb_au, lieb_ag, kagome).
# The motif selects the targeted C_n (see REQUIRED_CN in eval/dft_cn_filter.py);
# any motif in that table works, so a new motif needs no change here.
#
# Stages, and why each one is where it is:
#   7b  verify/repair the submitted geometry  -- MUST precede anything that
#       compares initial vs relaxed, which is stages 10 and 11
#   8   still a single monolayer after relaxation
#   9   deduplicate (a DFT relaxation can pull two samples onto one material)
#   10  layer-group comparison, annotate-only
#   10b targeted C_n, drops
#   11  export survivors to CIF, both geometries
#
# Env: $ENV_MLIP (pymatgen + spglib + ase; torch for the layer-group detector
# in sc2dscg.common.layer_symmetry). No network.
set -euo pipefail

if [ $# -eq 0 ]; then
    sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
SELF="$ROOT/eval/$(basename "${BASH_SOURCE[0]}")"
cd "$ROOT/eval"
[ -f "$ROOT/site.env" ] && . "$ROOT/site.env"
CIF_ROOT="${CIF_ROOT:-$ROOT/runs/dft_cifs}"
clean() { grep -v "DeprecationWarning\|std = (np.array" || true; }

SKIP_VERIFY=0
INPUT_SET=""
SPECS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-verify) SKIP_VERIFY=1; shift ;;
        --input-set)   INPUT_SET="$2"; shift 2
                       case "$INPUT_SET" in /*) ;; *) INPUT_SET="$CALLER_PWD/$INPUT_SET" ;; esac ;;
        -h|--help)     sed -n '2,35p' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)            echo "unknown option $1" >&2; exit 1 ;;
        *)             SPECS+=("$1"); shift ;;
    esac
done
[ ${#SPECS[@]} -gt 0 ] || { echo "give at least one <motif>:<label>" >&2; exit 1; }
set -- "${SPECS[@]}"

RAW=()
for spec in "$@"; do
    LBL="${spec##*:}"
    RAW+=("data/dft_results_${LBL}.json.gz")
    [ -f "data/dft_results_${LBL}.json.gz" ] || {
        echo "ERROR: data/dft_results_${LBL}.json.gz not found." >&2
        echo "  Produce it on the machine running jobflow-remote:" >&2
        echo "  python scripts/dft/extract_dft_results.py --label ${LBL}" >&2
        exit 1; }
done

# Stage 7b is OPTIONAL. Stages 8, 9 and 10b never look at the submitted
# geometry, so post-DFT filtering works without the DFT input set. It is needed
# only to compare unrelaxed vs DFT-relaxed: stage 10's verdicts and the
# *_initial.cif exports. When it is unavailable we say so and carry on rather
# than blocking the whole run.
VERIFIED=0
echo "################ stage 7b: verify the submitted geometry ################"
if [ "$SKIP_VERIFY" = "1" ]; then
    echo "SKIPPED (--skip-verify)"
else
    LOG="$(mktemp)"; trap 'rm -f "$LOG"' EXIT
    # --skip_missing makes a missing input set a warning, not a failure
    python dft_repair_initial_structure.py --input "${RAW[@]}" \
        ${INPUT_SET:+--input_set "$INPUT_SET"} --skip_missing >"$LOG" 2>&1 || {
            clean <"$LOG"; echo "stage 7b FAILED -- see above" >&2; exit 1; }
    clean <"$LOG"
    # the summary line is printed only when an input set was actually found
    grep -q "^TOTAL:" "$LOG" && VERIFIED=1
fi
if [ "$VERIFIED" = "0" ]; then
    cat <<'MSG'

  Continuing WITHOUT the DFT input set.
    unaffected : stage 8 (monolayer), stage 9 (dedup), stage 10b (C_n),
                 and every *_relaxed.cif
    affected   : stage 10's verdicts compare against whatever the extraction
                 stored, and *_initial.cif exports are SKIPPED
  To get them, re-run with --input-set <saved_data_before_DFT_*>.
MSG
fi
echo

for spec in "$@"; do
    MOTIF="${spec%%:*}"; LBL="${spec##*:}"
    B="data/dft_results_${LBL}"
    echo "################ ${MOTIF} (${LBL}) ################"
    echo "--- stage 8: single monolayer ---"
    python dft_monolayer_filter.py --input "${B}.json.gz"                       | clean | tail -4
    echo "--- stage 9: deduplicate ---"
    python dft_dedup.py            --input "${B}_monolayer.json.gz"             | clean | tail -4
    echo "--- stage 10: layer-group comparison (annotate only) ---"
    python dft_symmetry_check.py   --input "${B}_monolayer_dedup.json.gz"       | clean | tail -14
    echo "--- stage 10b: targeted C_n (drops) ---"
    python dft_cn_filter.py        --input "${B}_monolayer_dedup_symm.json.gz" \
                                   --motif "${MOTIF}"                           | clean | tail -3
    if [ "$VERIFIED" = "1" ]; then
        echo "--- stage 11: CIFs, both geometries ---"
    else
        echo "--- stage 11: CIFs, relaxed only (submitted geometry unverified) ---"
    fi
    OUT="${CIF_ROOT}/${LBL}"
    rm -rf "$OUT"        # stale CIFs from a previous run would mix in: indices shift
    GEOMS=("")
    [ "$VERIFIED" = "1" ] && GEOMS+=("--initial")
    for G in "${GEOMS[@]}"; do
        # shellcheck disable=SC2086
        python dft_survivors_to_cif.py \
            --input "${B}_monolayer_dedup_symm_cn.json.gz" \
            --out_dir "$OUT" --name_prefix "${MOTIF}" $G                        | clean | tail -3
    done
    echo
done

echo "################ done ################"
echo "CIFs under ${CIF_ROOT}/<label>/"
if [ "$VERIFIED" = "1" ]; then
    echo "  <motif>_<idx>_<formula>_relaxed.cif   what VASP produced"
    echo "  <motif>_<idx>_<formula>_initial.cif   the geometry submitted (verified, stage 7b)"
    echo "  manifest_{relaxed,initial}.json       layer group, energy, convergence, provenance"
else
    echo "  <motif>_<idx>_<formula>_relaxed.cif   what VASP produced"
    echo "  manifest_relaxed.json                 layer group, energy, convergence"
    echo "  NO *_initial.cif: the submitted geometry was not verified. Re-run with"
    echo "  --input-set <saved_data_before_DFT_*> to compare unrelaxed vs relaxed."
fi
echo "  symmetry_increased/ holds any structure that relaxed into a HIGHER-symmetry"
echo "  layer group, named ..._LGincrease_<from>to<to>_..."
