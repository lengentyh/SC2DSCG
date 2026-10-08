#!/bin/bash
# =============================================================================
#  prescreen.sh — run the whole MLIP prescreen for one generated set.
# =============================================================================
#
#  Everything between a generated .pt and a DFT-ready candidate list: validity,
#  the geometry filter, relaxation, the convex hull, phonons, deduplication and
#  novelty, plus the reports and CIF exports. Every Stable / S.U.N. number in
#  this repository comes from these stages, in this order.
#
#  USAGE
#     ./eval/prescreen.sh --gen_pt <file.pt> --label <name> [options]
#
#  REQUIRED INPUTS
#     --gen_pt   FILE   The generated structures, as written by
#                       scripts/constrained_generation.py or scripts/generation.py
#                       (named eval_gen_<motif>.pt). This is the only data input.
#     --label    NAME   Names every artifact this run produces, e.g. `kagome_1k`
#                       gives eval/data/valid_structures_kagome_1k.json,
#                       eval/runs/mlip_energy_kagome_1k.json, and so on. Use a
#                       fresh label for a fresh run; reusing one resumes it.
#
#  OPTIONAL INPUTS
#     --motif    NAME   Motif key (e.g. `kagome`), used only for the final
#                       C_n-retention report, looked up in
#                       eval/dft_cn_filter.py::REQUIRED_CN (an unknown key
#                       prints None). Omit to skip that report.
#     --device   cpu|cuda   Where the MLIP runs. Default cuda. Use cpu only for
#                       a tiny smoke test.
#     --workers  N      Processes for the validity + geometry stage, which is
#                       single-core per structure (the geometry filter
#                       dominates). Default 1; use more (e.g. 32) for large
#                       sets (tens of thousands of structures). Forking with
#                       torch loaded has a fixed start-up cost, so 1 is best for
#                       small sets.
#     --limit    N      Cap the stability stages (relax, hull, phonons) at the
#                       first N valid structures. Default: no cap (the whole
#                       population). `--limit 1000` is SLayerGen's protocol, used
#                       here only to compare checkpoints. It is a PREFIX slice:
#                       wrong on a file ordered by layer group.
#     --out_dir  DIR    Where S.U.N. CIFs go. Default runs/sun_cifs/<label>.
#     --no_geometry_filter
#                       Disable the close-contact + monolayer filter, which is
#                       ON by default.
#     --gate_phonons    Compute phonons ONLY for structures that passed E_hull
#                       (mlip_phonon.py --only_hull_stable). Changes NO reported
#                       number -- a structure that failed E_hull is not stable
#                       whatever its phonons do, and sun_metrics.py scores a
#                       missing phonon on an E_hull FAILURE as not-stable (an
#                       E_hull passer whose phonon failed stays undetermined) --
#                       it only skips the wasted work. Off by default here;
#                       scripts/submit_screening.sh turns it on by default.
#     --force           Re-run stages whose output already exists.
#     --stages  "N ..." Run only these stages (default: all, 1-8). Only 2 (relaxation)
#                       and 4 (phonons) use the GPU, so a GPU job can run "2 4" and
#                       CPU jobs the rest (scripts/submit_screening.sh). Stage 4 with
#                       --gate_phonons needs stage 3's output.
#
#  WHAT YOU GET
#     eval/runs/funnel_full_<label>.json   every stage as a count and a share
#                                          of everything generated
#     eval/runs/mp_hull_<label>.json       E_hull per structure
#     eval/runs/mlip_{energy,phonon}_<label>.json
#     eval/runs/relaxed_symmetry_<label>.json   post-relaxation layer group
#     eval/runs/flags_<label>.json         per-structure pass/fail flags
#     runs/sun_cifs/<label>/                S.U.N. structures, as generated
#     runs/sun_cifs_relaxed/<label>/        the same, relaxed
#
#  NOTES
#     * Two conda environments are required and this script switches between
#       them; names come from site.env (ENV_MAIN, ENV_MLIP).
#     * build_mp_hull.py queries the Materials Project, so it needs MP_API_KEY
#       (site.env), and it is the one stage that should not be run many-at-once.
#     * Stages 1-5 and 7 are skipped when their output exists, so re-running
#       resumes a partial run; 6 (funnel report) and 8 (CIF export, flags,
#       relaxed CIFs) always rerun. Use --force to override.
#     * For a set large enough that one relaxation job will not fit in a wall
#       limit, shard it: mlip_relax_energy.py and mlip_phonon.py take
#       --offset/--limit/--out_label, and merge_mlip_shards.py reassembles them.
#       This script runs them in a single process.
# =============================================================================
set -uo pipefail

R="${SC2DSCG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$R/site.env" ] && . "$R/site.env"
: "${CONDA_SH:=$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh}"
: "${ENV_MAIN:=sc2dscg}"; : "${ENV_MLIP:=sc2dscg-mlip}"
export PROJECT_ROOT="$R"; : "${HYDRA_JOBS:=$R/runs}"; export HYDRA_JOBS
: "${WANDB_MODE:=offline}"; export WANDB_MODE

GEN_PT=""; LABEL=""; MOTIF=""; DEVICE="cuda"; WORKERS=1; LIMIT=""
OUT_DIR=""; GEOM=1; FORCE=0; GATE=0; STAGES="1 2 3 4 5 6 7 8"
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) STAGES="$2"; shift 2 ;;
    --gen_pt) GEN_PT="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --motif) MOTIF="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --no_geometry_filter) GEOM=0; shift ;;
    --gate_phonons) GATE=1; shift ;;
    --force) FORCE=1; shift ;;
    # the whole leading comment block, however long it is (a fixed line range
    # spills into the code as soon as the header is edited)
    -h|--help) awk 'NR>1 {if (!/^#/) exit; print}' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done
[ -n "$GEN_PT" ] && [ -n "$LABEL" ] || { echo "ERROR: --gen_pt and --label are required (try --help)" >&2; exit 2; }
[ -f "$GEN_PT" ] || { echo "ERROR: no such file: $GEN_PT" >&2; exit 2; }
GEN_PT="$(cd "$(dirname "$GEN_PT")" && pwd)/$(basename "$GEN_PT")"
: "${OUT_DIR:=$R/runs/sun_cifs/$LABEL}"

L="$LABEL"; RUNS="$R/eval/runs"; DATA="$R/eval/data"
GEOM_FLAG=""; [ "$GEOM" -eq 0 ] && GEOM_FLAG="--no_geometry_filter"
LIM_FLAG=""; [ -n "$LIMIT" ] && LIM_FLAG="--limit $LIMIT"
GATE_FLAG=""; [ "$GATE" -eq 1 ] && GATE_FLAG="--only_hull_stable"

say()  { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
have() { [ "$FORCE" -eq 0 ] && [ -s "$1" ]; }
want() { [[ " $STAGES " == *" $1 "* ]]; }
die()  { echo "FAILED at: $*" >&2; exit 1; }
main() { conda activate "$ENV_MAIN" 2>/dev/null || die "conda activate $ENV_MAIN"; }

# Artifacts are found by label alone, and existing ones are reused (stages skipped,
# flags merged). Refuse to mix populations: the stage-1 file must come from this
# --gen_pt, and no later artifact of this label may predate it.
V="$DATA/valid_structures_$L.json"
if [ -s "$V" ]; then
  python3 -c "import json,os,sys; g=json.load(open(sys.argv[1])).get('gen_pt',''); \
sys.exit(0 if os.path.realpath(g)==os.path.realpath(sys.argv[2]) else 1)" "$V" "$GEN_PT" \
    || die "$V was made from a different file than $GEN_PT (same label, other run?): move it aside"
  for a in "$RUNS"/{mlip_energy,mp_hull,mlip_phonon,sun_metrics,relaxed_symmetry,flags,funnel_full}_"$L".json "$OUT_DIR"; do
    [ -e "$a" ] && [ "$a" -ot "$V" ] && die "$a is older than $V (left from an earlier population): move it aside"
  done
fi
mlip() { conda activate "$ENV_MLIP" 2>/dev/null || die "conda activate $ENV_MLIP"; }

# shellcheck disable=SC1090
. "$CONDA_SH" || die "sourcing $CONDA_SH"
cd "$R/eval"
echo "prescreen: label=$L  gen_pt=$GEN_PT"
echo "           geometry filter=$([ $GEOM -eq 1 ] && echo ON || echo OFF)  device=$DEVICE  workers=$WORKERS"

# 1. validity (SMACT + NN window) and the geometry filter (close contact + monolayer)
if want 1; then
say "1/8 validity + geometry filter"
if have "$DATA/valid_structures_$L.json"; then echo "  exists, skipping"; else
  main
  python export_valid_structures.py --gen_pt "$GEN_PT" --label "$L" \
      --workers "$WORKERS" $GEOM_FLAG || die "export_valid_structures.py"
fi
fi

# 2. relaxation (Orb-v3 + FIRE). Feeds both the hull and the phonons.
if want 2; then
say "2/8 MLIP relaxation"
if have "$RUNS/mlip_energy_$L.json"; then echo "  exists, skipping"; else
  mlip
  python mlip_relax_energy.py --label "$L" --device "$DEVICE" $LIM_FLAG || die "mlip_relax_energy.py"
fi
fi

# 3. convex hull, MP2020-corrected. Runs before phonons so the cheap stage
#    filters first; note `stable` also requires the relaxation to have converged.
if want 3; then
say "3/8 MP hull (E_hull)"
if have "$RUNS/mp_hull_$L.json"; then echo "  exists, skipping"; else
  mlip
  python build_mp_hull.py --label "$L" --progress_every 500 $LIM_FLAG || die "build_mp_hull.py"
fi
fi

# 4. Gamma-point phonons
if want 4; then
say "4/8 Gamma phonons"
if have "$RUNS/mlip_phonon_$L.json"; then echo "  exists, skipping"; else
  mlip
  python mlip_phonon.py --label "$L" --device "$DEVICE" $LIM_FLAG $GATE_FLAG \
      --relaxed_energy_json "$RUNS/mlip_energy_$L.json" || die "mlip_phonon.py"
fi
fi

# 5. dedup + novelty -> Stable / S.U.N., and persist the per-structure flags
if want 5; then
say "5/8 uniqueness, novelty, S.U.N."
if have "$RUNS/sun_metrics_$L.json"; then echo "  exists, skipping"; else
  main
  python sun_metrics.py --gen_pt "$GEN_PT" --label "$L" $GEOM_FLAG || die "sun_metrics.py"
fi
fi

# 6. the funnel report: every stage as a count and a share of all generated
if want 6; then
say "6/8 funnel report"
main
python funnel_full.py --gen_pt "$GEN_PT" --label "$L" $GEOM_FLAG || die "funnel_full.py"
fi

# 7. ANNOTATE-ONLY GATE: does the ML-relaxed structure keep its layer group?
#    Records the flag `layer_group_preserved` (lg_generated == lg_relaxed).
#    It DROPS NOTHING here. scripts/dft/prepare_dft_inputs.py selects on it
#    only when asked (--select sun+lg); otherwise it just tells you how much
#    of the stable yield kept its symmetry.
if want 7; then
say "7/8 post-relaxation symmetry  [annotate-only gate: ML-relaxed keeps LG]"
if have "$RUNS/relaxed_symmetry_$L.json"; then echo "  exists, skipping"; else
  main
  python relaxed_symmetry.py --label "$L" --gen_pt "$GEN_PT" || echo "  WARNING: relaxed_symmetry failed"
fi
fi

# 8. CIFs, as generated and relaxed
if want 8; then
say "8/8 S.U.N. CIFs"
main
python export_sun_cifs.py --gen_pt "$GEN_PT" --label "$L" \
    --hull_json "$RUNS/mp_hull_$L.json" --phonon_json "$RUNS/mlip_phonon_$L.json" \
    --out_dir "$OUT_DIR" $GEOM_FLAG || echo "  WARNING: as-generated CIF export failed"
mlip
python build_flags.py --label "$L" >/dev/null 2>&1 || true
python dump_relaxed_cifs.py --label "$L" --out_dir "$R/runs/sun_cifs_relaxed/$L" \
    --manifest "$OUT_DIR/manifest.json" --name_prefix "$L" \
    || echo "  WARNING: relaxed CIF export failed"

# summary
say "summary"
python - "$RUNS/funnel_full_$L.json" "$MOTIF" "$L" <<'PY'
import json, sys, os
f, motif, label = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(f))
g = d.get("n_generated") or 0
rows = [("generated","n_generated"),("valid","n_valid"),
        ("geometry filter","n_geometry_ok"),("relax converged","n_relaxation_converged"),
        ("stability determined","n_stability_determined"),
        ("E_hull < 0.2 (interim)","n_stable_ehull"),
        ("STABLE = E_hull + Gamma","n_stable_ehull_and_gamma"),
        ("S.U.N.","n_sun_structure")]
for name, k in rows:
    v = d.get(k)
    print(f"  {name:<22} {'—' if v is None else f'{v:,}'}" + (f"  ({100*v/g:.2f}% of generated)" if v is not None and g else ""))
# the annotate-only symmetry gate, reported but never subtracted
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(f)) + "/..")
    import flags as FL
    fl = FL.load(label)
    kept = len(fl.get("layer_group_preserved", []))
    # STANDARD: stable := E_hull + Gamma
    st = len(fl.get("stable_ehull_gamma", []))
    both = len(set(fl.get("layer_group_preserved", [])) & set(fl.get("stable_ehull_gamma", [])))
    if kept:
        print(f"\n  ML-relaxed keeps LG      {kept:,}"
              + (f"  ({100*kept/g:.2f}% of generated)" if g else ""))
        print(f"  stable AND keeps LG      {both:,}"
              + (f"  ({100*both/st:.1f}% of the {st:,} stable)" if st else ""))
        print("  (annotate-only: this gate drops nothing and does not change the DFT set)")
except Exception:
    pass
if motif:
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(f)) + "/..")
        import dft_cn_filter as CF
        print(f"\n  targeted C_n for '{motif}': {CF.REQUIRED_CN.get(motif)}"
              f"  (post-DFT filter, eval/dft_cn_filter.py)")
    except Exception:
        pass
PY
echo
echo "prescreen complete for label '$L'."
echo "  funnel : eval/runs/funnel_full_$L.json"
echo "  CIFs   : $OUT_DIR  and  $R/runs/sun_cifs_relaxed/$L"
echo "  next   : DFT confirmation -- see scripts/dft/FILTERING.md (stages 5-11)"
else
  echo
  echo "prescreen stages '$STAGES' done for label '$L'."
fi
