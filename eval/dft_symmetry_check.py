"""Compare the symmetry of each structure BEFORE and AFTER the DFT relaxation --
the post-DFT symmetry check, run after the duplicate check and before the
targeted C_n filter (eval/dft_cn_filter.py).

WHAT IT ANSWERS
    "Did relaxation change the symmetry I generated?" Each record from
    extract_dft_results.py carries both the submitted geometry
    (`initial_structure`) and the relaxed one (`structure`), so the comparison
    needs no extra input. TWO descriptors are measured on each side:

    LAYER GROUP (1-80) -- the primary answer, because these are 2D materials.
    Detected with spglib via sc2dscg.common.layer_symmetry.standardized_layergroup,
    the detection the pre-DFT stage (eval/relaxed_symmetry.py) also runs, through
    get_layergroup_symmetry_info, so pre- and post-DFT symmetry numbers are
    directly comparable. Classified as:

      preserved  same layer group
      increased  different group with MORE point operations than before
      lowered    different group with FEWER point operations
      changed    different group, same number of point operations (sideways move)
      unknown    one side could not be analysed

    Layer-group NUMBERS are not ordered by symmetry -- 77 is not "more" than
    70 -- so the direction is decided by the group ORDER (the number of
    distinct point operations; centring vectors are not counted). This is why
    increased /
    lowered are reported here even though the numbering carries no hierarchy.

    AN INCREASE IS A RESULT, NOT A FAILURE. Relaxing into a more symmetric
    cell than the one generated means the generated structure was a slightly
    distorted version of something real, and DFT found the real thing. Those
    records are kept even under --drop_lg_changed, and the CIF exporter
    (eval/dft_survivors_to_cif.py) files them under a `symmetry_increased/`
    subdirectory with the transition in the filename so they are easy to
    inspect as a group.

    SPACE GROUP -- kept as a secondary, reference-only descriptor. It is the 3D
    group of the vacuum-padded slab, hence a proxy; it is reported because it
    is what the C_n stage operates on and because raised/lowered IS defined for
    it via subgroup order:

      preserved  same space-group number
      raised     relaxed number > initial   (relaxation found a MORE symmetric cell)
      lowered    relaxed number < initial   (a distortion was energetically favoured)
      unknown    one side could not be analysed, or no initial_structure stored

    A record can be space-group "preserved" yet lack a proper C_n rotation --
    e.g. P-4m2 (#115) on both sides has an improper S_4 (det = -1), never a
    C_4 -- which is why stage 10b tests rotations explicitly rather than
    trusting this verdict.

WHY THE DEFAULT IS TO ANNOTATE, NOT TO DROP
    Symmetry lowering under relaxation is usually real physics, not an error --
    Jahn-Teller and Peierls distortions are exactly this. Discarding those
    would throw away the interesting cases. So by default every record is kept
    and labelled; pass --drop_lg_changed to keep only records whose LAYER GROUP
    survived or improved (`preserved` + `increased` -- the 2D-appropriate
    filter), or --drop_changed / --drop_lowered to filter on the space group
    instead.

    NOTE ON WHAT THIS IS *NOT*: the layer group measured here is the one the
    submitted geometry actually has, not the one the sample was CONDITIONED on
    at generation time. Those usually agree but need not. DFT records carry no
    conditioning metadata; eval/dft_lg_join.py maps each record back to its
    generated index through the DFT input set. The pre-DFT equivalent is
    scripts/validate_gen_2d.py, which does check the cell against its
    conditioned layer group's crystal system.

IN / OUT
    Reads  dft_results_<label>_monolayer_dedup.json.gz
    Writes ..._symm.json.gz, same shape, so the C_n stage reads it unchanged.

        python dft_symmetry_check.py --input data/dft_results_<dft_label>_monolayer_dedup.json.gz

Run under `sc2dscg-mlip` (pymatgen + spglib + torch, which
sc2dscg.common.layer_symmetry imports; no network).
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# The layer-group detector lives in the repo's own `sc2dscg` package, which is
# not installed -- eval/common.py puts the repo root on sys.path for exactly
# this reason. Do the same here so these scripts work from any cwd, without
# importing common.py (which drags in hydra and the main environment's stack).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _layer_group(struct_dict, symprec):
    """(layer group number 1-80, order of that group) or (None, None).

    These are 2D materials, so the LAYER group is the meaningful descriptor;
    the 3D space group of a vacuum-padded slab is only a proxy. Uses the same
    spglib layer-group path as the pre-DFT stage (eval/relaxed_symmetry.py via
    common.detect_layer_group_and_template), imported straight from
    sc2dscg.common.layer_symmetry so this module does not pull in common.py's
    hydra dependency chain.

    The ORDER (number of distinct point operations, centring not counted) is what
    makes "the symmetry went up" a decidable statement -- see the verdict
    discussion in the module docstring.
    """
    if struct_dict is None:
        return None, None
    try:
        from sc2dscg.common.layer_symmetry import standardized_layergroup
        d = standardized_layergroup(Structure.from_dict(struct_dict), symprec)
        # Count DISTINCT rotations (the point-group order). A centred cell
        # (c-groups, e.g. LG 26 cmm2) lists every rotation once per centring
        # vector, which would make p4 -> cmm2 (4 -> mm2, a sideways move)
        # read as an "increase" 4 -> 8.
        rots = {tuple(map(int, r.ravel())) for r in d["rotations"]}
        return int(d["number"]), len(rots)
    except Exception as exc:  # noqa: BLE001
        # A genuinely undetectable cell is 'unknown'; an ImportError is a
        # broken setup that would silently mark EVERY record unknown.
        if isinstance(exc, ImportError):
            raise
        return None, None


def _lg_verdict(lg0, ord0, lg1, ord1):
    """Classify an initial -> relaxed layer-group change.

        preserved  same layer group
        increased  different group, but MORE symmetry operations than before
        lowered    different group, FEWER operations (a distortion won)
        changed    different group, same number of operations -- neither
                   contains the other, so it is a sideways move, not a
                   hierarchy step
        unknown    either side undetectable

    Layer-group NUMBERS are not ordered by symmetry, so comparing 70 vs 77
    tells you nothing. The group ORDER does: the count of distinct point
    operations (centring vectors not counted, so p4 -> cmm2 is 4 -> 4,
    'changed'). A larger order does not by itself prove a supergroup.
    """
    if lg0 is None or lg1 is None:
        return "unknown"
    if lg0 == lg1:
        return "preserved"
    if ord0 is None or ord1 is None:
        return "changed"
    if ord1 > ord0:
        return "increased"
    if ord1 < ord0:
        return "lowered"
    return "changed"


def _symmetry(struct_dict, symprec, angle_tolerance):
    """(number, symbol) for a structure dict, or (None, None) if undetectable."""
    if struct_dict is None:
        return None, None
    try:
        spga = SpacegroupAnalyzer(Structure.from_dict(struct_dict),
                                  symprec=symprec, angle_tolerance=angle_tolerance)
        return int(spga.get_space_group_number()), str(spga.get_space_group_symbol())
    except Exception:  # noqa: BLE001 -- an unanalysable cell is 'unknown', not a crash
        return None, None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="dft_results_*.json.gz")
    ap.add_argument("--symprec", type=float, default=0.1,
                    help="SpacegroupAnalyzer symprec (default: 0.1, matching "
                         "scripts/compute_metrics.py's post-generation analysis)")
    ap.add_argument("--angle_tolerance", type=float, default=5.0)
    ap.add_argument(
        "--drop_lg_changed", action="store_true",
        help="drop records whose LAYER GROUP changed under relaxation, keeping "
             "`preserved` and `increased` (an increase is a more symmetric "
             "cell, not a failure). The 2D-appropriate filter; mutually "
             "exclusive with --drop_changed/--drop_lowered, which act on the "
             "space group")
    ap.add_argument("--drop_changed", action="store_true",
                    help="keep only records whose space group is unchanged")
    ap.add_argument("--drop_lowered", action="store_true",
                    help="keep 'preserved' and 'raised', drop 'lowered'")
    ap.add_argument("--out", default=None, help="output path (default: <input>_symm.json.gz)")
    ap.add_argument("--progress_every", type=int, default=25)
    args = ap.parse_args()

    if sum(map(bool, (args.drop_changed, args.drop_lowered, args.drop_lg_changed))) > 1:
        ap.error("--drop_changed, --drop_lowered and --drop_lg_changed are mutually "
                 "exclusive -- pick the one descriptor you want to filter on")
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"{args.input} not found -- see scripts/dft/FILTERING.md stages 7-10.")

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["results"]
    print(f"Read {len(rows)} DFT records from {args.input}", flush=True)
    print(f"SpacegroupAnalyzer(symprec={args.symprec}, angle_tolerance={args.angle_tolerance})",
          flush=True)

    kept, verdicts, lg_verdicts = [], Counter(), Counter()
    for i, r in enumerate(rows, 1):
        n0, s0 = _symmetry(r.get("initial_structure"), args.symprec, args.angle_tolerance)
        n1, s1 = _symmetry(r.get("structure"), args.symprec, args.angle_tolerance)
        if n0 is None or n1 is None:
            verdict = "unknown"
        elif n1 == n0:
            verdict = "preserved"
        elif n1 > n0:
            verdict = "raised"
        else:
            verdict = "lowered"
        verdicts[verdict] += 1

        # LAYER group -- the descriptor that actually applies to a 2D material.
        lg0, ord0 = _layer_group(r.get("initial_structure"), args.symprec)
        lg1, ord1 = _layer_group(r.get("structure"), args.symprec)
        lg_verdict = _lg_verdict(lg0, ord0, lg1, ord1)
        lg_verdicts[lg_verdict] += 1

        r["symmetry"] = {"symprec": args.symprec, "angle_tolerance": args.angle_tolerance,
                         "initial_number": n0, "initial_symbol": s0,
                         "relaxed_number": n1, "relaxed_symbol": s1, "verdict": verdict,
                         "layer_group_initial": lg0, "layer_group_relaxed": lg1,
                         "layer_group_order_initial": ord0,
                         "layer_group_order_relaxed": ord1,
                         "layer_group_verdict": lg_verdict}
        if args.drop_lg_changed:
            # An increase is not a failure to preserve symmetry -- it is a MORE
            # symmetric cell than the one generated -- so it is kept here too.
            keep = lg_verdict in ("preserved", "increased")
        elif args.drop_changed:
            keep = verdict == "preserved"
        elif args.drop_lowered:
            keep = verdict in ("preserved", "raised")
        else:
            keep = True
        if keep:
            kept.append(r)
        if args.progress_every and i % args.progress_every == 0:
            print(f"  {i}/{len(rows)} analysed", flush=True)

    out_path = args.out or (args.input[:-len(".json.gz")] + "_symm.json.gz"
                            if args.input.endswith(".json.gz") else args.input + "_symm.json.gz")
    payload["results"] = kept
    payload["symmetry_check"] = {
        "symprec": args.symprec, "angle_tolerance": args.angle_tolerance,
        "drop_changed": bool(args.drop_changed), "drop_lowered": bool(args.drop_lowered),
        "n_in": len(rows), "verdicts": dict(verdicts),
        "layer_group_verdicts": dict(lg_verdicts),
        "drop_lg_changed": bool(args.drop_lg_changed),
        "n_written": len(kept),
        "source": os.path.abspath(args.input),
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)

    print("\nrelaxation effect on LAYER group (the 2D descriptor):")
    for v in ("preserved", "increased", "lowered", "changed", "unknown"):
        if lg_verdicts[v]:
            print(f"  {v:<10} {lg_verdicts[v]}")
    print("\nrelaxation effect on space group (3D proxy, for reference):")
    for v in ("preserved", "raised", "lowered", "unknown"):
        if verdicts[v]:
            print(f"  {v:<10} {verdicts[v]}")
    dropping = args.drop_changed or args.drop_lowered or args.drop_lg_changed
    print(f"written: {len(kept)}" + ("" if dropping else "  (annotate-only; nothing dropped)"))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
