"""Export the S.U.N. structures of a generation run as CIF files.

S.U.N. = **S**table, **U**nique, **N**ovel. A generated structure qualifies when
all of the following hold (SLayerGen arXiv:2605.08262 Sec. 5 "Metrics"; the same
definition ``sun_metrics.py`` reports rates for):

  1. **Valid**      -- SLayerGen validity: every atom's nearest-neighbour
                       distance in [0.5, 7.5] A and a charge-balanced
                       composition (``common.validity``).
  2. **Stable**     -- MP2020-corrected E_hull < 0.2 eV/atom AND dynamically
                       stable at the Gamma point.
  3. **Unique**     -- not a StructureMatcher duplicate of an earlier valid
                       sample in the same run.
  4. **Novel**      -- not a StructureMatcher match of any training structure.

This script recomputes 1/3/4 itself (they are pure and deterministic) and reads
2 from the JSON files the MLIP pipeline already produced, so it never re-runs a
relaxation or a phonon calculation.

----------------------------------------------------------------------------
Usage
----------------------------------------------------------------------------

You need three inputs, all products of the standard pipeline in ../README.md:

  --gen_pt       eval_gen_<motif>.pt   from scripts/constrained_generation.py
                                       (or scripts/generation.py)
  --hull_json    mp_hull_<label>.json  from eval/build_mp_hull.py
  --phonon_json  mlip_phonon_<label>.json from eval/mlip_phonon.py

Example:

    conda activate sc2dscg
    python eval/export_sun_cifs.py \
        --gen_pt runs/eval_gen_<label>.pt \
        --hull_json eval/runs/mp_hull_<label>.json \
        --phonon_json eval/runs/mlip_phonon_<label>.json \
        --out_dir runs/sun_cifs/<label> \
        --label <label>

Writes ``<out_dir>/<label>_<index>.cif`` (``<index>`` is the structure's index in
the original generation run, so it is traceable back to the .pt) plus a
``<out_dir>/manifest.json`` recording, per exported structure, its index,
formula, detected layer group, E_hull, phonon verdict and unique/novel flags.

``--criterion`` selects a different cut if you want a broader set than S.U.N.:
``sun_structure`` (default), ``sun_template``, ``stable`` (E_hull + phonon, no
uniqueness/novelty), or ``stable_ehull`` (E_hull only).

----------------------------------------------------------------------------
Runtime
----------------------------------------------------------------------------

Dominated by the uniqueness/novelty StructureMatcher pass (composition-bucketed,
but still O(n^2) within a formula bucket) and by loading the training set. Expect
a few minutes for a 2,000-sample run. Everything else is trivial.

Requires ``training_data/alex_2d_all80/train_ori.pt`` for the novelty check -- it is one of the
large files not tracked in git; see ../README.md "Files you must supply".
"""
import argparse
import json
import os
import sys

# Resolve user-supplied paths against the ORIGINAL working directory: importing
# `common` below pulls in sc2dscg.common.utils, which chdir()s into PROJECT_ROOT.
_ORIG_CWD = os.getcwd()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common as C  # noqa: E402
import flags as FL  # noqa: E402
from tier1_5_metrics import (  # noqa: E402
    apply_geometry_filter,
    evaluate_generated,
    uniqueness_novelty_structure,
    uniqueness_novelty_template,
)

CRITERIA = ("sun_structure", "sun_template", "stable", "stable_ehull")


def _resolve(path):
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(_ORIG_CWD, path))


def _load_json(path, what, produced_by):
    if not os.path.exists(path):
        raise SystemExit(
            f"ERROR: {what} not found at\n    {path}\n"
            f"Produce it with {produced_by}, or pass the correct path explicitly.")
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(
        description="Export the S.U.N. structures of a generation run as CIF files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See the module docstring for a worked example.")
    ap.add_argument("--gen_pt", required=True,
                    help="eval_gen_<motif>.pt from scripts/{constrained_,}generation.py")
    ap.add_argument("--hull_json", required=True,
                    help="mp_hull_<label>.json from eval/build_mp_hull.py")
    ap.add_argument("--phonon_json", required=True,
                    help="mlip_phonon_<label>.json from eval/mlip_phonon.py")
    ap.add_argument("--out_dir", required=True, help="Directory to write CIFs into (created).")
    ap.add_argument("--label", required=True, help="CIF filename prefix, e.g. the motif name.")
    ap.add_argument("--criterion", choices=CRITERIA, default="sun_structure",
                    help="Which cut to export (default: sun_structure).")
    ap.add_argument("--symprec", type=float, default=0.1,
                    help="spglib tolerance for layer-group/Wyckoff detection (default: 0.1, "
                         "the value used throughout this repo's evaluation).")
    ap.add_argument("--no_geometry_filter", action="store_true",
                    help="do NOT enforce the geometry filter (close contact + single 2D "
                         "component). Off by default: the filter IS enforced, so the "
                         "counts here reproduce sun_metrics.py exactly.")
    ap.add_argument("--flags_label", default=None,
                    help="read persisted flags under this label instead of --label")
    ap.add_argument("--dry_run", action="store_true",
                    help="Report the counts but write nothing.")
    args = ap.parse_args()

    gen_pt = _resolve(args.gen_pt)
    hull_path = _resolve(args.hull_json)
    phonon_path = _resolve(args.phonon_json)
    out_dir = _resolve(args.out_dir)

    if not os.path.exists(gen_pt):
        raise SystemExit(f"ERROR: --gen_pt not found at\n    {gen_pt}")
    hull = _load_json(hull_path, "--hull_json", "eval/build_mp_hull.py")
    phonon = _load_json(phonon_path, "--phonon_json", "eval/mlip_phonon.py")

    print(f"Loading and validating {os.path.basename(gen_pt)} ...", flush=True)
    rows = evaluate_generated(gen_pt, symprec_eval=args.symprec)
    valid_indices = [i for i, r in enumerate(rows) if r.get("valid")]
    valid_rows = [rows[i] for i in valid_indices]
    print(f"  {len(valid_rows)} valid of {len(rows)} generated", flush=True)
    if not valid_rows:
        raise SystemExit("ERROR: no valid structures in this run; nothing to export.")

    # Must mirror sun_metrics.py exactly or the exported CIF count stops matching
    # the reported S.U.N. number.
    n_valid_prefilter = len(valid_rows)
    if args.no_geometry_filter:
        geom_counts = None
        print("  GEOMETRY FILTER DISABLED (--no_geometry_filter)", flush=True)
    else:
        screened, geom_counts = apply_geometry_filter(valid_rows)
        keep = {id(r) for r in screened}
        valid_indices = [i for i, r in zip(valid_indices, valid_rows) if id(r) in keep]
        valid_rows = screened
        print(f"  geometry filter: {geom_counts['n_geometry_ok']}/{n_valid_prefilter} "
              f"pass (rho>={C.K_COLLISION:.4f} and single 2D component @ "
              f"k={C.MONOLAYER_K})", flush=True)
        if not valid_rows:
            raise SystemExit("ERROR: no structures survived the geometry filter.")

    # Reuse the flags sun_metrics.py persisted, if present. Recomputing them here
    # means re-validating, re-running the geometry filter and reloading the
    # training set for uniqueness and novelty, just to find which structures to write.
    F = FL.load(args.flags_label or args.label)
    if F.get("un_structure") or F.get("un_template"):
        print(f"reusing persisted flags from {FL.path(args.flags_label or args.label)} "
              f"-- skipping the uniqueness/novelty recomputation", flush=True)
        un_struct = {"un_flags": [i in F["un_structure"] for i in valid_indices],
                     "unique_flags": [i in F["unique"] for i in valid_indices],
                     "novel_flags": [i in F["novel"] for i in valid_indices]}
        un_templ = {"un_flags": [i in F["un_template"] for i in valid_indices]}
    else:
        print("no persisted flags found; computing uniqueness/novelty "
              "(run sun_metrics.py first to avoid this)", flush=True)
        train_rows = C.load_ground_truth("train")
        un_struct = uniqueness_novelty_structure(valid_rows, train_rows)
        un_templ = uniqueness_novelty_template(valid_rows, train_rows)

    hull_by_index = {r["index"]: r for r in hull["results"]}
    phonon_by_index = {r["index"]: r for r in phonon["results"]}

    selected, n_evaluated = [], 0
    for k, orig_idx in enumerate(valid_indices):
        h = hull_by_index.get(orig_idx)
        p = phonon_by_index.get(orig_idx)
        # Same denominator as sun_metrics.py: only an E_hull verdict is
        # required. A missing phonon is expected when phonons are gated on
        # E_hull; such a structure cannot pass "stable" without one.
        if h is None:
            continue  # no E_hull result: stability undetermined
        eh_stable = h.get("stable")
        if eh_stable is None:
            continue  # relaxation did not converge
        n_evaluated += 1
        ph_stable = p is not None and p.get("dynamically_stable") is True
        stable = (eh_stable is True) and ph_stable

        keep = {
            "stable_ehull": eh_stable is True,
            "stable": stable,
            "sun_structure": stable and un_struct["un_flags"][k],
            "sun_template": stable and un_templ["un_flags"][k],
        }[args.criterion]
        if not keep:
            continue

        selected.append({
            "index": orig_idx,
            "structure": valid_rows[k]["structure"],
            "formula": valid_rows[k]["structure"].composition.reduced_formula,
            "detected_layer_group": valid_rows[k].get("detected_lg"),
            "conditioned_layer_group": valid_rows[k].get("cond_lg"),
            "e_above_hull_eV_atom": h.get("e_above_hull_eV_atom"),
            "stable_ehull": bool(eh_stable),
            "phonon_dynamically_stable": (p.get("dynamically_stable")
                                          if p is not None else None),
            "unique_structure": bool(un_struct["unique_flags"][k]),
            "novel_structure": bool(un_struct["novel_flags"][k]),
            "un_structure": bool(un_struct["un_flags"][k]),
            "un_template": bool(un_templ["un_flags"][k]),
        })

    print(f"\n{len(selected)} structures pass '{args.criterion}' "
          f"(of {n_evaluated} with a determined stability verdict, "
          f"{len(valid_rows)} valid, {len(rows)} generated)")

    if args.dry_run:
        print("--dry_run: nothing written.")
        return
    if not selected:
        print("Nothing to write.")
        return

    os.makedirs(out_dir, exist_ok=True)
    for entry in selected:
        cif_name = f"{args.label}_{entry['index']}.cif"
        entry["structure"].to(filename=os.path.join(out_dir, cif_name), fmt="cif")
        entry["cif"] = cif_name

    manifest = {
        "label": args.label,
        "criterion": args.criterion,
        "gen_pt": gen_pt,
        "hull_json": hull_path,
        "phonon_json": phonon_path,
        "symprec": args.symprec,
        "n_generated": len(rows),
        "n_valid": n_valid_prefilter,
        "geometry_filter": geom_counts,
        "n_screened": len(valid_rows),
        "n_evaluated_for_stability": n_evaluated,
        "n_exported": len(selected),
        "structures": [{k: v for k, v in e.items() if k != "structure"} for e in selected],
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Wrote {len(selected)} CIFs + manifest.json to {out_dir}")


if __name__ == "__main__":
    main()
