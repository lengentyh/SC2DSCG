"""Detect the layer group of the RELAXED structures.

`detect_layer_group_and_template` in tier1_5_metrics.evaluate_generated runs on
the GENERATED structure, so the per-LG funnels and JSD_G describe structures
BEFORE relaxation, while E_hull and the phonons describe them AFTER. This stage
measures the layer group after relaxation, which the layer-group-preserved flag
and the figures use.

This runs as its own stage rather than inside mlip_relax_energy.py because the
layer-group machinery (imported through common.py) needs hydra and
torch_geometric, which the MLIP environment does not have. It reads `relaxed_structure_cif`, which relaxation already stores, so no
GPU work is repeated.

Also records whether the relaxed layer group is CHIRAL -- a layer group is chiral
iff every point operation is a proper rotation (det = +1). Note p1 is chiral by
that definition while having no symmetry at all, so read `lg_relaxed` alongside it.

    python relaxed_symmetry.py --label <label> --gen_pt <...>.pt
"""
import argparse
import json
import os

import numpy as np
import torch
from pymatgen.core import Structure

import common as C
import flags as FL

_TAB = None


def chiral(lg):
    global _TAB
    if _TAB is None:
        _TAB = torch.load(os.path.join(C.ROOT, "training_data", "lg_wyckoff_tables.pt"),
                          weights_only=False)
    if lg not in _TAB:
        return None
    return all(round(float(np.linalg.det(np.array(r)))) == 1
               for r in _TAB[lg]["rotations"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--gen_pt", required=True, help="for the pre-relaxation layer group")
    ap.add_argument("--symprec", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only_flag", default=None,
                    help="restrict to structures carrying this flag, e.g. "
                         "stable_ehull. Two spglib layer-group detections per "
                         "structure take ~40 ms each, so this is much faster on "
                         "a small subset. Use it when only that subset is wanted; omit it "
                         "for the population-wide preservation rate.")
    args = ap.parse_args()

    with open(os.path.join(C.EVAL_RUNS, f"mlip_energy_{args.label}.json")) as f:
        energy = json.load(f)
    crys, _ = C.load_generated_pt(args.gen_pt)

    recs, preserved, to_excluded = [], [], []
    rows = energy["results"][:args.limit] if args.limit else energy["results"]
    if args.only_flag:
        sel = set(FL.load(args.label).get(args.only_flag, []))
        if not sel:
            raise SystemExit(f"no '{args.only_flag}' flags for {args.label}")
        before = len(rows)
        rows = [r for r in rows if r.get("index") in sel]
        print(f"--only_flag {args.only_flag}: {len(rows)} of {before} structures")
    for r in rows:
        cif = r.get("relaxed_structure_cif")
        if not cif:
            continue
        i = r["index"]
        gen = C.crystal_dict_to_structure(crys[i]) if i < len(crys) else None
        lg_gen = (C.detect_layer_group_and_template(gen, symprec=args.symprec)[0]
                  if gen is not None else None)
        try:
            lg_rel = C.detect_layer_group_and_template(
                Structure.from_str(cif, fmt="cif"), symprec=args.symprec)[0]
        except Exception:
            lg_rel = None
        keep = (lg_gen is not None and lg_gen == lg_rel)
        if keep:
            preserved.append(i)
        excluded = lg_rel in C.EXCLUDED_LGS
        if excluded:
            to_excluded.append(i)
        recs.append({"index": i, "lg_generated": lg_gen, "lg_relaxed": lg_rel,
                     "layer_group_preserved": keep,
                     "lg_relaxed_excluded": excluded,
                     "lg_relaxed_is_chiral": chiral(lg_rel) if lg_rel else None})

    from collections import Counter
    trans = Counter((r["lg_generated"], r["lg_relaxed"]) for r in recs)
    summary = {
        "label": args.label, "symprec": args.symprec,
        # Which population this covers. When set, layer_group_preserved exists
        # ONLY for structures carrying that flag, so a population-wide rate
        # cannot be computed from this file and `lg_kept` is not meaningful.
        "only_flag": args.only_flag,
        "n": len(recs),
        "n_layer_group_preserved": len(preserved),
        "n_collapsed_to_p1": sum(1 for r in recs if r["lg_relaxed"] == 1),
        # kept and labelled, not dropped: relaxed into a group excluded from generation
        # and evaluation (common.EXCLUDED_LGS; p1 is one of them)
        "n_relaxed_to_excluded_lg": len(to_excluded),
        "note": ("lg_generated is what every other metric in this project reports; "
                 "lg_relaxed is what the structure actually is when its E_hull and "
                 "phonons are computed. p1 counts as chiral by the det=+1 test while "
                 "having no symmetry at all -- read lg_relaxed alongside."),
        "transitions": {f"{a}->{b}": n for (a, b), n in trans.most_common()},
        "results": recs,
    }
    out = os.path.join(C.EVAL_RUNS, f"relaxed_symmetry_{args.label}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    FL.update(args.label, {"layer_group_preserved": preserved, "relaxed_to_excluded_lg": to_excluded})
    print(f"{args.label}: {len(recs)} relaxed structures, "
          f"{len(preserved)} keep their layer group, "
          f"{summary['n_collapsed_to_p1']} collapse to p1, "
          f"{summary['n_relaxed_to_excluded_lg']} relax into an excluded layer group (kept, labelled)")
    print(f"  top transitions: {list(summary['transitions'].items())[:6]}")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
