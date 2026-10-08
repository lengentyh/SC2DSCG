"""Cheap geometric prescreen, run before the expensive Orb-v3/MP-hull
pipeline. Pure geometry (ASE), no MLIP or network calls -- fast enough to
run on every valid structure.

Two checks, both built on ASE covalent radii (same radii table used for
both):

1. Collision / too-close-contact: flags any atom pair (periodic minimum-
   image distance) closer than K_COLLISION * (sum of ASE covalent radii).
   K_COLLISION=0.8094, the P1 of min_bond_ratio over the real Alex2D
   TRAINING structures of the 67-group re-split (find_collision_k.py, run in full on the training
   set; it writes eval/runs/collision_k_training.json): "no real training structure
   is compressed tighter than this, so a generated structure that is gets
   flagged." A fixed k=1.0 would not discriminate: most real training
   structures fail it, since covalent-radii-sum tables are
   calibrated to a "typical" single bond and plenty of real bonds are
   naturally shorter than that sum. At the calibrated P1, only ~1% of real
   training structures are flagged by construction.
2. Single-monolayer (C2DB's own method, Larsen, Pandey, Strange & Jacobsen,
   Phys. Rev. Materials 3, 034003 (2019)): ASE's `isolate_components`
   bonding-graph dimensionality test, computed at BOTH of this project's two
   known k values for direct comparison -- C2DB's own literature value
   (1.35) and this project's own data-driven Alex2D calibration (2.342,
   derived by eval/monolayer_k_full_train/ from all training structures
   of the 67-group re-split: P99 of the per-structure minimal-connecting-k
   distribution x1.05 margin).

    python prescreen_structures.py --label <label>
"""
import argparse
import json
import os

import numpy as np
from ase.data import covalent_radii
from ase.geometry.dimensionality import isolate_components

import mlip_common as M

K_COLLISION = 0.8093977923245377  # P1 of real Alex2D training data, see module docstring
MONOLAYER_KS = {"c2db": 1.35, "alex2d": 2.342}


def min_bond_ratio(atoms):
    """min over all atom pairs (periodic MIC distance) of d_ij / (r_i^cov + r_j^cov)."""
    n = len(atoms)
    if n < 2:
        return float("inf")
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    rsum = r[:, None] + r[None, :]
    np.fill_diagonal(d, np.inf)
    return float((d / rsum).min())


def monolayer_flags(atoms):
    out = {}
    for name, k in MONOLAYER_KS.items():
        try:
            comps = isolate_components(atoms, kcutoff=k)
            out[f"single_monolayer_{name}"] = set(comps.keys()) == {"2D"} and len(comps["2D"]) == 1
        except Exception:
            out[f"single_monolayer_{name}"] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    rows = M.load_valid_structures(args.label)
    print(f"Prescreening {len(rows)} valid structures for label={args.label}", flush=True)

    results = []
    for r in rows:
        atoms = M.structure_to_atoms(r["structure"])
        atoms.pbc = [True, True, False]
        ratio = min_bond_ratio(atoms)
        rec = {
            "index": r["index"],
            "min_bond_ratio": ratio,
            "no_close_contact": bool(ratio >= K_COLLISION),
        }
        rec.update(monolayer_flags(atoms))
        for name in MONOLAYER_KS:
            rec[f"passes_prescreen_{name}"] = rec["no_close_contact"] and rec[f"single_monolayer_{name}"]
        results.append(rec)

    n = len(results)
    summary = {
        "label": args.label,
        "k_collision": K_COLLISION,
        "monolayer_ks": MONOLAYER_KS,
        "n_valid": n,
        "n_no_close_contact": sum(r["no_close_contact"] for r in results),
    }
    for name in MONOLAYER_KS:
        summary[f"n_single_monolayer_{name}"] = sum(r[f"single_monolayer_{name}"] for r in results)
        summary[f"n_passes_prescreen_{name}"] = sum(r[f"passes_prescreen_{name}"] for r in results)
    summary["results"] = results

    os.makedirs(M.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(M.EVAL_RUNS, f"prescreen_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path}")
    print({k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    main()
