"""Derive a data-driven collision threshold (K_COLLISION, canonical value in
eval/common.py; prescreen_structures.py holds a standalone copy) from real
Alex2D training structures, the same percentile-based-margin methodology used
for MONOLAYER_K (eval/common.py; eval/monolayer_k_full_train/): compute, for
every training structure, min over all atom pairs (periodic MIC distance) of
d_ij / (r_i^cov + r_j^cov), then take a low percentile of that distribution
across the whole training set -- "no real training structure is ever
compressed tighter than this, so a generated structure that is should be
flagged."

A fixed k=1.0 (bond distance < literal sum of covalent radii) would not
discriminate: most real training structures fail it, since covalent-
radii-sum tables are calibrated to a "typical" single bond, and plenty of
real bonds (ionic, metallic, mismatched element pairs in the radii table)
are naturally shorter than that sum.

K_COLLISION is the P1 over the training split of the 67-group re-split
(training_data/alex_2d). load_ground_truth defaults to training_data/alex_2d_all80,
so select the re-split with EVAL_GT_ROOT. Run under `sc2dscg` from the
repository root (needs common.py's load_ground_truth, pymatgen/pyxtal/hydra):
    EVAL_GT_ROOT=training_data/alex_2d python eval/find_collision_k.py
Writes eval/runs/collision_k_training.json (k_collision = 0.8093978).
"""
import json
import os

import numpy as np
from ase.data import covalent_radii
from pymatgen.io.ase import AseAtomsAdaptor

import common as C

PERCENTILE = 1  # P1: only 1% of real training structures fall below this


def min_bond_ratio(atoms):
    n = len(atoms)
    if n < 2:
        return float("inf")
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    rsum = r[:, None] + r[None, :]
    np.fill_diagonal(d, np.inf)
    return float((d / rsum).min())


def main():
    rows = C.load_ground_truth("train")
    print(f"Computing min_bond_ratio for {len(rows)} training structures ...", flush=True)
    ratios = []
    for r in rows:
        atoms = AseAtomsAdaptor.get_atoms(r["structure"])
        atoms.pbc = [True, True, False]
        ratios.append(min_bond_ratio(atoms))
    ratios = np.array(ratios)
    ratios = ratios[np.isfinite(ratios)]

    percentiles = {p: float(np.percentile(ratios, p)) for p in [1, 5, 10, 25, 50]}
    k_collision = percentiles[PERCENTILE]

    out = {
        "n_train": len(ratios),
        "percentile_used": PERCENTILE,
        "k_collision": k_collision,
        "percentiles": percentiles,
    }
    os.makedirs(C.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(C.EVAL_RUNS, "collision_k_training.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    print(out)


if __name__ == "__main__":
    main()
