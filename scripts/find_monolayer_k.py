"""Find a data-driven k for the single-monolayer
dimensionality check (Crystal.get_dimensionality in compute_metrics.py),
using REAL Alex2D training structures instead of blindly reusing C2DB's own
k=1.35 (which was tuned on C2DB's own ICSD/COD-derived materials, a different
chemistry mix than Alexandria-2D).

Method (same "empirically derive from training data" pattern as the free-z
clamp, training_data_prep/compute_wp_free_param_ranges.py): for each of a random sample
of training structures (which are, by construction, real single monolayers),
find k_min -- the smallest bond-scale k at which the structure's periodic bond
graph (pbc=(True,True,False), matching the aperiodic-z convention) first forms
ONE connected component of dimensionality type 2D containing every atom. The
distribution of k_min across many known-good monolayers tells us how large k
needs to be for this dataset's own chemistry; a small upper-percentile of that
distribution (with a little margin) is a good default -- large enough not to
falsely reject real single layers, but not so large it starts bridging
genuinely separate defect components in generated structures.

Usage (run under the `sc2dscg` env, on a CPU node):
    python scripts/find_monolayer_k.py [--n_structures N] [--workers W]
Writes runs/monolayer_k_training.json and prints a percentile table.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from p_tqdm import p_map
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

os.environ.setdefault("PROJECT_ROOT", ROOT)
os.environ.setdefault("WANDB_DIR", os.path.join(ROOT, "runs", "wandb"))
os.environ.setdefault("WANDB_MODE", "offline")
os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)

from ase.geometry.dimensionality import rank_determination  # noqa: E402
from ase.geometry.dimensionality.bond_generator import next_bond  # noqa: E402
from ase.geometry.dimensionality import isolate_components  # noqa: E402

SINGLE_2D = (0, 0, 1, 0)


def k_min_for_structure(cif):
    """Smallest k at which the whole structure first collapses into a single
    2D component (or None if it never does / on any failure)."""
    try:
        st = Structure.from_str(cif, fmt='cif')
        atoms = AseAtomsAdaptor.get_atoms(st)
        atoms.pbc = [True, True, False]
        if len(atoms) < 2:
            return None
        rda = rank_determination.RDA(len(atoms))
        for (k, i, j, offset) in next_bond(atoms):
            rda.insert_bond(i, j, offset)
            if tuple(rda.check()) == SINGLE_2D:
                return float(k)
            if k > 10:  # safety cutoff -- not a real single monolayer
                return None
    except Exception:
        return None
    return None


def pass_rate_at_k(cifs, k, num_cpus=None):
    def check(cif):
        try:
            st = Structure.from_str(cif, fmt='cif')
            atoms = AseAtomsAdaptor.get_atoms(st)
            atoms.pbc = [True, True, False]
            comps = isolate_components(atoms, kcutoff=k)
            return set(comps.keys()) == {'2D'} and len(comps['2D']) == 1
        except Exception:
            return False
    results = p_map(check, cifs, num_cpus=num_cpus)
    return float(np.mean(results))


def main(args):
    train_path = os.path.join(ROOT, "training_data", "alex_2d_all80", "train_ori.pt")
    data = torch.load(train_path, map_location="cpu")
    random.seed(0)
    rows = random.sample(data, min(args.n_structures, len(data)))
    cifs = [r["cif"] for r in rows]

    print(f"Computing k_min for {len(cifs)} sampled training structures...")
    k_mins_raw = p_map(k_min_for_structure, cifs, num_cpus=args.workers)
    k_mins = np.array([k for k in k_mins_raw if k is not None])
    n_none = len(cifs) - len(k_mins)

    pct = {p: float(np.percentile(k_mins, p)) for p in [50, 90, 95, 99, 100]}
    print(f"\nn={len(cifs)}  never-single-2D={n_none} ({100*n_none/len(cifs):.1f}%)")
    print(f"k_min distribution over the rest (n={len(k_mins)}):")
    print(f"  mean={k_mins.mean():.4f}  std={k_mins.std():.4f}  "
          f"min={k_mins.min():.4f}  max={k_mins.max():.4f}")
    for p, v in pct.items():
        print(f"  p{p:<3} = {v:.4f}")

    # Proposed default: smallest k that is safely above where nearly all real
    # training monolayers already connect (p99 + a small margin), analogous
    # to the "empirically derived, margin-tightened" free-z clamp.
    k_proposed = round(pct[99] * 1.05, 3)
    print(f"\nProposed k (p99 * 1.05 margin) = {k_proposed}")
    print(f"(C2DB's own literature value: k=1.35)")

    print("\nSanity check -- training-data monolayer pass rate at each k:")
    for k in sorted(set([1.35, k_proposed, pct[99], pct[100]])):
        rate = pass_rate_at_k(cifs, k, num_cpus=args.workers)
        print(f"  k={k:.3f}: pass_rate={100*rate:.1f}%")

    out = {
        "n_sampled": len(cifs),
        "n_never_single_2d": int(n_none),
        "k_min_mean": float(k_mins.mean()),
        "k_min_std": float(k_mins.std()),
        "k_min_percentiles": pct,
        "k_proposed": k_proposed,
        "k_c2db": 1.35,
    }
    out_path = os.path.join(ROOT, "runs", "monolayer_k_training.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_structures", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=None,
                    help="num_cpus for p_map (default: pathos cpu_count()); "
                         "set to match --cpus-per-task under SLURM.")
    args = ap.parse_args()
    main(args)
