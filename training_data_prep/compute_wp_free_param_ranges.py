"""Empirical free-parameter (z) range per (layer group, Wyckoff
position), computed from REAL Alex2D training structures.

Bounds the free z of the layer-group generator, which
diffuses one free coordinate per Wyckoff-orbit representative, then
`lg_search_closest_wp` (sc2dscg/common/lg_wyckoff.py) does an UNCONSTRAINED
least-squares fit of that raw coordinate onto the matching Wyckoff position's exact
analytic formula. For Wyckoff positions with a free z-component, nothing bounds how
far from the layer's physical center that fit can land -- so a bad raw z produces a
bad (but internally "exact") symmetry-partner far away. This script computes the
empirical range real training data actually occupies for each such free z-component,
from a training-set subsample with labels re-derived by spglib. The clamp in
`closest_point` loads the full-training-set table instead
(training_data/wp_free_param_ranges_full_train.pt, built by
scripts/build_full_train_wp_ranges.py); this table is for comparison
(eval/wp_free_z_ranges/).

Every layer-group Wyckoff position's `field_coeffs` is of the form [A | b] (3x4) with
A block-diagonal in z (verified: A[2,:2] == 0 for every position in the table, i.e.
z never mixes with the periodic x,y free parameters). So whenever abs(A[2,2]) == 1, the
z-coordinate IS the (single) free parameter for that axis, directly identifiable and
independently clampable.

Usage (run under the `sc2dscg` env):
    python training_data_prep/compute_wp_free_param_ranges.py [--n_structures N]
Writes training_data/wp_free_param_ranges.pt: {(lg, letter, mult): {"n":, "mean":,
"std":, "min":, "max":, "p1":, "p99":}}
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
from pymatgen.core import Structure

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

os.environ.setdefault("PROJECT_ROOT", ROOT)
os.environ.setdefault("WANDB_DIR", os.path.join(ROOT, "runs", "wandb"))
os.environ.setdefault("WANDB_MODE", "offline")
os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)

from sc2dscg.common.layer_symmetry import get_layergroup_symmetry_info  # noqa: E402
from sc2dscg.common.lg_wyckoff import LG_TO_WYCKOFF_POSITIONS  # noqa: E402


def free_z_param(wp, orbit_index, frac_coord):
    """Solve the lstsq fit for orbit member `orbit_index`'s form and return p[2]
    (None if this position has no free z, i.e. A[2,2] != 1)."""
    A, b = wp.forms[orbit_index][:, :3], wp.forms[orbit_index][:, 3]
    if not np.isclose(abs(A[2, 2]), 1.0) or not np.allclose(A[2, :2], 0.0):
        return None
    p, *_ = np.linalg.lstsq(A, frac_coord - b, rcond=None)
    return float(p[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_structures", type=int, default=6000)
    ap.add_argument("--symprec", type=float, default=0.01,
                    help="spglib symprec for re-deriving the labels here "
                         "(the caches use 0.1, conf/data/alex_2d.yaml)")
    args = ap.parse_args()

    train_path = os.path.join(ROOT, "training_data", "alex_2d", "train_ori.pt")
    data = torch.load(train_path, map_location="cpu")
    random.seed(0)
    rows = random.sample(data, min(args.n_structures, len(data)))

    buckets = {}  # (lg, letter, mult) -> list of p2 values
    n_ok, n_fail = 0, 0
    for row in rows:
        try:
            st = Structure.from_str(row["cif"], fmt="cif")
        except Exception:
            continue
        try:
            crystal, sym_info, _, _, identifier = get_layergroup_symmetry_info(st, symprec=args.symprec)
        except Exception:
            n_fail += 1
            continue
        lg = sym_info["spacegroup"]
        labels = sym_info["labels"]
        wps = LG_TO_WYCKOFF_POSITIONS.get(lg)
        if wps is None:
            continue
        frac = crystal.frac_coords
        for i, label in enumerate(labels):
            # label = f"{mult}{letter}" (layer_symmetry.py convention)
            letter = label.lstrip("0123456789")
            mult = int(label[: len(label) - len(letter)])
            wp = next((w for w in wps if w.letter == letter and w.mult == mult), None)
            if wp is None:
                continue
            # Search all orbit-member forms for the (near-)exact fit, same as
            # lg_search_closest_wp does for generated points -- ground-truth atoms
            # should fit one member's subspace almost exactly.
            best = None
            for oi in range(wp.mult):
                p2 = free_z_param(wp, oi, frac[i])
                if p2 is None:
                    continue
                close = wp.closest_point(oi, frac[i])
                d = np.linalg.norm(close - frac[i])
                if best is None or d < best[0]:
                    best = (d, p2)
            if best is not None and best[0] < 0.05:
                buckets.setdefault((lg, letter, mult), []).append(best[1])
        n_ok += 1

    print(f"Processed {n_ok} structures ({n_fail} spglib failures).")
    out = {}
    for key, vals in buckets.items():
        arr = np.array(vals)
        out[key] = {
            "n": len(arr),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p1": float(np.percentile(arr, 1)),
            "p99": float(np.percentile(arr, 99)),
        }
        print(f"lg={key[0]:>3} wp={key[2]}{key[1]:<2} n={out[key]['n']:>5} "
              f"mean={out[key]['mean']:.4f} std={out[key]['std']:.4f} "
              f"range=[{out[key]['min']:.4f},{out[key]['max']:.4f}] "
              f"p1-p99=[{out[key]['p1']:.4f},{out[key]['p99']:.4f}]")

    out_path = os.path.join(ROOT, "training_data", "wp_free_param_ranges.pt")
    torch.save(out, out_path)
    print(f"\nWrote {len(out)} (lg,letter,mult) buckets -> {out_path}")


if __name__ == "__main__":
    main()
