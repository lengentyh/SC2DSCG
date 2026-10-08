"""Compute the per-layer-group z-origin shift (Delta) needed to align the Volume-E
Wyckoff table (sc2dscg/common/lg_wyckoff.py) with the training data's z=0.5 layer
centering (prepare_alex2d.py's layer_center, re-applied after spglib standardization
in lg_frame.py::table_layergroup_symmetry_info, which builds the training caches).

Volume E's own origin convention (Sec 1.2.7) is purely symmetry-element-based
(inversion centre, or highest site symmetry point) -- it has no notion of "where a
physically-populated layer's atoms sit", so Delta cannot be derived from the table
alone. It can only be measured by running the SAME classification used to build the
training data (spglib's get_layergroup, which follows the identical ITA origin
convention) on real, populated structures, and asking how far that symmetry-element
origin sits from the physical layer's own center. Empirically
this Delta is an EXACT, zero-variance, per-layer-group constant
(always 0.0 or 0.5 mod 1) -- not per-crystal -- because it reflects spglib's
deterministic origin-choice algorithm for that group, not anything data-dependent
about which specific atoms are present.

Usage: python training_data_prep/compute_lg_z_shift.py
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pymatgen.core import Structure

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sc2dscg.common.layer_symmetry import standardized_layergroup, _z_recenter_delta

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "training_data", "alex_2d")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "training_data", "lg_z_shift.json")


def main():
    by_lg = {}
    n_fail = 0
    for split in ("train", "val", "test"):
        path = os.path.join(DATA_DIR, f"{split}.csv")
        df = pd.read_csv(path)
        print(f"{split}: {len(df)} rows", flush=True)
        for i in range(len(df)):
            try:
                st = Structure.from_str(df.iloc[i]["cif"], fmt="cif")
                d = standardized_layergroup(st)
                delta = _z_recenter_delta(d["std_positions"][:, 2])
            except Exception:
                n_fail += 1
                continue
            by_lg.setdefault(int(d["number"]), []).append(float(delta))

    print(f"\nfailed to process: {n_fail}")
    print(f"layer groups represented: {len(by_lg)}/80")

    result = {}
    flagged = []
    for lg in sorted(by_lg):
        deltas = np.array(by_lg[lg])
        d0 = deltas[0]
        wrapped = ((deltas - d0 + 0.5) % 1.0) - 0.5 + d0
        std = wrapped.std()
        mean = wrapped.mean() % 1.0
        # snap to nearest of {0.0, 0.5} (mod 1) -- the only two values ever observed
        snapped = 0.0 if min(mean, 1 - mean) < abs(mean - 0.5) else 0.5
        result[lg] = snapped
        if std > 0.01 or len(deltas) < 3:
            flagged.append((lg, len(deltas), mean, std))

    missing = sorted(set(range(1, 81)) - set(by_lg))
    print(f"\nlayer groups with NO training examples (Delta defaults to 0.0, unvalidated): {missing}")
    for lg in missing:
        result[lg] = 0.0

    print("\nflagged groups (high variance or too few samples):")
    for lg, n, mean, std in flagged:
        print(f"  LG {lg}: n={n} mean={mean:.4f} std={std:.4f}")

    with open(OUT_PATH, "w") as f:
        json.dump({str(k): v for k, v in sorted(result.items())}, f, indent=2)
    print(f"\nwrote {OUT_PATH} ({len(result)} layer groups)")


if __name__ == "__main__":
    main()
