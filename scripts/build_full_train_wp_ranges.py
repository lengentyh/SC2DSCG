"""Full-training-set empirical free-parameter (z) range
per (layer group, Wyckoff position), computed from ALL of the Alex2D training
set using the LG/Wyckoff identities ACTUALLY STORED in the training data.

The sampler loads its output (sc2dscg/common/lg_wyckoff.py, skipping entries
with n = 0). Unlike training_data_prep/compute_wp_free_param_ranges.py (output
training_data/wp_free_param_ranges.pt, a subsample with labels re-derived by a
fresh spglib call), it uses every training row and the CACHED labels, which are
the identities the model was actually trained under; a fresh spglib call can
assign a different layer group to the same structure.

This script therefore:
  - uses ALL rows of the training cache (default training_data/alex_2d/train_ori.pt,
    the re-split without layer groups 1-2 and 8-18; no subsampling);
  - uses each row's own CACHED `spacegroup` and `labels` fields as the
    authoritative (layer group, Wyckoff position) identity -- it never calls
    get_layergroup_symmetry_info or any other spglib-based re-derivation;
  - still performs the same closest_point-style affine LEAST-SQUARES FIT (not
    a relabeling) against the Wyckoff table's own analytic form, purely to
    extract the free z-parameter value and to check that the cached label is
    geometrically consistent with the cached coordinates (a real fit-residual
    check, not a relabeling decision).

Writes training_data/wp_free_param_ranges_full_train.pt (--out_path); the
subsample table training_data/wp_free_param_ranges.pt is left untouched.

Usage (run under the `sc2dscg` env, from the repo root):
    python scripts/build_full_train_wp_ranges.py [--train_path ...] [--out_path ...]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append('.')
os.environ.setdefault("PROJECT_ROOT", os.path.abspath("."))
os.environ.setdefault("HYDRA_JOBS", os.path.join(os.environ["PROJECT_ROOT"], "runs"))
os.environ.setdefault("WANDB_DIR", os.path.join(os.environ["PROJECT_ROOT"], "runs", "wandb"))

from sc2dscg.common.lg_wyckoff import LG_TO_WYCKOFF_POSITIONS, fit_form  # noqa: E402

RESIDUAL_THRESHOLD = 0.05  # same convention as training_data_prep/compute_wp_free_param_ranges.py


def _raw_affine_fit(wp, orbit_index, frac_coord):
    """Least-squares fit of `frac_coord` onto orbit member `orbit_index`'s
    affine subspace, WITHOUT any clamping -- deliberately NOT wp.closest_point
    (which applies the empirical free-z clamp; using it here to measure ground
    -truth statistics would be circular). Returns (p, projected_point,
    residual_distance, sigma, beta) or None if this member has no free z."""
    FC = wp.forms[orbit_index]
    A, b = FC[:, :3], FC[:, 3]
    if not (np.isclose(abs(A[2, 2]), 1.0) and np.allclose(A[2, :2], 0.0)):
        return None
    p, _ = fit_form(FC, frac_coord)          # least squares over in-plane lattice images
    proj = A @ p + b
    d = proj - frac_coord
    d[:2] = np.minimum(np.abs(d[:2] % 1.0), np.abs((-d[:2]) % 1.0))  # xy periodic, z literal
    dist = float(np.linalg.norm(d))
    return p[2], proj, dist, float(A[2, 2]), float(b[2])


def main():
    ap = argparse.ArgumentParser()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--train_path", default=os.path.join(repo, "training_data/alex_2d/train_ori.pt"))
    ap.add_argument("--out_path", default=os.path.join(repo, "training_data/wp_free_param_ranges_full_train.pt"))
    args = ap.parse_args()

    data = torch.load(args.train_path, map_location="cpu", weights_only=False)
    print(f"Loaded {len(data)} training rows from {args.train_path} (using CACHED labels, no spglib recompute).")

    # accepted[(lg,letter,mult)] -> list of (p2, mp_id, residual)
    accepted = {}
    rejected_count = {}       # (lg,letter,mult) -> count of residual >= threshold
    unmatched_label_count = {}  # (lg,letter,mult) -> count where no matching WP object exists in the table
    n_rows_processed, n_rows_bad_arrays = 0, 0

    for row in data:
        lg = row.get("spacegroup")
        labels = row.get("labels")
        graph_arrays = row.get("graph_arrays")
        if lg is None or labels is None or graph_arrays is None:
            n_rows_bad_arrays += 1
            continue
        frac_coords = graph_arrays[0]
        if len(frac_coords) != len(labels):
            n_rows_bad_arrays += 1
            continue
        wps = LG_TO_WYCKOFF_POSITIONS.get(lg)
        if wps is None:
            continue
        mp_id = row.get("mp_id")

        for i, label in enumerate(labels):
            letter = label.lstrip("0123456789")
            mult_str = label[: len(label) - len(letter)]
            if not mult_str.isdigit():
                continue
            mult = int(mult_str)
            key = (lg, letter, mult)
            wp = next((w for w in wps if w.letter == letter and w.mult == mult), None)
            if wp is None:
                unmatched_label_count[key] = unmatched_label_count.get(key, 0) + 1
                continue

            frac_i = np.asarray(frac_coords[i], dtype=float)
            best = None
            for oi in range(wp.mult):
                fit = _raw_affine_fit(wp, oi, frac_i)
                if fit is None:
                    continue
                p2, proj, dist, sigma, beta = fit
                if best is None or dist < best[0]:
                    best = (dist, p2)
            if best is None:
                continue  # this position has no free z at all (not z-free); nothing to record
            dist, p2 = best
            if dist < RESIDUAL_THRESHOLD:
                accepted.setdefault(key, []).append((float(p2), mp_id, dist))
            else:
                rejected_count[key] = rejected_count.get(key, 0) + 1
        n_rows_processed += 1

    print(f"Processed {n_rows_processed} rows ({n_rows_bad_arrays} skipped: missing/misaligned arrays).")

    out = {}
    all_keys = set(accepted) | set(rejected_count) | set(unmatched_label_count)
    for key in sorted(all_keys):
        vals = accepted.get(key, [])
        p2s = np.array([v[0] for v in vals]) if vals else np.array([])
        residuals = np.array([v[2] for v in vals]) if vals else np.array([])
        distinct_structures = len({v[1] for v in vals})
        entry = {
            "n": len(vals),
            "distinct_structures": distinct_structures,
            "rejected_fit_count": rejected_count.get(key, 0),
            "unmatched_label_count": unmatched_label_count.get(key, 0),
        }
        if len(p2s) > 0:
            entry.update({
                "mean": float(p2s.mean()),
                "std": float(p2s.std()),
                "min": float(p2s.min()),
                "max": float(p2s.max()),
                "p1": float(np.percentile(p2s, 1)),
                "p99": float(np.percentile(p2s, 99)),
                "residual_mean": float(residuals.mean()),
                "residual_max": float(residuals.max()),
            })
        out[key] = entry

    n_accepted_ge8 = sum(1 for v in out.values() if v["n"] >= 8)
    n_accepted_lt8_gt0 = sum(1 for v in out.values() if 0 < v["n"] < 8)
    n_zero_accepted_but_rejected = sum(1 for v in out.values() if v["n"] == 0 and v["rejected_fit_count"] > 0)
    print(f"\n{len(out)} (lg,letter,mult) keys touched by the training set at all.")
    print(f"  n>=8 (well supported):                     {n_accepted_ge8}")
    print(f"  0<n<8 (sparse):                            {n_accepted_lt8_gt0}")
    print(f"  n==0, all fits rejected (cached label inconsistent with the affine fit): {n_zero_accepted_but_rejected}")

    torch.save(out, args.out_path)
    print(f"\nWrote {len(out)} buckets -> {args.out_path}")


if __name__ == "__main__":
    main()
