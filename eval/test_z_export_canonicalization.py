"""Tests for the shared aperiodic-z export
canonicalization (sc2dscg.common.layer_symmetry.canonicalize_aperiodic_z).

Plain assert-based script -- run with:
    python eval/test_z_export_canonicalization.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sc2dscg.common.layer_symmetry import canonicalize_aperiodic_z  # noqa: E402

results = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    results.append((name, status))
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    return condition


def pairwise_z_diffs_wrapped(z):
    d = z[:, None] - z[None, :]
    return (d + 0.5) % 1.0 - 0.5


def gap_thickness(z_mod1):
    zs = np.sort(z_mod1 % 1.0)
    if len(zs) == 1:
        return 0.0
    gaps = np.diff(np.concatenate([zs, [zs[0] + 1.0]]))
    return 1.0 - gaps.max()


# ---------------------------------------------------------------------------
# Boundary-straddling export: [0.95, 0.97, 1.02, 1.05] -> one contiguous
# centered layer, preserving pairwise physical z separations and thickness.
# ---------------------------------------------------------------------------
frac = torch.tensor([[0.1, 0.2, 0.95], [0.3, 0.4, 0.97], [0.5, 0.6, 1.02], [0.7, 0.8, 1.05]])
num_atoms = torch.tensor([4])
out, valid = canonicalize_aperiodic_z(frac, num_atoms)

z_in_np = frac[:, 2].numpy()
z_out_np = out[:, 2].numpy()
d_in = pairwise_z_diffs_wrapped(z_in_np)
d_out = pairwise_z_diffs_wrapped(z_out_np)
max_pairwise_err = np.abs(d_in - d_out).max()
thickness_in = gap_thickness(z_in_np)
thickness_out = gap_thickness(z_out_np)
xy_unchanged = torch.equal(out[:, :2], frac[:, :2])

check("boundary_straddling_single_contiguous_layer", bool(valid[0]),
      f"z_out={z_out_np.tolist()}")
check("boundary_straddling_pairwise_z_separations_preserved", max_pairwise_err < 1e-5,
      f"max pairwise diff error = {max_pairwise_err:.2e}")
check("boundary_straddling_thickness_preserved", abs(thickness_in - thickness_out) < 1e-5,
      f"thickness before={thickness_in:.6f} after={thickness_out:.6f}")
check("boundary_straddling_xy_unchanged", xy_unchanged)

# ---------------------------------------------------------------------------
# Pathological span (raw_z_span >= 1): must be explicitly flagged invalid,
# never silently %1-wrapped into an apparently valid structure.
# ---------------------------------------------------------------------------
frac2 = torch.tensor([[0.1, 0.1, 0.10], [0.2, 0.2, 0.50], [0.3, 0.3, 0.90],
                      [0.4, 0.4, 1.30], [0.5, 0.5, 1.70]])
num_atoms2 = torch.tensor([5])
out2, valid2 = canonicalize_aperiodic_z(frac2, num_atoms2)
check("pathological_span_flagged_invalid", not bool(valid2[0]))
check("pathological_span_not_wrapped", torch.equal(out2[:, 2], frac2[:, 2]),
      f"z should be left raw/unchanged: {out2[:, 2].tolist()} vs input {frac2[:, 2].tolist()}")

# ---------------------------------------------------------------------------
# Already-canonical training-style layer: fixed point / no-op to
# numerical tolerance.
# ---------------------------------------------------------------------------
frac3 = torch.tensor([[0.1, 0.1, 0.45], [0.2, 0.2, 0.48], [0.3, 0.3, 0.52], [0.4, 0.4, 0.55]])
num_atoms3 = torch.tensor([4])
out3, valid3 = canonicalize_aperiodic_z(frac3, num_atoms3)
check("already_canonical_is_fixed_point", (out3[:, 2] - frac3[:, 2]).abs().max().item() < 1e-6,
      f"max change = {(out3[:, 2] - frac3[:, 2]).abs().max().item():.2e}")

# ---------------------------------------------------------------------------
# x/y independence: canonicalization leaves x and y exactly unchanged,
# across ALL cases above (valid, invalid, and no-op).
# ---------------------------------------------------------------------------
xy_ok = (torch.equal(out[:, :2], frac[:, :2])
          and torch.equal(out2[:, :2], frac2[:, :2])
          and torch.equal(out3[:, :2], frac3[:, :2]))
check("xy_independence_across_all_cases", xy_ok)

# Multi-crystal batch sanity check: mixed valid/invalid/no-op crystals in one
# call must be handled independently and correctly.
batch_frac = torch.cat([frac, frac2, frac3], dim=0)
batch_num_atoms = torch.tensor([4, 5, 4])
batch_out, batch_valid = canonicalize_aperiodic_z(batch_frac, batch_num_atoms)
check("mixed_batch_valid_mask", list(batch_valid) == [True, False, True],
      f"valid_mask={list(batch_valid)} (expected [True, False, True])")
check("mixed_batch_xy_untouched", torch.equal(batch_out[:, :2], batch_frac[:, :2]))

print()
n_pass = sum(1 for _, s in results if s == "PASS")
print(f"{n_pass}/{len(results)} PASS")
if n_pass != len(results):
    sys.exit(1)
