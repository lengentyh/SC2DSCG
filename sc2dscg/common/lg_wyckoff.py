"""Per-layer-group Wyckoff-position table, sourced from International Tables for
Crystallography Volume E (subperiodic groups), used instead of a 3D space-group
lookup (pyxtal ``Group(spacegroup)``) on the sampling/generation path.

Layer-group numbers (1..80) OVERLAP with valid 3D space-group numbers, so pyxtal's
``Group(spacegroup)`` cannot be reused for layer groups -- it would silently apply the wrong
(3D) Wyckoff/orbit data. This module is a self-contained replacement built from
``training_data/lg_wyckoff_tables.pt`` (see training_data_prep/README.md +
training_data_prep/build_lg_wyckoff_tables.py for how that table is derived and
validated: 477 Wyckoff positions, each checked against the orbit-stabilizer theorem).

Each Wyckoff position is represented by an affine coordinate FORM (a 3x4 matrix
FC: row i = [cx, cy, cz, const] for output component i, so a free-parameter point
p=(x,y,z) maps to FC[:, :3] @ p + FC[:, 3]) plus the orbit-generating operations
(R_j, T_j) that produce its other members from that form. This supports the two
operations the reverse-diffusion sampler needs: projecting an arbitrary raw
fractional coordinate onto the position's coordinate subspace (closest_point),
and then expanding that projected point into the full orbit (expand_orbit) --
the layer-group analogs of pyxtal's ``search_cloest_wp`` / ``Wyckoff_position.operate``.
z is treated as APERIODIC (no wrap), matching the model's aperiodic-z coordinate
diffusion; x, y remain periodic (mod 1).
"""
import json
import os

import numpy as np
import torch

from sc2dscg.common.layer_symmetry import _orbit

_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "training_data", "lg_wyckoff_tables.pt")
_Z_SHIFT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "training_data", "lg_z_shift.json")
_FREE_Z_RANGES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "training_data", "wp_free_param_ranges_full_train.pt")

# Empirical range of the free z-parameter per (layer group, Wyckoff letter, mult),
# from scripts/build_full_train_wp_ranges.py over ALL training rows (the
# subsample table wp_free_param_ranges.pt is not loaded; eval/wp_free_z_ranges/
# compares the two). Entries with n = 0 carry no statistics and are dropped
# at load, which leaves those buckets unclamped.
# Used by LGWyckoffPosition.closest_point to bound the otherwise-unconstrained
# lstsq fit: an out-of-range free z, expanded via the exact group operation,
# would otherwise reproduce a widely-separated symmetry-partner atom. The clamp margin and the fallback for
# sparsely populated buckets are set just below.
_FREE_Z_RANGES = torch.load(_FREE_Z_RANGES_PATH, weights_only=False) if os.path.exists(_FREE_Z_RANGES_PATH) else {}
_FREE_Z_RANGES = {k: v for k, v in _FREE_Z_RANGES.items() if v.get("n", 0) > 0}
# Fallback half-width for (lg, letter, mult) buckets with too few training
# occurrences to trust their own percentiles (n < _MIN_N_FOR_OWN_RANGE): the pooled,
# mean-centered p99 magnitude across all well-populated buckets. Computed once below.
_MIN_N_FOR_OWN_RANGE = 8
# Widening factor (both sides) of the empirical [p1, p99] range used to clamp the
# free z-parameter in closest_point; overridable via the ASU_CLAMP_MARGIN env var.
_CLAMP_MARGIN = float(os.environ.get("ASU_CLAMP_MARGIN", 1.3))
if _FREE_Z_RANGES:
    _pooled = [max(abs(v["p1"] - v["mean"]), abs(v["p99"] - v["mean"]))
               for v in _FREE_Z_RANGES.values() if v["n"] >= _MIN_N_FOR_OWN_RANGE]
    _FALLBACK_HALF_WIDTH = float(np.median(_pooled)) * _CLAMP_MARGIN if _pooled else 0.15
else:
    _FALLBACK_HALF_WIDTH = 0.15


def _free_z_clamp_bounds(lg, letter, mult):
    """(lo, hi) clamp bounds for the free z-parameter of (lg, letter, mult), or
    None if no range info is available at all (leaves p unclamped)."""
    info = _FREE_Z_RANGES.get((lg, letter, mult))
    if info is None:
        return None
    if info["n"] >= _MIN_N_FOR_OWN_RANGE:
        half = max(abs(info["p1"] - info["mean"]), abs(info["p99"] - info["mean"])) * _CLAMP_MARGIN
    else:
        half = _FALLBACK_HALF_WIDTH
    return info["mean"] - half, info["mean"] + half


def _wrap_xy(v):
    v = v.copy()
    v[..., :2] = v[..., :2] % 1.0
    return v


def _periodic_diff_norm(a, b):
    """Distance with x,y periodic (mod 1, shortest image), z aperiodic (literal)."""
    d = a - b
    d[..., :2] = np.minimum(d[..., :2] % 1.0, (-d[..., :2]) % 1.0)
    return np.linalg.norm(d, axis=-1)


def fit_form(form, frac_coord):
    """Least-squares parameters p of the affine Wyckoff form x = A p + b closest to
    `frac_coord`, minimized over in-plane lattice images as well: x and y are
    periodic (z is not), so e.g. (0.16, 0.84) lies on (x, -x) only through the
    image (0.16, -0.16) + (0, 1). Returns (p, (nx, ny)), the image shift applied."""
    A, b = form[:, :3], form[:, 3]
    best = None
    for nx in (-1, 0, 1):
        for ny in (-1, 0, 1):
            d = frac_coord - b + np.array([nx, ny, 0.0])
            p, *_ = np.linalg.lstsq(A, d, rcond=None)
            r = np.linalg.norm(A @ p - d)
            if best is None or r < best[0] - 1e-12:
                best = (r, p, (nx, ny))
    return best[1], best[2]


class LGWyckoffPosition:
    def __init__(self, mult, letter, site_symm_onehot, field_coeffs, group_rotations, group_translations, lg=None):
        self.mult = mult
        self.letter = letter
        self.lg = lg
        self.site_symm_onehot = site_symm_onehot  # (17,13) np.float32
        # Regenerate this position's own orbit-generating ops (R_j, T_j) from a
        # concrete representative point (same convention as
        # layer_symmetry.get_layergroup_symmetry_info / build_lg_wyckoff_tables).
        rep_point = field_coeffs[:, :3] @ np.array([0.5128837, 0.2718281, 0.3141592]) + field_coeffs[:, 3]
        members, ops = _orbit(group_rotations, group_translations, rep_point, tol=1e-4)
        assert len(members) == mult, (letter, mult, len(members))
        # Per-orbit-member affine coordinate FORM: FC_k = [R_k @ FC[:,:3], R_k @ FC[:,3] + T_k]
        self.forms = []
        for R_k, T_k in ops:
            A_k = R_k @ field_coeffs[:, :3]
            b_k = R_k @ field_coeffs[:, 3] + T_k
            self.forms.append(np.concatenate([A_k, b_k[:, None]], axis=1))
        self.ops = ops  # orbit ops, used by expand_orbit; closest_point uses self.forms
        self._z_clamp = _free_z_clamp_bounds(lg, letter, mult) if lg is not None else None

    def closest_point(self, orbit_index, frac_coord):
        """Project frac_coord onto orbit member `orbit_index`'s coordinate
        subspace (least-squares over whichever of x,y,z are free, and over the
        in-plane periodic images; see fit_form), wrapped xy.

        Free-z clamp: if this axis has a free z-component (A[2,2] == +-1,
        decoupled from x,y -- true for every position in the table), clamp it to
        the empirical range real training data occupies for this (lg, letter,
        mult) before evaluating A@p+b. Without this, an out-of-range raw z from
        the diffusion model gets faithfully expanded by the (otherwise exact)
        group operation into a widely-separated symmetry-partner atom."""
        FC = self.forms[orbit_index]
        A, b = FC[:, :3], FC[:, 3]
        p, _ = fit_form(FC, frac_coord)
        if self._z_clamp is not None and np.isclose(abs(A[2, 2]), 1.0) and np.allclose(A[2, :2], 0.0):
            lo, hi = self._z_clamp
            p[2] = np.clip(p[2], lo, hi)
        return _wrap_xy(A @ p + b)

    def expand_orbit(self, frac_coord, repr_index):
        """Apply this position's `mult` orbit ops to `frac_coord` (assumed
        already on orbit member `repr_index`'s subspace), cycled to start at
        `repr_index` (matches pyxtal's `(index+repr_index)%len(wyckoff)` convention)."""
        out = []
        for i in range(self.mult):
            R_k, T_k = self.ops[(i + repr_index) % self.mult]
            out.append(_wrap_xy(R_k @ frac_coord + T_k))
        return out


_MISSING_TABLE_MSG = (
    "\n{} is missing.\n\n"
    "It is derived from International Tables for Crystallography, Volume E, "
    "which is copyrighted,\nso it is NOT distributed with this repository.\n"
    "Build it once from your own copy of the book (2nd edition, Wiley, 2010):\n"
    "  1. transcribe training_data/volume_e_raw.json  "
    "(schema: training_data_prep/README.md)\n"
    "  2. python training_data_prep/check_volume_e_json.py\n"
    "  3. python training_data_prep/build_lg_wyckoff_tables.py\n")


def _build_all():
    if not os.path.exists(_DATA_PATH):
        # Printed as well as raised: this module is imported through
        # hydra.utils.instantiate, which replaces the traceback with a terse
        # "Error locating target ..." and hides the chained cause unless
        # HYDRA_FULL_ERROR=1. Without the print, the actionable part is lost.
        import sys as _sys
        print(_MISSING_TABLE_MSG.format(os.path.normpath(_DATA_PATH)),
              file=_sys.stderr)
        raise FileNotFoundError(
            _MISSING_TABLE_MSG.format(os.path.normpath(_DATA_PATH)))
    raw = torch.load(_DATA_PATH, weights_only=False)
    with open(_Z_SHIFT_PATH) as f:
        z_shift = {int(k): v for k, v in json.load(f).items()}
    table = {}
    rotations_by_lg = {}
    for lg, g in raw.items():
        R_list = [np.asarray(r) for r in g["rotations"]]
        T_list = [np.asarray(t) for t in g["translations"]]
        rotations_by_lg[lg] = R_list  # unaffected by the z-shift below (rotations only)
        delta = z_shift.get(lg, 0.0)
        if delta:
            # Volume E's origin convention (Sec 1.2.7) is purely symmetry-element
            # based (inversion centre / highest site symmetry point) and has no
            # relationship to where a physically-populated layer's atoms actually
            # sit -- the training data instead centers each structure's layer at
            # z=0.5 (prepare_alex2d.py + lg_frame.py's post-standardization
            # recentering). `delta` (from
            # training_data_prep/compute_lg_z_shift.py, over the train/val/test splits)
            # is the per-layer-group shift needed to align this table with that
            # same z=0.5 convention -- empirically an EXACT, zero-variance
            # constant per group (0.0 or 0.5), not per-crystal, since it reflects
            # spglib's deterministic origin-choice algorithm for that group, not
            # anything data-dependent about which atoms are present.
            # Shifting every position by `delta` along z requires adjusting the
            # group's own translations via the standard origin-shift formula
            # T'_z = T_z + (1-R_zz)*delta (layer-group rotations are block-
            # diagonal in z, R_zz in {+1,-1} always -- verified empirically).
            # IMPORTANT: do NOT wrap T'_z mod 1 here -- although mathematically
            # T is a group element defined only mod 1, _orbit's z comparison is
            # deliberately UNWRAPPED (aperiodic), so reducing T'_z mod 1 can flip
            # which of two mod-1-equivalent representatives an op lands on (e.g.
            # for an R_zz=-1 inversion op, T'_z=1.0 vs 0.0 map a z=0.5 point to
            # +0.5 vs -0.5 respectively -- the same point crystallographically,
            # but seen as "different" by the unwrapped-z orbit/stabilizer checks,
            # which would otherwise raise a spurious orbit-size mismatch here).
            T_list = [t.copy() for t in T_list]
            for R, T in zip(R_list, T_list):
                R_zz = round(float(R[2, 2]))
                T[2] = T[2] + (1 - R_zz) * delta
        wps = []
        for p in g["positions"]:
            field_coeffs = np.asarray(p["field_coeffs"], dtype=float).copy()
            if delta:
                field_coeffs[2, 3] = (field_coeffs[2, 3] + delta) % 1.0
            wps.append(LGWyckoffPosition(
                mult=p["mult"], letter=p["letter"],
                site_symm_onehot=p["site_symm_onehot"],
                field_coeffs=field_coeffs,
                group_rotations=R_list, group_translations=T_list,
                lg=lg,
            ))
        table[lg] = wps
    return table, rotations_by_lg


LG_TO_WYCKOFF_POSITIONS, LG_ROTATIONS = _build_all()  # {lg: [LGWyckoffPosition, ...]}, {lg: [R, ...]}


def lg_search_closest_wp(layergroup, frac_coord_np, predicted_site_symm_onehot):
    """Layer-group analog of the pyxtal-based closest-WP search in
    ``modify_frac_coords_one``. Returns (new_points, wp, repr_index, min_ss_dist,
    proj_dist) where new_points is the expanded orbit (list of np.ndarray)."""
    wps = LG_TO_WYCKOFF_POSITIONS[layergroup]
    ss_dists = [np.linalg.norm(predicted_site_symm_onehot.ravel() - wp.site_symm_onehot.ravel()) for wp in wps]
    min_ss_dist = min(ss_dists)
    closest_wps = [wp for wp, d in zip(wps, ss_dists) if d == min_ss_dist]

    best = None
    for wp in closest_wps:
        for orbit_index in range(wp.mult):
            close = wp.closest_point(orbit_index, frac_coord_np)
            dist = _periodic_diff_norm(close, frac_coord_np)
            if best is None or dist < best[-1]:
                best = (close, wp, orbit_index, dist)
    close, wp, repr_index, proj_dist = best
    new_points = wp.expand_orbit(close, repr_index)
    return new_points, wp, repr_index, min_ss_dist, proj_dist
