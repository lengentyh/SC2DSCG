"""
Motif-constraint library for 2D (layer-group) constrained generation, adapted
from SCIGEN's motif search (https://github.com/RyotaroOKabe/SCIGEN).

The physical motif TEMPLATES (target_sites / target_species / lattice_constraint)
come unchanged from ``motif_constraints.py``. Every template places its atoms at
z=0.5, i.e. a single 2D layer, which is the 2D model's layer-centering convention
(see ``lg_frame.py`` / ``lg_wyckoff.py``'s z=0.5 alignment), so no gauge shift is
needed to reuse them here.

Algorithm:
  * Group filter: each layer group 1..80 is kept if its crystal system
    (``layer_symmetry.LATTICE_TYPE``) is allowed by the template and it contains
    the required C_n rotations (``lg_wyckoff.LG_ROTATIONS``).
  * Wyckoff-orbit search: single-orbit candidates come from the Volume-E table
    ``lg_wyckoff.LG_TO_WYCKOFF_POSITIONS`` (pyxtal's ``Group(n)`` is a 3D
    space-group table and does not apply to layer-group numbers); combinations of
    candidates whose union reproduces the template exactly are kept, and one
    decomposition per group is chosen.
  * Lattice: no k-vector conversion here; the constraint is expressed in conventional lattice
    parameters (SGEquiDiff convention), and c is NOT taken from the template's own placeholder
    (``lattice_constraint['c']``) -- it is overridden with the single global
    standardized constant (``training_data/c_fixed.json``), matching every training
    example. alpha=beta=90 (the 2D lattice constraint, SLayerGen Sec 7.2) in all 67
    generated layer groups (this repository excludes LG 1-2 and 8-18 from generation,
    ``exclude_layer_groups`` in conf/data/alex_2d.yaml), which is what every
    template's ``lattice_constraint`` hardcodes.
  * Site-symmetry one-hots come directly from each ``LGWyckoffPosition.site_symm_onehot``
    (17,13), precomputed when the Wyckoff table was built.

Register a new motif by adding its template to ``TEMPLATES`` in
``motif_constraints.py``.
"""

import itertools
import json
import os

import numpy as np

from sc2dscg.common.lg_wyckoff import LG_TO_WYCKOFF_POSITIONS, LG_ROTATIONS, _periodic_diff_norm
from sc2dscg.common.layer_symmetry import LATTICE_TYPE

# The motif templates -- physical placements only, group-search-agnostic.
from motif_constraints import (
    TEMPLATES, get_template,
    mod1, unique_frac, set_equal, subset_of,
    validate_template_species, orbit_species,
)

TOL = 1e-4

_C_FIXED_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "training_data", "c_fixed.json")
with open(_C_FIXED_PATH) as _f:
    C_FIXED = float(json.load(_f)["c_fixed"])  # single global standardized c (Angstrom)


# ============================================================
# Layer-group filters
# ============================================================

def compatible_lattice_system_2d(lg_number, allowed_systems):
    """Check whether the layer group belongs to one of the allowed crystal systems.

    2D layer-group taxonomy (``layer_symmetry.LATTICE_TYPE``) has 5 buckets
    (triclinic/monoclinic/orthorhombic/tetragonal/hexagonal) and no separate
    'trigonal' bucket -- trigonal layer groups live inside the 'hexagonal' range
    (LG 65-80), same physical axis system as hexagonal. A template that says
    "trigonal" is treated as "hexagonal" here.
    """
    if allowed_systems is None:
        return True
    if isinstance(allowed_systems, str):
        allowed_systems = [allowed_systems]
    allowed = {s.lower() for s in allowed_systems}
    if "trigonal" in allowed:
        allowed.add("hexagonal")
    return LATTICE_TYPE[lg_number] in allowed


def has_cn_2d(lg_number, n):
    """Check whether a layer group has an out-of-plane C_n rotation, working
    directly on the group's fractional (integer) rotation matrices -- rotation
    order is basis-independent, so this needs no Cartesian conversion."""
    if isinstance(n, int):
        n_list = [n]
    else:
        n_list = list(n)
    n_set = set(n_list)
    z_axis = np.array([0, 0, 1], dtype=int)
    I = np.eye(3, dtype=int)

    for R in LG_ROTATIONS[lg_number]:
        R = np.rint(R).astype(int)
        if not np.array_equal(R @ z_axis, z_axis):
            continue
        # Proper rotations only: a vertical mirror also fixes the z axis and has
        # order 2, so without this it would count as a C2.
        if int(round(np.linalg.det(R))) != 1:
            continue
        P = np.eye(3, dtype=int)
        order = None
        for m in range(1, 7):
            P = P @ R
            if np.array_equal(P, I):
                order = m
                break
        if order is None:
            continue
        for requested_n in n_set:
            if requested_n > 1 and order % requested_n == 0:
                return True
    return False


# ============================================================
# Core algorithm: template -> WP decompositions (layer-group version)
# ============================================================

def build_single_orbit_candidates_2d(lg_number, target_sites_unique, target_sites_raw, target_species=None):
    """Enumerate single Wyckoff-position orbits (layer group ``lg_number``)
    contributing to the template, from ``LG_TO_WYCKOFF_POSITIONS``.

    A candidate site x is only accepted for (wp, orbit_index) if x already lies
    EXACTLY (within TOL) on that orbit member's coordinate subspace -- i.e. x is
    genuinely a representative of that Wyckoff position, not just nearby.
    """
    candidates = []
    seen = set()  # dedupe: (wp identity, canonical rounded orbit) already recorded
    for wp in LG_TO_WYCKOFF_POSITIONS[lg_number]:
        for x in target_sites_unique:
            for orbit_index in range(wp.mult):
                proj = wp.closest_point(orbit_index, np.asarray(x, dtype=float))
                if _periodic_diff_norm(proj, np.asarray(x, dtype=float)) > TOL:
                    continue
                orbit = wp.expand_orbit(proj, orbit_index)
                if len(orbit) != wp.mult:
                    continue
                if not subset_of(orbit, target_sites_unique):
                    continue
                key = (id(wp), tuple(sorted(tuple(np.round(mod1(p), 6)) for p in orbit)))
                if key in seen:
                    continue
                seen.add(key)
                species = orbit_species(orbit, target_sites_raw, target_species)
                if target_species is not None and species is None:
                    continue
                candidates.append({
                    "wp": wp,
                    "x": mod1(proj),
                    "orbit": orbit,
                    "multiplicity": wp.mult,
                    "species": species,
                })
                break  # this x's match for this wp is found; other orbit_index values
                       # of the same wp would just re-derive the same orbit content
    return candidates


def search_wp_decompositions_2d(candidates, target_sites_unique, max_num_representatives=None):
    """Search all WP-orbit combos (from precomputed ``candidates``) whose union
    exactly reproduces the template -- pure combinatorics, group-agnostic."""
    target_total = len(target_sites_unique)
    decompositions = []
    if max_num_representatives is None:
        max_num_representatives = target_total

    for r in range(1, max_num_representatives + 1):
        for combo in itertools.combinations(candidates, r):
            total_mult = sum(item["multiplicity"] for item in combo)
            if total_mult != target_total:
                continue
            expanded = unique_frac([p for item in combo for p in item["orbit"]])
            if set_equal(expanded, target_sites_unique):
                decompositions.append(combo)
    return decompositions


def search_compatible_layer_groups(template):
    """Search driver over layer groups 1..80.

    For each compatible layer group, keep only one decomposition:
        1. smallest number of representatives M
        2. largest total site-symmetry order
        3. deterministic tie-breaking by Wyckoff labels
    """
    target_sites_raw = [mod1(p) for p in template["target_sites"]]
    target_species = template.get("target_species", None)
    validate_template_species(target_sites_raw, target_species)

    target_sites = unique_frac(target_sites_raw)
    allowed_crystal_systems = template.get("allowed_crystal_systems", None)
    required_cn = template.get("required_cn", None)
    max_num_representatives = template.get("max_num_representatives", None)

    results = []
    for lg_number in range(1, 81):
        if not compatible_lattice_system_2d(lg_number, allowed_crystal_systems):
            continue
        if required_cn is not None and not has_cn_2d(lg_number, required_cn):
            continue

        candidates = build_single_orbit_candidates_2d(lg_number, target_sites, target_sites_raw, target_species)
        decompositions = search_wp_decompositions_2d(candidates, target_sites, max_num_representatives)
        if not decompositions:
            continue

        group_order = len(LG_ROTATIONS[lg_number])

        def site_symmetry_score(decomp):
            return sum(group_order // item["multiplicity"] for item in decomp)

        def label_key(decomp):
            return tuple(item["wp"].letter for item in decomp)

        def species_key(decomp):
            return tuple(str(item.get("species", "")) for item in decomp)

        def decomposition_key(decomp):
            return (len(decomp), -site_symmetry_score(decomp), label_key(decomp), species_key(decomp))

        chosen_decomposition = min(decompositions, key=decomposition_key)

        results.append({
            "lg_number": lg_number,
            "crystal_system": LATTICE_TYPE[lg_number],
            "decompositions": [chosen_decomposition],
            "decomposition_score": {
                "M": len(chosen_decomposition),
                "site_symmetry_score": site_symmetry_score(chosen_decomposition),
                "labels": label_key(chosen_decomposition),
                "species": species_key(chosen_decomposition),
            },
        })

    return results


# ============================================================
# Sampler-ready constraint builders (2D version)
# ============================================================

def build_constraint_list_2d(name, d_nn=None, lg_numbers=None, verbose=True):
    """Build the list of sampler-ready constraint dicts for a motif, for the 2D
    (layer-group) model.

    Each dict has the schema consumed by ``scripts/constrained_generation.py`` /
    ``CSPDiffusion.sample_constrained``:

        {'layergroup': int, 'lengths': np.ndarray(3,) = (a,b,c),
         'angles': np.ndarray(3,) = (alpha,beta,gamma),
         'reps': [{'x': np.ndarray(3,), 'species': str,
                   'site_symm': np.ndarray(17, 13)}, ...],
         'd_nn': float, 'dnn_std': float,
         'lattice_constraint': dict (the template's own)}

    name       : key into TEMPLATES (e.g. 'cuprate')
    d_nn       : nearest-neighbour distance; default = template's own d_nn
    lg_numbers : optional list of layer-group numbers to keep (default: all
                 compatible groups the search finds)
    """
    template = get_template(name)
    if d_nn is None:
        d_nn = template["lattice_constraint"].get("d_nn", 2.5)
    dnn_std = template["lattice_constraint"].get("dnn_std", 0.05)

    results = search_compatible_layer_groups(template)

    lc = template["lattice_constraint"]
    a = lc["a_scale"] * d_nn
    b = lc.get("b_scale", lc["a_scale"]) * d_nn
    c = C_FIXED  # global standardized c, NOT the template's own placeholder
    alpha = lc.get("alpha_deg", 90.0)
    beta = lc.get("beta_deg", 90.0)
    gamma = lc["gamma_deg"]
    if alpha != 90.0 or beta != 90.0:
        raise ValueError(
            f"Motif '{name}' has alpha/beta != 90 ({alpha},{beta}) -- incompatible "
            "with the 2D lattice constraint (SLayerGen Sec 7.2: alpha=beta=90; it holds "
            "in the 67 layer groups this repository generates)."
        )

    if verbose:
        found = [r["lg_number"] for r in results]
        print(f"[{template['name']}] compatible layer groups: {found}")

    constraints = []
    for res in results:
        lg = res["lg_number"]
        if lg_numbers is not None and lg not in lg_numbers:
            continue
        decomposition = res["decompositions"][0]
        reps = []
        for item in decomposition:
            reps.append({
                "x": np.asarray(item["x"], dtype=float),
                "species": item["species"],
                "site_symm": np.asarray(item["wp"].site_symm_onehot, dtype=float),
            })
        constraints.append({
            "layergroup": int(lg),
            "lengths": np.array([a, b, c], dtype=float),
            "angles": np.array([alpha, beta, gamma], dtype=float),
            "reps": reps,
            "d_nn": float(d_nn),
            "dnn_std": float(dnn_std),
            "lattice_constraint": lc,
        })

    if lg_numbers is not None:
        missing = sorted(set(lg_numbers) - {c["layergroup"] for c in constraints})
        if missing:
            print(f"WARNING: requested layer groups not compatible with this "
                  f"motif (skipped): {missing}")

    if verbose:
        for c in constraints:
            print(f"  LG {c['layergroup']}: M={len(c['reps'])} reps "
                  f"({[r['species'] for r in c['reps']]})")

    if not constraints:
        raise RuntimeError(
            f"No constraints built for motif '{name}' "
            f"(lg_numbers={lg_numbers}). Check the layer-group selection."
        )
    return constraints


def export_constraints_2d(name, out_path, d_nn=None, lg_numbers=None):
    """Build and torch.save the constraint list for a motif to ``out_path``."""
    import torch  # local import so importing the library stays torch-free
    constraints = build_constraint_list_2d(name, d_nn=d_nn, lg_numbers=lg_numbers)
    torch.save(constraints, out_path)
    print(f"Saved {len(constraints)} constraint(s) for '{name}' to {out_path}")
    return constraints


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export a 2D (layer-group) motif constraint file for constrained generation.")
    parser.add_argument("--motif", required=True, choices=sorted(TEMPLATES),
                        help="Motif name from the TEMPLATES registry (reused from motif_constraints.py).")
    parser.add_argument("--out", required=True, help="Output .pt path.")
    parser.add_argument("--d_nn", type=float, default=None,
                        help="Nearest-neighbour distance (default: template's own).")
    parser.add_argument("--lg_numbers", nargs="+", type=int, default=None,
                        help="Layer-group numbers to keep (default: all compatible).")
    args = parser.parse_args()

    export_constraints_2d(args.motif, args.out, d_nn=args.d_nn, lg_numbers=args.lg_numbers)
