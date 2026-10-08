"""
Motif-template registry for 2D (layer-group) constrained generation.

Holds every motif TEMPLATE (``TEMPLATES``, looked up with ``get_template``) plus
the small helpers the rest of the repo shares:

  * fractional-coordinate and species utilities (``mod1``, ``unique_frac``,
    ``orbit_species`` ...), used by ``sc2dscg.common.lg_motif_constraints``,
    which does the layer-group Wyckoff search and builds the sampler-ready
    constraints,
  * ``lattice_from_template``, used by ``bond_kde.py``.

Register a new motif by adding its template to ``TEMPLATES`` at the bottom.
"""

import numpy as np

TOL = 1e-6


# ============================================================
# Basic fractional-coordinate utilities
# ============================================================

def mod1(x):
    """Reduce fractional coordinates into [0, 1)."""
    return np.mod(np.array(x, dtype=float), 1.0)


def same_frac(p, q, tol=TOL):
    """Compare two fractional coordinates modulo lattice translations."""
    d = np.array(p, dtype=float) - np.array(q, dtype=float)
    d -= np.round(d)
    return np.linalg.norm(d) < tol


def unique_frac(points, tol=TOL):
    """Remove duplicate fractional coordinates modulo lattice translations."""
    unique = []
    for p in points:
        p = mod1(p)
        if not any(same_frac(p, q, tol) for q in unique):
            unique.append(p)
    return unique


def set_equal(A, B, tol=TOL):
    """Check equality of two periodic point sets."""
    return len(A) == len(B) and all(
        any(same_frac(a, b, tol) for b in B) for a in A
    )


def subset_of(A, B, tol=TOL):
    """Check whether every point in A belongs to periodic point set B."""
    return all(any(same_frac(a, b, tol) for b in B) for a in A)


# ============================================================
# Species utilities
# ============================================================

def validate_template_species(target_sites, target_species):
    """Validate optional target_species field."""
    if target_species is None:
        return

    if len(target_sites) != len(target_species):
        raise ValueError(
            "target_species must have the same length as target_sites."
        )

    # If two user-given target coordinates are symmetry-equivalent modulo
    # translations, they must not carry different species labels.
    for i, (pi, spi) in enumerate(zip(target_sites, target_species)):
        for j, (pj, spj) in enumerate(zip(target_sites, target_species)):
            if j <= i:
                continue
            if same_frac(pi, pj) and spi != spj:
                raise ValueError(
                    f"Duplicate target site has inconsistent species: "
                    f"site {i} = {spi}, site {j} = {spj}."
                )


def species_at_point(p, target_sites_raw, target_species, tol=TOL):
    """Return the requested chemical species assigned to a target site."""
    if target_species is None:
        return None

    hits = [
        sp for q, sp in zip(target_sites_raw, target_species)
        if same_frac(p, q, tol)
    ]

    if len(hits) == 0:
        return None

    if len(set(hits)) > 1:
        raise ValueError(f"Ambiguous species assignment at {p}: {hits}")

    return hits[0]


def orbit_species(orbit, target_sites_raw, target_species, tol=TOL):
    """Return the species of an orbit if all its sites share one species."""
    if target_species is None:
        return None

    species = [
        species_at_point(p, target_sites_raw, target_species, tol)
        for p in orbit
    ]

    if any(sp is None for sp in species):
        return None

    if len(set(species)) != 1:
        return None

    return species[0]


# ============================================================
# Lattice builder
# ============================================================

def lattice_from_template(template, d_nn):
    """Build lattice matrix L from template['lattice_constraint']."""
    lc = template["lattice_constraint"]

    a = lc["a_scale"] * d_nn
    b = lc["b_scale"] * d_nn
    c = lc.get("c", 20.0)

    alpha = np.deg2rad(lc.get("alpha_deg", 90.0))
    beta = np.deg2rad(lc.get("beta_deg", 90.0))
    gamma = np.deg2rad(lc["gamma_deg"])

    ax = a
    ay = 0.0
    az = 0.0

    bx = b * np.cos(gamma)
    by = b * np.sin(gamma)
    bz = 0.0

    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz = np.sqrt(max(c ** 2 - cx ** 2 - cy ** 2, 0.0))

    L = np.array([
        [ax, bx, cx],
        [ay, by, cy],
        [az, bz, cz],
    ])

    return L


# ============================================================
# Motif templates
# ============================================================

# Template keys allowed_reps and lattice_constraint's mode, k_method and
# crystal_system are informational; no code reads them. lattice_constraint's c is not
# used for generation: the layer-group path sets c to C_FIXED from
# training_data/c_fixed.json (sc2dscg.common.lg_motif_constraints); here it
# only enters lattice_from_template, whose in-plane distances do not depend on it.

# Tetragonal Lieb lattice with Au on every site. The usable layer
# groups are {49,50,53,55,57,59,61} (LG 51 is compatible but leaves no room for a free atom).
# d_nn is the metallic nearest-neighbour distance (fcc Au) and is a FALLBACK only:
# under --bond_source data every crystal draws its own d_nn from the Alex2D
# Au-Au KDE, and this value is ignored.
lieb_tetra_au_template = {
    "name": "Lieb lattice (Tetragonal, Au)",
    "target_sites": [
        np.array([0.0, 0.0, 0.5]),
        np.array([1 / 2, 0.0, 0.5]),
        np.array([0.0, 1 / 2, 0.5]),
    ],
    "target_species": ["Au", "Au", "Au"],
    "allowed_reps": None,
    "allowed_crystal_systems": ["tetragonal"],
    "required_cn": [2, 4],
    "max_num_representatives": 3,
    "lattice_constraint": {
        "mode": "fixed_metric",
        "k_method": "tag",
        "crystal_system": "tetragonal",
        "d_nn": 2.88,
        "dnn_std": 0.05,
        "a_scale": 2.0,
        "b_scale": 2.0,
        "alpha_deg": 90.0,
        "beta_deg": 90.0,
        "gamma_deg": 90.0,
        "c": 20.0,
    },
}


# Same geometry as lieb_tetra_au; only the species differ, so the
# usable layer groups are the same ({49,50,53,55,57,59,61}).
# d_nn is the metallic nearest-neighbour distance (fcc Ag) and is a FALLBACK only:
# under --bond_source data every crystal draws its own d_nn from the Alex2D
# Ag-Ag KDE, and this value is ignored.
lieb_tetra_ag_template = {
    "name": "Lieb lattice (Tetragonal, Ag)",
    "target_sites": [
        np.array([0.0, 0.0, 0.5]),
        np.array([1 / 2, 0.0, 0.5]),
        np.array([0.0, 1 / 2, 0.5]),
    ],
    "target_species": ["Ag", "Ag", "Ag"],
    "allowed_reps": None,
    "allowed_crystal_systems": ["tetragonal"],
    "required_cn": [2, 4],
    "max_num_representatives": 3,
    "lattice_constraint": {
        "mode": "fixed_metric",
        "k_method": "tag",
        "crystal_system": "tetragonal",
        "d_nn": 2.89,
        "dnn_std": 0.05,
        "a_scale": 2.0,
        "b_scale": 2.0,
        "alpha_deg": 90.0,
        "beta_deg": 90.0,
        "gamma_deg": 90.0,
        "c": 20.0,
    },
}


kagome_template = {
    "name": "kagome lattice",
    "target_sites": [
        np.array([1 / 2, 0.0, 0.5]),
        np.array([0.0, 1 / 2, 0.5]),
        np.array([1 / 2, 1 / 2, 0.5]),
    ],
    "target_species": ["V", "V", "V"],
    "allowed_reps": None,
    "allowed_crystal_systems": ["trigonal", "hexagonal"],
    "required_cn": [3],
    "max_num_representatives": 3,
    "lattice_constraint": {
        "mode": "fixed_metric",
        "k_method": "tag",
        "crystal_system": "hexagonal",
        "d_nn": 2.5,
        "dnn_std": 0.05,        # std (A) for optional per-crystal NN-distance jitter
        "a_scale": 2,
        "b_scale": 2,
        "alpha_deg": 90.0,
        "beta_deg": 90.0,
        "gamma_deg": 120.0,
        "c": 20.0,
    },
}


cuprate_template = {
    "name": "2D cuprate",
    "target_sites": [
        np.array([0.0, 0.0, 0.5]),
        np.array([1 / 2, 0.0, 0.5]),
        np.array([0.0, 1 / 2, 0.5]),
    ],
    "target_species": ["Cu", "O", "O"],
    "allowed_reps": None,
    "allowed_crystal_systems": ["tetragonal"],
    "required_cn": [2, 4],
    "max_num_representatives": 3,
    "lattice_constraint": {
        "mode": "fixed_metric",
        "k_method": "tag",
        "crystal_system": "tetragonal",
        "d_nn": 1.92,
        "dnn_std": 0.05,        # std (A) for optional per-crystal NN-distance jitter
        "a_scale": 2.0,
        "b_scale": 2.0,
        "alpha_deg": 90.0,
        "beta_deg": 90.0,
        "gamma_deg": 90.0,
        "c": 20.0,
    },
}


# Registry: motif name -> template.  Add new motifs here.
TEMPLATES = {
    "lieb_tetra_au": lieb_tetra_au_template,
    "lieb_tetra_ag": lieb_tetra_ag_template,
    "kagome": kagome_template,
    "cuprate": cuprate_template,
}


# ============================================================
# Template lookup
# ============================================================

def get_template(name):
    """Look up a motif template by name (see TEMPLATES for the choices)."""
    if name not in TEMPLATES:
        raise KeyError(
            f"Unknown motif '{name}'. Available: {sorted(TEMPLATES)}"
        )
    return TEMPLATES[name]
