"""Shared utilities for the SLayerGen-methodology evaluation suite.

Self-contained: imports only from this repository's own ``sc2dscg``/``scripts``
(read-only). All evaluation logic lives
here and in the sibling scripts in this directory.

Run under the main environment (see ../README.md; needs pymatgen, spglib,
smact -- the stack the rest of this repo's scripts use). The separate MLIP
pipeline (relaxation / energy / phonons, mlip_*.py in this same directory)
runs under a second, separate environment instead, since Orb-v3 requires
torch>=2.6, incompatible with the main environment's pinned torch 2.1.0/cu118
stack.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
import yaml
from pymatgen.core import Lattice, Structure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_DATA = os.path.join(EVAL_ROOT, "data")
EVAL_RUNS = os.path.join(EVAL_ROOT, "runs")

# Required before importing anything under sc2dscg (hydra config dir resolution) --
# same convention as scripts/*.py.
os.environ.setdefault("PROJECT_ROOT", ROOT)
os.environ.setdefault("WANDB_DIR", os.path.join(ROOT, "runs", "wandb"))
os.environ.setdefault("WANDB_MODE", "offline")
os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_utils import get_crystals_list, smact_validity  # noqa: E402
from sc2dscg.common.layer_symmetry import get_layergroup_symmetry_info, canonicalize_aperiodic_z  # noqa: E402

C_FIXED = json.load(open(os.path.join(ROOT, "training_data", "c_fixed.json")))["c_fixed"]
N_LAYER_GROUPS = 80
# Layer groups left out of training, generation, metrics and figures: those whose
# lattice does not require alpha = beta = 90 (conf/data/alex_2d.yaml exclude_layer_groups).
# A generated structure detected in one of them (e.g. after relaxation) is kept and
# labelled EXCLUDED_LABEL, not dropped.
EXCLUDED_LGS = frozenset(yaml.safe_load(open(os.path.join(ROOT, "conf", "data", "alex_2d.yaml")))["exclude_layer_groups"])
ALLOWED_LGS = [lg for lg in range(1, N_LAYER_GROUPS + 1) if lg not in EXCLUDED_LGS]
EXCLUDED_LABEL = "excluded LG"


# ----------------------------------------------------------------------------
# Loading generated samples
# ----------------------------------------------------------------------------

def load_generated_pt(pt_path):
    """Load an eval_gen_*.pt (produced by scripts/generation.py or
    scripts/constrained_generation.py) into a list of crystal-array dicts + the
    conditioning layer groups."""
    d = torch.load(pt_path, map_location="cpu")
    # Aperiodic z is UNWRAPPED by design (see scripts/validate_gen_2d.py); a
    # naive `%1` here would split contiguous thin layers across the z=0/1
    # boundary. Use the shared, gap-aware
    # canonicalization instead -- do not reintroduce a local `%1` here.
    frac_coords, _valid_mask = canonicalize_aperiodic_z(d["frac_coords"], d["num_atoms"])
    crys_list = get_crystals_list(
        frac_coords, d["atom_types"], d["lengths"], d["angles"], d["num_atoms"])
    cond_lg = d["spacegroups"].tolist() if "spacegroups" in d else [None] * len(crys_list)
    return crys_list, cond_lg


def crystal_dict_atom_types(cd):
    atom_types = cd["atom_types"]
    if hasattr(atom_types, "shape") and len(atom_types.shape) > 1:
        atom_types = np.argmax(atom_types, axis=-1) + 1
    return np.asarray(atom_types)


def crystal_dict_to_structure(cd):
    """crys_array_dict -> pymatgen Structure, or None if it can't be constructed.
    Mirrors compute_metrics.Crystal.get_structure's basic sanity checks without
    the (slow) fingerprinting compute_metrics.Crystal also does."""
    atom_types = crystal_dict_atom_types(cd)
    lengths, angles, frac = cd["lengths"], cd["angles"], cd["frac_coords"]
    if len(atom_types) == 0 or len(atom_types) > 30:
        return None
    if (atom_types < 1).any() or (atom_types > 94).any():
        return None
    lengths_l = np.asarray(lengths).tolist()
    angles_l = np.asarray(angles).tolist()
    # NaN/inf FIRST: every comparison against NaN is False, so the bounds below
    # silently pass a NaN lattice through (raw generations can carry NaN
    # lengths/angles), and it then raises deep inside pymatgen's LLL
    # reduction when distance_matrix is first touched. Mirrors the same check in
    # scripts/compute_metrics.py::Crystal.get_structure.
    if not np.isfinite(lengths_l).all() or not np.isfinite(angles_l).all():
        return None
    if min(lengths_l) < 1 or max(lengths_l) > 1000:
        return None
    if any(a <= 0 or a >= 180 for a in angles_l):
        return None
    frac = np.asarray(frac)
    if np.isnan(frac).any() or np.isinf(frac).any():
        return None
    if (frac > 1).any() or (frac < 0).any():
        return None
    try:
        st = Structure(lattice=Lattice.from_parameters(*(lengths_l + angles_l)),
                       species=atom_types, coords=frac, coords_are_cartesian=False)
    except Exception:
        return None
    if st.volume < 0.1:
        return None
    return st


# ----------------------------------------------------------------------------
# Validity: SLayerGen's exact two-sided structural-validity bound.
# ----------------------------------------------------------------------------

def structural_validity_slayergen(structure, lo=0.5, hi=7.5):
    """'all atomic nearest-neighbor distances between 0.5A and 7.5A' (Sec 5 Metrics).
    Differs from this repo's own structure_validity (scripts/eval_utils.py), which only
    enforces the lower bound. Every metric in eval/ uses this two-sided bound, as
    SLayerGen does (README.md, "Conventions that change the numbers by large
    factors")."""
    dist_mat = structure.distance_matrix
    n = dist_mat.shape[0]
    if n == 1:
        return True  # no pair distances to check
    dist_mat = dist_mat + np.diag(np.full(n, np.inf))
    nn_dist = dist_mat.min(axis=1)  # each atom's nearest-neighbor distance
    return bool(((nn_dist >= lo) & (nn_dist <= hi)).all())


def compositional_validity(atom_types):
    elem_counter = Counter(atom_types.tolist())
    if len(elem_counter) == 0:
        return False
    elems, counts = zip(*sorted(elem_counter.items()))
    counts = np.array(counts)
    counts = counts / np.gcd.reduce(counts)
    try:
        return bool(smact_validity(elems, tuple(counts.astype(int).tolist())))
    except Exception:
        return False


def validity(structure, atom_types):
    try:
        sv = structural_validity_slayergen(structure)
    except Exception:
        # A NaN/degenerate lattice makes pymatgen's LLL reduction raise
        # ValueError deep inside distance_matrix rather than return a normal
        # False. Mirrors the try/except in compositional_validity: a structure
        # that cannot even be evaluated is not structurally valid, and one bad
        # structure must not crash validity-checking for a whole batch.
        # (crystal_dict_to_structure rejects non-finite lattice params up
        # front; this is the backstop for structures built elsewhere.)
        sv = False
    cv = compositional_validity(atom_types)
    return cv, sv, (cv and sv)


# ----------------------------------------------------------------------------
# Geometry filter: close contact + single 2D component.
#
# ENFORCED BY DEFAULT, as the screening stage between validity and relaxation
# (order as in prescreen.sh):
#   construct -> SMACT + NN in [0.5, 7.5] A   =  "Valid"
#             -> rho >= K_COLLISION AND single 2D component @ MONOLAYER_K   <- here
#             -> repad -> relax -> hull -> phonon -> dedup + novelty
#
# Both tests use ASE's covalent_radii table and in-plane-only periodicity
# (pbc = [True, True, False], matching this project's layer-group convention).
# This is the single source of truth; prescreen_structures.py holds a standalone
# copy of the same two predicates for the separate MLIP environment. The two
# must be kept in step by hand.
# ----------------------------------------------------------------------------

# P1 of rho over the real Alex2D TRAINING structures of the 67-group re-split
# (training_data/alex_2d; find_collision_k.py writes eval/runs/collision_k_training.json),
# so ~1% of real training structures fail by construction. A fixed k=1.0 would flag
# most real training structures, i.e. it would not discriminate.
K_COLLISION = 0.8093977923245377

# Bond-cutoff scale for the Larsen et al. (PRM 3, 034003 (2019)) bonding-graph
# dimensionality test, calibrated on the full Alex2D training set of the 67-group
# re-split (training_data/alex_2d; eval/monolayer_k_full_train/: P99 of the
# per-structure minimal-connecting-k distribution x 1.05). The C2DB literature
# value 1.35 is available as MONOLAYER_K_C2DB but is miscalibrated for this
# dataset's chemistry (81.5% pass rate on known-good single monolayers, vs 99%+ at
# the value below; eval/monolayer_k_full_train/results_rebuilt_split.json).
MONOLAYER_K = 2.342
MONOLAYER_K_C2DB = 1.35


def _structure_to_atoms_2d(structure):
    """pymatgen Structure -> ASE Atoms with in-plane-only periodicity."""
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.pbc = [True, True, False]
    return atoms


def min_bond_ratio(structure):
    """rho = min over atom pairs i<j of d_ij / (r_i^cov + r_j^cov), with d_ij the
    minimum-image distance under in-plane periodic boundary conditions and r^cov
    from ASE's covalent_radii. Fewer than 2 atoms -> inf (nothing to check)."""
    from ase.data import covalent_radii
    atoms = _structure_to_atoms_2d(structure)
    n = len(atoms)
    if n < 2:
        return float("inf")
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    rsum = r[:, None] + r[None, :]
    np.fill_diagonal(d, np.inf)
    return float((d / rsum).min())


def single_monolayer(structure, k=MONOLAYER_K):
    """True iff the bond graph (two atoms bonded when d_ij < k*(r_i+r_j)) forms
    exactly ONE connected component AND that component is of dimensionality 2D.
    Larsen et al. method as implemented by ASE's isolate_components. Any
    exception counts as a failure."""
    from ase.geometry.dimensionality import isolate_components
    try:
        comps = isolate_components(_structure_to_atoms_2d(structure), kcutoff=k)
        return bool(set(comps.keys()) == {"2D"} and len(comps["2D"]) == 1)
    except Exception:
        return False


def geometry_validity(structure, k_collision=K_COLLISION, monolayer_k=MONOLAYER_K):
    """(no_close_contact, is_single_monolayer, passes_both) for one structure.

    A structure that cannot be evaluated at all counts as failing both tests --
    same convention as single_monolayer's own except branch, and it keeps one
    pathological structure from aborting a whole batch."""
    try:
        rho = min_bond_ratio(structure)
    except Exception:
        return False, False, False
    ncc = bool(rho >= k_collision)
    mono = single_monolayer(structure, k=monolayer_k)
    return ncc, mono, (ncc and mono)


# ----------------------------------------------------------------------------
# Layer-group detection + Wyckoff templates (used by JSD_G and U.N. Template)
# ----------------------------------------------------------------------------

def detect_layer_group_and_template(structure, symprec=0.1):
    """Layer group number (1-80) + Counter of occupied-Wyckoff-position labels
    (one entry per symmetrically-unique orbit, following the same convention as
    scripts/compute_metrics.py's CrystalWPTemplates for the 3D case,
    but using spglib's layer-group machinery (get_layergroup_symmetry_info) instead
    of pyxtal's 3D Group(). Returns (None, None) if detection fails."""
    try:
        _, sym_info, _, _, identifiers = get_layergroup_symmetry_info(
            structure, symprec=symprec, num_repr=0)
    except Exception:
        return None, None
    lg = int(sym_info["spacegroup"])
    labels = sym_info["labels"]
    seen = set()
    wp_labels = []
    for uid, label in zip(identifiers, labels):
        if uid in seen:
            continue
        seen.add(uid)
        wp_labels.append(label)
    return lg, Counter(wp_labels)


def template_key(lg, wp_counter):
    return (lg, frozenset(wp_counter.items()))


# ----------------------------------------------------------------------------
# Layer-specific distributional-metric ingredients (thickness, areal density)
# ----------------------------------------------------------------------------

def monolayer_thickness_angstrom(structure):
    """Cartesian z-extent (Angstrom) of the single contiguous layer, using the same
    largest-consecutive-gap contiguity method used by this project's own Alex2D
    data-preparation step (SLayerGen Appendix 7.8.1), re-implemented here so it
    also works on possibly-imperfect generated structures."""
    z = np.sort(structure.frac_coords[:, 2] % 1.0)
    c_len = structure.lattice.c
    if len(z) == 1:
        return 0.0
    gaps = np.diff(np.concatenate([z, [z[0] + 1.0]]))
    biggest_gap = gaps.max()
    span_frac = 1.0 - biggest_gap  # contiguous span = everything but the largest vacuum gap
    return float(span_frac * c_len)


def areal_density_ug_per_cm2(structure):
    """Total mass / projected ab-plane area, in micrograms/cm^2 (SLayerGen W_rho)."""
    mass_amu = sum(site.specie.atomic_mass for site in structure)
    mass_ug = mass_amu * 1.66053906660e-18  # amu -> micrograms
    a, b = structure.lattice.a, structure.lattice.b
    gamma_deg = structure.lattice.gamma
    area_ang2 = a * b * np.sin(np.radians(gamma_deg))
    area_cm2 = area_ang2 * 1e-16
    return float(mass_ug / area_cm2)


def num_unique_elements(structure):
    return len(set(structure.species))


# ----------------------------------------------------------------------------
# Ground-truth (train/test) loading
# ----------------------------------------------------------------------------

def load_ground_truth(split):
    """split in {'train','test'} -> list of dicts with pre-cached fields from this
    repo's own training_data/alex_2d_all80/*_ori.pt (cif, layer group @ the cache's symprec 0.1, formation
    energy). No CSV join needed -- everything is already in the cached _ori.pt.
    EVAL_GT_ROOT (environment) selects another data folder, for a model trained on a
    different split; default training_data/alex_2d_all80."""
    gt_root = os.environ.get("EVAL_GT_ROOT") or os.path.join(ROOT, "training_data", "alex_2d_all80")
    path = os.path.join(gt_root, f"{split}_ori.pt")
    data = torch.load(path, map_location="cpu")
    out = []
    for row in data:
        if int(row["spacegroup"]) in EXCLUDED_LGS:
            continue
        try:
            st = Structure.from_str(row["cif"], fmt="cif")
        except Exception:
            continue
        out.append({
            "structure": st,
            "layer_group": int(row["spacegroup"]),
            "formation_energy_per_atom": row.get("formation_energy_per_atom"),
            "mp_id": row.get("mp_id"),
        })
    return out
