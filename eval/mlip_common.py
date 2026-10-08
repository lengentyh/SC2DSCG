"""Shared utilities for the MLIP-based pieces of the evaluation suite
(relaxation, single-point energy, phonon dynamical stability). Runs under a
second, separate environment (torch>=2.6, orb-models, ase, pymatgen, phonopy)
-- deliberately has NO dependency on the main sc2dscg package (which needs
torch_geometric/hydra, incompatible with this env's torch 2.6). Structures are
exchanged with the main-environment side of the pipeline as plain CIF strings
via export_valid_structures.py (this directory).
"""
import json
import os

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

EVAL_ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_DATA = os.path.join(EVAL_ROOT, "data")
EVAL_RUNS = os.path.join(EVAL_ROOT, "runs")
ROOT = os.path.dirname(EVAL_ROOT)

with open(os.path.join(ROOT, "training_data", "c_fixed.json")) as _f:
    C_FIXED = json.load(_f)["c_fixed"]  # 33.5728 A; see the Alex2D data-preparation step

ORB_MODEL_NAME = "orb_v3_conservative_inf_mpa"  # matches the paper's choice for Alex2D

# PROJECT-WIDE CONVENTION: every MLIP-side
# test or post-generation operation re-pads each structure's c-axis to ITS OWN
# measured monolayer thickness + VACUUM_ANGSTROM, matching SLayerGen Sec 5
# ("we padded the lattice c-axis to 25A of vacuum and fixed it during
# relaxation") -- NOT the training-time global c_fixed constant. Apply via
# repad_vacuum() below.
VACUUM_ANGSTROM = 25.0


def load_valid_structures(label):
    path = os.path.join(EVAL_DATA, f"valid_structures_{label}.json")
    with open(path) as f:
        payload = json.load(f)
    rows = []
    for r in payload["structures"]:
        st = Structure.from_str(r["cif"], fmt="cif")
        rows.append({"index": r["index"], "structure": st, "cond_layer_group": r["cond_layer_group"]})
    return rows


def load_orb_calculator(device="cpu", model_name=ORB_MODEL_NAME):
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator
    model = getattr(pretrained, model_name)(device=device, precision="float32-high")
    return ORBCalculator(model, device=device)


def structure_to_atoms(structure):
    return AseAtomsAdaptor.get_atoms(structure)


def atoms_to_structure(atoms):
    return AseAtomsAdaptor.get_structure(atoms)


def repad_vacuum(structure, vacuum=VACUUM_ANGSTROM):
    """Rescale c to (this structure's own measured monolayer thickness +
    `vacuum`), instead of this project's training-time global c_fixed
    constant -- mirrors SLayerGen's own MLIP-evaluation-time protocol
    (paper Sec 5 "Metrics": "we padded the lattice c-axis to 25A of vacuum
    ... during relaxation"), which pads per-structure to just enough
    vacuum rather than reusing the training-time global constant for every
    structure regardless of its own thickness.

    Finds the contiguous layer via the same largest-consecutive-gap method
    as monolayer_thickness_angstrom / prepare_alex2d.py's layer_center (not
    assumed pre-centered -- recomputed here so this is correct even if
    called on a structure that hasn't already been through
    canonicalize_aperiodic_z), recenters it to z=0.5, then rescales only
    the c-axis length (a, b, angles, and every atom's Cartesian x/y are
    unchanged).
    """
    z = structure.frac_coords[:, 2] % 1.0
    order = np.argsort(z)
    z_sorted = z[order]
    if len(z_sorted) == 1:
        thickness = 0.0
        z_centered = z.copy()
    else:
        gaps = np.diff(np.concatenate([z_sorted, [z_sorted[0] + 1.0]]))
        gap_idx = int(np.argmax(gaps))
        cut = (z_sorted[gap_idx] + gaps[gap_idx] / 2.0) % 1.0
        z_unwrapped = (z - cut) % 1.0  # contiguous span now avoids the 0/1 seam
        thickness = float((z_unwrapped.max() - z_unwrapped.min()) * structure.lattice.c)
        center = (z_unwrapped.max() + z_unwrapped.min()) / 2.0
        z_centered = z_unwrapped + (0.5 - center)

    c_old = structure.lattice.c
    c_new = thickness + vacuum
    frac = structure.frac_coords.copy()
    frac[:, 2] = 0.5 + (z_centered - 0.5) * (c_old / c_new)

    new_lattice = Lattice.from_parameters(
        structure.lattice.a, structure.lattice.b, c_new,
        structure.lattice.alpha, structure.lattice.beta, structure.lattice.gamma)
    new_structure = Structure(new_lattice, structure.species, frac, coords_are_cartesian=False)
    return new_structure, {"thickness_A": thickness, "c_original_A": c_old, "c_repadded_A": c_new}


def phonopy_atoms_to_ase(phonopy_atoms):
    """PhonopyAtoms (a finite-displacement supercell) -> ASE Atoms, for force
    evaluation via an ASE calculator (phonopy itself has no ASE dependency)."""
    from ase import Atoms
    return Atoms(symbols=phonopy_atoms.symbols,
                 cell=phonopy_atoms.cell,
                 scaled_positions=phonopy_atoms.scaled_positions,
                 pbc=True)
