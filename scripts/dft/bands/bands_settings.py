"""The VASP settings for the band runs, in one place.

Separated from the scripts that use them so there is exactly ONE definition of
the INCAR, the k-mesh rule and the k-path construction. Import it; do not copy
values out of it.

PROVENANCE. `SCREENING_INCAR` holds the electronic tags of
`scripts/dft/workflow_DFT.py`, the workflow that produced the relaxed
structures, so these bands describe the same electronic problem those
relaxations solved. It differs from that INCAR only in EDIFF (1e-6 instead of
1e-5, see below) and in leaving out the relaxation and file-output tags, which
STATIC_OVERRIDES / NONSCF_OVERRIDES set for the band runs.

THE DELIBERATE DEVIATIONS are all here, each with its reason:

    k-spacing  0.15 -> 0.10 1/A in-plane (write_inputs.py --dk). Still
               k_z = 1: the slab is aperiodic along c, so there is nothing to
               sample there.
    EDIFF      1e-5 -> 1e-6. The non-SCF band run
               reads the charge density the SCF produces; 1e-5 is fine for
               forces and loose for that.
    NSW/IBRION relaxation tags replaced by NSW = 0, IBRION = -1. ISIF, POTIM,
               EDIFFG and LATTICE_CONSTRAINTS are DROPPED rather than set to
               something inert, so a stray relaxation cannot happen.
    LCHARG     False -> True in the static step. REQUIRED: the non-SCF step
               reads that CHGCAR.
    LORBIT     unset -> 11. REQUIRED for orbital constitutions; this is the
               tag that writes the site- and lm-projected weights.
    NEDOS      unset -> 3001, so the accompanying DOS is worth plotting.
    ISYM       -1 -> 2 for the SCF (the structures are exactly symmetrized, so
               VASP may use an irreducible k-mesh); the band run keeps -1.

CARRIED OVER UNCHANGED, and worth knowing about -- see README.md:

    ISPIN = 1  non-spin-polarized, transition metals included, matching the
               screening relaxations; magnetic structures will therefore show
               no exchange splitting.
"""
import json
import os

# ---------------------------------------------------------------------------
# The two genuinely site-specific values of the band workflow. Set them in
# site.env (see site.env.template); the fallbacks below keep every tracked
# script machine-agnostic:
#   BANDS_ROOT  where the VASP band runs live. Defaults to runs/bands inside
#               the repo. It is kept OUT of the tracked tree by .gitignore.
#   VASP_BIN    the VASP executable. Defaults to whatever `vasp_std` resolves
#               to on $PATH, so no absolute path is baked in anywhere.
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BANDS_ROOT = os.environ.get("BANDS_ROOT") or os.path.join(
    os.environ.get("SC2DSCG_ROOT", _REPO_ROOT), "runs", "bands")
VASP_BIN = os.environ.get("VASP_BIN", "vasp_std")

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- the screening INCAR of scripts/dft/workflow_DFT.py, EDIFF tightened ----
SCREENING_INCAR = {
    "GGA": None,          # plain PBE from the PAW POTCAR, not atomate2's PBEsol
    "ENCUT": None,        # = 1.3 x max(ENMAX) via PREC High
    "PREC": "High",
    "ISYM": -1,
    "ISPIN": 1,
    "EDIFF": 1e-6,        # screening used 1e-5; = write_inputs.py --ediff default
    "NELM": 100,
    "NELMDL": 10,
    "ALGO": "Fast",
    "SIGMA": 0.1,
    "ISMEAR": 0,
    # 128 ranks / KPAR 16 = 8 per k-group; 8 / NCORE 4 = NPAR 2. That is the
    # layout workflow_DFT.py describes for ONE 128-core node. Ranks must stay
    # a multiple of KPAR x NCORE = 64.
    "KPAR": 16,
    "NCORE": 4,
    "LAECHG": False,
    "LVTOT": False,
    "LELF": False,
}

STATIC_OVERRIDES = {
    "NSW": 0,
    "IBRION": -1,
    # ISYM = 2, overriding the screening protocol's -1. The protocol turns
    # symmetry OFF because as-generated geometries are only approximately
    # symmetric and VASP must not snap them. These structures are different:
    # make_structures.py already snapped them exactly, so the symmetry is real.
    #
    # It is also the right symmetry. VASP has no layer groups, but for a
    # vacuum-padded slab it does not need them: ~25 A of vacuum forbids any 3D
    # operation with a c-component, so the slab's space group has exactly the
    # layer group's operations. Payoff: an irreducible SCF k-mesh, several
    # times smaller than the full one.
    "ISYM": 2,
    "LCHARG": True,       # REQUIRED: the non-SCF step reads this
    "LWAVE": False,
    "LORBIT": 11,
    "NEDOS": 3001,
}

NONSCF_OVERRIDES = {
    "NSW": 0,
    "IBRION": -1,
    "ICHARG": 11,         # read the SCF density, do not update it
    # ISYM = -1 for the BAND run, deliberately, even though the SCF uses 2
    # (symmetry speeds up the SCF; the band path is run in full). Symmetry
    # buys nothing here and risks something: the band
    # KPOINTS is an explicit line through the BZ, chosen to be plotted in
    # order. There is no irreducible wedge to exploit along a line, so ISYM
    # cannot save time -- but if VASP decided to fold equivalent points it
    # would return fewer than requested and the plot's x-axis would silently
    # stop matching the path. No upside, real downside.
    #
    # This costs nothing: the expensive symmetry reduction already happened in
    # the SCF, and this step only re-diagonalises at fixed charge density.
    "ISYM": -1,
    "LCHARG": False,
    "LWAVE": False,
    "LORBIT": 11,         # REQUIRED: writes the projected weights
    "NEDOS": 3001,
    "ISMEAR": 0,
}


# SIGMA SEED. write_inputs.py starts each SCF at the SIGMA that custodian's
# LargeSigmaHandler settled on during that structure's own screening
# relaxation (incar_of_record.SIGMA of its DFT record). Starting from the
# protocol's 0.1 instead makes the handler fire and restart the run from
# scratch. This is legitimate only because the band structures are not
# compared quantitatively across structures: SIGMA shifts E_F and the
# occupations. --no_sigma_seed keeps the protocol value.


def kmesh_2d(structure, dk):
    """Gamma-centred (nx, ny, 1) at ~dk 1/A in-plane.

    Same formula as kpoints_gamma_2d in workflow_DFT.py, with dk passed in.
    k_z = 1 because the slab is aperiodic along c.
    """
    b1, b2, _ = structure.lattice.reciprocal_lattice.abc
    return max(1, round(b1 / dk)), max(1, round(b2 / dk)), 1


def load_manifest(symprec=0.1):
    """The make_structures.py manifest for a given symmetrization tolerance."""
    path = os.path.join(HERE, "structures", f"manifest_sym{symprec:g}.json")
    if not os.path.exists(path):
        raise SystemExit(
            f"ERROR: {path} not found.\n"
            f"  Build it first:  python scripts/dft/bands/make_structures.py "
            f"--symprec {symprec:g}")
    with open(path) as fh:
        return json.load(fh)


def build_kpoints(entry, n_per_segment, lattice_matrix=None, density=None):
    """Explicit reciprocal-mode Kpoints along this structure's 2D path.

    NOT pymatgen's HighSymmKpath, which builds a 3D path from the slab's space
    group and would include k_z points that are meaningless with 25 A of
    vacuum. The points come from the manifest, already expressed in the basis
    of the cell being run (see make_structures.py -> kpath_2d).

    With a lattice, sampling is proportional to segment length so the spacing
    is uniform along the path; `density` (points per 1/A) sets the resolution
    and keeps it the same across structures. That pairs with the band plot,
    whose x axis is the true cumulative distance in reciprocal space.
    """
    import sys
    sys.path.insert(0, HERE)
    from pymatgen.io.vasp.inputs import Kpoints
    import kpath_2d

    pts = [(lab, tuple(f)) for lab, f in entry["kpath_points_used"]]
    kpts, labels = kpath_2d.line_mode_kpoints(pts, n_per_segment,
                                              lattice_matrix, density)
    return Kpoints(comment=f"2D path {entry['kpath']} ({entry['kpath_basis']})",
                   num_kpts=len(kpts),
                   style=Kpoints.supported_modes.Reciprocal,
                   kpts=kpts, kpts_weights=[1.0] * len(kpts), labels=labels)
