"""Layer-group symmetry information of a training structure, expressed in the
frame of the Volume-E Wyckoff table (sc2dscg/common/lg_wyckoff.py).

Generation expands every predicted representative with the table's orbit
operations, so the training data must describe each orbit in that same frame:
same origin and axes, the table's multiplicity, and the table's site-symmetry
one-hot. table_layergroup_symmetry_info guarantees this; it differs from
layer_symmetry.get_layergroup_symmetry_info in three ways:

1. Operations and positions share one frame. spglib reports a dataset's
   rotations/translations in the frame of its INPUT cell but std_positions in its
   re-standardized frame; the two differ whenever re-standardizing is not the
   identity (e.g. LG 40/41: a <-> b swap plus an origin shift). Here the
   operations of every spglib call are used only with that call's input cell.
   Starting from spglib's standardized cell, the first cell of the
   re-standardization sequence in which every orbit is a table position is used
   (usually the first; the sequence normally reaches a fixed point at once).
2. Site-symmetry one-hots follow the table. In hexagonal groups the 17x13 one-hot
   depends on which orbit member it is computed at; the table's one-hot describes
   the member on the position's first form. Each orbit gets the table position
   whose first form fits one of its members exactly, and that position's one-hot.
3. Orbits come from spglib's equivalent_atoms and must match the table
   multiplicity. (layer_symmetry._orbit identifies points within 0.1 fractional,
   3.4 A along z for c = 33.6 A, so it can merge distinct mirror partners.)

The stored coordinates are the table orbit of the projected representative, so
they satisfy the table's symmetry exactly.
"""
import numpy as np
import spglib
from pymatgen.core import Lattice, Structure

from sc2dscg.common.layer_symmetry import _z_recenter_delta, group_binary_repr
from sc2dscg.common.lg_wyckoff import LG_TO_WYCKOFF_POSITIONS, _periodic_diff_norm, _wrap_xy, fit_form


class FrameError(ValueError):
    """The structure could not be expressed in the table's frame."""


def _layergroup(cell, symprec):
    ds = spglib.get_layergroup(cell, aperiodic_dir=2, symprec=symprec)
    if ds is None:
        raise FrameError("spglib found no layer group")
    return ds


def _std_cell(ds):
    return np.array(ds['std_lattice']), np.array(ds['std_positions']), list(ds['std_types'])


def assign_table_position(lg, members, tol):
    """Table Wyckoff position of one orbit (members: (m, 3) frac coords).

    Returns (wp, orbit points in table order): the table's expansion of the
    member that lies on the position's first form, matching `members`
    one-to-one within `tol` (fractional distance). Raises FrameError if none."""
    for wp in LG_TO_WYCKOFF_POSITIONS[lg]:
        if wp.mult != len(members):
            continue
        for x in members:
            p, _ = fit_form(wp.forms[0], x)
            proj = _wrap_xy(wp.forms[0][:, :3] @ p + wp.forms[0][:, 3])
            if _periodic_diff_norm(proj, x) > tol:
                continue
            pts = np.asarray(wp.expand_orbit(proj, 0))
            D = np.array([[_periodic_diff_norm(a, b) for b in members] for a in pts])
            if D.min(1).max() <= tol and D.min(0).max() <= tol:
                return wp, pts
    raise FrameError(f"LG {lg}: no table position reproduces an orbit of size {len(members)}")


def _assign_all(lg, pos, eq, tol):
    return [(rep, *assign_table_position(lg, pos[eq == rep], tol)) for rep in np.unique(eq)]


def table_layergroup_symmetry_info(structure, symprec=0.1, tol=1e-3, max_iter=4):
    """Table-frame counterpart of layer_symmetry.get_layergroup_symmetry_info,
    with the same return value (crystal, sym_info, dummy_repr_ind,
    dummy_origin_ind, identifier) and sym_info keys (no dummy padding).

    `crystal` has its layer centred at z = 0.5 and its lattice in pymatgen's
    from_parameters orientation (= data_utils.lattice_params_to_matrix).
    Raises FrameError when no cell of the sequence fits the table.
    """
    ds = _layergroup((structure.lattice.matrix, structure.frac_coords,
                      [s.specie.Z for s in structure]), symprec)
    for _ in range(max_iter):
        lat, pos, types = _std_cell(ds)
        ds = _layergroup((lat, pos, types), symprec)   # its operations act on `pos`
        lg = int(ds['number'])
        # Layer centring (prepare_alex2d.layer_center convention): contiguous
        # layer, mean z = 0.5. For groups with a z-reversing operation this is
        # the symmetry centre, which lg_z_shift.json puts at 0.5 in the table.
        pos = pos.copy()
        pos[:, 2] = (pos[:, 2] + _z_recenter_delta(pos[:, 2])) % 1.0
        try:
            orbits = _assign_all(lg, pos, np.asarray(ds['equivalent_atoms']), tol)
            break
        except FrameError as e:
            err = e
    else:
        raise err

    species, coords, matrices, anchors, identifier = [], [], [], [], []
    hmwyckoffs, labels, site_symm_binarys = [], [], []
    for uid, (rep, wp, pts) in enumerate(orbits):
        anchor = len(coords)
        one_hot = np.asarray(wp.site_symm_onehot).astype(int)
        for k, p in enumerate(pts):
            R_k, T_k = wp.ops[k]
            aff = np.eye(4)
            aff[:3, :3], aff[:3, 3] = R_k, T_k
            species.append(int(types[rep]))
            coords.append(p)
            matrices.append(aff)
            anchors.append(anchor)
            identifier.append(uid)
            hmwyckoffs.append(wp.letter)
            labels.append(f"{wp.mult}{wp.letter}")
            site_symm_binarys.append(one_hot)

    crystal = Structure(Lattice.from_parameters(*Lattice(lat).parameters), species,
                        np.asarray(coords), coords_are_cartesian=False)
    sym_info = {
        'anchors': np.array(anchors),
        'wyckoff_ops': np.array(matrices),
        'spacegroup': lg,
        'hmwyckoffs': hmwyckoffs,
        'site_symm_binarys': site_symm_binarys,
        'labels': labels,
        'number_representatives': len(coords),
        'sg_binary': group_binary_repr(np.asarray(ds['rotations']), lat.T, lg),
    }
    n = len(coords)
    return crystal, sym_info, np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.array(identifier)
