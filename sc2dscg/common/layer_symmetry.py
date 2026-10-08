"""Layer-group symmetry utilities for the 2D pipeline.

Self-consistent, spglib-based replacement for SymmCD's pyxtal space-group path.
Everything is done in ONE basis: spglib's standardized conventional layer-group cell
(obtained by re-running ``spglib.get_layergroup`` on the standardized cell). This avoids
the spglib<->pyxtal layer-group convention incompatibility.

The site-symmetry one-hot reproduces pyxtal's (15 axis x 13 class) semantics
(``all_sym_directions`` / ``get_highest_symmetry``), extended by two hexagonal axes to
17 x 13 (the discrete-diffusion code's SITE_SYMM_AXES=17, SITE_SYMM_PGS=13) -- but each
operation's type/axis is computed from its CARTESIAN (orthogonal) matrix, because
hexagonal rotations are non-orthogonal in fractional coordinates -- which is exactly where
pyxtal's fractional axis parser fails.

Provenance: the Cartesianization below is a change of basis for classifying the
axes of site-symmetry operations (ITA Vol. A Ch. 9 Sec 9.1.1). It is distinct from
the hexagonal correction of SLayerGen Sec 4.4, which uses the same basis
B = [[1,-1/2,0],[0,sqrt(3)/2,0],[0,0,1]] for group-wrapped-normal coordinate scores;
that correction is not implemented in this repository (coordinate diffusion uses the
plain wrapped normal, diff_utils.d_log_p_wrapped_normal).
"""
import numpy as np
import spglib
import torch
from pymatgen.core import Structure, Lattice

# Symmetry directions (fractional/crystal). Rows 0-14 are pyxtal's all_sym_directions
# verbatim (so non-hexagonal encodings match pyxtal exactly); rows 15-16 ADD the two
# hexagonal in-plane axes [1,2,0],[2,1,0] that pyxtal's fixed set omits -- these are
# required by hexagonal layer-group site symmetries. Non-hexagonal ops never align with
# rows 15-16, so those rows stay class '1' and non-hex encodings are unchanged.
#
# Provenance of the added rows: International Tables for Crystallography Vol. A,
# Table 2.2.4.1 (p. 19, lattice symmetry directions). The hexagonal family's secondary
# set is {[100],[010],[-1-10]} and its tertiary set {[1-10],[120],[-2-10]}; up to sign
# those are rows 0, 1, 8 and 7, 15, 16. Independently, the complete set of stabilizer
# axes observed over all 80 layer groups is {[001],[100],[010],[110],[1-10],[120],[210]},
# which is exactly that secondary+tertiary set. pyxtal's rows 13-14 ([1,-2,0],[2,-1,0])
# are NOT standard hexagonal directions and never activate here; they are kept only so
# that rows 0-14 stay index-compatible with pyxtal/SymmCD.
# Matching happens in CARTESIAN space (dirs_cart = M @ SYM_DIRECTIONS.T below), which is
# what forces the extension: with 15 rows, stabilizer_to_one_hot raises "axis matches no
# symmetry direction" on real hexagonal layer-group sites.
SYM_DIRECTIONS = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
    [1, -1, 0], [1, 1, 0], [0, 1, -1], [0, 1, 1],
    [-1, 0, 1], [1, 0, 1], [1, -2, 0], [2, -1, 0],
    [1, 2, 0], [2, 1, 0],
], dtype=float)

# 10 element-symbol columns, in pyxtal's to_matrix_representation order.
ELEM = ['1', '-1', '2', 'm', '3', '4', '-4', '-3', '6', '-6']
# 13 site-symmetry classes -> reference presence patterns (pyxtal get_highest_symmetry).
REF_PATTERNS = [
    (np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]), '1'),
    (np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]), '-1'),
    (np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0]), '2'),
    (np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0]), 'm'),
    (np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0]), '3'),
    (np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0]), '2/m'),
    (np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0]), '4'),
    (np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0]), '-4'),
    (np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 0]), '-3'),
    (np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0]), '6'),
    (np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 1]), '-6'),
    (np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0]), '4/m'),
    (np.array([1, 1, 1, 1, 1, 0, 0, 1, 1, 1]), '6/m'),
]
N_AXES, N_SS = 17, 13  # 15 pyxtal directions + 2 hexagonal (see SYM_DIRECTIONS)


def _rotation_order_and_axis(Rc):
    """(order, axis) of a proper Cartesian rotation Rc (det=+1, orthogonal)."""
    t = np.clip((np.trace(Rc) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(t)
    if ang < 1e-4:
        return 1, None  # identity
    order = int(round(2 * np.pi / ang))
    # axis = eigenvector of eigenvalue +1
    w, v = np.linalg.eig(Rc)
    axis = None
    for i in range(3):
        if abs(w[i].real - 1.0) < 1e-3 and abs(w[i].imag) < 1e-3:
            axis = v[:, i].real
            break
    if axis is None:  # 180 deg fallback: axis from (Rc+I)
        M = Rc + np.eye(3)
        axis = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
    return order, axis / np.linalg.norm(axis)


def analyze_op(Rc):
    """Classify an orthogonal Cartesian op. -> (kind, elem_symbol, axis or None).

    kind in {'identity','inversion','rotation','rotoinversion'}.
    """
    det = round(np.linalg.det(Rc))
    if det == 1:
        order, axis = _rotation_order_and_axis(Rc)
        if order == 1:
            return 'identity', '1', None
        return 'rotation', {2: '2', 3: '3', 4: '4', 6: '6'}[order], axis
    else:  # det == -1
        if np.allclose(Rc, -np.eye(3), atol=1e-3):
            return 'inversion', '-1', None
        order, axis = _rotation_order_and_axis(-Rc)  # proper part
        # rotoinversion of rotation_order n; n==2 is a mirror 'm' (axis = plane normal)
        return 'rotoinversion', {2: 'm', 3: '-3', 4: '-4', 6: '-6'}[order], axis


def stabilizer_to_one_hot(stab_rots_frac, lattice_matrix_columns):
    """(17,13) one-hot for a site whose stabilizer point-rotations (fractional, integer)
    are ``stab_rots_frac``. ``lattice_matrix_columns`` M has lattice vectors as COLUMNS
    (x_cart = M @ x_frac)."""
    M = np.asarray(lattice_matrix_columns, dtype=float)
    Minv = np.linalg.inv(M)
    dirs_cart = (M @ SYM_DIRECTIONS.T).T
    dirs_cart /= np.linalg.norm(dirs_cart, axis=1, keepdims=True)

    mat = np.zeros((N_AXES, len(ELEM)), dtype=int)
    mat[:, 0] = 1  # identity on every axis
    inversion = False
    for R in stab_rots_frac:
        Rc = M @ np.asarray(R, dtype=float) @ Minv
        kind, sym, axis = analyze_op(Rc)
        if kind == 'identity':
            continue
        if kind == 'inversion':
            inversion = True
            continue
        a = axis / np.linalg.norm(axis)
        j = int(np.argmax(np.abs(dirs_cart @ a)))
        if not np.isclose(abs(dirs_cart[j] @ a), 1.0, atol=1e-2):
            raise ValueError(f"axis {axis} matches no symmetry direction")
        mat[j, ELEM.index(sym)] = 1
    if inversion:
        mat[:, 1] = 1

    one_hot = np.zeros((N_AXES, N_SS), dtype=int)
    for i in range(N_AXES):
        for k, (pat, _) in enumerate(REF_PATTERNS):
            if np.array_equal(mat[i], pat):
                one_hot[i, k] = 1
                break
        else:
            raise ValueError(f"axis {i} pattern {mat[i]} matches no site-symmetry class")
    return one_hot


# --------------------------------------------------------------------------------------
# Step 1: structure -> layer-group symmetry info (SymmCD get_symmetry_info analog)
# --------------------------------------------------------------------------------------
LATTICE_TYPE = {**{n: 'triclinic' for n in (1, 2)},
                **{n: 'monoclinic' for n in range(3, 19)},
                **{n: 'orthorhombic' for n in range(19, 49)},
                **{n: 'tetragonal' for n in range(49, 65)},
                **{n: 'hexagonal' for n in range(65, 81)}}
# 5 layer-group crystal systems (one-hot order for group conditioning).
CRYSTAL_SYSTEMS = ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'hexagonal']


def _close(a, b, tol=0.1):
    """Equal fractional points: xy periodic (mod 1), z aperiodic (no wrap)."""
    d = np.asarray(a) - np.asarray(b)
    d[:2] -= np.round(d[:2])
    return np.linalg.norm(d) < tol


def _z_recenter_delta(z):
    """Circular shift Delta (mod 1) that makes ``z`` contiguous (cut at the largest gap,
    same as prepare_alex2d.py's ``layer_center``) and centers its mean at 0.5."""
    z = np.asarray(z) % 1.0
    if len(z) > 1:
        zs = np.sort(z)
        gaps = np.diff(np.concatenate([zs, [zs[0] + 1.0]]))
        cut = (zs[np.argmax(gaps)] + 0.5 * gaps.max()) % 1.0
    else:
        cut = (z[0] + 0.5) % 1.0
    contig_mean = ((z - cut) % 1.0).mean()
    return (0.5 - contig_mean - cut) % 1.0


def canonicalize_aperiodic_z(frac_coords, num_atoms):
    """Export-time aperiodic-z canonicalization -- THE SHARED
    implementation for every downstream consumer of raw generation output
    (scripts/convert_gen_to_cif.py, scripts/validate_gen_2d.py,
    eval/common.py::load_generated_pt). Do not re-implement this logic at any
    call site.

    A naive per-atom ``frac_coords[:, 2] %= 1.0`` would split a contiguous thin
    layer across the z=0/1 boundary whenever an atom's raw z straddles an
    integer; this function avoids that.

    For each crystal (a contiguous ``num_atoms[i]``-atom block of
    ``frac_coords``), computed on the RAW z BEFORE any modulo operation:

      - ``raw_z_span = max(z) - min(z)``.
      - If ``raw_z_span < 1``: apply the SAME largest-gap-cut +
        recenter-to-0.5 transform (``_z_recenter_delta``, above) that
        ``lg_frame.table_layergroup_symmetry_info`` already applies to real
        training structures at preprocessing time -- generation-time export uses
        the identical convention as training-time ground truth. This is a
        rigid per-crystal translation (mod 1) with the branch cut placed
        inside the largest vacuum gap, so it preserves every intra-layer
        pairwise z separation and the overall layer thickness exactly.
      - If ``raw_z_span >= 1``: information is provably, irreversibly lost by
        ANY bounded [0,1) representation (two genuinely different physical
        layers can alias to the same wrapped output). z is left
        UNCHANGED (raw, literal, unwrapped) for that crystal, so it is
        naturally caught and rejected by ``Crystal.get_structure()``'s
        existing ``(frac_coords > 1).any() / (frac_coords < 0).any()`` check
        downstream, rather than being silently coerced into an
        apparently-valid but physically wrong structure.

    x, y are never touched.

    Returns ``(new_frac_coords, valid_mask)`` where ``new_frac_coords`` has
    the same type/shape/dtype as the input, and ``valid_mask[i]`` is False for
    every crystal with ``raw_z_span >= 1`` (whose z was left untouched, raw,
    for diagnostics -- not silently wrapped into looking valid)."""
    is_torch = hasattr(frac_coords, "detach")
    out = frac_coords.clone() if is_torch else np.array(frac_coords, copy=True)
    num_atoms_list = num_atoms.tolist() if hasattr(num_atoms, "tolist") else list(num_atoms)
    valid_mask = np.ones(len(num_atoms_list), dtype=bool)

    start = 0
    for ci, n in enumerate(num_atoms_list):
        end = start + n
        if n > 0:
            z_slice = out[start:end, 2]
            z_np = z_slice.detach().cpu().numpy() if is_torch else np.asarray(z_slice)
            raw_span = float(z_np.max() - z_np.min()) if n > 1 else 0.0
            if raw_span < 1.0:
                delta = _z_recenter_delta(z_np)
                new_z = (z_np + delta) % 1.0
                if is_torch:
                    out[start:end, 2] = torch.as_tensor(new_z, dtype=out.dtype, device=out.device)
                else:
                    out[start:end, 2] = new_z
            else:
                valid_mask[ci] = False  # raw_z_span >= 1: leave z untouched, flag invalid
        start = end
    return out, valid_mask

def standardized_layergroup(structure, symprec=0.1):
    """spglib layer-group analysis in ONE self-consistent basis.

    Returns dict with the standardized conventional cell and the conventional-cell
    operations (obtained by re-running get_layergroup on the standardized cell, so ops and
    positions share a basis). Keys: number, std_lattice(3x3 rows=vectors), std_positions,
    std_types, rotations, translations, equivalent_atoms, wyckoffs.
    """
    cell = (structure.lattice.matrix, structure.frac_coords,
            [s.specie.Z for s in structure])
    ds = spglib.get_layergroup(cell, aperiodic_dir=2, symprec=symprec)
    std = (np.array(ds['std_lattice']), np.array(ds['std_positions']),
           list(ds['std_types']))
    ds2 = spglib.get_layergroup(std, aperiodic_dir=2, symprec=symprec)
    return {
        'number': ds2['number'],
        'std_lattice': np.array(ds2['std_lattice']),
        'std_positions': np.array(ds2['std_positions']),
        'std_types': np.array(ds2['std_types']),
        'rotations': np.array(ds2['rotations']),
        'translations': np.array(ds2['translations']),
        'equivalent_atoms': np.array(ds2['equivalent_atoms']),
        'wyckoffs': list(ds2['wyckoffs']),
    }


def _stabilizer_rots(R, T, x, tol=0.1):
    return [r for r, t in zip(R, T) if _close(r @ x + t, x, tol)]


def _orbit(R, T, x, tol=0.1):
    """Distinct orbit members of x and, for each, ONE generating op (R,t)."""
    members, ops = [], []
    for r, t in zip(R, T):
        p = r @ x + t
        p[:2] = p[:2] % 1.0
        if not any(_close(p, q, tol) for q in members):
            members.append(p)
            ops.append((r, t))
    return members, ops


def get_layergroup_symmetry_info(structure, symprec=0.1, num_repr=0):
    """Layer-group analog of SymmCD's ``get_symmetry_info``.

    Returns (crystal, sym_info, dummy_repr_ind, dummy_origin_ind, identifier), where
    ``crystal`` is the standardized conventional cell and ``sym_info`` has the same keys
    SymmCD's space-group path produces, but with:
      - 'spacegroup' = the LAYER-group number (1..80),
      - 'site_symm_binarys' = (17,13) one-hots from ``stabilizer_to_one_hot``.
    """
    d = standardized_layergroup(structure, symprec)
    lg = d['number']
    R, T, pos, typ = d['rotations'], d['translations'], d['std_positions'], d['std_types']
    eq, wyck = d['equivalent_atoms'], d['wyckoffs']
    Mcol = d['std_lattice'].T  # columns = lattice vectors

    species, coords, matrices, anchors, identifier = [], [], [], [], []
    hmwyckoffs, labels, site_symm_binarys = [], [], []
    for uid, rep in enumerate(np.unique(eq)):
        i = int(rep)
        rots = _stabilizer_rots(R, T, pos[i])
        one_hot = stabilizer_to_one_hot(rots, Mcol)
        members, ops = _orbit(R, T, pos[i])
        mult = int((eq == rep).sum())  # spglib multiplicity in the conventional cell
        label = f"{mult}{wyck[i]}"
        anchor = len(matrices)
        for p, (r, t) in zip(members, ops):
            aff = np.eye(4)
            aff[:3, :3] = r
            aff[:3, 3] = t
            species.append(int(typ[i]))
            coords.append(p)
            matrices.append(aff)
            anchors.append(anchor)
            identifier.append(uid)
            hmwyckoffs.append(wyck[i])
            labels.append(label)
            site_symm_binarys.append(one_hot)

    # z-recentering: spglib's std-cell origin convention is chosen purely from the
    # layer group's symmetry (e.g. an inversion center or mirror at z=0), with no
    # awareness of the physical layer-centering already applied upstream
    # (prepare_alex2d.py's layer_center, mean z=0.5). For layer groups whose spglib
    # origin lands away from 0.5, this can split one thin, contiguous layer across the
    # z=0/1 periodic boundary once cached as raw (unwrapped) floats. Since the
    # aperiodic-z diffusion never wraps z, this corrupts the training target.
    # Re-apply the same contiguity+centering transform prepare_alex2d.py uses, on the
    # FINAL orbit-expanded real-atom coordinates only (dummy padding, added below, is
    # excluded since it's random placeholder, not physical). Done here -- after all
    # (R,T)-dependent stabilizer/orbit/site-symmetry computation above is finished --
    # so the group-theoretic machinery (which uses spglib's native, unshifted
    # convention throughout) needs no adjustment at all.
    if coords:
        real_coords = np.array(coords)
        delta = _z_recenter_delta(real_coords[:, 2])
        # The final %1.0 is required, not optional: `delta` is only correct mod 1 (it
        # folds in a per-element contiguity wrap, see _z_recenter_delta), so without
        # it the whole structure can land uniformly one integer off from z=0.5 (e.g.
        # centered at -0.5) -- consistent WITHIN the structure but inconsistent
        # ACROSS structures, which corrupts the training target just the same.
        real_coords[:, 2] = (real_coords[:, 2] + delta) % 1.0
        coords = list(real_coords)

    gt_num_coords = len(coords)
    if num_repr:  # pad with dummy representatives (SymmCD convention)
        for _ in range(num_repr - gt_num_coords):
            species.append(0)
            coords.append(np.random.uniform(size=3))
            matrices.append(np.eye(4))
            anchors.append(len(matrices) - 1)
            identifier.append(-1)
            hmwyckoffs.append('1')
            labels.append('1a')
            site_symm_binarys.append(np.zeros((N_AXES, N_SS), dtype=int))

    coords = np.array(coords)
    coords[:, :2] %= 1.0
    crystal = Structure(lattice=Lattice(d['std_lattice']),
                        species=[max(z, 1) for z in species], coords=coords,
                        coords_are_cartesian=False)
    sym_info = {
        'anchors': np.array(anchors),
        'wyckoff_ops': np.array(matrices),
        'spacegroup': lg,                    # layer-group number (reuses SymmCD key)
        'hmwyckoffs': hmwyckoffs,
        'site_symm_binarys': site_symm_binarys,
        'labels': labels,
        'number_representatives': gt_num_coords,
        'sg_binary': group_binary_repr(R, Mcol, lg),  # layer-group conditioning (226-d)
    }
    if num_repr:
        dro = np.array([0] * num_repr, dtype=int)
        drr = np.array([0] * gt_num_coords + [1] * (num_repr - gt_num_coords), dtype=int)
    else:
        dro = np.zeros(gt_num_coords, dtype=int)
        drr = np.zeros(gt_num_coords, dtype=int)
    return crystal, sym_info, drr, dro, np.array(identifier)


# --------------------------------------------------------------------------------------
# Group-level conditioning (SymmCD get_spacegroup_binary_repr analog)
# --------------------------------------------------------------------------------------
LG_CONDITION_DIM = len(CRYSTAL_SYSTEMS) + N_AXES * N_SS  # 5 + 17*13 = 226


def group_binary_repr(rotations, lattice_matrix_columns, lg_number):
    """Layer-group conditioning vector: [crystal-system one-hot (5)] + [point-group
    fingerprint (17x13 flattened)]. The fingerprint encodes the group's point group (all
    unique rotation parts) with the SAME axis/class scheme as the site-symmetry one-hot, so
    it is self-consistent with `stabilizer_to_one_hot`. Analogous to SymmCD's
    get_spacegroup_binary_repr (lattice-type one-hot + point-group matrix representation)."""
    sys_oh = np.zeros(len(CRYSTAL_SYSTEMS), dtype=int)
    sys_oh[CRYSTAL_SYSTEMS.index(LATTICE_TYPE[lg_number])] = 1
    uniq = {tuple(np.round(r).astype(int).ravel()) for r in rotations}
    rots = [np.array(u, dtype=float).reshape(3, 3) for u in uniq]
    pg = stabilizer_to_one_hot(rots, lattice_matrix_columns).ravel()
    return np.concatenate([sys_oh, pg]).astype(np.float32)
