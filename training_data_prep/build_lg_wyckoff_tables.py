"""Stage 2 (run with sc2dscg-env python, has sympy+numpy+torch): turn the
transcribed Volume E tables (training_data/volume_e_raw.json) into a
per-layer-group Wyckoff/site-symmetry table, replacing pyxtal's 3D
Group(spacegroup) machinery.

That JSON is NOT distributed with this repository (Volume E is copyrighted);
transcribe it by hand from your own copy of the book and validate it with
`python training_data_prep/check_volume_e_json.py` first. The schema is
documented in training_data_prep/README.md.

For each layer group:
  - parse the general position's coordinate list -> full set of (R,T) affine
    coset-representative operations (crossed with the C-centering vectors, if
    any) -- this is the layer-group analog of spglib's rotations/translations.
  - for each Wyckoff position (incl. the general one): parse its first orbit
    entry into linear coefficients over (x,y,z); evaluate at a generic
    representative point to get stabilizer rotations (reusing
    layer_symmetry._stabilizer_rots); encode site symmetry via
    layer_symmetry.stabilizer_to_one_hot (SAME (17,13) scheme used for the
    training data, so it's dimensionally/semantically compatible with the
    model's predicted site_symm).
  - VALIDATE every position via the orbit-stabilizer theorem:
    mult(position) * |stabilizer| == mult(general position).

Output: training_data/lg_wyckoff_tables.pt (torch.save), one entry per layer group 1..80.
"""
import json
import os
import sys

import numpy as np
import sympy
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application,
)
import torch

# Repo-relative (training_data_prep/ sits one level below the repo root, like scripts/).
# Binding to the repo root keeps this script reading and writing THIS repo's
# training_data/ and importing THIS repo's sc2dscg/, wherever the repo is
# cloned.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
from sc2dscg.common.layer_symmetry import (  # noqa: E402
    stabilizer_to_one_hot, _stabilizer_rots, LATTICE_TYPE,
)

# Override with $VOLUME_E_JSON to build from a transcription kept outside the repo.
RAW_JSON = os.environ.get("VOLUME_E_JSON",
                          os.path.join(REPO_ROOT, "training_data", "volume_e_raw.json"))
OUT = os.path.join(REPO_ROOT, "training_data", "lg_wyckoff_tables.pt")

X, Y, Z = sympy.symbols("x y z")
TRANSFORMS = standard_transformations + (implicit_multiplication_application,)

# Representative numeric values for the free parameters (generic, no accidental
# coincidences like x==y or x==1/2).
REP_XYZ = {X: sympy.Rational(5128837, 10000000), Y: sympy.Rational(2718281, 10000000),
           Z: sympy.Rational(3141592, 10000000)}


def parse_field(text):
    expr = parse_expr(text, transformations=TRANSFORMS, local_dict={"x": X, "y": Y, "z": Z})
    expr = sympy.expand(expr)
    cx, cy, cz = expr.coeff(X), expr.coeff(Y), expr.coeff(Z)
    const = sympy.nsimplify(expr - cx * X - cy * Y - cz * Z)
    return cx, cy, cz, const


def parse_entry(entry_str):
    """'x,y,z' style triplet -> ((cx,cy,cz,const) x3)."""
    fields = entry_str.split(",")
    assert len(fields) == 3, entry_str
    return tuple(parse_field(f) for f in fields)


def entry_to_RT(entry_str):
    fields = parse_entry(entry_str)
    R = sympy.Matrix([[f[0], f[1], f[2]] for f in fields])
    T = sympy.Matrix([f[3] for f in fields])
    return R, T


def parse_centering(vec_str):
    """'(1/2,1/2,0)+' -> sympy 3-vector."""
    inner = vec_str.strip().rstrip("+").strip("()")
    parts = [sympy.nsimplify(parse_expr(p, transformations=TRANSFORMS)) for p in inner.split(",")]
    return sympy.Matrix(parts)


# Canonical, generic (non-accidentally-symmetric) lattice metrics per crystal
# system / layer-group monoclinic subtype (matches
# lattice_sampler.lattice_transform_and_log_prob_mask_2d exactly).
def canonical_lengths_angles(lg):
    if 1 <= lg <= 2:  # triclinic
        return (1.0, 1.3, 1.7), (80.0, 95.0, 110.0)
    if 3 <= lg <= 7:  # monoclinic/oblique: alpha=beta=90, gamma free
        return (1.0, 1.3, 1.7), (90.0, 90.0, 100.0)
    if 8 <= lg <= 18:  # monoclinic/rectangular: beta=gamma=90, alpha free
        return (1.0, 1.3, 1.7), (100.0, 90.0, 90.0)
    if 19 <= lg <= 48:  # orthorhombic
        return (1.0, 1.3, 1.7), (90.0, 90.0, 90.0)
    if 49 <= lg <= 64:  # tetragonal: a=b
        return (1.0, 1.0, 1.7), (90.0, 90.0, 90.0)
    if 65 <= lg <= 80:  # hexagonal: a=b, gamma=120
        return (1.0, 1.0, 1.7), (90.0, 90.0, 120.0)
    raise ValueError(lg)


def lattice_matrix_columns(lengths, angles_deg):
    """Same convention as data_utils.lattice_params_to_matrix_torch (rows=a,b,c
    in Cartesian), transposed to columns-as-vectors for stabilizer_to_one_hot."""
    a, b, c = lengths
    alpha, beta, gamma = np.deg2rad(angles_deg)
    ca, cb, cg = np.cos(alpha), np.cos(beta), np.cos(gamma)
    sa, sb = np.sin(alpha), np.sin(beta)
    val = np.clip((ca * cb - cg) / (sa * sb), -1.0, 1.0)
    gamma_star = np.arccos(val)
    va = np.array([a * sb, 0.0, a * cb])
    vb = np.array([-b * sa * np.cos(gamma_star), b * sa * np.sin(gamma_star), b * ca])
    vc = np.array([0.0, 0.0, c])
    rows = np.stack([va, vb, vc])  # rows = vectors
    return rows.T  # columns = vectors


def build_group_ops(entries, centering_vecs):
    """entries: list of 'x,y,z' general-position strings (n_explicit of them).
    centering_vecs: list of sympy 3-vectors (translations), length n_cent.
    Returns list of (R (3x3 sympy Matrix), T (3 sympy Matrix)) of length
    n_explicit*n_cent, T reduced mod 1 (xy) / kept exact for z (aperiodic)."""
    ops = []
    for e in entries:
        R, T = entry_to_RT(e)
        for cv in centering_vecs:
            Tc = T + cv
            Tc = sympy.Matrix([sympy.Mod(Tc[0], 1), sympy.Mod(Tc[1], 1), Tc[2]])
            ops.append((R, Tc))
    return ops


def to_float_point(fields, subs):
    return np.array([float(sympy.nsimplify(f[0] * subs[X] + f[1] * subs[Y] + f[2] * subs[Z] + f[3]))
                      for f in fields])


def main(out_path=OUT):
    with open(RAW_JSON) as f:
        raw = json.load(f)["results"]

    out = {}
    n_ok, n_fail = 0, 0
    for lg_str, v in raw.items():
        lg = int(lg_str)
        try:
            centering = [parse_centering(s) for s in v["centering_vectors"]]
            general_row = next(r for r in v["rows"] if r["mode"] == "general")
            R_ops = build_group_ops(general_row["entries"], centering)
            general_mult = general_row["mult"]
            assert len(R_ops) == general_mult, (lg, len(R_ops), general_mult)
            R_list = [np.array(R.tolist(), dtype=float) for R, T in R_ops]
            T_list = [np.array(T.tolist(), dtype=float).ravel() for R, T in R_ops]

            lengths, angles = canonical_lengths_angles(lg)
            Mcol = lattice_matrix_columns(lengths, angles)

            positions = []
            for row in v["rows"]:
                fields = parse_entry(row["entries"][0])
                rep_point = to_float_point(fields, REP_XYZ)
                stab = _stabilizer_rots(R_list, T_list, rep_point, tol=1e-6)
                assert row["mult"] * len(stab) == general_mult, \
                    (lg, row["letter"], row["mult"], len(stab), general_mult)
                one_hot = stabilizer_to_one_hot(stab, Mcol)
                field_coeffs = np.array(
                    [[float(f[0]), float(f[1]), float(f[2]), float(f[3])] for f in fields]
                )  # (3,4): rows=x,y,z OUTPUT components; cols=[cx,cy,cz,const]
                positions.append(dict(
                    mult=row["mult"], letter=row["letter"],
                    site_symm_printed=row.get("site_symm", ""),  # optional: informational, unread downstream
                    site_symm_onehot=one_hot.astype(np.float32),
                    field_coeffs=field_coeffs.astype(np.float32),
                    stabilizer_order=len(stab),
                ))
            out[lg] = dict(
                hm_symbol=v["hm_symbol"],
                crystal_system=LATTICE_TYPE[lg],
                general_mult=general_mult,
                rotations=np.array(R_list, dtype=float),
                translations=np.array(T_list, dtype=float),
                positions=positions,
            )
            n_ok += 1
        except Exception as e:
            print(f"LG {lg} FAILED: {type(e).__name__}: {e}")
            n_fail += 1

    print(f"built {n_ok}/80 layer groups OK, {n_fail} failed")
    torch.save(out, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    # optional argv[1]: write the table somewhere else (e.g. to verify a
    # rebuild without overwriting an existing training_data/lg_wyckoff_tables.pt)
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
