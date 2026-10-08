"""Small-sample layer-group validation: validity (Crystal class) + per-layer-group
lattice-constraint checks (SLayerGen Sec 7.2).

compute_metrics.py's GenEval needs ~1000 valid crystals; for this smoke-scale
sample we compute validity directly and verify the layer-group lattice
constraint (Sec 7.2 -- note LG monoclinic subtypes differ from 3D space groups).
"""
import argparse
import sys

import torch

sys.path.append("scripts")
sys.path.append(".")
from eval_utils import get_crystals_list
from compute_metrics import Crystal
from sc2dscg.common.layer_symmetry import canonicalize_aperiodic_z

_ap = argparse.ArgumentParser(
    description="Small-sample layer-group validity/lattice-constraint check.",
    epilog="example: python scripts/validate_gen_2d.py "
           "runs/my_run/eval_gen_my_run.pt")
_ap.add_argument("gen_pt", help="path to an eval_gen_*.pt written by "
                                "scripts/generation.py or scripts/constrained_generation.py")
_args = _ap.parse_args()
d = torch.load(_args.gen_pt, map_location="cpu")
# Aperiodic z is UNWRAPPED by design; a naive `%1` here would split
# contiguous thin layers across the z=0/1 boundary. Use the shared, gap-aware
# canonicalization instead -- do not reintroduce a local `%1` here.
frac_coords, _valid_mask = canonicalize_aperiodic_z(d["frac_coords"], d["num_atoms"])
crys_list = get_crystals_list(frac_coords, d["atom_types"], d["lengths"], d["angles"], d["num_atoms"])
lgs = d["spacegroups"].tolist()


def crystal_system(lg):
    n = int(lg)
    if n <= 2:
        return "triclinic"
    if n <= 7:
        return "monoclinic_oblique"
    if n <= 18:
        return "monoclinic_rectangular"
    if n <= 48:
        return "orthorhombic"
    if n <= 64:
        return "tetragonal"
    return "hexagonal"


def lg_constraint_ok(cs, a, b, al, be, ga, tol=1e-2, atol=0.5):
    eq = lambda x, y: abs(x - y) <= tol * max(abs(x), abs(y), 1.0)
    ang = lambda x, y: abs(x - y) <= atol
    if cs == "triclinic":
        return True
    if cs == "monoclinic_oblique":
        return ang(al, 90) and ang(be, 90)  # gamma free
    if cs == "monoclinic_rectangular":
        return ang(be, 90) and ang(ga, 90)  # alpha free
    if cs == "orthorhombic":
        return ang(al, 90) and ang(be, 90) and ang(ga, 90)
    if cs == "tetragonal":
        return eq(a, b) and ang(al, 90) and ang(be, 90) and ang(ga, 90)
    if cs == "hexagonal":
        return eq(a, b) and ang(al, 90) and ang(be, 90) and ang(ga, 120)
    return True


n = len(crys_list)
n_constr = n_comp = n_struct = n_valid = n_lg_ok = 0
rows = []
for i, (cd, lg) in enumerate(zip(crys_list, lgs)):
    c = Crystal(cd)
    a, b, cc = cd["lengths"].tolist()
    al, be, ga = cd["angles"].tolist()
    cs = crystal_system(lg)
    ok = lg_constraint_ok(cs, a, b, al, be, ga)
    n_constr += int(c.constructed)
    n_comp += int(getattr(c, "comp_valid", False))
    n_struct += int(getattr(c, "struct_valid", False))
    n_valid += int(getattr(c, "valid", False))
    n_lg_ok += int(ok)
    rows.append((i, lg, cs, round(a, 2), round(b, 2), round(cc, 2),
                 round(al, 1), round(be, 1), round(ga, 1),
                 c.constructed, getattr(c, "valid", False), ok))

print(f"\n{'id':>2} {'lg':>3} {'system':>22} {'a':>6}{'b':>7}{'c':>7} "
      f"{'al':>6}{'be':>6}{'ga':>6}  {'constr':>6} {'valid':>5} {'lg_ok':>5}")
for r in rows:
    print(f"{r[0]:>2} {r[1]:>3} {r[2]:>22} {r[3]:>6}{r[4]:>7}{r[5]:>7} "
          f"{r[6]:>6}{r[7]:>6}{r[8]:>6}  {str(r[9]):>6} {str(r[10]):>5} {str(r[11]):>5}")

print(f"\n=== Layer-group small-sample validation ({n} crystals) ===")
print(f"constructed:      {n_constr}/{n}")
print(f"comp_valid:       {n_comp}/{n}")
print(f"struct_valid:     {n_struct}/{n}")
print(f"valid (comp&str): {n_valid}/{n}")
print(f"LG constraint OK: {n_lg_ok}/{n}  (per crystal system from generated LG, Sec 7.2)")
