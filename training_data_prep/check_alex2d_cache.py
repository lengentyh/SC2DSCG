"""Check Alex2D caches built by build_alex2d_cache.py, and optionally compare
them with another cache of the same split.

    ASU_CLAMP_MARGIN=1e9 python training_data_prep/check_alex2d_cache.py \
        --new training_data/alex_2d_all80 [--old <other cache dir>] [--limit N]

(ASU_CLAMP_MARGIN=1e9 disables the free-z clamp, so the orbit check tests the
geometry only.) Per split:
  - built / skipped rows and skip reasons;
  - composition of every built row equals the CIF's (and, with --old, how often
    the other cache's does);
  - k equals lattice_params_to_ks_torch(lengths, angles), and exp(S(k)) gives
    back the lengths and angles;
  - orbit expansion: for every orbit, the representative CrystDataset picks,
    with its cached one-hot, expanded by lg_search_closest_wp (the generation
    step) reproduces the orbit (<= 1e-3 A); rows in excluded groups are skipped;
  - with --old, against the other cache: same layer group, same orbit count, same atom
    count, and whether the structure is otherwise unchanged (same lattice and the
    same atoms within 1e-3 A, up to in-plane lattice translations).
Writes <new>/check_report.json.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("PROJECT_ROOT", ROOT)

from omegaconf import OmegaConf  # noqa: E402
from pymatgen.core import Composition, Element, Structure  # noqa: E402

from sc2dscg.common.data_utils import (  # noqa: E402
    lattice_ks_to_matrix_torch, lattice_matrix_to_params, lattice_params_to_ks_torch, lattice_params_to_matrix)
from sc2dscg.common.lg_wyckoff import lg_search_closest_wp  # noqa: E402
from sc2dscg.pl_data.dataset import POINT  # noqa: E402

TOL_A = 1e-3


def composition(zs):
    return Composition(Counter(Element.from_Z(int(z)).symbol for z in zs)).reduced_composition


def frac_dist_A(a, b, L):
    """Distances (A) between frac points a (n,3) and b (m,3); x, y periodic."""
    d = a[:, None, :] - b[None, :, :]
    d[..., :2] -= np.round(d[..., :2])
    return np.linalg.norm(d @ L, axis=-1)


def same_atoms(fa, za, fb, zb, L):
    if len(fa) != len(fb) or sorted(za) != sorted(zb):
        return False
    D = frac_dist_A(fa, fb, L)
    D[np.asarray(za)[:, None] != np.asarray(zb)[None, :]] = np.inf
    return D.min(1).max() <= TOL_A and D.min(0).max() <= TOL_A


def orbit_check(r, L):
    """(n orbits, n reproduced, worst error in A) of one record."""
    frac, types = r["graph_arrays"][0], r["graph_arrays"][1]
    ident, onehots = r["identifier"], r["site_symm_binary"].numpy()
    ok, worst = 0, 0.0
    uids = np.unique(ident)
    for uid in uids:
        idx = np.where(ident == uid)[0]
        rep = idx[((frac[idx] - POINT) ** 2).sum(1).argmin()]      # CrystDataset's choice
        pts, *_ = lg_search_closest_wp(int(r["spacegroup"]), np.asarray(frac[rep], float), onehots[rep])
        pts = np.asarray(pts)
        if len(pts) != len(idx):
            worst = np.inf
            continue
        D = frac_dist_A(pts, frac[idx], L)
        err = max(D.min(1).max(), D.min(0).max())
        worst = max(worst, err)
        ok += err <= TOL_A
    return len(uids), ok, worst


def check_split(split, args, excluded):
    new = torch.load(os.path.join(args.new, f"{split}_ori.pt"), map_location="cpu", weights_only=False)
    if args.limit:
        new = new[:args.limit]
    old = ({r["mp_id"]: r for r in torch.load(os.path.join(args.old, f"{split}_ori.pt"),
                                              map_location="cpu", weights_only=False)}
           if args.old else None)
    skipped = json.load(open(os.path.join(args.new, f"{split}_skipped.json")))
    st, per_lg_changed, orbit_fail = Counter(), Counter(), []

    lengths = torch.tensor(np.array([r["graph_arrays"][2] for r in new]), dtype=torch.float64)
    angles = torch.tensor(np.array([r["graph_arrays"][3] for r in new]), dtype=torch.float64)
    ks = torch.tensor(np.array([r["graph_arrays"][4] for r in new]), dtype=torch.float64)
    dk = (ks - lattice_params_to_ks_torch(lengths, angles)).abs().max(1).values
    Lrt = lattice_ks_to_matrix_torch(ks)
    rt = np.array([lattice_matrix_to_params(m) for m in Lrt.numpy()])  # (a,b,c,alpha,beta,gamma)
    d_len = np.abs(rt[:, :3] - lengths.numpy()).max(1)
    d_ang = np.abs(rt[:, 3:] - angles.numpy()).max(1)

    for i, r in enumerate(new):
        frac, types = r["graph_arrays"][0], r["graph_arrays"][1]
        lg = int(r["spacegroup"])
        L = lattice_params_to_matrix(*r["graph_arrays"][2], *r["graph_arrays"][3])
        st["composition_matches_cif"] += composition(types) == Structure.from_str(r["cif"], fmt="cif").composition.reduced_composition
        if lg in excluded:
            st["rows_in_excluded_lgs"] += 1
        else:
            n, ok, worst = orbit_check(r, L)
            st["orbits_checked"] += n
            st["orbits_reproduced"] += ok
            st["structures_checked"] += 1
            st["structures_reproduced"] += ok == n
            if ok != n and len(orbit_fail) < 20:
                orbit_fail.append((r["mp_id"], lg, n - ok, float(worst)))
        if old is None:
            continue
        o = old.get(r["mp_id"])
        if o is None:
            st["not_in_old_cache"] += 1
            continue
        st["common"] += 1
        st["old_composition_matches_cif"] += composition(o["graph_arrays"][1]) == Structure.from_str(r["cif"], fmt="cif").composition.reduced_composition
        st["same_lg"] += int(o["spacegroup"]) == lg
        st["same_n_orbits"] += len(np.unique(o["identifier"])) == len(np.unique(r["identifier"]))
        same_n = int(o["graph_arrays"][7]) == int(r["graph_arrays"][7])
        st["same_atom_count"] += same_n
        same_lat = np.allclose(o["graph_arrays"][2], r["graph_arrays"][2], atol=TOL_A) and \
            np.allclose(o["graph_arrays"][3], r["graph_arrays"][3], atol=1e-3)
        st["same_lattice"] += same_lat
        unchanged = same_n and same_lat and same_atoms(np.asarray(o["graph_arrays"][0]), o["graph_arrays"][1],
                                                       np.asarray(frac), types, L)
        st["unchanged_structure"] += unchanged
        if unchanged:
            st["unchanged_k_differs"] += not np.allclose(o["graph_arrays"][4], r["graph_arrays"][4], atol=1e-6)
            st["unchanged_one_hot_differs"] += not np.array_equal(
                np.asarray(o["site_symm_binary"]), np.asarray(r["site_symm_binary"]))
        else:
            per_lg_changed[lg] += 1

    rep = {
        "built": len(new), "skipped": len(skipped),
        "skip_reasons": dict(Counter(s["error"].split(":")[0] for s in skipped)),
        **{k: int(v) for k, v in st.items()},
        "k_vs_params_max": float(dk.max()), "k_roundtrip_max_dlength_A": float(d_len.max()),
        "k_roundtrip_max_dangle_deg": float(d_ang.max()),
        "changed_structures_per_lg": dict(sorted(per_lg_changed.items())),
        "orbit_failures(mp_id, LG, n failed, worst A)": orbit_fail,
    }
    print(f"== {split}: " + json.dumps(rep), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", default=os.path.join(ROOT, "training_data", "alex_2d_all80"),
                    help="cache folder to check (default training_data/alex_2d_all80)")
    ap.add_argument("--old", default=None,
                    help="optional second cache of the same split to compare against")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    excluded = set(OmegaConf.load(os.path.join(ROOT, "conf", "data", "alex_2d.yaml")).exclude_layer_groups)
    report = {s: check_split(s, args, excluded) for s in args.splits}
    with open(os.path.join(args.new, "check_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)


if __name__ == "__main__":
    main()
