"""Export valid generated structures (CIF strings only, no torch/hydra dependency)
so the MLIP pipeline (eval/mlip_*.py, run under the separate
`sc2dscg-mlip` env -- torch>=2.6, incompatible with sc2dscg's torch_geometric
stack) can load them without needing sc2dscg's environment at all.

Run under the `sc2dscg` env (same as tier1_5_metrics.py):
    python export_valid_structures.py --gen_pt <eval_gen_*.pt> --label <name>
Writes eval/data/valid_structures_<label>.json

The GEOMETRY FILTER (close contact + single 2D component, see eval/common.py) is
ENFORCED HERE BY DEFAULT, which is the screening stage the protocol places
between validity and dedup. Only geometry-passing structures are written, so
every downstream stage that consumes this file -- mlip_relax_energy.py,
mlip_phonon.py, build_mp_hull.py -- inherits the filter with no change of its
own. The payload records the pre-filter and post-filter counts plus each written
structure's flags, and ``geometry_filter`` is null only when the filter was
explicitly disabled with --no_geometry_filter. Check that field, not this
docstring, to know whether a given artifact was screened.
"""
import argparse
import functools
import json
import multiprocessing as mp
import os

import common as C


def _one(item, geometry_filter):
    """Validity (+ geometry filter) for a single generated crystal.

    Returns (row_or_None, n_valid, n_ncc, n_mono). Split out as a module-level
    function so it can run in a multiprocessing Pool: the geometry filter costs
    ~50 ms per structure (ASE's isolate_components dominates), about 15
    CPU-hours per million structures and the whole cost of this stage.
    """
    i, cd, lg_cond = item
    st = C.crystal_dict_to_structure(cd)
    if st is None:
        return None, 0, 0, 0
    comp_valid, struct_valid, valid = C.validity(st, C.crystal_dict_atom_types(cd))
    if not valid:
        return None, 0, 0, 0
    row = {
        "index": i,
        "cif": st.to(fmt="cif"),
        "cond_layer_group": int(lg_cond) if lg_cond is not None else None,
    }
    if not geometry_filter:
        return row, 1, 0, 0
    ncc, mono, geom_ok = C.geometry_validity(st)
    if not geom_ok:
        return None, 1, int(ncc), int(mono)
    row["no_close_contact"] = ncc
    row["single_monolayer"] = mono
    return row, 1, int(ncc), int(mono)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--no_geometry_filter", action="store_true",
                    help="do NOT enforce the geometry filter (close contact + single 2D "
                         "component). Off by default: the filter IS enforced. Ablation "
                         "only.")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes for the validity + geometry filter. "
                         "1 runs single-process. The stage is embarrassingly "
                         "parallel per structure, so this scales ~linearly with cores.")
    args = ap.parse_args()

    crys_list, cond_lg = C.load_generated_pt(args.gen_pt)
    items = [(i, cd, lg) for i, (cd, lg) in enumerate(zip(crys_list, cond_lg))]
    work = functools.partial(_one, geometry_filter=not args.no_geometry_filter)

    if args.workers > 1:
        with mp.Pool(args.workers) as pool:
            out = pool.map(work, items, chunksize=64)
    else:
        out = [work(it) for it in items]

    rows = []
    n_valid = n_ncc = n_mono = 0
    for row, v, ncc, mono in out:
        n_valid += v
        n_ncc += ncc
        n_mono += mono
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda r: r["index"])

    geometry_filter = None if args.no_geometry_filter else {
        "k_collision": C.K_COLLISION,
        "monolayer_k": C.MONOLAYER_K,
        "n_no_close_contact": n_ncc,
        "n_single_monolayer": n_mono,
        "n_geometry_ok": len(rows),
    }

    os.makedirs(C.EVAL_DATA, exist_ok=True)
    out_path = os.path.join(C.EVAL_DATA, f"valid_structures_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump({"gen_pt": args.gen_pt, "n_valid": n_valid,
                   "n_structures": len(rows), "geometry_filter": geometry_filter,
                   "structures": rows}, f)
    if geometry_filter is None:
        print(f"Wrote {len(rows)} valid structures (GEOMETRY FILTER DISABLED) -> {out_path}")
    else:
        print(f"valid {n_valid}  no_close_contact {n_ncc}  single_monolayer {n_mono}  "
              f"both {len(rows)}")
        print(f"Wrote {len(rows)} valid + geometry-screened structures -> {out_path}")


if __name__ == "__main__":
    main()
