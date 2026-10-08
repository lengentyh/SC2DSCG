"""Post-DFT filter: DROP structures that lost the motif's TARGETED C_n rotation.

Stage 10b, after dft_symmetry_check.py and before the CIF export.

WHY THIS IS SEPARATE FROM dft_symmetry_check.py
    That script compares the layer group (and, for reference, the space group)
    before and after DFT relaxation and, by design, only annotates -- because symmetry lowering is often real
    physics (Jahn-Teller, Peierls) and discarding it would throw away the
    interesting cases. Its own docstring notes it does NOT check the relaxed cell
    against what the sample was generated for.

    This filter asks the narrower, sharper question the motif actually cares
    about: is the out-of-plane C_n rotation THE MOTIF WAS BUILT AROUND still
    there? A cuprate sample that has lost its 4-fold axis is no longer a cuprate
    motif whatever else it became. Unlike the layer-group comparison, this needs
    no conditioning metadata -- only the motif's `required_cn`, which is a
    property of the template, not of the individual sample.

    DEFAULT IS TO DROP (--keep_all to annotate only). That is the opposite of
    dft_symmetry_check.py's default and it is deliberate: losing a targeted
    rotation means the structure is off-target, not merely distorted.

required_cn is a literal table (REQUIRED_CN below) so this script stays
self-contained in the MLIP environment:
    lieb_tetra_au / lieb_au [2,4]   lieb_tetra_ag / lieb_ag [2,4]
    cuprate [2,4]                   kagome [3]
These match the templates' required_cn in motif_constraints.py.

    python dft_cn_filter.py --input data/dft_results_x_monolayer_dedup_symm.json.gz \\
        --motif cuprate

Run under `sc2dscg-mlip` (pymatgen + spglib; no torch, no network).
"""
import argparse
import gzip
import json
import os

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

REQUIRED_CN = {
    "lieb_tetra_au": [2, 4], "lieb_tetra_ag": [2, 4],
    # DFT job tags for the Lieb motifs (run_post_dft.sh passes the tag as --motif)
    "lieb_au": [2, 4], "lieb_ag": [2, 4],
    "cuprate": [2, 4], "kagome": [3],
}


def has_cn(symmops, ns):
    """Out-of-plane C_n rotation present, for any n in ns. The operation
    must be a proper rotation fixing the z axis, and its order must be one of
    the requested n."""
    if ns is None:
        return None
    want = set([ns] if isinstance(ns, int) else ns)
    z = np.array([0, 0, 1], dtype=int)
    I = np.eye(3, dtype=int)
    for op in symmops:
        R = np.rint(np.array(op.rotation_matrix)).astype(int)
        if not np.array_equal(R @ z, z):
            continue
        # A PROPER rotation only: a vertical mirror sigma_v (e.g. diag(1,-1,1))
        # also fixes the z axis and has order 2, but it is not a C2.
        if int(round(np.linalg.det(R))) != 1:
            continue
        P = np.eye(3, dtype=int)
        for m in range(1, 7):
            P = P @ R
            if np.array_equal(P, I):
                if m in want and m > 1:
                    return True
                break
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--motif", default=None, help=f"one of {sorted(REQUIRED_CN)}")
    ap.add_argument("--required_cn", type=int, nargs="+", default=None,
                    help="override the motif lookup, e.g. --required_cn 4")
    ap.add_argument("--symprec", type=float, default=0.1)
    ap.add_argument("--angle_tolerance", type=float, default=5.0)
    ap.add_argument("--keep_all", action="store_true",
                    help="annotate only, drop nothing. Default is to DROP losers.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--progress_every", type=int, default=25)
    args = ap.parse_args()

    ns = args.required_cn
    if ns is None:
        if args.motif is None:
            raise SystemExit("give --motif or --required_cn")
        if args.motif not in REQUIRED_CN:
            raise SystemExit(f"unknown motif '{args.motif}'; known: {sorted(REQUIRED_CN)}")
        ns = REQUIRED_CN[args.motif]

    op = gzip.open if args.input.endswith(".gz") else open
    with op(args.input, "rt") as f:
        payload = json.load(f)
    recs = payload["results"] if isinstance(payload, dict) else payload

    if ns is None:
        print(f"motif '{args.motif}' targets no C_n rotation -- filter is a no-op; "
              f"passing all {len(recs)} records through unchanged")
        kept, n_ok, n_bad, n_unknown = recs, 0, 0, len(recs)
    else:
        kept, n_ok, n_bad, n_unknown = [], 0, 0, 0
        for k, r in enumerate(recs, 1):
            st = r.get("structure")
            keep_cn = None
            if st:
                try:
                    sga = SpacegroupAnalyzer(Structure.from_dict(st),
                                             symprec=args.symprec,
                                             angle_tolerance=args.angle_tolerance)
                    keep_cn = has_cn(sga.get_symmetry_operations(), ns)
                except Exception:
                    keep_cn = None
            r["required_cn"] = ns
            r["retains_target_cn"] = keep_cn
            if keep_cn is True:
                n_ok += 1
                kept.append(r)
            elif keep_cn is False:
                n_bad += 1
                if args.keep_all:
                    kept.append(r)
            else:
                n_unknown += 1
                if args.keep_all:
                    kept.append(r)
            if k % args.progress_every == 0:
                print(f"  {k}/{len(recs)}", flush=True)

    if args.out:
        out = args.out
    elif args.input.endswith(".json.gz"):
        out = args.input[:-len(".json.gz")] + "_cn.json.gz"
    else:
        out = args.input[:-len(".json")] + "_cn.json"
    body = {"n_results": len(kept), "results": kept}
    if isinstance(payload, dict):
        body = {**{k: v for k, v in payload.items() if k != "results"}, **body}
    body["cn_filter"] = {
        "motif": args.motif, "required_cn": ns, "symprec": args.symprec,
        "dropped": not args.keep_all,
        "n_in": len(recs), "n_retains_cn": n_ok,
        "n_lost_cn": n_bad, "n_undetermined": n_unknown,
    }
    with (gzip.open(out, "wt") if out.endswith(".gz") else open(out, "w")) as f:
        json.dump(body, f)
    print(f"required C_n {ns}: {n_ok} retain, {n_bad} lost, {n_unknown} undetermined")
    print(f"{'kept' if args.keep_all else 'wrote'} {len(kept)} of {len(recs)} -> {out}")


if __name__ == "__main__":
    main()
