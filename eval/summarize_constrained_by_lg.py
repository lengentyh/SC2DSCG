"""Constrained-generation stability, broken down BY LAYER GROUP.

The aggregate number is not the point here. Constrained generation is run with
`--lg_weighting uniform` (equal counts per usable layer group) specifically so
each LG has the statistical power to be ranked -- the question being answered is
"which layer group actually yields stable constrained structures", not "what is
the average".

Reads eval/runs/{mp_hull,mlip_phonon}_<prefix><motif>.json (labels as named by
scripts/constrained_campaign.sbatch, default prefix t10k_), which carry
`cond_layer_group` per structure end-to-end from export_valid_structures.py.
Hull numbers are MP2020-corrected; phonon numbers come from mlip_phonon.py.

The geometry filter is already applied by export_valid_structures.py, so these
artifacts hold only geometry-passing structures. If an
eval/runs/prescreen_<label>.json exists (made by prescreen_structures.py), its
pass flags are applied on top.

    python summarize_constrained_by_lg.py [--label_prefix t10k_] [--motifs cuprate kagome] [--md]

The default --motifs covers cuprate and kagome; pass --motifs for any other
motif (e.g. --motifs cuprate lieb_tetra_au lieb_tetra_ag kagome).
"""
import argparse
import json
import math
import os

import mlip_common as M

THRESH = 0.2


def wilson(k, n, z=1.96):
    """Wilson score interval -- correct at small n and near 0/1, unlike the
    normal approximation, which matters here since some LG cells are small."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(label, geometry_filter=True):
    hp = os.path.join(M.EVAL_RUNS, f"mp_hull_{label}.json")
    pp = os.path.join(M.EVAL_RUNS, f"mlip_phonon_{label}.json")
    if not os.path.exists(hp):
        return None
    hull = {r["index"]: r for r in json.load(open(hp))["results"]}
    ph = {}
    if os.path.exists(pp):
        for r in json.load(open(pp))["results"]:
            if not r.get("error"):
                ph[r["index"]] = bool(r.get("dynamically_stable"))

    n_prefilter = len(hull)
    gp = os.path.join(M.EVAL_RUNS, f"prescreen_{label}.json")
    if geometry_filter and os.path.exists(gp):
        passing = {r["index"] for r in json.load(open(gp))["results"]
                   if r["passes_prescreen_alex2d"]}
        hull = {i: r for i, r in hull.items() if i in passing}
        ph = {i: v for i, v in ph.items() if i in passing}
        print(f"  [{label}] prescreen flags: {len(hull)}/{n_prefilter} structures kept")
    return hull, ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label_prefix", default="t10k_",
                    help="label = <prefix><motif> (default: t10k_, the constrained campaign's)")
    ap.add_argument("--motifs", nargs="+", default=["cuprate", "kagome"])
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--no_geometry_filter", action="store_true",
                    help="ignore eval/runs/prescreen_<label>.json even if it exists")
    args = ap.parse_args()

    for motif in args.motifs:
        label = f"{args.label_prefix}{motif}"
        got = load(label, geometry_filter=not args.no_geometry_filter)
        if got is None:
            print(f"\n### {motif}: mp_hull_{label}.json not found (still computing?)")
            continue
        hull, ph = got

        by_lg = {}
        for idx, r in hull.items():
            lg = r.get("cond_layer_group")
            d = by_lg.setdefault(lg, {"n": 0, "eh": 0, "ehg": 0, "n_ph": 0})
            if r.get("stable") is None:
                continue
            d["n"] += 1
            if r["stable"]:
                d["eh"] += 1
            if idx in ph:
                d["n_ph"] += 1
                if r["stable"] and ph[idx]:
                    d["ehg"] += 1

        tot = {"n": 0, "eh": 0, "ehg": 0, "n_ph": 0}
        for d in by_lg.values():
            for k in tot:
                tot[k] += d[k]

        print(f"\n### motif: {motif}")
        if args.md:
            print("| layer group | n eval | Stable(E_hull) | +phonon | phon\\|E_hull | 95% CI on +phonon |")
            print("|---|---:|---:|---:|---:|---|")
        else:
            print(f'{"LG":>5s} {"n":>5s} {"Stable(Eh)":>14s} {"+phonon":>14s} {"phon|Eh":>8s} {"95% CI (+phonon)":>20s}')
            print("-" * 74)
        for lg in sorted(by_lg, key=lambda l: (-(by_lg[l]["ehg"] / by_lg[l]["n"]) if by_lg[l]["n"] else 0, l)):
            d = by_lg[lg]
            if d["n"] == 0:
                continue
            lo, hi = wilson(d["ehg"], d["n"])
            cond = f'{100 * d["ehg"] / d["eh"]:.1f}%' if d["eh"] else "n/a"
            if args.md:
                print(f'| {lg} | {d["n"]} | {d["eh"]} ({100*d["eh"]/d["n"]:.1f}%) | '
                      f'{d["ehg"]} ({100*d["ehg"]/d["n"]:.1f}%) | {cond} | [{100*lo:.1f}, {100*hi:.1f}]% |')
            else:
                print(f'{lg:5} {d["n"]:5d} {d["eh"]:5d} ({100*d["eh"]/d["n"]:5.1f}%) '
                      f'{d["ehg"]:5d} ({100*d["ehg"]/d["n"]:5.1f}%) {cond:>8s} '
                      f'{f"[{100*lo:.1f}, {100*hi:.1f}]%":>20s}')
        if tot["n"]:
            lo, hi = wilson(tot["ehg"], tot["n"])
            n_all, eh_all, ehg_all = tot["n"], tot["eh"], tot["ehg"]
            pc_eh = 100 * eh_all / n_all
            pc_ehg = 100 * ehg_all / n_all
            cond_all = f"{100 * ehg_all / eh_all:.1f}%" if eh_all else "n/a"
            ci = f"[{100 * lo:.1f}, {100 * hi:.1f}]%"
            if args.md:
                print(f"| **ALL** | {n_all} | {eh_all} ({pc_eh:.1f}%) | "
                      f"{ehg_all} ({pc_ehg:.1f}%) | {cond_all} | {ci} |")
            else:
                print("-" * 74)
                print(f"{'ALL':>5s} {n_all:5d} {eh_all:5d} ({pc_eh:5.1f}%) "
                      f"{ehg_all:5d} ({pc_ehg:5.1f}%) {cond_all:>8s} {ci:>20s}")
            print("\nNOTE: the ALL row mixes layer groups in EQUAL proportion (uniform "
                  "allocation),\nnot in Alex2D's natural proportion -- it is NOT comparable to "
                  "an unconstrained\nrate. The per-LG rows are the meaningful output.")


if __name__ == "__main__":
    main()
