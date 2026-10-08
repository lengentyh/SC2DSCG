"""Turn the motif_presence JSONs into a concise markdown summary
(runs/motif_presence/summary.md by default)."""
import argparse
import glob
import json
import os
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ORDER = ["cuprate", "lieb_tetra_au", "lieb_tetra_ag", "kagome"]
SHOW = ["V2", "V0", "V1", "V3"]


def pct(h, n):
    return "-" if n == 0 else f"{100.0 * h / n:.2f}%"


def load(results_dir, source):
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, f"{source}_*.json"))):
        d = json.load(open(f))
        out[(d["meta"]["motif"], d["meta"]["species_mode"])] = d
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default=os.path.join(REPO, "runs/motif_presence/results"))
    p.add_argument("--out", default=os.path.join(REPO, "runs/motif_presence/summary.md"))
    p.add_argument("--sources", nargs="+", default=["train", "gen"])
    args = p.parse_args()

    L = []
    L.append("# Motif presence — results\n")
    L.append("Does each motif occur *spontaneously*, in Alex2D training data and in ")
    L.append("**unconstrained** generation? Criterion, motifs and conventions: ")
    L.append("[`eval/motif_presence/README.md`](../../eval/motif_presence/README.md). Headline is **V2** — exact in-plane fractional ")
    L.append("match, any in-plane translation, species as prescribed, ")
    L.append("`|z_j - z_anchor|*c < 0.5 Å`.\n")

    data = {s: load(args.results_dir, s) for s in args.sources}
    present = [s for s in args.sources if data[s]]

    # ---- headline table -----------------------------------------------------
    # does any source drop structures? then show both denominators for it
    has_excl = {s: any(d["V2"].get("total_unusable", 0) for d in data[s].values())
                for s in present}

    L.append("## Headline (V2)\n")
    cols = []
    for s in present:
        cols.append(f"{s}: hits")
        cols.append(f"{s}: rate (usable)")
        if has_excl[s]:
            cols.append(f"{s}: rate (all generated)")
    L.append("| motif | species mode | " + " | ".join(cols) + " |")
    L.append("|" + "---|" * (2 + len(cols)))
    for m in ORDER:
        modes = sorted({k[1] for s in present for k in data[s] if k[0] == m},
                       key=lambda x: (x != "exact", x))
        for mode in modes:
            cells = []
            for s in present:
                d = data[s].get((m, mode))
                if d is None:
                    cells += ["-"] * (3 if has_excl[s] else 2)
                    continue
                v = d["V2"]
                ntot = v.get("total_generated", v["total_scanned"])
                cells.append(f"{v['total_hits']}")
                cells.append(f"**{pct(v['total_hits'], v['total_scanned'])}** "
                             f"<sub>/{v['total_scanned']}</sub>")
                if has_excl[s]:
                    cells.append(f"{pct(v['total_hits'], ntot)} <sub>/{ntot}</sub>")
            L.append(f"| `{m}` | {mode} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- exclusions ---------------------------------------------------------
    for s in present:
        if not has_excl[s]:
            continue
        any_d = next(iter(data[s].values()))
        L.append(f"### Excluded generations — {s}\n")
        L.append("`layer_symmetry.canonicalize_aperiodic_z` leaves z RAW for any ")
        L.append("crystal whose raw z-span \u2265 1, because no bounded [0,1) ")
        L.append("representation can encode it; the rest of the eval suite rejects ")
        L.append("those too. They are excluded from the *usable* denominator and ")
        L.append("counted in the *all generated* one.\n")
        agg = {}
        for d in data[s].values():
            for lg, e in d["V2"]["per_lg"].items():
                agg[int(lg)] = (e.get("n_total", e["n"]), e.get("unusable", 0))
        # Summary sentences computed from this run's numbers.
        n_all = sum(nt for nt, _ in agg.values()); n_un = sum(un for _, un in agg.values())
        high = [f"LG {lg} ({pct(un, nt)})" for lg, (nt, un) in sorted(agg.items()) if nt and un / nt > 0.3]
        empty = [f"LG {lg}" for lg, (nt, un) in sorted(agg.items()) if nt and un == nt]
        L.append(f"In this run {n_un:,} of {n_all:,} generated structures ({pct(n_un, n_all)}) "
                 "are unusable. "
                 + (f"Groups above 30%: {', '.join(high)}. " if high else "No group is above 30%. ")
                 + (f"**No usable structure at all in {', '.join(empty)}**, so those columns "
                    "are empty rather than zero." if empty else ""))
        L.append("")
        L.append("| LG | generated | unusable | % unusable |")
        L.append("|---|---|---|---|")
        for lg in sorted(agg):
            nt, un = agg[lg]
            flag = " **\u26a0**" if nt and un / nt > 0.3 else ""
            L.append(f"| {lg} | {nt} | {un} | {pct(un, nt)}{flag} |")
        L.append("")

    # ---- per layer group ----------------------------------------------------
    for s in present:
        L.append(f"## Per layer group — {s} (V2 hits / scanned)\n")
        for m in ORDER:
            entries = [(mode, d) for (mm, mode), d in data[s].items() if mm == m]
            if not entries:
                continue
            entries.sort(key=lambda e: (e[0] != "exact", e[0]))
            lgs = sorted({int(lg) for _, d in entries for lg in d["V2"]["per_lg"]})
            L.append(f"**`{m}`**\n")
            L.append("| mode | " + " | ".join(f"LG {x}" for x in lgs) + " | total |")
            L.append("|" + "---|" * (2 + len(lgs)))
            for mode, d in entries:
                cells = []
                for lg in lgs:
                    e = d["V2"]["per_lg"].get(str(lg))
                    if e is None:
                        cells.append("-")
                    elif e["hits"]:
                        cells.append(f"**{e['hits']}**/{e['n']}")
                    else:
                        cells.append(f"0/{e['n']}")
                v = d["V2"]
                cells.append(f"**{v['total_hits']}**/{v['total_scanned']}")
                L.append(f"| {mode} | " + " | ".join(cells) + " |")
            L.append("")

    # ---- sensitivity --------------------------------------------------------
    L.append("## Sensitivity to the criterion (hits)\n")
    L.append("V0/V1 pin the motif to the standard origin; V1/V3 loosen the in-plane ")
    L.append("match from exact to 0.5 Å.\n")
    L.append("| source | motif | mode | " + " | ".join(SHOW) + " |")
    L.append("|" + "---|" * (3 + len(SHOW)))
    for s in present:
        for m in ORDER:
            for (mm, mode), d in sorted(data[s].items()):
                if mm != m:
                    continue
                L.append(f"| {s} | `{m}` | {mode} | " +
                         " | ".join(str(d[v]["total_hits"]) for v in SHOW if v in d) + " |")
    L.append("")

    # ---- bond-length diagnostic --------------------------------------------
    L.append("## Bond-length sanity of the hits (diagnostic, NOT a filter)\n")
    L.append("A coordinate match does not guarantee a *bonded* net: the motif sites ")
    L.append("scale with the cell, so a hit in a very large cell can have a physically ")
    L.append("meaningless neighbour distance. `implied nn` = `a/2`, the motif's own ")
    L.append("nearest-neighbour distance at the matched cell. No hit is excluded on ")
    L.append("this basis \u2014 the numbers below are here so you can judge.\n")
    L.append("`hit records` is the number of hits whose full record was stored ")
    L.append("(`--hit_limit`, default 500), which can be fewer than the total hit ")
    L.append("count above; the statistics are over those records.\n")
    L.append("| source | motif | mode | hit records | implied nn (\u00c5) median | min | max |")
    L.append("|---|---|---|---|---|---|---|")
    for s in present:
        for m in ORDER:
            for (mm, mode), d in sorted(data[s].items(), key=lambda kv: (kv[0][1] != "exact",)):
                if mm != m:
                    continue
                nn = sorted(h["implied_nn_ang"] for h in d["V2"]["hits"])
                if not nn:
                    L.append(f"| {s} | `{m}` | {mode} | 0 | - | - | - |")
                    continue
                med = nn[len(nn) // 2]
                L.append(f"| {s} | `{m}` | {mode} | {len(nn)} | {med:.2f} | "
                         f"{nn[0]:.2f} | {nn[-1]:.2f} |")
    L.append("")

    # ---- interpretation -----------------------------------------------------
    L.append("## Reading the numbers\n")
    L.append("**The geometry is symmetry-forced; the chemistry is not.** In LG 55/57/61 ")
    L.append("the Wyckoff orbit `2c` is *exactly* {(\u00bd,0), (0,\u00bd)} and `1a` is (0,0); ")
    L.append("in LG 72/73/77 the orbit `3c`/`3d` is *exactly* the kagome triangle ")
    L.append("{(\u00bd,0), (0,\u00bd), (\u00bd,\u00bd)}. Any structure that simply occupies those ")
    L.append("orbits reproduces the motif's coordinates automatically. That is why the ")
    L.append("permissive modes can run high in those groups while `exact` stays low.\n")
    L.append("So the `exact` column is the meaningful one: it measures whether the right ")
    L.append("*elements* land on those orbits, which is the part the motif constraint ")
    L.append("actually supplies. The gap between `exact` and the permissive mode is the ")
    L.append("share of the motif that symmetry alone already gives you.\n")
    L.append("`lieb_tetra_au` and `lieb_tetra_ag` have identical `any_uniform` numbers by ")
    L.append("construction \u2014 same geometry, same layer groups, differing only in the ")
    L.append("pinned element. `exact` = 0 against `any_uniform` > 0 would mean the Lieb ")
    L.append("geometry occurs, but not with the pinned element.\n")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
