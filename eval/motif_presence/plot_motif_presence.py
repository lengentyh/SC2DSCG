"""Motif-presence rates per layer group, training vs unconstrained generation.

    python eval/motif_presence/plot_motif_presence.py \
        --out eval/figures/motif_presence_rates.png

(A) Alex2D training data, (B) unconstrained generation (1000 samples per layer
group). Rate in % of the structures scanned in that layer group, against layer
group. Reads the JSONs written by motif_presence.py.

BAR STYLE IS THE SUN-RATE STYLE, reused rather than re-invented: the same
grouped-bar geometry, the same `edgecolor=surface, linewidth=1.2` separation,
the same recessive y grid, and the same log-axis convention as
eval/plot_lg_distribution.py (floor = smallest positive value / 3). DPI and the
theme come from that module too, so this figure cannot drift from the rest.

ZERO BARS ARE NOT DRAWN. A log axis has no position for 0, and a zero-height
bar is invisible on a linear one; either way an absent bar means "no structure
matched". A whole group with no bars for a motif therefore reads as zero -- and
a group outside the motif's compatible range has no bars by construction
(cuprate/Lieb are tetragonal-only, kagome hexagonal-only), which the two region
labels and the divider make explicit.

SIX SERIES, NOT SEVEN. pattern (Lieb) is drawn once: the Au and Ag templates
are the same geometry in the same layer groups and differ only in the pinned
element, so their pattern (= any single element on all three sites) numbers are
identical by construction. Drawing both would be a duplicate bar.

PALETTE. Hue = motif, lightness = mode, from the project's validated slots
(plot_lg_distribution.THEME). Bars have no shape channel, so the palette was
checked on an ALL-PAIRS basis per region -- the two regions never share an x
position, so only within-region pairs can be confused: tetragonal worst CVD
dE 8.3, hexagonal 24.4, both at or above the target of 8 (normal-vision worst
19.8 / 24.3 against a floor of 15).
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(EVAL)
sys.path.insert(0, EVAL)
sys.path.insert(0, REPO)
os.environ.setdefault("PROJECT_ROOT", REPO)
from plot_lg_distribution import DEFAULT_DPI, THEME  # noqa: E402
import motif_presence as _mp  # noqa: E402

# Compatible layer groups, taken from motif_presence.MOTIFS (the search
# constrained generation uses), never typed in: tetragonal = union over the
# cuprate/Lieb motifs, hexagonal = kagome.
TET = sorted(set().union(*(_mp.MOTIFS[m]["lgs"]
                           for m in ("cuprate", "lieb_tetra_au", "lieb_tetra_ag"))))
HEX = sorted(_mp.MOTIFS["kagome"]["lgs"])
LGS = TET + HEX

# (motif key, mode, legend label, colour). Order is the draw/legend order and
# is fixed -- never cycled.
SERIES = [
    ("cuprate",       "exact",   "exact (2D cuprate)",   "#1467c3"),
    ("cuprate",       "pattern", "pattern (2D cuprate)", "#7eb4fa"),
    ("lieb_tetra_au", "exact",   "exact (Lieb (Au))",    "#ad4213"),
    ("lieb_tetra_au", "pattern", "pattern (Lieb)",       "#fa916a"),
    ("lieb_tetra_ag", "exact",   "exact (Lieb (Ag))",    "#187b56"),
    ("kagome",        "exact",   "exact (kagome)",       "#a11cb5"),
    ("kagome",        "pattern", "pattern (kagome)",     "#e882fa"),
]
MOTIFS = ["cuprate", "lieb_tetra_au", "lieb_tetra_ag", "kagome"]
SLOT = 0.82

# One type scale for the whole figure: ticks and axis labels bold at 12.75 /
# 14.25 pt; BAR_LBL is the per-bar percentage and
# REGION is the "tetragonal / hexagonal" heading (black + bold, not muted).
TICK_FS, LABEL_FS, REGION_FS, BAR_LBL_FS = 12.75, 14.25, 11.0, 7.6


def usable_lgs():
    """The layer groups constrained generation actually samples, per motif.

    DERIVED, not typed in: this reapplies the exact filter
    scripts/constrained_generation.py::ConstrainedSampleDataset uses -- compatible,
    has training stats, and admits at least one representative count >= nk + 1
    (the motif's pinned representatives plus room for one free atom). That last
    clause is why the tetragonal motifs lose LG 51, whose Alex2D representative
    counts are only {1, 2} against nk = 2: there is nowhere to put a free atom,
    so the sampler never generates it and the S.U.N.-rate figures have no LG 51
    column. Using the same set here makes the two figure families share an
    x axis instead of coincidentally agreeing.
    """
    import torch
    import sc2dscg.common.lg_motif_constraints as mc
    sg_num_atoms, _, mapper = torch.load(
        os.path.join(REPO, "training_data", "alex_2d_all80", "sg_info.pt"))
    out = {}
    for motif in MOTIFS:
        cons = {c["layergroup"]: c
                for c in mc.build_constraint_list_2d(motif, verbose=False)}
        keep = []
        for lg, c in cons.items():
            nk = len(c["reps"])
            if lg not in mapper or lg not in sg_num_atoms:
                continue
            if not any(int(n) >= nk + 1 for n in sg_num_atoms[lg]):
                continue
            keep.append(lg)
        out[motif] = sorted(keep)
    return out


def load(results_dir, source, motif):
    """{mode: {lg: (hits, n)}} for one motif."""
    out = {}
    for fn in sorted(os.listdir(results_dir)):
        if not fn.startswith(f"{source}_{motif}_") or not fn.endswith(".json"):
            continue
        d = json.load(open(os.path.join(results_dir, fn)))
        if d["meta"]["motif"] != motif:
            continue
        mode = "exact" if d["meta"]["species_mode"] == "exact" else "pattern"
        out[mode] = {int(lg): (e["hits"], e["n"])
                     for lg, e in d["V2"]["per_lg"].items()}
    return out


def rate(data, motif, mode, lg):
    """Rate in %, or None where there is nothing to plot."""
    e = data[motif].get(mode, {}).get(lg)
    if e is None:
        return None                 # motif not compatible with this layer group
    hits, n = e
    if n == 0:
        return None                 # no usable structure at all
    return 100.0 * hits / n


def _fmt(v):
    """Percentage label: enough digits to be honest at every magnitude."""
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def panel(ax, data, T, title, letter, floor, tet, hexg):
    lgs = tet + hexg
    tet_s = [s for s in SERIES if s[0] != "kagome"]
    hex_s = [s for s in SERIES if s[0] == "kagome"]

    for motif, mode, label, colour in SERIES:
        pool = hex_s if motif == "kagome" else tet_s
        k = pool.index((motif, mode, label, colour))
        # One bar width for the whole figure, set by the busiest region, so a
        # hexagonal bar is not 2.5x fatter than a tetragonal one just because
        # fewer series live there. Each region stays centred on its tick.
        bw = SLOT / max(len(tet_s), len(hex_s))
        off = (k - (len(pool) - 1) / 2) * bw
        xs, ys = [], []
        for i, lg in enumerate(lgs):
            r = rate(data, motif, mode, lg)
            if r is None or r <= 0:      # zero bars are not drawn
                continue
            xs.append(i + off)
            ys.append(r)
        if xs:
            ax.bar(xs, np.array(ys) - floor, bw, bottom=floor, label=label,
                   color=colour, edgecolor=T["surface"], linewidth=1.2, zorder=3)
            # Value on every bar. Rotated, because a grouped bar at 22 x-slots
            # (default --groups usable) is far narrower than "100". Precision follows magnitude: these
            # span three decades and a fixed format would print either "0%"
            # for the rare series or five digits for the common ones.
            for x, v in zip(xs, ys):
                ax.text(x, v * 1.15, _fmt(v), rotation=90, ha="center",
                        va="bottom", fontsize=BAR_LBL_FS, color=T["text"],
                        zorder=5, clip_on=False)

    ax.set_yscale("log")
    ax.set_ylim(floor, 900.0)
    ax.set_xlim(-0.6, len(lgs) - 0.4)
    ax.axvline(len(tet) - 0.5, color=T["muted"], linewidth=1.0, alpha=0.6, zorder=1)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"], color=T["text"],
                       fontsize=TICK_FS, fontweight="bold")
    # Stop ticking at 100. The axis runs to 900 only to clear the rotated bar
    # labels above the tallest bar; a log axis would otherwise keep placing
    # minor ticks across that empty headroom.
    ax.yaxis.set_minor_locator(mticker.FixedLocator(
        [m * 10.0 ** e for e in range(-2, 2) for m in range(2, 10)
         if floor < m * 10.0 ** e <= 100]))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("rate  (%)", color=T["text"], fontsize=LABEL_FS,
                  fontweight="bold")
    ax.grid(axis="y", color=T["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T["muted"])
    ax.set_title(f"({letter}) {title}", color=T["text"], fontsize=13.0,
                 loc="left", pad=10, fontweight="bold")
    ax.text((len(tet) - 1) / 2, 0.975, "tetragonal  (cuprate, Lieb)",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=REGION_FS, color=T["text"], fontweight="bold")
    ax.text(len(tet) + (len(hexg) - 1) / 2, 0.975, "hexagonal  (kagome)",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=REGION_FS, color=T["text"], fontweight="bold")


def verify(loaded, results_dir):
    """Re-read the JSONs and confirm every plotted rate matches, so the figure
    and the summary table (summarize.py) cannot silently disagree."""
    n = 0
    for src in loaded:
        for motif in MOTIFS:
            for fn in sorted(os.listdir(results_dir)):
                if not fn.startswith(f"{src}_{motif}_") or not fn.endswith(".json"):
                    continue
                d = json.load(open(os.path.join(results_dir, fn)))
                mode = "exact" if d["meta"]["species_mode"] == "exact" else "pattern"
                for lg, e in d["V2"]["per_lg"].items():
                    assert loaded[src][motif][mode][int(lg)] == (e["hits"], e["n"])
                    n += 1
    print(f"verify: {n} (hits, n) pairs match the JSONs exactly")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=os.path.join(REPO, "runs/motif_presence/results"))
    p.add_argument("--out", default=os.path.join(REPO, "eval/figures/motif_presence_rates.png"))
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                   help=f"output resolution (default {DEFAULT_DPI})")
    p.add_argument("--mode", default="light", choices=sorted(THEME))
    p.add_argument("--no_pdf", action="store_true")
    p.add_argument("--groups", default="usable",
                   choices=["usable", "compatible", "nonempty"],
                   help="which layer groups get an axis slot. 'usable' "
                        "(default) = the set constrained generation actually "
                        "samples, so this figure shares an x axis with the "
                        "S.U.N.-rate figures; 'compatible' = every compatible "
                        "group; 'nonempty' = only groups with at least one bar.")
    args = p.parse_args()
    T = THEME[args.mode]

    sources = [("train", "Alex2D training data"),
               ("gen", "Unconstrained generation")]
    loaded = {src: {m: load(args.results_dir, src, m) for m in MOTIFS}
              for src, _ in sources}
    verify(loaded, args.results_dir)

    # Which layer groups get an axis slot.
    def hits_at(lg):
        return sum((loaded[src][m].get(md, {}).get(lg) or (0, 0))[0]
                   for src, _ in sources for m, md, _, _ in SERIES)

    def scanned_at(lg, src):
        for m in MOTIFS:
            for md in ("exact", "pattern"):
                e = loaded[src][m].get(md, {}).get(lg)
                if e is not None:
                    return e[1]
        return 0

    if args.groups == "usable":
        u = usable_lgs()
        tet_keep = sorted(set().union(*(u[m] for m in MOTIFS if m != "kagome")))
        hex_keep = sorted(u["kagome"])
        print(f"groups=usable (matches the S.U.N.-rate figures): "
              f"tetragonal {tet_keep}, hexagonal {hex_keep}")
        for lg in [g for g in TET if g not in tet_keep] + \
                  [g for g in HEX if g not in hex_keep]:
            print(f"  LG {lg} omitted: not in constrained generation's usable "
                  f"set (no room for a free atom beyond the motif)")
    elif args.groups == "nonempty":
        tet_keep = [lg for lg in TET if hits_at(lg)]
        hex_keep = [lg for lg in HEX if hits_at(lg)]
    else:
        tet_keep, hex_keep = list(TET), list(HEX)

    # An axis slot with no bar is ambiguous unless it is spelled out, so say
    # which kept groups are empty and why: scanned and nothing matched, or no
    # usable structure to scan at all.
    for lg in tet_keep + hex_keep:
        if hits_at(lg):
            continue
        why = ("no usable structure generated -- could not be scanned"
               if scanned_at(lg, "gen") == 0 else
               f"scanned {scanned_at(lg, 'train')} training / "
               f"{scanned_at(lg, 'gen')} generated, no match")
        print(f"  LG {lg} kept but empty: {why}")

    tet, hexg = tet_keep, hex_keep
    lgs = tet + hexg

    # One floor for BOTH panels, so A and B stay directly comparable. Same rule
    # as plot_lg_distribution's log mode: smallest positive value / 3.
    pos = [r for src, _ in sources for motif, mode, _, _ in SERIES for lg in lgs
           if (r := rate(loaded[src], motif, mode, lg)) is not None and r > 0]
    floor = min(pos) / 3.0

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 9.0), sharex=True,
                             gridspec_kw=dict(hspace=0.34))
    fig.patch.set_facecolor(T["surface"])
    for ax, (src, title), letter in zip(axes, sources, "ab"):
        ax.set_facecolor(T["surface"])
        panel(ax, loaded[src], T, title, letter, floor, tet, hexg)

    for a in axes:
        a.set_xticks(np.arange(len(lgs)))
        a.set_xticklabels([str(lg) for lg in lgs], color=T["text"],
                          fontsize=TICK_FS, fontweight="bold")
        a.tick_params(axis="x", labelbottom=True, length=3, color=T["muted"])
    axes[-1].set_xlabel("layer group", color=T["text"], fontsize=LABEL_FS,
                        fontweight="bold", labelpad=8)
    fig.align_ylabels(axes)          # both "rate (%)" at the same x

    # Legend: every `exact` on the top row, every `pattern` on the bottom.
    # Matplotlib fills a legend COLUMN-major, so the handle order below is
    # interleaved exact/pattern per motif and a blank slot stands in for the
    # Lieb Ag pattern that is deliberately not drawn -- that is what puts the
    # two modes on their own rows and keeps each column a single motif.
    from matplotlib.patches import Patch
    by = {(m, mode): (lab, c) for m, mode, lab, c in SERIES}
    blank = Patch(facecolor="none", edgecolor="none", label=" ")

    def swatch(key):
        if key not in by:
            return blank
        lab, c = by[key]
        return Patch(facecolor=c, edgecolor=T["surface"], linewidth=1.2, label=lab)

    handles = []
    for motif in MOTIFS:                       # one column per motif
        handles.append(swatch((motif, "exact")))
        handles.append(swatch((motif, "pattern")))
    fig.legend(handles=handles, loc="lower center", ncol=len(MOTIFS),
               frameon=False, labelcolor=T["text"], fontsize=11,
               handletextpad=0.6, columnspacing=2.2, handlelength=1.8,
               bbox_to_anchor=(0.5, -0.055))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=T["surface"], bbox_inches="tight")
    print(f"wrote {args.out}  ({args.dpi} dpi)")
    if not args.no_pdf:
        pdf = os.path.splitext(args.out)[0] + ".pdf"
        fig.savefig(pdf, facecolor=T["surface"], bbox_inches="tight")
        print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
