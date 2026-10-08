"""The four-panel version of the per-layer-group yield figure.

    python eval/plot_lg_bars_grid.py --out eval/figures/lg_bars_grid.png

(a) 2D cuprate, (b) Lieb Au, (c) Lieb Ag, (d) kagome by default; --panels
takes any number of labels in any order and lays them out on a grid, so a new
motif needs no edit here.

WHY A SEPARATE SCRIPT. plot_lg_distribution.py owns one figure and one axis,
and the standard figure set depends on its output byte-for-byte. Rather than
reshape it into something that can draw into a caller's axis, this module
IMPORTS it and reuses the parts that are hard to get right -- build_lg_of,
counts_for (every series definition, including the DFT join and the
raised-layer-group case), the conditioned-set derivation, nice_ceil, _fmt_pct,
the palette and the series names. Only the drawing is re-implemented, and the
percentages are cross-checked against the standalone panels (on by default;
--no_verify skips it), so the two cannot silently disagree.

DENOMINATORS are the ones the standalone panels use (`--denominator sun`):
  training            share of the training structures in THAT PANEL's
                      compatible layer groups
  S.U.N.              share of all S.U.N. structures for that label
  S.U.N.+LG (ML/DFT)  share of the SAME S.U.N. total, not of themselves
Each panel is normalised independently, exactly as its standalone figure is.

THE RAISED SERIES IS PER PANEL. A structure whose layer group increased under
DFT relaxation is drawn at the group it moved INTO -- but only if that group is
on the panel's axis. A structure raised into a group outside the motif's
compatible set gets a DESTINATION-ONLY column, appended to the axis and marked
with a star (e.g. "17*"): only the raised bar is drawn there, and the column is
excluded from every denominator, so the compatible groups' percentages do not
move (training is normalised within the compatible groups, comparable across
panels). The script prints a note for each such column.
"""
import argparse
import os
import sys
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL)
sys.path.insert(0, EVAL)

import plot_lg_distribution as P          # noqa: E402

# Default panel labels, in panel order. Labels follow the constrained
# campaign's naming <PREFIX>_<motif> (scripts/constrained_campaign.sbatch,
# default PREFIX t10k); pass --panels for other labels. Panels carry a letter
# only; the motif names belong in the caption.
DEFAULT_PANELS = ["t10k_cuprate", "t10k_lieb_tetra_au", "t10k_lieb_tetra_ag",
                  "t10k_kagome"]
BASE_SERIES = ["training", "sun", "sun_lg_kept"]
LEGEND = {"training": "training", "sun": "S.U.N.",
          "sun_lg_kept": "S.U.N.+LG (ML)", "dft_lg_kept": "S.U.N.+LG (DFT)",
          "dft_lg_raised": "S.U.N.+LG raised (DFT)"}
ORDER = ["training", "sun", "sun_lg_kept", "dft_lg_kept", "dft_lg_raised"]


def panel_data(label, repo, eval_runs, min_bar):
    """Percentages, counts and layer groups for one panel.

    Mirrors plot_lg_distribution's `--denominator sun` arithmetic: training is
    a share within the plotted groups, every measured series is a share of the
    S.U.N. total over those same groups.
    """
    gen_pt = os.path.join(repo, "runs", f"eval_gen_{label}.pt")
    dft = os.path.join(eval_runs, f"dft_lg_{label}.json")
    series = list(BASE_SERIES)
    notes = []
    if os.path.exists(dft):
        series.append("dft_lg_kept")
        import json
        recs = json.load(open(dft))
        recs = recs.get("results", recs)
        if any(r.get("layer_group_verdict") == "increased" for r in recs):
            series.append("dft_lg_raised")

    ns = types.SimpleNamespace(
        label=label, gen_pt=gen_pt if os.path.exists(gen_pt) else None,
        by="conditioned", repo=repo, threshold=0.2,
        dft_symmetry=dft if os.path.exists(dft) else None, dft_hull=None,
        series=series, training_scope="all", absolute=False,
        training_denominator="all", denominator="sun")

    lg_of = P.build_lg_of(ns, eval_runs)
    raw = {s: P.counts_for(s, ns, eval_runs, lg_of) for s in series}

    # The conditioned set, including groups that were conditioned on but whose
    # structures all failed out before the hull stage.
    cond = {r.get("cond_layer_group") for r in
            P._hull_rows(os.path.join(eval_runs, f"mp_hull_{label}.json"))
            if r.get("cond_layer_group")}
    if ns.gen_pt:
        import torch
        d = torch.load(ns.gen_pt, map_location="cpu", weights_only=False)
        cond |= {int(v) for v in d["spacegroups"].tolist()}
    lgs = sorted(cond)

    # A raised structure sits at the group it moved INTO. When that group is
    # not one of the motif's compatible groups it is
    # appended to the axis as a DESTINATION-ONLY column: the raised bar is
    # drawn there, every other series is blank there, and -- the point -- the
    # column is excluded from every denominator, so the percentages of the
    # compatible groups do not move (normalising over it would rescale the
    # training bars and break comparability with the other panels).
    base_lgs = list(lgs)
    extra = []
    if "dft_lg_raised" in series:
        extra = sorted(g for g, c in raw["dft_lg_raised"].items()
                       if g not in base_lgs and c)
        if extra:
            notes.append(
                f"LG {extra} added as destination-only column(s) for "
                f"{sum(raw['dft_lg_raised'][g] for g in extra)} DFT-raised "
                f"structure(s); excluded from all denominators")
    lgs = base_lgs + extra

    counts = {s: np.array([float(raw[s].get(g, 0)) for g in lgs]) for s in series}
    if extra:
        # nothing but the raised series may occupy a destination-only column
        for s in series:
            if s != "dft_lg_raised":
                counts[s][len(base_lgs):] = 0.0
    n_base = len(base_lgs)
    sun_total = counts["sun"][:n_base].sum()
    pct = {}
    for s in series:
        if s == "training":
            tot = counts[s][:n_base].sum()
            pct[s] = 100 * counts[s] / (tot or 1.0)
        else:
            pct[s] = 100 * counts[s] / (sun_total or 1.0)

    y_top = P.nice_ceil(max(v.max() for v in pct.values()))
    draw = {s: (np.where((pct[s] > 0) & (pct[s] < min_bar * y_top),
                         min_bar * y_top, pct[s]) if min_bar else pct[s])
            for s in series}
    return dict(label=label, lgs=lgs, series=series, pct=pct, counts=counts,
                draw=draw, y_top=y_top, sun_total=sun_total, notes=notes,
                extra=extra)


def draw_log_panel(ax, d, T, fontsize, chrome, vscale, floor, top):
    """Log-y version, styled like eval/motif_presence/plot_motif_presence.py:
    bars rise from a shared floor, zero bars are not drawn, and each bar
    carries one small upright label just above it -- no stacking needed,
    because every label sits over its own bar."""
    lgs, series = d["lgs"], d["series"]
    n_s, n_g = len(series), len(lgs)
    x = np.arange(n_g)
    slot = 0.74
    bw = slot / n_s * 0.88
    tick_fs = fontsize * 0.82 * chrome
    # same label-to-tick ratio as the motif-presence figure (7.6 / 12.75 pt)
    fs = tick_fs * 7.6 / 12.75 * vscale
    texts = []

    ax.set_facecolor(T["surface"])
    ax.grid(axis="y", color=T["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(T["muted"])

    for k, s in enumerate(series):
        off = (k - (n_s - 1) / 2) * (slot / n_s)
        v = d["pct"][s]
        m = v > 0
        ax.bar(x[m] + off, v[m] - floor, bw, bottom=floor,
               color=T["series"][ORDER.index(s)], edgecolor=T["surface"],
               linewidth=0.8, zorder=3, label=LEGEND[s])
        for xi, vi in zip(x[m] + off, v[m]):
            texts += [ax.text(xi, vi * 1.15, P._fmt_pct(vi, "sig2"), rotation=90,
                    ha="center", va="bottom", fontsize=fs, color=T["text"],
                    zorder=5, clip_on=False)]

    ax.set_yscale("log")
    ax.set_ylim(floor, top)
    ax.set_xlim(-0.6, n_g - 0.4)
    ax.set_xticks(x)
    extra = set(d.get("extra") or ())
    ax.set_xticklabels([f"{g}*" if g in extra else str(g) for g in lgs],
                       color=T["text"], fontsize=tick_fs, fontweight="bold")
    # decade ticks up to 100 only; the space above is headroom for labels
    import matplotlib.ticker as mticker
    majors = [10.0 ** e for e in range(-4, 3) if floor <= 10.0 ** e <= 100]
    ax.set_yticks(majors)
    ax.set_yticklabels([f"{v:g}%" for v in majors], color=T["text"],
                       fontsize=tick_fs, fontweight="bold")
    ax.yaxis.set_minor_locator(mticker.FixedLocator(
        [m_ * 10.0 ** e for e in range(-4, 2) for m_ in range(2, 10)
         if floor < m_ * 10.0 ** e <= 100]))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(colors=T["muted"], labelsize=tick_fs, length=0)
    ax.set_xlabel("Compatible layer group", color=T["text"],
                  fontsize=fontsize * 0.98 * chrome, fontweight="bold")
    return texts


def fit_labels(ax, d, texts, figwidth):
    """Shrink one panel's bar labels to its bar pitch, measured on the FINAL
    layout. An upright label is about one font size wide, so a label wider
    than the pitch overlaps its neighbour (kagome: 15 groups x 5 series).
    Roomier panels keep the full size. Returns the size used."""
    if not texts:
        return None
    pitch = (ax.get_position().width * figwidth * 72.0
             / len(d["lgs"]) * 0.74 / len(d["series"]))
    fs = min(texts[0].get_fontsize(), pitch * 1.05)
    for t in texts:
        t.set_fontsize(fs)
    return fs


def draw_panel(ax, d, T, min_bar, fontsize, chrome=1.0, vscale=1.0):
    lgs, series = d["lgs"], d["series"]
    n_s, n_g = len(series), len(lgs)
    x = np.arange(n_g)
    slot, y_top = 0.74, d["y_top"]
    bw = slot / n_s * 0.88

    ax.set_facecolor(T["surface"])
    ax.grid(axis="y", color=T["grid"], linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(T["grid"])

    for k, s in enumerate(series):
        off = (k - (n_s - 1) / 2) * (slot / n_s)
        ax.bar(x + off, d["draw"][s], bw, color=T["series"][ORDER.index(s)],
               edgecolor=T["surface"], linewidth=0.8, zorder=3,
               label=LEGEND[s])

    # Value labels, stacked per group so near-equal neighbours never collide.
    fs = fontsize * (0.62 if n_g > 10 else 0.72) * vscale
    # In a dense panel the bar pitch is narrower than a bold doubled label, so
    # labels of ADJACENT GROUPS overlap however much they are stacked within a
    # group. Turning them upright removes the horizontal extent that causes it; the
    # roomier panels keep horizontal text.
    rot = 90 if n_g > 10 else 0

    # No zero labels anywhere: they would be most of the ink in the dense
    # panels. An absent bar
    # among labelled neighbours reads as zero; the exact zeros are in the .txt.
    for i in range(n_g):
        stack = sorted(((d["draw"][s][i], k) for k, s in enumerate(series)
                        if d["pct"][s][i] > 0), key=lambda t: t[0])
        prev = None
        for v, k in stack:
            # The vertical gaps have to grow with the text, or doubled labels
            # sit on top of each other inside a group.
            pad = 0.022 * vscale * (1.6 if rot else 1.0)
            gap = 0.062 * vscale * (1.9 if rot else 1.0)
            base = v + y_top * pad
            y = base if prev is None else max(base, prev + y_top * gap)
            prev = y
            s = series[k]
            off = (k - (n_s - 1) / 2) * (slot / n_s)
            ax.text(x[i] + off, y, P._fmt_pct(d["pct"][s][i], "sig2"),
                    ha="center", va="bottom", fontsize=fs, color=T["muted"],
                    fontweight="bold", rotation=rot, zorder=4)

    ax.set_xlim(-0.6, n_g - 0.4)
    # nice_ceil leaves ~3% over the tallest bar, which is enough for a small
    # label and not for a doubled one; extend the axis rather than clip it.
    ax.set_ylim(0, y_top * (1.0 + 0.05 * max(0.0, vscale - 1.0)))
    ax.set_xticks(x)
    # A destination-only column is not a compatible group, so it is starred
    # rather than passed off as one.
    extra = set(d.get("extra") or ())
    ax.set_xticklabels([f"{g}*" if g in extra else str(g) for g in lgs],
                       color=T["text"], fontsize=fontsize * 0.82 * chrome,
                       fontweight="bold")
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _p: f"{v:g}%" if v >= 0.1 else (f"{v:.2g}%" if v > 0 else "0%")))
    ax.tick_params(colors=T["muted"], labelsize=fontsize * 0.82 * chrome,
                   length=0)
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_xlabel("Compatible layer group", color=T["text"],
                  fontsize=fontsize * 0.98 * chrome, fontweight="bold")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--panels", nargs="+", default=None,
                   help="labels in panel order (default: cuprate, Lieb Au, "
                        "Lieb Ag, kagome)")
    p.add_argument("--out", default=os.path.join(EVAL, "figures", "lg_bars_grid.png"))
    p.add_argument("--layout", choices=["wide", "grid"], default="wide",
                   help="wide: all panels but the last side by side on top, "
                        "the last (the densest, kagome) across the full bottom "
                        "row; grid: --ncols columns")
    p.add_argument("--figsize", nargs=2, type=float, default=None,
                   metavar=("W", "H"))
    p.add_argument("--dpi", type=int, default=P.DEFAULT_DPI)
    p.add_argument("--fontsize", type=float, default=11.0)
    p.add_argument("--chrome_scale", type=float, default=2.0,
                   help="multiplier on the legend, tick labels, x label and "
                        "panel letters (default 2.0). The per-bar value labels "
                        "are NOT scaled by it -- pass --value_scale for those.")
    p.add_argument("--linear", action="store_true",
                   help="linear y with stacked bold labels; default is "
                        "log y with small labels")
    p.add_argument("--value_scale", type=float, default=None,
                   help="multiplier on the per-bar value labels only "
                        "(default: 1.0 on log y; 2.0 on --linear).")
    p.add_argument("--ncols", type=int, default=2, help="with --layout grid")
    p.add_argument("--min_bar", type=float, default=0.012,
                   help="minimum drawn height for a nonzero bar, as a fraction "
                        "of that panel's y range. A PRESENCE MARKER, not a "
                        "length; printed values stay exact.")
    p.add_argument("--theme", choices=["light", "dark"], default="light")
    p.add_argument("--no_verify", action="store_true",
                   help="skip the cross-check against the standalone .txt tables")
    p.add_argument("--table", action="store_true")
    a = p.parse_args()

    if a.value_scale is None:
        a.value_scale = 2.0 if a.linear else 1.0
    labels = a.panels or list(DEFAULT_PANELS)

    eval_runs = os.path.join(EVAL, "runs")
    n_train = [None]                     # filled lazily, only when --table
    T = P.THEME[a.theme]
    panels = []
    for lb in labels:
        if not os.path.exists(os.path.join(eval_runs, f"mp_hull_{lb}.json")):
            raise SystemExit(f"no mp_hull_{lb}.json -- is '{lb}' the right label?")
        panels.append(panel_data(lb, REPO, eval_runs, a.min_bar))

    if a.figsize is None:
        a.figsize = [24.0, 14.0] if a.layout == "wide" else [20.0, 12.5]
    if a.layout == "wide" and len(panels) > 1:
        # The last panel gets the whole bottom row: kagome has 15 groups x 5
        # series, so at a quarter of the figure its bars and labels are cramped.
        n_top = len(panels) - 1
        fig = plt.figure(figsize=tuple(a.figsize), dpi=a.dpi)
        gs = fig.add_gridspec(2, n_top)
        axes = [fig.add_subplot(gs[0, i]) for i in range(n_top)]
        axes.append(fig.add_subplot(gs[1, :]))
    else:
        ncols = a.ncols
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=tuple(a.figsize), dpi=a.dpi)
    fig.patch.set_facecolor(T["surface"])
    axes = np.atleast_1d(axes).ravel()

    # One floor and top for every panel, so the panels stay comparable (the
    # motif-presence rule: floor = smallest positive value / 3).
    pos = [v for d in panels for s in d["series"] for v in d["pct"][s] if v > 0]
    floor, top = min(pos) / 3.0, max(pos) * 4.0
    label_texts = {}
    for ax, d, letter in zip(axes, panels, "abcdefgh"):
        if a.linear:
            draw_panel(ax, d, T, a.min_bar, a.fontsize, a.chrome_scale,
                       a.value_scale)
        else:
            label_texts[id(ax)] = draw_log_panel(
                ax, d, T, a.fontsize, a.chrome_scale, a.value_scale, floor, top)
        # Letter only -- the motif names live in the caption, so the panels
        # carry no titles.
        ax.set_title(f"({letter})", color=T["text"],
                     fontsize=a.fontsize * 1.55 * a.chrome_scale,
                     loc="left", pad=8,
                     fontweight="bold")
    for ax in axes[len(panels):]:
        ax.set_visible(False)

    # One legend for the whole figure, in the fixed series order, so a panel
    # that lacks the DFT or raised series still reads against the same key.
    seen, handles, names = set(), [], []
    for ax, d in zip(axes, panels):
        for h, s in zip(ax.containers, d["series"]):
            if s not in seen:
                seen.add(s)
                handles.append(h)
                names.append(LEGEND[s])
    order = sorted(range(len(names)), key=lambda i: ORDER.index(
        [k for k, v in LEGEND.items() if v == names[i]][0]))
    leg = fig.legend([handles[i] for i in order], [names[i] for i in order],
                     loc="upper center", ncol=len(order), frameon=False,
                     fontsize=a.fontsize * 0.88 * a.chrome_scale,
                     labelcolor=T["text"],
                     handlelength=1.5, columnspacing=1.8,
                     bbox_to_anchor=(0.5, 1.0))
    for t in leg.get_texts():
        t.set_color(T["text"])

    # leave a band for the legend, and give the panel
    # letters room so they do not sit on the row above
    fig.tight_layout(rect=(0, 0, 1, 0.935), h_pad=3.0, w_pad=2.5)
    label_fs = [fit_labels(ax, d, label_texts[id(ax)], a.figsize[0])
                for ax, d in zip(axes, panels) if id(ax) in label_texts]

    if not a.linear:
        print(f"log y: floor {floor:.3g}%, top {top:.3g}%, bar labels "
              + " / ".join(f"{f:.1f}" for f in label_fs) + " pt per panel")
    for d, letter in zip(panels, "abcdefgh"):
        print(f"({letter}) {d['label']}: {len(d['lgs'])} layer groups {d['lgs']}, "
              f"{int(d['sun_total'])} S.U.N., series={d['series']}")
        for n in d["notes"]:
            print(f"     NOTE: {n}")
        n_stub = sum(int(((d['pct'][s] > 0) &
                          (d['pct'][s] < a.min_bar * d['y_top'])).sum())
                     for s in d["series"])
        if n_stub and a.linear:
            print(f"     {n_stub} bar(s) drawn at the {a.min_bar:.3g} minimum "
                  f"height as presence markers")
        if a.table:
            # `training` is held as a share of 1, so its count has to be
            # reconstructed the way plot_lg_distribution does it, or the column
            # would print "(0)" beside a nonzero bar.
            if n_train[0] is None:
                import pandas as pd
                n_train[0] = len(pd.read_csv(
                    os.path.join(REPO, "training_data/alex_2d_all80/train.csv"),
                    usecols=["material_id"]))
            w = 22
            print("      LG" + "".join(LEGEND[s].rjust(w) for s in d["series"]))
            for i, g in enumerate(d["lgs"]):
                cells = []
                for s in d["series"]:
                    n = (int(round(d["counts"][s][i] * n_train[0]))
                         if s == "training" else int(round(d["counts"][s][i])))
                    txt = (P._fmt_pct(d["pct"][s][i], "sig2", table=True) + "%"
                           + f"  ({n})")
                    cells.append(f"{txt:>{w}}")
                print(f"      {g:>3}" + "".join(cells))

    if not a.no_verify:
        verify(panels)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, facecolor=T["surface"], bbox_inches="tight")
    print(f"\nwrote {a.out}  ({a.figsize[0]}x{a.figsize[1]} in @ {a.dpi} dpi)")


def verify(panels):
    """Cross-check every panel against its standalone .txt table.

    The grid re-implements the drawing, so a divergence in the arithmetic would
    show up as two figures that disagree. Rather than trust that, parse the
    counts out of each standalone table and compare.

    Columns are matched BY HEADER NAME, not by position: a standalone table
    made before DFT results existed has fewer series (no DFT column), and only
    the shared columns are compared.
    """
    import re
    ok, checked = True, 0
    for d in panels:
        path = os.path.join(EVAL, "figures", f"lg_bars_{d['label']}.txt")
        if not os.path.exists(path):
            print(f"  verify: no {os.path.basename(path)} to compare against "
                  f"(run eval/make_lg_bars.sh {d['label']})")
            continue
        lines = open(path).read().splitlines()
        hdr = next((l for l in lines if l.strip().startswith("LG")), None)
        if hdr is None:
            print(f"  verify: could not find a header in {os.path.basename(path)}")
            continue
        # header -> which of our series it is, by the legend text
        cols = [c.strip() for c in re.split(r"\s{2,}", hdr.strip())][1:]
        name_of = {P.NICE.get(s, s): s for s in ORDER}
        col_series = [name_of.get(c) for c in cols]
        rows = {}
        for l in lines:
            m = re.match(r"\s*(\d+)\s", l)
            if not m or "%" not in l:
                continue
            # Compare the PERCENTAGE text, not the count: `training` is stored
            # here as a share of 1 and in the table as a reconstructed
            # structure count, so counts are not comparable across the two
            # while the printed percentages are exactly so.
            got = re.findall(r"([\d.]+)%\s+\(\d+\)", l)
            if got:
                rows[int(m.group(1))] = got
        missing = [c for c, s_ in zip(cols, col_series) if s_ is None]
        if missing:
            print(f"  verify: {os.path.basename(path)} has unrecognised "
                  f"column(s) {missing}; skipping those")
        absent = [s for s in d["series"] if s not in col_series]
        if absent:
            print(f"  verify: {os.path.basename(path)} predates "
                  f"{[LEGEND[s] for s in absent]}; comparing the shared columns only")
        for g, vals in rows.items():
            if g not in d["lgs"]:
                print(f"  verify MISMATCH {d['label']}: table has LG {g}, grid does not")
                ok = False
                continue
            i = d["lgs"].index(g)
            for c_i, s_ in enumerate(col_series):
                if s_ is None or s_ not in d["series"] or c_i >= len(vals):
                    continue
                mine = P._fmt_pct(d["pct"][s_][i], "sig2", table=True)
                if mine != vals[c_i]:
                    print(f"  verify MISMATCH {d['label']} LG {g} {LEGEND[s_]}: "
                          f"grid {mine}% vs standalone {vals[c_i]}%")
                    ok = False
                else:
                    checked += 1
    print(f"  verify: {checked} cell(s) match their standalone table" if ok else
          "  verify: FAILED -- the grid and the standalone panels disagree")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
