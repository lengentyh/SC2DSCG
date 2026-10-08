"""Compare two or more finished arms on one set of histograms.

    python eval/plot_arms_compare.py \
        --labels <label_au> <label_ag> --names Au Ag \
        --out runs/figs/lieb_au_ag.png --table

eval/plot_lg_distribution.py takes a single --label, so it cannot overlay two
arms; this does. Four panels, all read off the same per-structure artifacts:

  (a) E_hull distribution over every stability-determined structure, with the
      0.2 eV/atom gate marked
  (b) layer group AS GENERATED (measured, not conditioned -- the project
      convention) over the screened population
  (c) layer group of the S.U.N. structures
  (d) the share of each layer group's STABLE structures that kept their layer
      group through ML relaxation

Palette: the two series are #D97706 / #2E6F9E. Checked, not eyeballed --
normal-vision dE 29.4, deuteranopia 28.4, protanopia 21.6 (OKLab x100), so the
pair survives both common CVD types. Do not substitute a gold/silver pair: the
obvious literal choice collapses under deuteranopia.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = os.path.dirname(os.path.abspath(__file__))
# Layer groups excluded from generation and evaluation (conf/data/alex_2d.yaml): a
# structure measured in one is kept and shown in one labelled category, EXCLUDED.
import yaml  # noqa: E402
with open(os.path.join(EVAL, "..", "conf", "data", "alex_2d.yaml")) as _f:
    EXCLUDED_LGS = set(yaml.safe_load(_f)["exclude_layer_groups"])
EXCLUDED = "excl. LG"
SERIES = ["#D97706", "#2E6F9E", "#4B8F3A", "#8C5BBF"]   # fixed order, never cycled
INK, MUTED, GRID = "#1F2328", "#57606A", "#D8DEE4"


def _load(label):
    def j(p):
        with open(os.path.join(EVAL, "runs", p)) as f:
            return json.load(f)
    hull = j(f"mp_hull_{label}.json"); hull = hull["results"] if "results" in hull else hull
    flags = j(f"flags_{label}.json");  flags = flags.get("flags", flags)
    flags = {k: set(v) for k, v in flags.items() if isinstance(v, list)}
    sym = j(f"relaxed_symmetry_{label}.json"); sym = sym["results"] if "results" in sym else sym
    ehull = {r["index"]: r.get("e_above_hull_eV_atom") for r in hull}
    lg_gen = {r["index"]: (EXCLUDED if r.get("lg_generated") in EXCLUDED_LGS else r.get("lg_generated"))
              for r in sym}
    return ehull, lg_gen, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--dpi", type=int, default=600, help="output resolution in dots per inch (default 600)")
    a = ap.parse_args()
    assert len(a.labels) == len(a.names), "--labels and --names must match"

    arms = [(_n, *_load(_l)) for _n, _l in zip(a.names, a.labels)]
    lgs = sorted({g for _, _, lg, _ in arms for g in lg.values() if g},
                 key=lambda g: (g == EXCLUDED, g if g != EXCLUDED else 0))   # the excluded bin last
    # keep the motif's own groups readable: drop groups nothing lands in
    lgs = [g for g in lgs if any(sum(1 for v in lg.values() if v == g) for _, _, lg, _ in arms)]

    fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.patch.set_facecolor("white")
    for x in ax.ravel():
        x.set_facecolor("white")
        x.grid(axis="y", color=GRID, lw=.7, zorder=0)
        x.set_axisbelow(True)
        for s in ("top", "right"): x.spines[s].set_visible(False)
        for s in ("left", "bottom"): x.spines[s].set_color(GRID)
        x.tick_params(colors=MUTED, labelsize=9)

    # (a) E_hull
    A = ax[0, 0]
    bins = np.linspace(-0.2, 2.0, 56)
    for i, (nm, eh, _, fl) in enumerate(arms):
        v = np.array([e for k, e in eh.items() if e is not None and k in fl["stability_determined"]])
        A.hist(v, bins=bins, histtype="step", lw=2, color=SERIES[i], label=f"{nm}  (n={len(v):,})", zorder=3)
    A.axvline(a.threshold, color=INK, lw=1.2, ls="--", zorder=4)
    A.annotate(f"stability gate {a.threshold} eV/atom", (a.threshold, A.get_ylim()[1]*.55),
               xytext=(-7, 0), textcoords="offset points", fontsize=8.5, color=INK,
               rotation=90, ha="right", va="center")
    A.set_xlabel("E$_{hull}$ (eV/atom)", color=INK); A.set_ylabel("structures", color=INK)
    A.set_title("(a) Thermodynamic distance to the hull", color=INK, fontsize=11, loc="left")
    A.legend(frameon=False, fontsize=9, labelcolor=INK)

    def grouped(axis, counts, title, ylab, pct=False, denom=None, logy=False, min_n=0):
        w = .38
        xs = np.arange(len(lgs))
        for i, (nm, c) in enumerate(counts):
            raw = [c.get(g, 0) for g in lgs]
            dnm = [denom[i][1].get(g, 0) for g in lgs] if pct else [0]*len(lgs)
            # A percentage over a handful of structures is noise (one structure
            # can read "100%"). Below min_n the bar is suppressed and the raw
            # count is shown.
            vals = [(100*v/d if d else 0) if pct else v for v, d in zip(raw, dnm)]
            keep = [(not pct) or (d >= min_n) for d in dnm]
            px = xs + (i - (len(counts)-1)/2)*w
            axis.bar([x for x, k in zip(px, keep) if k], [v for v, k in zip(vals, keep) if k],
                     w*.92, color=SERIES[i], label=nm, zorder=3, edgecolor="white", linewidth=1.2)
            for x_, v_, r_, d_, k_ in zip(px, vals, raw, dnm, keep):
                if not k_:
                    if d_ > 0:
                        axis.annotate(f"n={d_}", (x_, 0), ha="center", va="bottom", fontsize=6.5,
                                      color=MUTED, rotation=90, xytext=(0, 2), textcoords="offset points")
                elif v_ > 0:
                    txt = f"{v_:.0f}%\n{r_}/{d_}" if pct else f"{r_}"
                    axis.annotate(txt, (x_, v_), ha="center", va="bottom", fontsize=7,
                                  color=MUTED, rotation=0 if pct else 90,
                                  xytext=(0, 2), textcoords="offset points")
        if logy:
            axis.set_yscale("log"); axis.set_ylim(bottom=0.7)
        else:
            axis.set_ylim(top=axis.get_ylim()[1]*1.22)
        axis.set_xticks(xs); axis.set_xticklabels([str(g) for g in lgs])
        axis.set_xlabel("layer group (as generated)", color=INK)
        axis.set_ylabel(ylab, color=INK)
        axis.set_title(title, color=INK, fontsize=11, loc="left")
        axis.legend(frameon=False, fontsize=9, labelcolor=INK)

    def tally(lg_gen, idx):
        c = {}
        for i in idx:
            g = lg_gen.get(i)
            if g: c[g] = c.get(g, 0) + 1
        return c

    scr = [(nm, tally(lg, fl["geometry_ok"])) for nm, _, lg, fl in arms]
    sun = [(nm, tally(lg, fl["sun_structure"])) for nm, _, lg, fl in arms]
    stb = [(nm, tally(lg, fl["stable_ehull_gamma"])) for nm, _, lg, fl in arms]
    kept = [(nm, tally(lg, fl["stable_ehull_gamma"] & fl["layer_group_preserved"])) for nm, _, lg, fl in arms]
    grouped(ax[0, 1], scr, "(b) Screened structures by layer group  (log scale)",
            "structures", logy=True)
    grouped(ax[1, 0], sun, "(c) S.U.N. by layer group", "structures")
    grouped(ax[1, 1], kept, "(d) Stable structures that KEPT their layer group",
            "% of that group's stable", pct=True, denom=stb, min_n=10)
    ax[1, 1].annotate("groups with fewer than 10 stable structures are shown as n= only:\n"
                      "a percentage over a handful of structures is not a rate",
                      (0.02, 0.93), xycoords="axes fraction", fontsize=7.5, color=MUTED, va="top")

    fig.suptitle("Lieb tetragonal: " + " vs ".join(a.names), color=INK, fontsize=13, x=.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, .96])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, facecolor="white")
    print(f"wrote {a.out}")
    if a.table:
        print(f"\n{'LG':>4}" + "".join(f"{nm+' scr':>10}{nm+' SUN':>9}{nm+' kept':>10}" for nm, _ in scr))
        for g in lgs:
            row = f"{g:>4}"
            for i, (nm, c) in enumerate(scr):
                row += f"{c.get(g,0):>10}{sun[i][1].get(g,0):>9}{kept[i][1].get(g,0):>10}"
            print(row)


if __name__ == "__main__":
    main()
