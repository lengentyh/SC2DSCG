"""The standard layer-group figure, but with SEVERAL ARMS overlaid.

    python eval/plot_lg_multi_arm.py \
        --labels <label_au> <label_ag> --names Au Ag \
        --arm_series sun sun_lg_kept --denominator sun \
        --title "Lieb: training vs S.U.N. vs S.U.N. that kept its layer group" \
        --out runs/figs/lieb_au_ag_sun_lg_kept.png

eval/plot_lg_distribution.py takes a single --label, so the standard set in
eval/make_lg_figures.sh cannot put two motifs on one axis. This does, and it
does it by IMPORTING that script and calling its own build_lg_of/counts_for,
so the recording conventions cannot drift between the single-arm and
multi-arm figures:

  * x-axis is the layer group each structure MEASURABLY HAS AS GENERATED
    (--by generated), the project convention -- conditioning is only a lower
    bound on symmetry and is frequently exceeded.
  * the `training` bar is shown ONLY for conditioned groups and normalised
    within them (the --training_scope generation rule): a training share on a
    group that was never a generation target is not a like-for-like number.
  * --denominator makes each arm's subset series a share of THAT ARM'S parent
    total (so S.U.N.+keeps-LG reads as a share of that arm's S.U.N.), matching
    the single-arm figure's --denominator sun.
  * conditioned groups carry a red frame on the axis, with no legend entry and
    no footnote.

Palette: hue carries the ELEMENT, lightness the series, and the subset series
also gets a hatch. Every adjacent and cross-element pair was checked rather
than eyeballed -- min normal-vision dE 16.8, min deuteranopia 16.8, min
protanopia 14.0 (OKLab x100), so identity never rests on color alone.
"""
import argparse, json, os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_lg_distribution as P                      # reuse, never reimplement

TRAIN_C = "#9AA4AE"
ARM_C = {0: ["#D97706", "#92400E"], 1: ["#2E6F9E", "#17405C"], 2: ["#4B8F3A", "#26541C"]}
INK, MUTED, GRID, FRAME = "#1F2328", "#57606A", "#D8DEE4", "#C0392B"
NICE = {"sun": "S.U.N.", "sun_lg_kept": "S.U.N. + kept LG", "stable": "stable",
        "training": "training"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--arm_series", nargs="+", required=True,
                    help="series to draw per arm, e.g. `sun` or `sun sun_lg_kept`")
    ap.add_argument("--denominator", default=None,
                    help="per-arm parent series, e.g. sun")
    ap.add_argument("--no_training", action="store_true")
    ap.add_argument("--by", default="generated", choices=["generated", "conditioned", "relaxed"])
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=os.path.dirname(HERE))
    ap.add_argument("--dpi", type=int, default=600, help="output resolution in dots per inch (default 600)")
    a = ap.parse_args()
    assert len(a.labels) == len(a.names), "--labels and --names must match"
    if a.denominator and a.denominator not in a.arm_series:
        raise SystemExit(f"--denominator {a.denominator} must be in --arm_series")
    ER = os.path.join(HERE, "runs")

    arms, cond = [], set()
    for lab, nm in zip(a.labels, a.names):
        ns = SimpleNamespace(by=a.by, label=lab, repo=a.repo, threshold=a.threshold,
                             gen_pt=None, dft_hull=None, dft_symmetry=None)
        lg_of = P.build_lg_of(ns, ER)
        raw = {s: P.counts_for(s, ns, ER, lg_of) for s in a.arm_series}
        cond |= {r.get("cond_layer_group") for r in P._hull_rows(f"{ER}/mp_hull_{lab}.json")
                 if r.get("cond_layer_group")}
        arms.append((nm, ns, raw))

    # groups to show: everything any measured series lands in, plus every
    # conditioned group (so a group generated for and yielding nothing stays
    # visible rather than silently vanishing)
    lgs = set(cond)
    for _, _, raw in arms:
        for s in a.arm_series:
            lgs |= {g for g, v in raw[s].items() if v}
    lgs = sorted(g for g in lgs if g)

    train = None
    if not a.no_training:
        t = P.counts_for("training", arms[0][1], ER, None)
        v = np.array([float(t.get(g, 0)) if g in cond else 0.0 for g in lgs])
        train = 100 * v / v.sum() if v.sum() else v

    series, labels_, colors, hatches = [], [], [], []
    if train is not None:
        series.append(train); labels_.append("training"); colors.append(TRAIN_C); hatches.append(None)
    tables = {}
    for ai, (nm, _, raw) in enumerate(arms):
        den = sum(float(raw[a.denominator].get(g, 0)) for g in lgs) if a.denominator else None
        for si, s in enumerate(a.arm_series):
            cnt = np.array([float(raw[s].get(g, 0)) for g in lgs])
            pct = 100 * cnt / den if den else (100 * cnt / cnt.sum() if cnt.sum() else cnt)
            series.append(pct); labels_.append(f"{nm} {NICE.get(s, s)}")
            colors.append(ARM_C[ai % 3][si % 2]); hatches.append("///" if si else None)
            tables[f"{nm} {NICE.get(s,s)}"] = (cnt, pct)

    n = len(series)
    xs = np.arange(len(lgs)); w = min(.8 / n, .22)
    fig, ax = plt.subplots(figsize=(max(8.2, .92 * len(lgs) + 2.6), 5.0))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)

    big = max(v.max() for v in series)
    for i, (v, lb, c, h) in enumerate(zip(series, labels_, colors, hatches)):
        px = xs + (i - (n - 1) / 2) * w
        ax.bar(px, v, w * .9, color=c, label=lb, zorder=3,
               edgecolor="white", linewidth=1.0, hatch=h)
        # label only bars above 4% of the tallest: a number on every bar is
        # noise, and the .txt beside the figure carries every exact value
        for x_, v_ in zip(px, v):
            if v_ >= .04 * big:
                ax.annotate(f"{v_:.1f}", (x_, v_), ha="center", va="bottom", rotation=90,
                            fontsize=6.8, color=MUTED, xytext=(0, 2),
                            textcoords="offset points")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(g) for g in lgs])
    # red frame = this group was conditioned on. No legend entry, no footnote.
    for t_, g in zip(ax.get_xticklabels(), lgs):
        if g in cond:
            t_.set_bbox(dict(facecolor="none", edgecolor=FRAME, lw=1.3, pad=2.2))
    ax.set_xlabel(f"layer group ({'as generated' if a.by=='generated' else a.by})", color=INK)
    ax.set_ylabel("% of that series"
                  + (f"  (hatched: % of that arm's {NICE.get(a.denominator,a.denominator)})"
                     if a.denominator else ""), color=INK, fontsize=8.5)
    if a.title: fig.suptitle(a.title, color=INK, fontsize=11.5, x=.012, ha="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, ncol=min(n, 3),
              loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0)
    ax.set_ylim(top=max(1e-9, big) * 1.22)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, facecolor="white")
    print(f"wrote {a.out}")

    txt = os.path.splitext(a.out)[0] + ".txt"
    with open(txt, "w") as f:
        f.write(f"basis: --by {a.by}   ({P.basis_text(a.by)})\n")
        if a.denominator:
            f.write(f"subset series are a share of THAT ARM'S {a.denominator} total\n")
        f.write(f"red-framed groups were conditioned on: {sorted(cond)}\n\n")
        hdr = "  LG" + "".join(f"{k:>26}" for k in tables)
        f.write(hdr + "\n")
        for gi, g in enumerate(lgs):
            f.write(f"{g:>4}" + "".join(f"{int(c[gi]):>12,}{p[gi]:>13.2f}%" for c, p in tables.values()) + "\n")
        f.write("\ntotals: " + "  ".join(f"{k}={int(c.sum()):,}" for k, (c, _) in tables.items()) + "\n")
    print(f"wrote {txt}")


if __name__ == "__main__":
    main()
