"""Plot the nearest-neighbour separation KDEs that drive constrained generation.

    python eval/plot_bond_kde.py --out eval/figures/bond_kde_motifs.png
    python eval/plot_bond_kde.py --figsize 9 5 --dpi 600 --out fig.pdf

Run it in the ``sc2dscg`` env (needs scipy + pymatgen via bond_kde). A pair
already in ``eval/data/bond_nn_cache/`` plots in seconds; a pair that is not
cached is mined from ``training_data/alex_2d_all80/train.csv`` first, which takes minutes,
and is then cached for good.

One curve per motif, each the *same* KDE that ``bond_kde.sample_d_nn`` draws
d_nn from during constrained generation -- this script calls
``bond_kde.get_kde`` rather than re-fitting, so the figure cannot drift from
the sampler. Defaults cover the four motifs in motif_constraints.TEMPLATES:

    Lieb (Au)   Au-Au      Lieb (Ag)   Ag-Ag
    2D cuprate  Cu-O       kagome      V-V

The species pair is NOT hardcoded per motif: it is auto-detected from the
template geometry by ``bond_kde.infer_nn_pair``, so ``--motifs`` accepts any
name in ``motif_constraints.TEMPLATES`` and gets the right pair for free.

WHAT THE x AXIS MEANS, precisely: the shortest A-B separation of each A atom
in the Alex2D TRAINING split, by 6 A radial cutoff -- a separation, not a
bonding-model bond length (see bond_kde._nn_distances_one_structure). For the
metals this matters: the Au-Au/Ag-Ag samples run out to the 6 A cutoff, so
those curves have real weight well beyond any metallic bond length.

By default each curve is clipped to its own observed [min, max], because
``sample_d_nn`` rejection-samples to exactly that window; a gaussian_kde has
infinite support but the sampler never draws outside it. ``--no_clip_support``
shows the raw unclipped KDE instead.

Palette: #D97706 / #2E6F9E / #7F3B08 / #40004B, fixed order, never cycled.
Computed, not eyeballed -- worst of all six pairs is dE 22.5 (normal vision),
19.5 (protanopia/deuteranopia, Machado 2009 severity 1.0, OKLab x100), so
every pair survives both common CVD types. The repo's usual 4-series set
(#D97706/#2E6F9E/#4B8F3A/#8C5BBF) FAILS here: it was validated for adjacent
pairs with two series, but four overlapping curves make all six pairs
adjacent, and #D97706 vs #4B8F3A collapses to dE 2.3 under protanopia. Au and
Ag keep their established arm colours from plot_arms_compare.py. Line styles
differ too, so identity survives grayscale printing.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL)
sys.path.insert(0, REPO)

from bond_kde import get_kde, infer_nn_pair          # noqa: E402
from motif_constraints import TEMPLATES              # noqa: E402

DEFAULT_MOTIFS = ["lieb_tetra_au", "lieb_tetra_ag", "cuprate", "kagome"]

SERIES = ["#D97706", "#2E6F9E", "#7F3B08", "#40004B"]   # fixed order, never cycled
DASHES = [(None, None), (5.5, 2.0), (1.4, 1.6), (7.0, 2.0, 1.4, 2.0)]
INK, MUTED, GRID = "#1F2328", "#57606A", "#D8DEE4"

# Short legend names; anything else falls back to the template's own "name".
MOTIF_LABEL = {
    "lieb_tetra_au": "Lieb",
    "lieb_tetra_ag": "Lieb",
    "cuprate": "2D cuprate",
    "kagome": "kagome",
}


def pair_str(sa, sb):
    return f"{sa}–{sb}"          # en dash


def collect(motifs):
    """(label, species_a, species_b, samples, kde, literature_d_nn, a_scale) per motif."""
    out = []
    for name in motifs:
        template = TEMPLATES[name]
        a, b, _scale = infer_nn_pair(template)
        kde, samples = get_kde(a, b)
        if kde is None:
            print(f"[plot_bond_kde] SKIPPING {name} ({a}-{b}): only {len(samples)} Alex2D "
                  f"training samples, too few for a KDE (bond_kde.MIN_SAMPLES). "
                  f"Constrained generation falls back to the literature d_nn for it.")
            continue
        label = MOTIF_LABEL.get(name, template["name"])
        lc = template["lattice_constraint"]
        out.append((label, a, b, np.asarray(samples, float), kde,
                    lc.get("d_nn"), lc["a_scale"]))
    if not out:
        raise SystemExit("No motif had enough Alex2D samples to plot.")
    return out


def realized_d_nn(gen_pt, a_scale):
    """The d_nn values a finished constrained-generation run actually used.

    Inverts what constrained_generation.py does: it sets the conditioned cell
    to a = b = a_scale * d_nn, so d_nn = a / a_scale. Reads ``lengths_known``
    (the imposed cell), not ``lengths``; for a constrained run they are equal
    -- diffusion never moves the conditioned lattice -- but ``lengths_known``
    is the imposed quantity by definition, so it is the honest source.
    """
    import torch
    d = torch.load(gen_pt, map_location="cpu")
    return d["lengths_known"].numpy()[:, 0] / float(a_scale)


def main():
    p = argparse.ArgumentParser(
        description="KDE of training-set nearest-neighbour separations per motif.")
    p.add_argument("--motifs", nargs="+", default=DEFAULT_MOTIFS,
                   choices=sorted(TEMPLATES), metavar="MOTIF",
                   help=f"default: {' '.join(DEFAULT_MOTIFS)}")
    p.add_argument("--names", nargs="+", default=None,
                   help="Override legend labels (one per plotted motif).")
    p.add_argument("--out", default=os.path.join(EVAL, "figures", "bond_kde_motifs.png"),
                   help="Output path; extension picks the format (.png/.pdf/.svg).")
    # --- figure geometry / typography: all tunable ---
    p.add_argument("--figsize", nargs=2, type=float, default=[7.2, 4.4], metavar=("W", "H"),
                   help="Figure size in inches (default 7.2 4.4).")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--fontsize", type=float, default=11.0,
                   help="Base font size; ticks/legend/title scale from it.")
    p.add_argument("--linewidth", type=float, default=2.0)
    p.add_argument("--xlim", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                   help="Default: exactly the sampled window (union over motifs of "
                        "the sampler's [min, max] rejection bounds).")
    p.add_argument("--pad", type=float, default=0.0,
                   help="Angstrom of blank axis added beyond the sampled window "
                        "(default 0 -- the axis IS the sampled range).")
    p.add_argument("--ylim", nargs=2, type=float, default=None, metavar=("LO", "HI"))
    p.add_argument("--legend_loc", default="upper right")
    p.add_argument("--title", default="Nearest-neighbour separation in the training data",
                   help='Plot title; pass "" for none.')
    # --- content switches ---
    p.add_argument("--normalize", choices=["density", "peak"], default="density",
                   help="density (true KDE, what the sampler draws from) or peak "
                        "(each curve scaled to 1, easier to compare shapes).")
    p.add_argument("--grid_points", type=int, default=800)
    p.add_argument("--no_clip_support", action="store_true",
                   help="Show the raw KDE instead of clipping to the sampler's "
                        "rejection window [min, max] of the observed samples.")
    p.add_argument("--no_fill", action="store_true", help="Curves only, no shaded fill.")
    p.add_argument("--fill_alpha", type=float, default=0.09)
    p.add_argument("--mark_median", action="store_true",
                   help="Tick each curve's sample median on the axis.")
    p.add_argument("--mark_lit_dnn", action="store_true",
                   help="Mark the template's literature (fallback) d_nn.")
    p.add_argument("--legend_n", action="store_true", default=True,
                   help="Show sample counts in the legend (default on).")
    p.add_argument("--no_legend_n", dest="legend_n", action="store_false")
    p.add_argument("--no_window_marks", action="store_true",
                   help="Hide the vertical rules that show where each curve is "
                        "truncated at the sampler's rejection bounds.")
    p.add_argument("--verify_gen", nargs="+", default=None, metavar="GEN_PT",
                   help="Paths to finished runs/eval_gen_*.pt, one per plotted motif "
                        "and in the same order. Reads the d_nn each run actually "
                        "used and checks it against the plotted support.")
    p.add_argument("--overlay_gen", action="store_true",
                   help="With --verify_gen, also draw the realized d_nn histogram "
                        "behind each curve.")
    a = p.parse_args()

    series = collect(a.motifs)
    if a.names:
        if len(a.names) != len(series):
            raise SystemExit(f"--names has {len(a.names)} entries but {len(series)} "
                             f"motifs were plotted (some may have been skipped).")
        series = [(nm,) + rest[1:] for nm, rest in zip(a.names, series)]
    if a.verify_gen and len(a.verify_gen) != len(series):
        raise SystemExit(f"--verify_gen has {len(a.verify_gen)} paths but {len(series)} "
                         f"motifs were plotted; give one per motif, same order.")

    if a.xlim:
        lo, hi = a.xlim
    else:
        # THE AXIS IS THE SAMPLED WINDOW, exactly. Every plotted motif's full
        # rejection window [min, max] fits, and nothing beyond it is implied.
        # A percentile-based range would truncate the sampled range for a motif
        # with a thin long tail; the support is a fact about the sampler, so
        # the support wins. Use --xlim to zoom deliberately, --pad for breathing room.
        lo = max(0.0, min(s[3].min() for s in series) - a.pad)
        hi = max(s[3].max() for s in series) + a.pad
    x = np.linspace(lo, hi, a.grid_points)

    fs = a.fontsize
    fig, ax = plt.subplots(figsize=tuple(a.figsize), dpi=a.dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=fs * 0.85)

    print(f"{'motif':22s} {'pair':7s} {'n':>6s} {'mean':>6s} {'med':>6s} "
          f"{'sd':>6s} {'min':>6s} {'max':>6s} {'peak':>6s}  lit d_nn")
    verdicts = []
    for i, (label, sa, sb, samples, kde, lit, a_scale) in enumerate(series):
        color = SERIES[i % len(SERIES)]
        y = kde(x)
        peak = float(x[np.argmax(y)])
        w_lo, w_hi = float(samples.min()), float(samples.max())
        if not a.no_clip_support:
            y = np.where((x >= w_lo) & (x <= w_hi), y, np.nan)
        scale_y = 1.0 / np.nanmax(y) if a.normalize == "peak" else 1.0
        if a.normalize == "peak":
            y = y * scale_y

        # The sampler's rejection bounds, drawn as what they are: hard walls.
        # Without these the left truncation reads as a rendering glitch, and
        # the right bound (where density is ~0) is invisible entirely.
        if not (a.no_clip_support or a.no_window_marks):
            for bound in (w_lo, w_hi):
                ax.plot([bound, bound], [0, float(kde([bound])[0]) * scale_y],
                        lw=a.linewidth * 0.55, color=color, alpha=0.85,
                        solid_capstyle="butt", zorder=3 + i)

        if a.verify_gen:
            got = realized_d_nn(a.verify_gen[i], a_scale)
            inside = (got >= w_lo - 1e-6) & (got <= w_hi + 1e-6)
            verdicts.append((label, pair_str(sa, sb), os.path.basename(a.verify_gen[i]),
                             len(got), float(got.min()), float(got.max()),
                             w_lo, w_hi, int((~inside).sum())))
            if a.overlay_gen:
                ax.hist(got, bins=80, range=(lo, hi), density=(a.normalize == "density"),
                        histtype="stepfilled", color=color, alpha=0.14, lw=0, zorder=1)

        pair = pair_str(sa, sb)
        leg = f"{label}  ({pair})"
        if a.legend_n:
            leg += f",  n={len(samples):,}"
        ax.plot(x, y, lw=a.linewidth, color=color, dashes=DASHES[i % len(DASHES)],
                label=leg, zorder=3 + i, solid_capstyle="round")
        if not a.no_fill:
            ax.fill_between(x, 0, np.nan_to_num(y), color=color,
                            alpha=a.fill_alpha, lw=0, zorder=2)
        if a.mark_median:
            med = float(np.median(samples))
            ax.plot([med], [0], marker="|", ms=11, mew=a.linewidth, color=color,
                    clip_on=False, zorder=6)
        if a.mark_lit_dnn and lit is not None:
            ax.axvline(lit, color=color, lw=1.0, ls=":", alpha=0.75, zorder=1)

        print(f"{label:22s} {pair:7s} {len(samples):6d} {samples.mean():6.3f} "
              f"{np.median(samples):6.3f} {samples.std():6.3f} {samples.min():6.3f} "
              f"{samples.max():6.3f} {peak:6.3f}  {lit}")

    if verdicts:
        print(f"\n--- verify: d_nn a finished run ACTUALLY used vs the plotted support ---")
        print(f"{'motif':14s} {'pair':7s} {'n':>7s} {'run min':>8s} {'run max':>8s} "
              f"{'plot lo':>8s} {'plot hi':>8s} {'outside':>8s}  verdict")
        ok = True
        for lb, pr, fn, n, gmin, gmax, wlo, whi, n_out in verdicts:
            good = n_out == 0 and gmin >= wlo - 1e-6 and gmax <= whi + 1e-6
            ok &= good
            print(f"{lb:14s} {pr:7s} {n:7d} {gmin:8.3f} {gmax:8.3f} {wlo:8.3f} {whi:8.3f} "
                  f"{n_out:8d}  {'PASS' if good else 'FAIL'}   ({fn})")
        print("ALL PASS -- the plotted support is the sampled range." if ok else
              "FAIL -- a run used d_nn outside the plotted support; the figure is "
              "NOT the sampled range. Did the run use --bond_source literature, or a "
              "different template/a_scale?")

    ax.set_xlim(lo, hi)
    if a.ylim:
        ax.set_ylim(*a.ylim)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Nearest-neighbour separation ($\mathrm{\AA}$)",
                  fontsize=fs, color=INK)
    ax.set_ylabel(r"Probability density ($\mathrm{\AA}^{-1}$)" if a.normalize == "density"
                  else "Relative density (peak = 1)", fontsize=fs, color=INK)
    if a.title:
        ax.set_title(a.title, fontsize=fs * 1.08, color=INK, pad=9)
    leg = ax.legend(loc=a.legend_loc, fontsize=fs * 0.82, frameon=True,
                    framealpha=0.92, edgecolor=GRID, labelcolor=INK,
                    handlelength=2.6, borderpad=0.6)
    leg.get_frame().set_linewidth(0.7)

    fig.tight_layout()
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {a.out}  ({a.figsize[0]}x{a.figsize[1]} in @ {a.dpi} dpi)")


if __name__ == "__main__":
    main()
