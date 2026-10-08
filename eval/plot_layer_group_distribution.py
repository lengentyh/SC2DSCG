"""Plot the layer-group occurrence distribution of generated samples against
the training set, as an overlaid bar chart (training in gray/translucent
behind, generated in solid color in front) over the allowed layer groups
(C.ALLOWED_LGS; groups 1-2 and 8-18 are excluded from generation and evaluation).
Structures detected in an excluded group are kept, as one labelled bar at the right.

Two populations, each read from its own counts file (produced by
layer_group_distribution.py / raw_layer_group_distribution.py -- run those
first):
  - "raw": the conditioning layer group given to the model for every one of
    the N generated samples, before any construction/validity filtering.
  - "valid": the layer group spglib-detected in the final structure, valid
    samples only (matches the JSD_G metric's own convention).

Default plots both, stacked, sharing the x-axis, so the effect of validity
filtering on the layer-group distribution is visible directly.

    python plot_layer_group_distribution.py --label <label>
    python plot_layer_group_distribution.py --label <label> --which valid
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import common as C

GEN_COLOR = "#2a78d6"  # categorical slot 1 (blue)
TRAIN_COLOR = "#808080"
TRAIN_ALPHA = 0.45

POPULATIONS = {
    "raw": {
        "file": "layer_group_dist_raw_{label}.json",
        "gen_key": "gen_counts_raw",
        "n_key": "n_generated_raw",
        "gen_label": "Generated (raw, before any filter, N={n:,})",
        "title": "raw generated (before filtering)",
    },
    "valid": {
        "file": "layer_group_dist_{label}.json",
        "gen_key": "gen_counts",
        "n_key": "n_valid_generated",
        "gen_label": "Generated (valid only, N={n:,})",
        "title": "valid generated (after filtering)",
    },
}


def _load(label, which):
    spec = POPULATIONS[which]
    in_path = os.path.join(C.EVAL_RUNS, spec["file"].format(label=label))
    with open(in_path) as f:
        d = json.load(f)
    lgs = C.ALLOWED_LGS

    def counts(c):   # allowed groups, then the excluded ones summed into one bin
        return np.array([c.get(str(g), 0) for g in lgs]
                        + [sum(v for k, v in c.items() if int(k) in C.EXCLUDED_LGS)], dtype=float)
    gen_counts, train_counts = counts(d[spec["gen_key"]]), counts(d["train_counts"])
    n_gen = d[spec["n_key"]]
    n_train = d["n_train"]
    return lgs, gen_counts / gen_counts.sum(), train_counts / train_counts.sum(), n_gen, n_train, spec


def _excluded_text():
    """Compact ranges of the excluded groups, e.g. '1-2, 8-18'."""
    out, run = [], []
    for g in sorted(C.EXCLUDED_LGS):
        if run and g != run[-1] + 1:
            out.append(run)
            run = []
        run.append(g)
    out.append(run)
    return ", ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in out)


def _plot_one(ax, label, which):
    lgs, gen_frac, train_frac, n_gen, n_train, spec = _load(label, which)
    x = np.append(np.arange(len(lgs)), len(lgs) + 1)   # one-slot gap before the excluded bin
    ax.bar(x, train_frac, width=0.9, color=TRAIN_COLOR, alpha=TRAIN_ALPHA,
           label=f"Training data (Alex2D train, N={n_train:,})", zorder=1)
    ax.bar(x, gen_frac, width=0.9, color=GEN_COLOR, alpha=0.85,
           label=spec["gen_label"].format(n=n_gen), zorder=2)
    ax.bar(x[-1:], gen_frac[-1:], width=0.9, color="none", edgecolor="black", hatch="//", zorder=3,
           label=f"{C.EXCLUDED_LABEL} (groups {_excluded_text()}), kept")
    ax.set_ylabel("Fraction of structures")
    ax.set_title(f"Layer-group distribution: {spec['title']} ({label}) vs. training data")
    ax.set_xlim(-1, len(lgs) + 2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--which", choices=["raw", "valid", "both"], default="both")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=600, help="output resolution in dots per inch (default 600)")
    args = ap.parse_args()

    whichs = ["raw", "valid"] if args.which == "both" else [args.which]
    fig, axes = plt.subplots(len(whichs), 1, figsize=(20, 5.5 * len(whichs)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, which in zip(axes, whichs):
        _plot_one(ax, args.label, which)
    axes[-1].set_xlabel(f"Layer group number ({len(C.ALLOWED_LGS)} allowed groups)")
    ticks = [i for i, g in enumerate(C.ALLOWED_LGS) if g % 5 == 0 or i == 0]
    axes[-1].set_xticks(ticks + [len(C.ALLOWED_LGS) + 1])
    axes[-1].set_xticklabels([str(C.ALLOWED_LGS[i]) for i in ticks] + [C.EXCLUDED_LABEL])
    fig.tight_layout()

    out_dir = os.path.join(C.EVAL_ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if args.which == "both" else f"_{args.which}"
    out_path = args.out or os.path.join(out_dir, f"layer_group_distribution_{args.label}{suffix}.png")
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
