"""Compare layer-group distributions as a grouped bar chart.

    python eval/plot_lg_distribution.py --label <label> \
        --series training sun --out runs/figs/<label>_sun.png --table

Series: training, generated, screened, determined, stable (E_hull+Gamma),
stable_ehull_only, sun, lg_kept, {stable,stable_ehull_only,sun}_lg_kept,
sun_relaxed, dft_stable, dft_lg_kept, dft_lg_raised. Each normalises to a
percentage within the plotted groups; --denominator makes a subset series a
share of its parent instead.

--by picks the x-axis: `generated` (default) = the group a structure MEASURABLY
HAS as generated, `conditioned` = the group requested, `relaxed` = the group it
has after ML relaxation. Conditioning is only a lower bound on symmetry and is
often exceeded, so `generated` is the honest label; see eval/README.md.

eval/make_lg_figures.sh writes the standard set for every label and checks the
invariants afterwards with eval/check_lg_figures.py.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

# Categorical slots 1 and 2 (blue, orange) then aqua/yellow, in fixed order --
# never cycled. Both light and dark steps were checked for colour-vision
# separation of the pairs used here (worst adjacent CVD dE 24.7 light / 26.8 dark).
THEME = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e",
              "grid": "#d8d7d2",
              # 5th slot #762A83 added for dft_lg_raised; checked against the
              # other four, worst pair dE 22.3 normal / 15.1 protan-deutan
              "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#762A83"],
              "mark": "#c5221f"},
    "dark":  {"surface": "#1a1a19", "text": "#ffffff", "muted": "#c3c2b7",
              "grid": "#3a3a38",
              "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#9E4C98"],
              "mark": "#f07a76"},
}
NICE = {"training": "Training data", "generated": "Generated",
        "screened": "Valid + geometry", "determined": "Stability determined",
        # STANDARD: stable := E_hull < 0.2 AND
        # Gamma-phonon-stable. `stable_ehull_only` is the intermediate.
        "stable": "Stable (E$_{hull}$ + Γ)",
        "stable_ehull_only": "E$_{hull}$ < 0.2 only",
        "sun": "S.U.N.", "dft_stable": "Stable (DFT)",
        "lg_kept": "ML-relaxed keeps LG",
        "stable_lg_kept": "Stable + keeps LG",
        "stable_ehull_only_lg_kept": "E$_{hull}$-only + keeps LG",
        "sun_lg_kept": "S.U.N. + keeps LG",
        "sun_relaxed": "S.U.N. (LG after relaxation)",
        "dft_lg_kept": "DFT-relaxed keeps LG",
        "dft_lg_raised": "DFT-relaxed RAISED LG"}



# ONE default resolution for every figure this module and its callers produce.
# 600 dpi: print-quality, and the same default as
# every other plotting script in the repo. Overridable with --dpi.
DEFAULT_DPI = 600

# Layer groups excluded from generation and evaluation (conf/data/alex_2d.yaml;
# training uses all 80). They
# get no bar of their own; a structure measured in one of them (e.g. after
# relaxation) is kept and counted in a single labelled bar, EXCLUDED_BIN.
EXCLUDED_BIN = "excluded"


def _excluded_lgs(repo):
    import yaml
    with open(os.path.join(repo, "conf", "data", "alex_2d.yaml")) as f:
        return set(yaml.safe_load(f)["exclude_layer_groups"])


def build_lg_of(args, eval_runs):
    """index -> layer group, under the chosen binning.

    `conditioned` uses cond_layer_group: the group the model was ASKED for.
    `relaxed` uses lg_relaxed from relaxed_symmetry_<label>.json: the group the
    structure ACTUALLY has after ML relaxation. Under `relaxed`, groups that
    were never conditioned on appear -- most importantly LG 1 (p1), where a
    structure has lost all symmetry.
    """
    if args.by == "conditioned":
        rows = _hull_rows(f"{eval_runs}/mp_hull_{args.label}.json")
        return {r["index"]: r.get("cond_layer_group") for r in rows}
    path = f"{eval_runs}/relaxed_symmetry_{args.label}.json"
    if not os.path.exists(path):
        raise SystemExit(
            f"--by {args.by} needs {path}. Run:\n"
            f"  python eval/relaxed_symmetry.py --label {args.label} --gen_pt <pt>")
    d = json.load(open(path))
    if d.get("only_flag"):
        print(f"  note: relaxed_symmetry covered only '{d['only_flag']}' structures, "
              f"so --by {args.by} bins only those")
    key = "lg_generated" if args.by == "generated" else "lg_relaxed"
    return {r["index"]: r.get(key) for r in d["results"]}

def _fmt_pct(v, mode="fixed2", table=False):
    """Percentage text for the table and the in-plot value labels.

    `fixed2` (default): 2 decimals in the table, 2 decimals below 1% and 1
    decimal above it in the labels; a nonzero value too small for 2 decimals
    (< 0.005) prints 2 significant digits so it is not mistaken for a zero.

    `sig2` keeps 2 significant digits below 1%, for figures whose interesting
    series live at 0.001-0.05% (see --absolute), where 2 decimals would merge
    distinct values. Select it with --value_precision sig2.
    """
    if v <= 0:
        return "0.00" if table else "0"
    if mode == "sig2":
        return f"{v:.2g}" if v < 0.1 else (f"{v:.2f}" if v < 1 else f"{v:.1f}")
    if v < 0.005:
        return f"{v:.2g}"
    return f"{v:.2f}" if (table or v < 1) else f"{v:.1f}"


def nice_ceil(v):
    """Smallest "round" number >= v, for a y-axis top with no dead band.

    Steps are the ones a reader expects on a percentage axis (1, 1.2, 1.5, 2,
    2.5, 3, 4, 5, 6, 8, 10 x 10**k), e.g. 58.1 -> 60 and 35.0 -> 40.
    """
    import math
    if v <= 0:
        return 1.0
    # Round UP to a multiple of a nice step, with the step chosen so the axis
    # carries roughly 4-10 of them (a fixed list of tops can leave a large
    # dead band).
    # The top must clear the tallest bar by ~3%, because that bar's value
    # label is drawn above it (y_top * 0.022) and would otherwise be clipped:
    # a bare ceil would return 35 for a 35.0% bar.
    need = v / 0.97
    e = math.floor(math.log10(v))
    for step in (10 ** (e - 1), 2 * 10 ** (e - 1), 5 * 10 ** (e - 1), 10 ** e):
        top = math.ceil(need / step - 1e-12) * step
        if 3.5 <= top / step <= 10.5:
            return top
    return 10 ** (e + 1)


def auto_break(values):
    """Pick a y-axis break from the data: the widest multiplicative gap.

    Returns (low_top, high_bottom) -- the top of the lower panel and the bottom
    of the upper one. The break goes where the data is already empty, so no bar
    is cut and nothing is hidden in the gap; a hand-chosen break can do better
    for a specific figure, which is what `--break_axis LOW HIGH` is for.
    """
    v = sorted(set(round(x, 12) for x in values if x > 0))
    if len(v) < 3:
        return None
    # ignore the gap below the smallest value (the lower panel starts at 0)
    best = None
    for i in range(len(v) - 1):
        if v[i + 1] / v[i] < 2.0:      # not a real gap
            continue
        # Balance the panels: what makes a bar unreadable is the dynamic range
        # INSIDE its panel, so minimise the worse of the two (taking the widest
        # gap can leave a large range inside one panel).
        lower = v[i] / v[0]
        upper = v[-1] / v[i + 1]
        score = max(lower, upper)
        if best is None or score < best[0]:
            best = (score, i)
    if best is None:
        return None
    i = best[1]
    # Pad both sides into the gap, but never past its middle: a fixed 1.45x
    # each side needs a ratio above 2.1; on a smaller gap it would give a lower
    # panel whose top sits ABOVE the upper panel's bottom -- overlapping panels
    # that silently misplace every bar.
    ratio = v[i + 1] / v[i]
    f = min(1.45, ratio ** 0.5 * 0.97)
    return v[i] * f, v[i + 1] / f


def basis_text(by):
    return {"relaxed": "counted by the layer group each structure ENDS UP IN after ML relaxation",
            "generated": "counted by the layer group each structure MEASURABLY HAS as generated",
            "conditioned": "counted by the layer group each structure was CONDITIONED ON"}[by]


def _hull_rows(path):
    if not os.path.exists(path):
        raise SystemExit(f"missing hull json: {path}")
    return json.load(open(path))["results"]


def counts_for(series, args, eval_runs, lg_of=None):
    """-> Counter over layer group. One place per series so adding one is a case.

    Every measured series bins through `lg_of`, so switching --by conditioned /
    relaxed changes the axis for all of them at once.
    """
    def binned(indices):
        return collections.Counter(lg_of[i] for i in indices
                                   if lg_of.get(i) is not None)

    if series == "training":
        import torch
        _, lg_dist, _ = torch.load(os.path.join(args.repo, "training_data/alex_2d_all80/sg_info.pt"),
                                  map_location="cpu", weights_only=False)
        d = np.asarray(lg_dist, dtype=float)
        # a share, not a count; scaled later. Keyed 1..80.
        return {lg: float(d[lg - 1]) for lg in range(1, len(d) + 1)}

    if series == "generated":
        if not args.gen_pt:
            raise SystemExit("--series generated requires --gen_pt")
        import torch
        if args.by != "conditioned":
            raise SystemExit("--series generated is only defined for "
                             "--by conditioned (the .pt records the conditioning "
                             "group, not any relaxed one)")
        d = torch.load(args.gen_pt, map_location="cpu", weights_only=False)
        return collections.Counter(int(x) for x in d["spacegroups"].tolist())

    if series in ("lg_kept", "stable_lg_kept",
                  "stable_ehull_only_lg_kept", "sun_lg_kept"):
        # The annotate-only symmetry gate: lg_generated == lg_relaxed, measured
        # on the RELAXED geometry by relaxed_symmetry.py. Intersecting it with
        # `stable` or `sun` shows how much of the reported yield actually kept
        # its layer group -- without changing what goes to DFT.
        sys.path.insert(0, os.path.join(args.repo, "eval"))
        import flags as FL
        # If relaxed_symmetry ran with --only_flag, the flag covers only that
        # subset -- so `lg_kept` would silently mean "kept LG among <subset>"
        # while being labelled population-wide. Refuse instead of mislabelling.
        rs = f"{eval_runs}/relaxed_symmetry_{args.label}.json"
        if series == "lg_kept" and os.path.exists(rs):
            only = json.load(open(rs)).get("only_flag")
            if only:
                raise SystemExit(
                    f"relaxed_symmetry for {args.label} was run with "
                    f"--only_flag {only}, so 'layer_group_preserved' exists only "
                    f"for structures carrying '{only}'. A population-wide "
                    f"'lg_kept' cannot be computed from it.\n"
                    f"Use --series training stable_lg_kept "
                    f"instead, or re-run relaxed_symmetry.py without --only_flag.")
        kept = set(FL.load(args.label).get("layer_group_preserved", []))
        if not kept:
            raise SystemExit(
                f"no 'layer_group_preserved' flags for {args.label}. "
                f"Run: python eval/relaxed_symmetry.py --label {args.label} --gen_pt <pt>")
        rows = _hull_rows(f"{eval_runs}/mp_hull_{args.label}.json")
        if series == "lg_kept":
            sel = lambda r: r["index"] in kept
        elif series == "stable_ehull_only_lg_kept":
            sel = lambda r: r["index"] in kept and r.get("stable") is True
        elif series == "stable_lg_kept":
            # stable by E_hull AND Gamma-phonon, and kept its layer group
            gam = set(FL.load(args.label).get("stable_ehull_gamma", []))
            if not gam:
                raise SystemExit(f"no 'stable_ehull_gamma' flags for {args.label}; "
                                 f"run sun_metrics.py first")
            sel = lambda r: r["index"] in kept and r["index"] in gam
        else:
            idx = set(FL.load(args.label).get("sun_structure", []))
            sel = lambda r: r["index"] in kept and r["index"] in idx
        return binned([r["index"] for r in rows if sel(r)])

    if series == "sun":
        sys.path.insert(0, os.path.join(args.repo, "eval"))
        import flags as FL
        idx = set(FL.load(args.label).get("sun_structure", []))
        return binned(idx)

    if series == "sun_relaxed":
        # The SAME S.U.N. structures as `sun`, but binned by the layer group
        # measured AFTER ML relaxation -- deliberately NOT through lg_of, so it
        # can sit beside `sun` (binned by --by) in one figure and show where
        # relaxation moved them. With --by generated that contrast is the point.
        sys.path.insert(0, os.path.join(args.repo, "eval"))
        import flags as FL
        idx = set(FL.load(args.label).get("sun_structure", []))
        rp = f"{eval_runs}/relaxed_symmetry_{args.label}.json"
        if not os.path.exists(rp):
            raise SystemExit(
                f"series 'sun_relaxed' needs {rp}. Run:\n"
                f"  python eval/relaxed_symmetry.py --label {args.label} --gen_pt <pt>")
        lgr = {r["index"]: r.get("lg_relaxed")
               for r in json.load(open(rp))["results"]}
        miss = sum(1 for i in idx if lgr.get(i) is None)
        if miss:
            print(f"  note: {miss} of {len(idx)} S.U.N. structures have no "
                  f"lg_relaxed and are omitted from 'sun_relaxed'")
        return collections.Counter(lgr[i] for i in idx if lgr.get(i) is not None)

    if series == "dft_lg_kept":
        # Mirror of lg_kept for the DFT relaxation. Reads a per-structure
        # `layer_group_preserved` keyed by the SAME `index` the MLIP artifacts
        # use, from --dft_symmetry: eval/runs/dft_lg_<label>.json, written by
        # eval/dft_lg_join.py from the post-DFT layer-group verdicts.
        path = args.dft_symmetry
        if not path or not os.path.exists(path or ""):
            raise SystemExit(
                "series 'dft_lg_kept' needs --dft_symmetry FILE: a json/json.gz of\n"
                "  [{'index': <same index as the MLIP artifacts>,\n"
                "    'layer_group_preserved': true|false}, ...]\n"
                "Make it with eval/dft_lg_join.py --motif <motif> --dft_label <label>\n"
                "(writes eval/runs/dft_lg_<label>.json) after eval/run_post_dft.sh.")
        import gzip
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            recs = json.load(fh)
        recs = recs.get("results", recs) if isinstance(recs, dict) else recs
        kept = {r["index"] for r in recs if r.get("layer_group_preserved") is True}
        return binned(kept)

    if series == "dft_lg_raised":
        # The other outcome of the DFT symmetry check: relaxation found a
        # SUPERGROUP, so the structure gained symmetry rather than keeping or
        # losing its layer group. Reported separately because folding it into
        # `dft_lg_kept` would label a group change as "kept", and dropping it
        # makes a real, converged result invisible.
        path = args.dft_symmetry
        if not path or not os.path.exists(path or ""):
            raise SystemExit("series 'dft_lg_raised' needs --dft_symmetry FILE "
                             "(produce it with eval/dft_lg_join.py)")
        import gzip
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            recs = json.load(fh)
        recs = recs.get("results", recs) if isinstance(recs, dict) else recs
        if not any("layer_group_verdict" in r for r in recs):
            raise SystemExit(
                f"{path} has no per-record `layer_group_verdict`, so 'increased' "
                f"cannot be separated from 'lost'. Re-make it with "
                f"eval/dft_lg_join.py, which writes that field.")
        # Binned by the layer group the structure RAISED INTO, deliberately NOT
        # through lg_of. A raised structure's whole
        # point is that it left its conditioned group, so showing it there
        # would put a "DFT" bar under a group it no longer belongs to. Its
        # S.U.N. and ML-relaxed bars stay where they are -- this series is the
        # only one that moves, so the new group shows a DFT bar alone unless
        # other structures independently put S.U.N./ML bars there.
        raised = [r for r in recs if r.get("layer_group_verdict") == "increased"]
        if raised and any(r.get("layer_group_dft_relaxed") is None for r in raised):
            raise SystemExit(
                f"{path} records an 'increased' verdict without "
                f"`layer_group_dft_relaxed`, so the group it moved INTO is "
                f"unknown. Re-make it with eval/dft_lg_join.py.")
        for r in raised:
            print(f"  dft_lg_raised: index {r['index']} LG "
                  f"{r.get('layer_group_submitted')} -> "
                  f"{r['layer_group_dft_relaxed']} after DFT; plotted at "
                  f"{r['layer_group_dft_relaxed']}")
        return collections.Counter(int(r["layer_group_dft_relaxed"]) for r in raised)

    if series == "dft_stable":
        path = args.dft_hull or f"{eval_runs}/dft_hull_{args.label}.json"
        rows = _hull_rows(path)
        return binned([r["index"] for r in rows if _is_stable(r, args.threshold)])

    rows = _hull_rows(f"{eval_runs}/mp_hull_{args.label}.json")
    if series == "screened":
        keep = lambda r: True
    elif series == "stable_ehull_only":
        keep = lambda r: r.get("stable") is True
    elif series == "determined":
        keep = lambda r: r.get("e_above_hull_eV_atom") is not None and r.get("converged")
    elif series == "stable":
        ph = json.load(open(f"{eval_runs}/mlip_phonon_{args.label}.json"))["results"]
        ok = {p["index"] for p in ph if p.get("dynamically_stable") is True}
        keep = lambda r: r.get("stable") is True and r["index"] in ok
    else:
        raise SystemExit(f"unknown series: {series}")
    return binned([r["index"] for r in rows if keep(r)])


def _is_stable(r, thr):
    e = r.get("e_above_hull_eV_atom", r.get("e_above_hull"))
    return e is not None and e < thr


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="artifact label, e.g. <prefix>_<motif> from scripts/constrained_campaign.sbatch")
    p.add_argument("--series", nargs="+", default=["training", "stable"],
                   help=f"two or more of: {', '.join(NICE)}")
    p.add_argument("--out", required=True, help="output image (.png/.pdf/.svg)")
    p.add_argument("--gen_pt", default=None, help="needed by --series generated")
    p.add_argument("--dft_hull", default=None, help="override the DFT hull json path")
    p.add_argument("--dft_symmetry", default=None,
                   help="json/json.gz with per-structure layer_group_preserved "
                        "after DFT relaxation, keyed by `index`; needed by "
                        "--series dft_lg_kept")
    p.add_argument("--threshold", type=float, default=0.2, help="E_hull cutoff, eV/atom")
    p.add_argument("--denominator", default=None, metavar="SERIES",
                   help="normalise measured series by this series' total "
                        "instead of their own, so a subset series reads as a "
                        "share of its parent. `training` always uses its own scope.")
    p.add_argument("--absolute", action="store_true",
                   help="EVERY series becomes a percentage of its own full "
                        "population instead of a share within the plotted groups: "
                        "`training` of ALL Alex2D training data, every measured "
                        "series of ALL generated structures (needs --gen_pt). Bars "
                        "then compare directly across series and sum to less than "
                        "100%%. Overrides --denominator.")
    p.add_argument("--training_scope", choices=["all", "generation"], default="all",
                   help="`generation` shows the training share only for "
                        "conditioned groups, normalised among them; `all` "
                        "(default) spreads it over every plotted group.")
    p.add_argument("--only_nonzero", nargs="?", const="", default=None,
                   metavar="SERIES",
                   help="drop groups that are neither requested at generation nor "
                        "have a nonzero value. Keys on the last series by default; "
                        "name a series to key on that instead, e.g. --only_nonzero "
                        "sun keeps a group holding S.U.N. structures even if none "
                        "of them kept their layer group.")
    p.add_argument("--top", type=int, default=None,
                   help="keep the N largest groups in the last series and fold "
                        "the rest into one `other` bar.")
    p.add_argument("--by", choices=["conditioned", "generated", "relaxed"],
                   default="generated",
                   help="x-axis: `generated` (default, the measured as-generated "
                        "group), `conditioned`, or `relaxed`. `generated` and "
                        "`relaxed` need relaxed_symmetry_<label>.json.")
    p.add_argument("--layer_groups", nargs="+", default=None,
                   help="restrict to these groups (default: those present in the "
                        "non-training series, which is the compatible set). Pass "
                        "the word `conditioned` instead of a list to use this "
                        "label's own conditioning set, so the same command works "
                        "for any motif.")
    p.add_argument("--title", default=None,
                   help='plot title; pass "" for none')
    p.add_argument("--xlabel", default=None,
                   help="override the x-axis label (default describes --by)")
    p.add_argument("--ylabel", default=None,
                   help='override the y-axis label; pass "" for none (the y ticks '
                        'carry a %% sign, so the unit survives without it)')
    p.add_argument("--legend_names", nargs="+", default=None,
                   help="exact legend text, one per --series, replacing the "
                        "self-describing default (which appends the denominator)")
    p.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"),
                   help="figure size in inches (default: width scales with the "
                        "number of groups, height 4.6)")
    p.add_argument("--training_denominator", choices=["all", "compatible"],
                   default="all",
                   help="with --absolute, what the training bar is a share OF: "
                        "`all` (default) every training structure; `compatible` "
                        "only training structures already in the plotted layer "
                        "groups, so the same bar reads much higher. Same data, "
                        "different question.")
    p.add_argument("--ylim", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                   help="y limits in percent, e.g. --ylim 0 60 to drop the empty "
                        "band above the tallest bar. Linear axes only; --logy, "
                        "--ypow and --break_axis set their own.")
    p.add_argument("--ytight", action="store_true",
                   help="set the y top to the nearest round number above the "
                        "tallest bar instead of leaving 52%% headroom, dropping "
                        "the empty band. Combine with --legend_loc auto so the "
                        "legend does not land on a bar. Ignored if --ylim is given.")
    p.add_argument("--min_bar", type=float, default=0.0, metavar="FRAC",
                   help="draw every NONZERO bar at least this fraction of the "
                        "y-axis height (try 0.012), so a sub-1%% value still "
                        "shows a stub under its own colour and the reader can "
                        "tell which series a tiny value belongs to. The stub is "
                        "a PRESENCE MARKER, not a length: its printed value "
                        "stays exact. Exact zeros are never given a stub. "
                        "Linear axes only.")
    p.add_argument("--legend_loc", default="upper left",
                   help="legend position (matplotlib loc string). Move it when a "
                        "tightened --ylim brings a tall bar up under it.")
    p.add_argument("--legend_ncol", type=int, default=1,
                   help="legend columns; 2 keeps a 5-series legend clear of a "
                        "tall bar when --ylim is tightened")
    p.add_argument("--counts", action="store_true",
                   help="add the EXACT structure count behind every percentage "
                        "to the printed table, plus each series' denominator. "
                        "Training counts are reconstructed from its share and "
                        "the training-set size (they come out integral).")
    p.add_argument("--smart_labels", action="store_true",
                   help="resolve value-label collisions per group by stacking "
                        "them (two bars of similar height otherwise print over "
                        "each other, e.g. \"18.819.2\"). Off by default.")
    p.add_argument("--ypow", type=float, default=None, metavar="P",
                   help="compress the y axis with a POWER scale y**P (try 0.33) "
                        "instead of a log scale or an axis break. One unbroken "
                        "axis, zero is still zero, and a 500x range fits: the "
                        "cube root turns 560x into 8x. Ticks stay in %%.")
    p.add_argument("--break_axis", nargs="*", type=float, default=None,
                   metavar="Y",
                   help="split the y axis into two linear panels with a gap, "
                        "instead of a log scale. No values = pick the break at "
                        "the widest gap in the data; two values = LOW_TOP "
                        "HIGH_BOTTOM, e.g. --break_axis 0.06 0.15.")
    p.add_argument("--ytick_percent", action="store_true",
                   help="append %% to the y tick labels; turn it on whenever "
                        "--ylabel \"\" drops the unit from the axis title.")
    p.add_argument("--value_precision", choices=["fixed2", "sig2"], default="fixed2",
                   help="value-label/table precision; `sig2` keeps 2 significant "
                        "digits below 1%% (needed when bars sit at 0.001-0.05%%)")
    p.add_argument("--logy", action="store_true",
                   help="log y axis. Useful with --absolute, where a training bar "
                        "near 2%% and a DFT bar near 0.05%% share one axis.")
    p.add_argument("--theme", choices=["light", "dark"], default="light")
    p.add_argument("--hatch", action="store_true",
                   help="add a texture to each series, for print and forced-colors")
    p.add_argument("--show_zeros", action="store_true",
                   help="label 0%% values with a '0' (default: a 0%% value shows nothing)")
    p.add_argument("--labels", choices=["auto", "all", "top", "none"], default="auto",
                   help="value labels; auto = all when <=8 groups, else top 3/series")
    p.add_argument("--enrichment", action="store_true",
                   help="print series[-1]/series[0] ratios per group")
    p.add_argument("--table", action="store_true", help="print the numbers")
    p.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                   help=f"output resolution (default {DEFAULT_DPI})")
    args = p.parse_args()

    if len(args.series) < 2:
        raise SystemExit("--series needs at least two entries to compare")
    # The 3rd light-mode slot (aqua) sits at 2.74:1 against the light surface,
    # below the 3:1 contrast floor, which needs relief from visible labels or
    # a table view -- so with 3+ series in light mode, do not let the figure
    # ship with neither.
    if args.theme == "light" and len(args.series) >= 3 and args.labels == "none":
        print("note: 3+ series in light mode -- forcing value labels on "
              "(slot 3 is below the 3:1 contrast floor; labels are its relief). "
              "Use --theme dark or --table if you need labels off.")
        args.labels = "auto"
    eval_runs = os.path.join(args.repo, "eval", "runs")

    lg_of = build_lg_of(args, eval_runs)
    gen_counts = {}
    _hp = f"{eval_runs}/mp_hull_{args.label}.json"
    if args.by in ("relaxed", "generated") and os.path.exists(_hp):
        _cond_of = {r["index"]: r.get("cond_layer_group") for r in _hull_rows(_hp)}
        gen_counts = dict(counts_for(args.series[-1], args, eval_runs, _cond_of))
    # The groups actually used at generation. Under --by relaxed these must stay
    # visible even when nothing relaxed into them, and they
    # are marked on the axis so a reader can tell a conditioned group from a
    # group structures merely drifted into.

    # Keep these two separate: cond_set scopes the training share (conditioned
    # groups only); frame_set decides the red frames and follows --by. Merging
    # them would put a training bar on a group never conditioned on.
    cond_set = set()
    _h = f"{eval_runs}/mp_hull_{args.label}.json"
    if os.path.exists(_h):
        cond_set = {r.get("cond_layer_group") for r in _hull_rows(_h)
                    if r.get("cond_layer_group")}
    if args.gen_pt:
        # The hull artifact only holds structures that SURVIVED to the hull
        # stage, so a group everything failed out of vanishes from the
        # "conditioned set" -- exactly the group whose zero is worth showing.
        # The .pt records what was actually requested, so prefer it and union
        # the two.
        import torch as _torch
        _d = _torch.load(args.gen_pt, map_location="cpu", weights_only=False)
        _asked = {int(v) for v in _d["spacegroups"].tolist()}
        _added = sorted(_asked - cond_set)
        if _added:
            print(f"  conditioned set: +{_added} from {os.path.basename(args.gen_pt)} "
                  f"(conditioned on, nothing reached the hull stage)")
        cond_set |= _asked
    frame_set = set(cond_set)
    if args.by == "relaxed":
        # bars show where structures WENT; frame where they CAME FROM
        _rp = f"{eval_runs}/relaxed_symmetry_{args.label}.json"
        if os.path.exists(_rp):
            frame_set = {r.get("lg_generated") for r in json.load(open(_rp))["results"]
                         if r.get("lg_generated")}
    conditioned = frame_set          # name kept for the marking code below
    raw = {s: counts_for(s, args, eval_runs, lg_of) for s in args.series}
    excl = _excluded_lgs(args.repo)
    for s in args.series:          # fold the excluded groups into one labelled bin
        n_excl = sum(float(raw[s].pop(lg)) for lg in list(raw[s]) if lg in excl)
        if n_excl:
            raw[s][EXCLUDED_BIN] = n_excl

    # Which groups to show: the compatible set, taken from a measured series
    # rather than from `training` (which spans all 80).
    if args.layer_groups:
        # `conditioned` keeps the command motif-agnostic: the set comes from the
        # label's own hull artifact, never from a hand-typed list.
        if [str(v).lower() for v in args.layer_groups] == ["conditioned"]:
            if not cond_set:
                raise SystemExit(
                    f"--layer_groups conditioned needs cond_layer_group in "
                    f"{eval_runs}/mp_hull_{args.label}.json")
            lgs = sorted(cond_set)
            print(f"  --layer_groups conditioned: {len(lgs)} groups {lgs}")
        else:
            lgs = sorted(int(v) for v in args.layer_groups if int(v) not in excl)
    else:
        # The universe is the CONDITIONING set -- every group the run actually
        # targeted -- not the groups with nonzero counts in a plotted series. A
        # group that yielded zero must still appear: "we conditioned on it and
        # nothing survived" is a result, and filtering it out hides it.
        seen = set()
        if args.by in ("relaxed", "generated"):
            # every group anything landed in, plus the source groups, so a source
            # group that nothing relaxed into is still visible as a zero
            seen = {v for v in lg_of.values() if v is not None} | set(conditioned)
            hull = f"{eval_runs}/mp_hull_{args.label}.json"
            if os.path.exists(hull):
                seen |= {r.get("cond_layer_group") for r in _hull_rows(hull)
                         if r.get("cond_layer_group")}
        else:
            hull = f"{eval_runs}/mp_hull_{args.label}.json"
            if os.path.exists(hull):
                seen = {r.get("cond_layer_group") for r in _hull_rows(hull)
                        if r.get("cond_layer_group")}
        if not seen and args.gen_pt:
            import torch
            d = torch.load(args.gen_pt, map_location="cpu", weights_only=False)
            seen = {int(x) for x in d["spacegroups"].tolist()}
        if not seen:                      # last resort: whatever the series have
            for s in args.series:
                seen |= {lg for lg, n in raw[s].items() if n}
        # A series that bins OUTSIDE lg_of (sun_relaxed) can land in groups the
        # lg_of-derived universe never contains, and they would be dropped
        # silently -- hiding most of the series. Union in every measured
        # series' own groups. Series binned through lg_of add nothing new.
        for s in args.series:
            if s != "training":
                seen |= {lg for lg, n in raw[s].items() if n}
        lgs = sorted(v for v in seen if isinstance(v, int) and v not in excl)
    if args.only_nonzero is not None:
        key = args.only_nonzero or args.series[-1]
        if key not in args.series:
            raise SystemExit(f"--only_nonzero {key} is not in --series")
        # keep every REQUESTED group (one that produced nothing is a result),
        # plus any other group with a nonzero value in `key`
        nz = {lg for lg in lgs if float(raw[key].get(lg, 0)) > 0} | set(cond_set)
        nz &= set(lgs)
        dropped = len(lgs) - len(nz)
        lgs = sorted(nz)
        print(f"  --only_nonzero {key}: kept {len(lgs)} groups "
              f"({len(conditioned & set(lgs))} of them generation groups), "
              f"dropped {dropped} empty")

    if not lgs:
        raise SystemExit("no layer groups to plot")

    # Too many categories is unreadable (--by relaxed can give 35+). Keep the N
    # most populated in the LAST series and fold the rest into one 'other' bar:
    # totals are preserved and the count of folded groups is shown on the axis.
    # This must happen BEFORE normalisation, or the percentages are computed over
    # one group list and plotted against another.
    folded = 0
    if args.top and len(lgs) > args.top:
        last = args.series[-1]
        rank = sorted(lgs, key=lambda l: -float(raw[last].get(l, 0)))
        # conditioned groups are always kept -- folding one into `other` would
        # hide the fact that it was generated for and yielded nothing
        head = sorted(set(rank[:args.top]) | (conditioned & set(lgs)))
        tail = [l for l in lgs if l not in set(head)]
        folded = len(tail)
        for sname in args.series:
            tot = sum(float(raw[sname].get(l, 0)) for l in tail)
            for l in tail:
                raw[sname].pop(l, None)
            raw[sname]["other"] = tot
        lgs = head + ["other"]
        print(f"  folded {folded} groups into 'other' (kept top {args.top} by {last})")
    if any(float(raw[s].get(EXCLUDED_BIN, 0)) for s in args.series):
        lgs = lgs + [EXCLUDED_BIN]
        print(f"  '{EXCLUDED_BIN}' bar: structures measured in an excluded layer group "
              f"({', '.join(str(g) for g in sorted(excl))}), kept and labelled")

    # A raised structure moves to a group that need not be on the axis (the
    # axis is usually the motif's conditioned set). Silently dropping it would
    # undo the whole point of showing it, so say so.
    if "dft_lg_raised" in args.series:
        off_axis = {g: c for g, c in raw["dft_lg_raised"].items() if g not in lgs}
        if off_axis:
            print(f"  WARNING: {sum(off_axis.values())} DFT-raised structure(s) "
                  f"moved into layer group(s) {sorted(off_axis)}, which are NOT "
                  f"on this axis, so they are not drawn. Add them with "
                  f"--layer_groups {' '.join(str(g) for g in sorted(g for g in set(lgs) | set(off_axis) if isinstance(g, int)))}")

    # Normalise each series to a percentage WITHIN the plotted groups.
    pct, totals, raw_vals = {}, {}, {}
    gen_mask = np.array([lg in cond_set for lg in lgs])
    for s in args.series:
        vals = np.array([float(raw[s].get(lg, 0)) for lg in lgs])
        if s == "training" and args.training_scope == "generation":
            # normalise within the generation groups and blank the rest: the
            # other groups were never generation targets, so a training share
            # there is not a like-for-like comparison
            vals = np.where(gen_mask, vals, 0.0)
        raw_vals[s] = vals
        totals[s] = vals.sum()
        if s != "training" and totals[s] == 0:
            # An all-zero series renders as "this motif has none anywhere" when
            # the truth is normally "that stage has not run yet". But it can
            # also be non-empty and entirely OFF-AXIS, which is a different
            # problem with a different fix, so say which one it is.
            off = {g: c for g, c in raw[s].items() if g not in lgs and c}
            if off:
                raise SystemExit(
                    f"series '{s}' has {sum(off.values())} structure(s) for label "
                    f"'{args.label}', but all of them are in layer group(s) "
                    f"{sorted(off)}, which are NOT on this axis, so the series "
                    f"would plot as all-zero.\n"
                    f"  either put those groups on the axis:  --layer_groups "
                    f"{' '.join(str(g) for g in sorted(set(lgs) | set(off)))}\n"
                    f"  or drop '{s}' from --series and report it in the caption.")
            raise SystemExit(
                f"series '{s}' has no structures for label '{args.label}' -- the "
                f"stage producing it has probably not run. Refusing to plot an "
                f"all-zero series.")
    n_generated = None
    if args.absolute:
        # Each series against its own FULL population, so the four bars in a
        # group are directly comparable and none is renormalised by which
        # groups happen to be plotted.
        #   training -> sg_info.pt's lg_dist is already a share of all training
        #               data (it sums to 1.0 over all 80 layer groups), so the
        #               raw value * 100 IS the percentage. Do not re-divide by
        #               the plotted subtotal; that would silently change the
        #               denominator to "training structures in these groups".
        #   measured -> the number of generated structures in the run.
        if not args.gen_pt:
            raise SystemExit("--absolute needs --gen_pt to know how many "
                             "structures were generated (the denominator).")
        import torch
        n_generated = int(torch.load(args.gen_pt, map_location="cpu",
                                     weights_only=False)["num_atoms"].shape[0])
        if args.denominator:
            print("  note: --absolute overrides --denominator")
        for s in args.series:
            if s == "training":
                # `all`: lg_dist already sums to 1 over all 80 groups, so the raw
                # value IS the share of every training structure. `compatible`:
                # re-base onto the plotted groups only, which answers "within the
                # groups this motif can occupy, where does the training data
                # sit?" -- a different question, not a correction.
                den = (raw_vals[s].sum() if args.training_denominator == "compatible"
                       else 1.0)
                pct[s] = 100 * raw_vals[s] / (den or 1.0)
            else:
                pct[s] = 100 * raw_vals[s] / n_generated
        print(f"  --absolute: measured series are % of {n_generated:,} generated "
              f"structures; training is % of all Alex2D training data")
    else:
        if args.denominator:
            if args.denominator not in args.series:
                raise SystemExit(f"--denominator {args.denominator} is not in --series")
            den = totals[args.denominator]
            if not den:
                raise SystemExit(f"--denominator series '{args.denominator}' totals 0")
        for s in args.series:
            vals = raw_vals[s]
            # `training` is a probability share, not a count, so a count denominator
            # cannot apply to it -- it always normalises within its own scope.
            if args.denominator and s != "training":
                pct[s] = 100 * vals / den
            else:
                pct[s] = 100 * vals / vals.sum() if vals.sum() else vals
    print(f"basis: --by {args.by}"
          + (f" --denominator {args.denominator}" if args.denominator else "")
          + (f" --training_scope {args.training_scope}" if args.training_scope != "all" else "")
          + f"   ({basis_text(args.by)})")
    print(f"layer groups: {lgs}")
    for s in args.series:
        n = totals[s]
        print(f"  {NICE.get(s,s):<22} total = "
              + (f"{n:.4f} (share)" if s == "training" else f"{n:,.0f} structures"))

    if args.table or args.enrichment:
        # Exact counts alongside the percentages. `training` is stored as a
        # share of the whole training set, so its count is share * N_train;
        # that product is integral to <0.05 for every group, which is the check
        # that N_train is the right denominator.
        n_train = None
        if args.counts and "training" in args.series:
            import pandas as pd
            n_train = len(pd.read_csv(os.path.join(args.repo, "training_data/alex_2d_all80/train.csv"),
                                      usecols=["material_id"]))

        def _n(s, i):
            v = raw_vals[s][i]
            if s == "training":
                return None if n_train is None else int(round(v * n_train))
            return int(round(v))

        w = max(len(NICE.get(s, s)) for s in args.series) + 2
        if args.counts:
            w = max(w, 22)
        print("\n" + "LG".rjust(4) + "".join(NICE.get(s, s).rjust(w) for s in args.series)
              + ("enrichment".rjust(12) if args.enrichment else ""))
        for i, lg in enumerate(lgs):
            cells = []
            for s in args.series:
                txt = _fmt_pct(pct[s][i], args.value_precision, table=True) + "%"
                if args.counts:
                    cnt = _n(s, i)
                    txt += f"  ({cnt if cnt is not None else '-'})"
                cells.append(f"{txt:>{w}}")
            line = f"{lg:>4}" + "".join(cells)
            if args.enrichment:
                a, b = pct[args.series[0]][i], pct[args.series[-1]][i]
                line += (f"{b/a:>11.2f}x" if a > 0 else f"{'inf':>12}")
            print(line)
        if args.counts:
            tot_cells = []
            for s in args.series:
                t = sum(_n(s, i) or 0 for i in range(len(lgs)))
                tot_cells.append(f"{str(t) + ' total':>{w}}")
            print(" sum" + "".join(tot_cells))
            print("\n  denominator of each percentage:")
            for s in args.series:
                if s == "training":
                    d = (f"{sum(_n(s, i) or 0 for i in range(len(lgs))):,} training "
                         f"structures in these {len(lgs)} layer groups"
                         if not args.absolute else
                         f"all {n_train:,} training structures"
                         if n_train else "all training data")
                elif args.absolute:
                    d = f"all {n_generated:,} generated structures"
                elif args.denominator:
                    d = (f"all {int(round(totals[args.denominator])):,} "
                         f"{NICE.get(args.denominator, args.denominator)}")
                else:
                    d = f"its own total over these {len(lgs)} layer groups"
                print(f"    {NICE.get(s, s):<24} {d}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    T = THEME[args.theme]
    hatches = ["", "///", "...", "\\\\\\"]

    n_s, n_g = len(args.series), len(lgs)
    data_max = max(max(pct[t].max() for t in args.series), 1e-9)
    # 2px-equivalent surface gap between adjacent bars: leave 12% of the slot
    # empty between bars and 26% between groups.
    slot = 0.74
    bw = slot / n_s * 0.88
    x = np.arange(n_g)
    # width grows with categories but is capped, or a 35-group figure ends up
    # ~39 inches wide and illegible
    width = min(18.0, max(6.4, 0.78 * n_g + 2.2))
    # A broken y axis is the alternative to --logy when the series span
    # decades: two LINEAR panels with a gap, so every bar keeps a readable
    # length without a log scale's compression.
    brk_lo_top = brk_hi_bot = None
    ax_hi = None
    if args.break_axis is not None:
        if args.logy or args.ypow:
            raise SystemExit("--break_axis, --logy and --ypow are three "
                             "alternatives for the same problem; pick one.")
        if len(args.break_axis) == 2:
            brk_lo_top, brk_hi_bot = sorted(args.break_axis)
            if not brk_lo_top < brk_hi_bot:
                raise SystemExit("--break_axis needs LOW_TOP < HIGH_BOTTOM.")
        elif len(args.break_axis) == 0:
            got = auto_break([v for t in args.series for v in pct[t]])
            if got is None:
                raise SystemExit(
                    "--break_axis: no gap wide enough to break at. Give explicit "
                    "bounds (--break_axis LOW_TOP HIGH_BOTTOM) or use --logy.")
            brk_lo_top, brk_hi_bot = got
        else:
            raise SystemExit("--break_axis takes 0 or 2 values.")
        if brk_lo_top >= brk_hi_bot:
            raise SystemExit(
                f"break panels overlap (lower top {brk_lo_top:.4g}% >= upper "
                f"bottom {brk_hi_bot:.4g}%); give explicit --break_axis bounds.")
        print(f"  y-axis break: lower panel 0-{brk_lo_top:.4g}%, "
              f"upper panel {brk_hi_bot:.4g}-{data_max * 1.25:.4g}%")
        # State the compression each panel still carries: a panel whose own
        # dynamic range is large has invisible bars in it, and a break cannot
        # fix that -- the caller needs to know to use --ypow or --logy instead.
        for nm, vals in (("lower", [v for t in args.series for v in pct[t]
                                    if 0 < v <= brk_lo_top]),
                         ("upper", [v for t in args.series for v in pct[t]
                                    if v >= brk_hi_bot])):
            if vals and max(vals) / min(vals) > 30:
                print(f"  WARNING: the {nm} panel still spans "
                      f"{max(vals) / min(vals):.0f}x ({min(vals):.4g}% to "
                      f"{max(vals):.4g}%), so its smallest bars stay hairlines. "
                      f"Consider --ypow 0.33 instead of --break_axis.")
        hidden = [(t, lgs[i], pct[t][i]) for t in args.series
                  for i in range(n_g) if brk_lo_top < pct[t][i] < brk_hi_bot]
        if hidden:
            raise SystemExit(
                "--break_axis would hide bars inside the gap: "
                + ", ".join(f"{t} LG {g} = {v:.4g}%" for t, g, v in hidden)
                + ". Widen the panels or move the break.")
        fig, (ax_hi, ax) = plt.subplots(
            2, 1, sharex=True, dpi=args.dpi,
            figsize=tuple(args.figsize) if args.figsize else (width, 5.0),
            gridspec_kw={"height_ratios": [1.0, 1.5], "hspace": 0.10})
    else:
        fig, ax = plt.subplots(figsize=tuple(args.figsize) if args.figsize else (width, 4.6),
                               dpi=args.dpi)
    TARGETS = [ax] if ax_hi is None else [ax_hi, ax]
    LEGEND_AX = ax if ax_hi is None else ax_hi
    fig.patch.set_facecolor(T["surface"])
    for _t in TARGETS:
        _t.set_facecolor(T["surface"])

    def _lbl_ax(v):
        """Which panel a value label belongs on."""
        return ax if ax_hi is None or v < brk_hi_bot else ax_hi

    # The drawn height can differ from the value: --min_bar gives a nonzero bar
    # a visible floor. `pct` stays the source of truth for every printed
    # number; `draw` is only the geometry. They are the same array unless
    # --min_bar is in play, which keeps the default output untouched.
    y_top_linear = (args.ylim[1] if args.ylim else
                    nice_ceil(data_max) if args.ytight else
                    max(data_max * 1.52, 1))
    floor = 0.0
    if args.min_bar:
        if args.logy or args.ypow or ax_hi is not None:
            print("  note: --min_bar applies to linear axes only; ignored here.")
        else:
            floor = args.min_bar * y_top_linear
            n_stub = sum(int((pct[t] > 0).sum() and ((pct[t] > 0) & (pct[t] < floor)).sum())
                         for t in args.series)
            print(f"  --min_bar {args.min_bar}: {n_stub} nonzero bar(s) below "
                  f"{floor:.3g}% are drawn at that height as presence markers; "
                  f"their labels still show the true value")
    draw = {t: (np.where((pct[t] > 0) & (pct[t] < floor), floor, pct[t])
                if floor else pct[t]) for t in args.series}

    legend_override = None
    if args.legend_names:
        if len(args.legend_names) != n_s:
            raise SystemExit(f"--legend_names has {len(args.legend_names)} entries "
                             f"but there are {n_s} series")
        legend_override = dict(zip(args.series, args.legend_names))

    def _leg(name):
        """Self-contained legend text: what the series is, and what its bars are
        a percentage OF, including the absolute total. The figure must be
        readable from axes + legend alone -- unless --legend_names deliberately
        replaces it with short text (a paper caption carrying the denominators
        instead)."""
        if legend_override:
            return legend_override[name]
        base = NICE.get(name, name)
        if name == "training":
            scope = ("of Alex2D training data, requested layer groups only"
                     if args.training_scope == "generation"
                     else "of Alex2D training data")
            return f"{base}  (% {scope})"
        if args.absolute:
            return f"{base}  (% of the {n_generated:,} generated)"
        den = args.denominator or name
        n = int(round(totals.get(den, 0)))
        dn = NICE.get(den, den)
        return f"{base}  (% of the {n:,} {dn})"
    for k, s in enumerate(args.series):
        off = (k - (n_s - 1) / 2) * (slot / n_s)
        for _t in TARGETS:
            _t.bar(x + off, draw[s], bw,
                   label=_leg(s) if _t is LEGEND_AX else "_nolegend_",
                   color=T["series"][k % len(T["series"])],
                   edgecolor=T["surface"], linewidth=1.2,
                   hatch=hatches[k % len(hatches)] if args.hatch else None, zorder=3)

    # On a log axis a zero bar has no position at all, and the linear "just
    # above the axis" offsets below would land off-figure, so the zero labels
    # need the axis floor up front -- which means computing it before the
    # labels are drawn rather than with set_ylim afterwards.
    pos_vals = [v for s in args.series for v in pct[s] if v > 0]
    log_bottom = (min(pos_vals) / 3.0) if (args.logy and pos_vals) else None

    # Log-mode label placement, resolved per GROUP rather than per series.
    # A fixed nudge (or a parity stagger) only moves the collision around: bars
    # 1.5x apart still put their labels at the same height. So sort each
    # group's labels by height and push each one up until it clears the one
    # below by a constant factor -- the only rule that scales to any value
    # pattern.
    LBL_GAP = 1.5          # minimum ratio between successive label baselines
    log_lbl = {}
    if args.logy or args.ypow or ax_hi is not None or args.smart_labels:
        # One resolver for every compressed presentation. Log space needs a
        # multiplicative gap; the break and power axes are linear within a
        # panel, so they need an additive one measured against that panel.
        for i in range(n_g):
            for panel in (TARGETS if ax_hi is not None else [ax]):
                if ax_hi is not None:
                    ref = ((data_max * 1.25 - brk_hi_bot) if panel is ax_hi
                           else brk_lo_top)
                else:
                    ref = data_max
                # Zeros join the stack in the linear-panel modes: a "0" label
                # and a 0.0033 label otherwise land at the same height and
                # collide ("0.00330"). Log mode keeps its fixed floor for them,
                # since 0 has no multiplicative position.
                stack = sorted(((draw[s][i], k) for k, s in enumerate(args.series)
                                if (pct[s][i] > 0 or not args.logy)
                                and (ax_hi is None or _lbl_ax(pct[s][i]) is panel)),
                               key=lambda t: t[0])
                prev = None
                for v, k in stack:
                    if args.logy:
                        y = v * 1.12 if prev is None else max(v * 1.12, prev * LBL_GAP)
                    elif args.ypow:
                        # The gap has to be constant ON SCREEN, so measure it in
                        # transformed units. In data units a fixed lift throws a
                        # 0.004% label far above its bar on a compressed axis.
                        pw = args.ypow
                        tv, tref = v ** pw, ref ** pw
                        base = tv + tref * 0.018
                        t = base if prev is None else max(base, prev + tref * 0.05)
                        y = t ** (1.0 / pw)
                        prev = t
                        log_lbl[(k, i)] = y
                        continue
                    else:
                        base = v + ref * 0.02
                        y = base if prev is None else max(base, prev + ref * 0.055)
                    log_lbl[(k, i)] = y
                    prev = y

    # value labels: never one on every bar when there are many groups
    if args.labels != "none":
        # every bar carries its percentage unless explicitly asked for `top`
        show = {s: set(np.argsort(pct[s])[-3:]) for s in args.series} \
            if args.labels == "top" else {s: set(range(n_g)) for s in args.series}
        fs = 6.2 if n_g > 12 else (7.0 if n_g > 8 else 7.4)
        for k, s in enumerate(args.series):
            off = (k - (n_s - 1) / 2) * (slot / n_s)
            for i in range(n_g):
                if pct[s][i] <= 0:
                    # 0% shows nothing by default (no bar, no label). With
                    # --show_zeros a measured zero is labelled "0", so a missing
                    # bar cannot be read as "no data"; a blanked training bar never is.
                    if args.show_zeros and (s != "training" or args.training_scope != "generation" \
                            or lgs[i] in cond_set):
                        if (k, i) in log_lbl and not args.logy:
                            y0 = log_lbl[(k, i)]
                        elif log_bottom:
                            y0 = log_bottom * 1.25
                        elif ax_hi is not None:
                            # a zero belongs at the FOOT of the lower panel; the
                            # global data_max offsets used below would float it
                            # into the middle of the figure
                            y0 = brk_lo_top * (0.015 + 0.05 * k)
                        else:
                            y0 = data_max * (0.012 + 0.045 * k)
                        ax.text(x[i] + off, y0, "0",
                                ha="center", va="bottom", fontsize=fs,
                                color=T["muted"], zorder=4)
                    continue
                if i not in show[s]:
                    continue
                # Short bars put their labels at nearly the same height, where
                # adjacent series collide ("0.270.58"). Stagger those by series.
                # On a log axis every bar has room above it, so no stagger is
                # needed -- a multiplicative nudge keeps the gap constant.
                if args.logy or args.ypow or ax_hi is not None or args.smart_labels:
                    _lbl_ax(pct[s][i]).text(
                        x[i] + off, log_lbl[(k, i)],
                        _fmt_pct(pct[s][i], args.value_precision),
                        ha="center", va="bottom", fontsize=fs,
                        color=T["muted"], zorder=4)
                    continue
                # Lift and stagger are measured against the span of the panel
                # the label lands on; the global maximum in break mode would
                # throw short bars' labels into the middle of the figure.
                tgt = _lbl_ax(pct[s][i])
                ref = data_max
                if ax_hi is not None:
                    ref = ((data_max * 1.25 - brk_hi_bot) if tgt is ax_hi
                           else brk_lo_top)
                lift = ref * 0.02
                if pct[s][i] < ref * 0.06:
                    lift += ref * 0.045 * k
                tgt.text(x[i] + off, draw[s][i] + lift,
                         _fmt_pct(pct[s][i], args.value_precision),
                         ha="center", va="bottom", fontsize=fs,
                         color=T["muted"], zorder=4)

    # headroom so the one-column legend sits above the bars and the red frames
    if args.ypow:
        pw = args.ypow
        ax.set_yscale("function", functions=(
            lambda v: np.power(np.clip(v, 0, None), pw),
            lambda v: np.power(np.clip(v, 0, None), 1.0 / pw)))
        ax.set_ylim(0, data_max * 1.35)
        # A power axis has no natural tick rhythm, so give it explicit decade
        # anchors plus their halves -- the labels a reader of percentages
        # expects, and enough of them that the compression is visible.
        import math
        from matplotlib.ticker import FixedLocator
        lo_t = min(v for t in args.series for v in pct[t] if v > 0)
        cand = [0.0]
        e = math.floor(math.log10(lo_t))
        while 10 ** e <= data_max * 1.35:
            for m in (1, 2, 5):
                v = m * 10 ** e
                if lo_t * 0.5 <= v <= data_max * 1.35:
                    cand.append(v)
            e += 1
        # Thin the anchors so no two ticks sit closer than 4.5% of the axis
        # height ON SCREEN. Decade anchors are evenly spaced in log terms, not
        # in this transform, so near zero they pile into an illegible blur
        # ("0.005/0.002/0.001/0.0005" overlapping).
        tmax = (data_max * 1.35) ** pw
        keep, last_t = [], None
        for v in sorted(set(cand)):
            t = v ** pw
            if last_t is None or t - last_t >= 0.045 * tmax:
                keep.append(v)
                last_t = t
        ax.yaxis.set_major_locator(FixedLocator(keep))
    elif args.logy:
        ax.set_yscale("log")
        ax.set_ylim(log_bottom, data_max * 6.0)
    elif ax_hi is not None:
        ax.set_ylim(0, brk_lo_top)
        ax_hi.set_ylim(brk_hi_bot, data_max * 1.25)
    elif args.ylim:
        ax.set_ylim(*args.ylim)
    elif args.ytight:
        ax.set_ylim(0, y_top_linear)
    else:
        ax.set_ylim(0, max(data_max * 1.52, 1))
    ax.set_xticks(x)
    def _lab(lg):
        if lg == "other":
            return f"other ({folded})" if folded else "other"
        if lg == EXCLUDED_BIN:
            return "excl. LG"
        return str(lg)
    ticks = ax.set_xticklabels([_lab(lg) for lg in lgs], color=T["text"],
                               rotation=0, fontsize=8.5)
    for i, t in enumerate(ticks):
        if lgs[i] in conditioned:
            t.set_color(T["mark"]); t.set_fontweight("bold")
    # The y ticks carry a % sign, so a figure with --ylabel "" still states its
    # unit -- which is the only reason dropping the label is safe.
    if args.ytick_percent:
        from matplotlib.ticker import FuncFormatter
        for _t in TARGETS:
            _t.yaxis.set_major_formatter(FuncFormatter(
                lambda v, _p: f"{v:g}%" if v >= 0.1 else (f"{v:.2g}%" if v > 0 else "0%")))
    elif args.ylabel == "":
        print("  WARNING: --ylabel \"\" removes the only statement of the unit; "
              "pass --ytick_percent so the y ticks carry it.")
    default_ylabel = (f"% of each series' full population"
                      if args.absolute
                      else f"share of each series across these {n_g} layer groups (%)")
    ax.set_ylabel(default_ylabel if args.ylabel is None else args.ylabel,
                  color=T["text"], fontsize=9.5)
    ax.set_xlabel(args.xlabel if args.xlabel is not None else
                  {"generated":
                   "layer group measured on the structure AS GENERATED",
                   "relaxed":
                   "layer group measured on the structure AFTER ML relaxation",
                   "conditioned":
                   "layer group REQUESTED at generation"}[args.by],
                  color=T["text"], fontsize=9.5)
    # `--title ""` means NO title (an explicit empty string is a request, not a
    # missing value); omitting --title keeps the default.
    if args.title != "":
        TARGETS[0].set_title(args.title or f"Layer-group distribution — {args.label}",
                             color=T["text"], fontsize=11, pad=12)
    for _t in TARGETS:
        _t.tick_params(colors=T["muted"], labelsize=8.5, length=0)
    marked = [i for i, lg in enumerate(lgs) if lg in conditioned]
    # The frame exists to separate generation groups from the rest. If every
    # plotted group is a generation group there is nothing to separate, so drawing
    # a frame round all of them says nothing -- skip it.
    if marked and len(marked) < n_g:
        # Frame + bold red tick: two encodings, never colour alone.
        for _t in TARGETS:
            # each panel frames its own span, so the box reads as continuous
            y0, y1 = _t.get_ylim()
            fh = (y1 - y0) if ax_hi is not None else data_max * 1.10
            for i in marked:
                _t.add_patch(mpatches.Rectangle(
                    (i - 0.46, y0), 0.92, fh, fill=False,
                    edgecolor=T["mark"], linewidth=1.5, zorder=4, clip_on=False))


    for _t in TARGETS:
        _t.grid(axis="y", color=T["grid"], linewidth=0.6, zorder=0)
        _t.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            _t.spines[sp].set_visible(False)
        _t.spines["bottom"].set_color(T["grid"])
    if ax_hi is not None:
        # The upper panel has no baseline of its own -- a spine there would read
        # as "zero". Mark the cut with the break glyph instead.
        ax_hi.spines["bottom"].set_visible(False)
        ax_hi.tick_params(axis="x", length=0)
        ax.text(-0.028, 1.0, "\u2248", transform=ax.transAxes, ha="center",
                va="center", fontsize=15, color=T["muted"], clip_on=False)
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
        ax_hi.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="lower"))
    handles, labels = LEGEND_AX.get_legend_handles_labels()
    # The red frame and bold red tick are deliberately left unlabelled: no
    # legend entry and no footnote for the frame.
    loc = args.legend_loc
    if loc == "auto":
        # Put the legend over whichever half has the shorter bars. With a
        # tightened y top there is no dead band left to hide in, so a fixed
        # "upper left" lands on top of the data for any motif whose tallest
        # group is on the left.
        half = max(1, n_g // 2)
        left = max([pct[t][i] for t in args.series for i in range(half)] or [0])
        right = max([pct[t][i] for t in args.series for i in range(half, n_g)] or [0])
        loc = "upper left" if left <= right else "upper right"
        print(f"  --legend_loc auto -> {loc} "
              f"(tallest bar: left half {left:.3g}%, right half {right:.3g}%)")
    leg = LEGEND_AX.legend(handles, labels, frameon=False, fontsize=8.5,
                           loc=loc,
                    ncol=args.legend_ncol, labelcolor=T["text"], handlelength=1.6,
                    borderaxespad=0.2, labelspacing=0.35)
    for t in leg.get_texts():
        t.set_color(T["text"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, facecolor=T["surface"], bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
