"""The combined figure: crystal structures beside (or above) their band
structures, in two layouts.

    python scripts/dft/bands/plot_combined.py --bands_root "$BANDS_ROOT"   # both layouts
    python scripts/dft/bands/plot_combined.py --layout side   # only the tall one
    python scripts/dft/bands/plot_combined.py --layout stack  # only the wide one

Two arrangements of the SAME eight panels, written to two files:

    side   4 rows x 2 columns, crystal LEFT of its bands.  Portrait.
            -> figures/combined.png
    stack  2 rows x 4 columns, crystal ABOVE its bands, one motif per column.
            Landscape -- wider than tall.
            -> figures/combined_landscape.png

BOTH KEEP THE CAPTION'S PAIRING. The letters run (a,b) (c,d) (e,f) (g,h) per
motif in either layout -- down each column in `stack`, across each row in
`side` -- so one caption describes both files and (b,d,f,h) are the band
panels in each.

    (a,b) 2D cuprate   (c,d) Lieb (Au)   (e,f) Lieb (Ag)   (g,h) kagome

Left/top panels are drawn FROM THE CIF in structures/ -- the same symmetrized
geometry the DFT ran on, checked against the run's POSCAR rather than assumed.
Band panels call analyze_bands.draw_bands, the same function that makes the
standalone per-motif figures, so the two cannot disagree.

MISSING RUNS ARE DRAWN AS EMPTY PANELS, labelled with what is missing, rather
than silently omitted. A figure with a blank (d) is honest; a figure that
renumbers around the gap is not.
"""
import argparse
import json
import os

import bands_settings
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Caption order, with the display names the caption uses.
PANELS = [
    ("cuprate", "2D cuprate"),
    ("lieb_au", "Lieb (Au)"),
    ("lieb_ag", "Lieb (Ag)"),
    ("kagome", "kagome"),
]
LETTERS = "abcdefgh"

# PER-PANEL ENERGY WINDOW. Each motif is shown over
# the range where its own interesting states sit, rather than a common +/-4 eV.
# These are editable defaults. A window that does not contain the Fermi level
# (here lieb_au's, chosen to show a d manifold below E_F) has no dashed E_F line.
MOTIF_WINDOWS = {
    "cuprate": (-2.0, 2.0),
    "lieb_au": (-5.0, -1.0),
    "lieb_ag": (-2.0, 2.0),
    "kagome": (-0.5, 3.5),
}
# HOW MANY CELLS EACH CRYSTAL PANEL TILES, (nx, ny), fractional allowed.
# Default 2 x 2. kagome shows a SINGLE cell: its hexagonal cell tiled 2 x 2
# would be much wider than a square cell, making it the only panel limited by
# WIDTH rather than height -- a smaller A-per-inch there and visibly smaller
# atoms. _tiled's pad still pulls in the atoms just outside, so the net closes
# rather than being cut at the cell edge.
TILING = {"kagome": (1.0, 1.0)}
DEFAULT_TILING = (2, 2)

# Cells tiled for the SIDE view, (along a, along b). Default is (nx, 1): one
# cell deep, as many across as the top view. A rotated panel needs the other
# way round -- with a turned vertical, tiling along a no longer widens the side
# view at all, so it has to tile along b instead.
SIDE_TILING = {}

# HOW THE CELL IS MEASURED ON A PANEL.
#   "bar"     a horizontal bar under the top view, spanning the a edge. Enough
#             for a square cell, where a = b and the axes are orthogonal.
#   "vectors" an arrow along EACH lattice vector, labelled and rotated with it
#             Useful for oblique or hexagonal cells, whose edges point in
#             directions a horizontal bar cannot express.
# A motif not named here uses DEFAULT_CELL_SCALE, "bar": the horizontal
# double-headed arrow under the top view, labelled "a = <length> A". Naming a
# motif with "vectors" draws plot_crystal's per-vector arrows (_cell_arrows).
CELL_SCALE = {}
DEFAULT_CELL_SCALE = "bar"

# In-plane rotation of a crystal panel, degrees, FOR DRAWING ONLY -- the bands,
# the Brillouin zone and the k-path all come from the unrotated cell.
#
# A motif not named here is drawn unrotated, with a along x, so the cell bar
# measures the a edge. Naming a motif rotates its drawing
# (plot_crystal.rotated_in_plane), and nothing else.
ROTATE_DEG = {}

# Marker area per motif, where the default is too coarse for a dense manifold.
MOTIF_SCALE = {"lieb_au": 10.0}

# TYPE SIZES: the band panels' tick labels and the formulae are 22 pt (2x the
# 11 pt default), and the panel letters (a)...(h) a further 1.5x (33 pt). The
# figure size is deliberately NOT scaled with them, so the text is large
# relative to the figure, which is meant to be reduced to a column width in
# print.
#
# The axis label and the two legends are scaled ALONGSIDE them, so no text in
# the figure is much smaller than the 22 pt ticks. Each entry below sets one
# text element's size.
FONTS = dict(
    letter=33,           # (a) ... (h)
    formula=22,          # the chemical formula beside a crystal panel's letter
    tick=22,             # band panel x and y tick labels
    axis_label=22,       # "E - E_F (eV)"
    band_legend=16,      # the orbital-series legend
    species_legend=16,   # the element legend under each crystal panel
    legend_marker=13.0,  # marker size in both legends, to match the text
    bz_label=14,         # Gamma / X / M / K on the Brillouin-zone insets
)
DEFAULT_SCALE = 22.0

# Figure geometry per layout. The crystal column/row is given enough of the
# figure that its panels come out as TALL as the band panels beside them --
# they are sized from the available height first (see _place_crystal), so the
# space has to be there for them to use.
GEOMETRY = {
    # rows, cols, figsize, width_ratios, height_ratios, wspace, hspace, margins
    #
    # The crystal row/column is given MORE than an even share (height_ratios
    # 1.6 in stack) so the crystals come out large: they are sized to fill the
    # height they are given, at true scale, so the only way to enlarge them is
    # to hand them more room. hspace is correspondingly small -- the crystals
    # grow into the gap, which is what makes the figure read as compact rather
    # than as two separate strips.
    #
    # wspace and the margins cannot be squeezed further: 22 pt
    # tick labels plus a 22 pt rotated axis label need roughly 0.06 of the
    # figure width to the left of every band panel, and that space has to exist
    # or the labels collide with whatever is to their left.
    # side: the rows have to be TALL, because a crystal panel here can only be
    # as large as its row is high -- it shares the row with its band panel, so
    # there is no height_ratios lever. A top+side crystal stack is usually
    # taller than it is wide, so the crystal column is deliberately the narrow
    # one; 0.62 leaves room for a wide (hexagonal) stack.
    "side": dict(nr=4, nc=2, figsize=(11.0, 18.0),
                 width_ratios=[0.62, 1.0], height_ratios=None,
                 wspace=0.20, hspace=0.22,
                 margins=dict(left=0.035, right=0.99, top=0.95, bottom=0.04)),
    # The crystal row is 1.6x the band row, so the crystal panels (drawn at
    # true scale, where width can only be bought with height) come close to
    # the band panels in width. Pushed further, every panel becomes
    # width-limited and the widest block gets the smallest Angstroms-per-inch,
    # pulling the atom sizes apart.
    "stack": dict(nr=2, nc=4, figsize=(19.0, 12.3),
                  width_ratios=None, height_ratios=[1.6, 1.0],
                  wspace=0.34, hspace=0.15,
                  margins=dict(left=0.042, right=0.995, top=0.935,
                               bottom=0.055)),
}
OUT_NAME = {"side": "combined.png", "stack": "combined_landscape.png"}


def load_manifest(symprec):
    p = os.path.join(HERE, "structures", f"manifest_sym{symprec:g}.json")
    if not os.path.exists(p):
        raise SystemExit(f"ERROR: {p} not found; run make_structures.py first")
    with open(p) as fh:
        return {e["motif"]: e for e in json.load(fh)["structures"]}


def load_run_index(bands_root):
    """{motif: {scf, bands}} from write_inputs.py's index.json, if present."""
    p = os.path.join(bands_root, "index.json")
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return {e["motif"]: e for e in json.load(fh)["structures"]}


def _place_crystal(fig, cell, st, pc, letter, formula, legend_fontsize,
                   valign="center", align_box=None,
                   legend_room=0.034, title_room=0.0,
                   legend_markersize=None, tiling=DEFAULT_TILING,
                   side_tiling=None, rotate_deg=0.0,
                   cell_scale=DEFAULT_CELL_SCALE):
    """Top + side view inside `cell`, on ONE shared x scale, and return them.

    The two axes are positioned BY HAND rather than by aspect="equal", because
    equal-aspect axes are letterboxed independently -- same data scale but
    different box widths, so the side view stops lining up under the top one.

    Sized FROM THE AVAILABLE HEIGHT first, then clamped by the available width.
    Doing it the other way round (width first) leaves the crystal panels much
    shorter than the band panels next to them.

    Heights go through the FIGURE'S ASPECT RATIO: set_position takes fractions
    of the figure, so on a non-square figure an equal fraction of width and of
    height is not an equal length -- getting this wrong turns every atom into
    an ellipse.

    `valign` decides where a stack that came out WIDTH-limited sits in its
    cell. A thin slab gives a short side view, so its stack
    cannot fill the height and some slack is left over. With valign="center"
    the slack is split above and below, which drops that panel's title below
    the others -- visible in the landscape layout, where all four titles are
    meant to read as one row. valign="top" puts all the slack underneath
    instead, so the titles line up across the row.

    `align_box` is the BAND panel's box. Given it, the crystal takes that
    panel's left edge and maximum width instead of being centred in its own
    cell, so (a) sits squarely above (b) and the two panel letters share an x
    position. Centring in the cell does not achieve that -- the two cells are
    the same width, but a centred crystal would not share the left edge of
    the band axes, which fill theirs.

    `title_room` reserves height for the title ABOVE the top view, needed once
    the titles are 22 pt -- otherwise the stack fills the cell and the title is
    drawn over whatever sits above it.
    """
    nx, ny = tiling
    if rotate_deg:
        st = pc.rotated_in_plane(st, rotate_deg)
    sx, sy = side_tiling if side_tiling is not None else (nx, 1)
    top_atoms = pc._tiled(st, nx, ny)
    rmax = max(pc.radius_of(sym) for sym, _ in top_atoms) * 0.62
    # Both views share one x range, so it has to cover BOTH sets of atoms --
    # with independent tilings the side view is no longer a subset of the top.
    xs = ([p[0] for _, p in top_atoms]
          + [p[0] for _, p in pc._tiled(st, sx, sy)])
    pad = 2.6 * rmax                      # left margin for the thickness bar
    # A near-vertical cell-length arrow lives in the LEFT margin, at true
    # length, with its label beside it -- so that margin has to be wider than
    # the thickness bar alone needs.
    edge = 0.0
    if cell_scale == "vectors":
        _, need_left = pc._cell_arrow_room(st.lattice.matrix, rmax)
        edge = max(0.0, need_left - pad)
    xlim = (min(xs) - rmax * 1.3 - pad - edge, max(xs) + rmax * 1.3 + edge)

    ax_top = fig.add_subplot(cell)
    ax_side = fig.add_subplot(cell)
    _, ylim_t = pc.draw_top(ax_top, st, nx=nx, ny=ny, xlim=xlim,
                            label_fontsize=legend_fontsize,
                            cell_scale=cell_scale)
    # The thickness label scales with the type size too, so it is not the
    # smallest text in the figure beside 22 pt ticks; it carries a number.
    _, ylim_s = pc.draw_side(ax_side, st, nx=sx, ny=sy, xlim=xlim,
                             label_fontsize=legend_fontsize)

    box = cell.get_position(fig)
    fw, fh = fig.get_size_inches()
    R = fw / fh
    xr = xlim[1] - xlim[0]
    ht = ylim_t[1] - ylim_t[0]
    hs = ylim_s[1] - ylim_s[0]
    # A thin blank band between the two views. The
    # cell bar and its number sit in the top view's own bottom margin, so this
    # gap is purely white space separating that number from the side view.
    gap = 0.016
    tgt = box if align_box is None else align_box

    usable_h = box.height - gap - legend_room - title_room
    # height-first: the width that makes the stack exactly fill usable_h
    w = usable_h * xr / (R * (ht + hs))
    if w > tgt.width:                     # not enough width: fall back to it
        w = tgt.width
    k = w * R / xr
    top_h, side_h = ht * k, hs * k

    # CENTRED on the target box. Flush-left would put a
    # narrow crystal panel off to one side of the wide band panel below it.
    left = tgt.x0 + 0.5 * (tgt.width - w)
    slack = max(0.0, usable_h - (top_h + side_h))
    y_side = box.y0 + legend_room + (slack if valign == "top" else 0.5 * slack)
    ax_side.set_position([left, y_side, w, side_h])
    ax_top.set_position([left, y_side + side_h + gap, w, top_h])

    # The legend is pinned to the BOTTOM OF THE CELL, not to the side view.
    # With valign="top" all the leftover slack sits under the side view, so a
    # legend anchored to that axes floats upward by exactly that slack (on a
    # thin slab, level with the other panels' atoms).
    # Cancelling the slack here keeps all four legends on one line, while the
    # titles stay on one line at the top.
    leg_y = -0.02 - (slack / side_h if side_h > 0 else 0.0)
    pc.species_legend(ax_side, st, fontsize=legend_fontsize,
                      y=leg_y if valign == "top" else -0.02,
                      markersize=legend_markersize)
    # The header is NOT an axes title: it has to be placed relative to the band
    # panel's tick labels, which do not exist yet. build() draws it once the
    # whole figure has been laid out and measured.
    return ax_top, ax_side


def build(fig, layout, man, runs, args, ab, pc, Structure, StructureMatcher):
    g = GEOMETRY[layout]
    kw = dict(hspace=g["hspace"], wspace=g["wspace"])
    if g["width_ratios"]:
        kw["width_ratios"] = g["width_ratios"]
    if g["height_ratios"]:
        kw["height_ratios"] = g["height_ratios"]
    outer = fig.add_gridspec(g["nr"], g["nc"], **g["margins"], **kw)
    # Height reserved inside each crystal cell, in figure fractions, for the
    # 22 pt title above the top view and the species legend below the side
    # view. Both scale with the type size, so they are derived from it rather
    # than being two more magic numbers.
    fh = fig.get_size_inches()[1]
    title_room = 1.25 * FONTS["letter"] / 72.0 / fh
    legend_room = 2.0 * FONTS["species_legend"] / 72.0 / fh

    missing = []
    headers = []
    for idx, (motif, nice) in enumerate(PANELS):
        entry = man.get(motif)
        if entry is None:
            missing.append(f"{motif}: not in the manifest")
            continue
        if layout == "side":
            cell_c, cell_b = outer[idx, 0], outer[idx, 1]
        else:                              # stack: one motif per column
            cell_c, cell_b = outer[0, idx], outer[1, idx]

        poscar = os.path.join(HERE, "structures",
                              os.path.basename(entry["poscar"]))
        cif = poscar.replace(".vasp", ".cif")
        st = Structure.from_file(cif)
        if not StructureMatcher().fit(st, Structure.from_file(poscar)):
            missing.append(f"{motif}: CIF does not match the POSCAR the DFT ran")
            print(f"  WARNING: {motif}: the CIF drawn in "
                  f"({LETTERS[2 * idx]}) is NOT the cell the band run used.")

        # The band axes go in FIRST, so the crystal panel can be aligned to
        # its box: in the landscape layout (a) has to sit directly above (b),
        # and the letters have to share an x position.
        ax_b = fig.add_subplot(cell_b)

        ax_top, _ = _place_crystal(fig, cell_c, st, pc, LETTERS[2 * idx],
                       st.composition.reduced_formula,
                       legend_fontsize=FONTS["species_legend"],
                       # landscape: the four titles form one row, so top-align
                       valign="top" if layout == "stack" else "center",
                       # stack: align to the BAND panel's box, so (a) sits
                       # directly above (b). side: align to the crystal cell's
                       # own left edge, so (a,c,e,g) form a straight left
                       # column -- centring them made each title start at a
                       # different x, since the panels have different widths.
                       align_box=(ax_b.get_position() if layout == "stack"
                                  else cell_c.get_position(fig)),
                       legend_room=legend_room, title_room=title_room,
                       legend_markersize=FONTS["legend_marker"],
                       tiling=TILING.get(motif, DEFAULT_TILING),
                       side_tiling=SIDE_TILING.get(motif),
                       rotate_deg=ROTATE_DEG.get(motif, 0.0),
                       cell_scale=CELL_SCALE.get(motif, DEFAULT_CELL_SCALE))
        # Headers are drawn at the very end, once the tick labels exist and can
        # be measured -- see _place_headers.
        headers.append(dict(
            letter_c=LETTERS[2 * idx], formula=st.composition.reduced_formula,
            ax_top=ax_top, letter_b=LETTERS[2 * idx + 1], ax_b=ax_b,
            # stack: the crystal letter takes the band panel's x, so (a) sits
            # above (b). side: they are in different COLUMNS, so sharing an x
            # would put (a) on top of (b)'s panel -- it takes its own column's
            # left edge instead.
            x_c=None if layout == "stack" else cell_c.get_position(fig).x0))

        lo, hi = (tuple(args.window) if args.window
                  else MOTIF_WINDOWS.get(motif, (-4.0, 4.0)))
        scale = MOTIF_SCALE.get(motif, DEFAULT_SCALE)

        rec = runs.get(motif, {})
        bdir, sdir = rec.get("bands"), rec.get("scf")
        have = bdir and os.path.isdir(bdir) and any(
            os.path.exists(os.path.join(bdir, n))
            for n in ("vasprun.xml", "vasprun.xml.gz"))
        if not have:
            missing.append(f"{motif}: no finished band run under {bdir}")
            ax_b.text(0.5, 0.5, f"band run not finished\n({motif})",
                      transform=ax_b.transAxes, ha="center", va="center",
                      fontsize=FONTS["band_legend"], color="#898781")
            ax_b.set_xticks([])
            ax_b.set_yticks([])
            for sp in ax_b.spines.values():
                sp.set_color("#ced4da")
            ab.add_bz_inset(ax_b, st, entry["kpath_points_used"],
                        label_fontsize=FONTS["bz_label"])
            continue  # the header for this panel is already recorded

        vr = ab.load_run(bdir)
        efermi, _ = ab.fermi_from(sdir, vr)
        ab.draw_bands(ax_b, vr, efermi, lo, hi, vr.final_structure,
                      motif=motif, quiet=True, scale=scale,
                      kpath_points=entry["kpath_points_used"],
                      tick_fontsize=FONTS["tick"],
                      label_fontsize=FONTS["axis_label"],
                      legend_fontsize=FONTS["band_legend"],
                      legend_markersize=FONTS["legend_marker"])
        ab.add_bz_inset(ax_b, st, entry["kpath_points_used"],
                        label_fontsize=FONTS["bz_label"])

    _place_headers(fig, headers)
    return missing


def _subscripted(formula):
    """Al2(SO4)3 -> mathtext with the counts as subscripts.

    Wrapped in \\mathbf, not left to fontweight="bold": a weight set on the
    Text object does not reach inside mathtext, so the subscripts would have
    come out light next to bold element symbols. \\mathbf gives the upright
    bold face that matches the panel letters exactly.
    """
    out, i = [], 0
    while i < len(formula):
        if formula[i].isdigit():
            j = i
            while j < len(formula) and formula[j].isdigit():
                j += 1
            out.append("_{%s}" % formula[i:j])
            i = j
        else:
            out.append(formula[i])
            i += 1
    return r"$\mathbf{" + "".join(out) + r"}$"


def _place_headers(fig, headers):
    """Draw every panel letter flush with its band panel's y-LABEL.

    Not axes titles, and not text at the axes' left edge. The band panel's
    y tick labels and its rotated "E - E_F (eV)" occupy a strip OUTSIDE the
    axes box, so a letter placed at the axes edge sits well to the right of the
    leftmost ink in its panel, and (a) and (b) end up on different x positions
    even when their axes are perfectly aligned. The letters are therefore put
    at the left edge of the band panel's tight bounding box, which is exactly
    where the y-label starts.

    This needs a laid-out figure: the tight bbox does not exist until the tick
    labels have been generated. Hence one draw here, and text widths taken from
    the renderer rather than by drawing a second time.
    """
    from matplotlib.font_manager import FontProperties
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    # Enough clearance that the parenthesis of a 33 pt "(b)" does not dip
    # below the axes' top spine -- at 0.004 it sat on the frame.
    pad_y = 0.012
    for h in headers:
        letter_c, formula = h["letter_c"], h["formula"]
        letter_b, ax_b, ax_top = h["letter_b"], h["ax_b"], h["ax_top"]
        x = inv.transform_bbox(ax_b.get_tightbbox(rend)).x0
        # band panel: the letter alone, above its axes
        fig.text(x, ax_b.get_position().y1 + pad_y, f"({letter_b})",
                 fontsize=FONTS["letter"], fontweight="bold", va="baseline",
                 ha="left")
        if ax_top is None:
            continue
        if h["x_c"] is not None:
            x = h["x_c"]
        # crystal panel: the letter stays at the leftmost ink, but the FORMULA
        # is CENTRED OVER THE STRUCTURE -- the panel
        # is centred on its band panel and narrower than it, so a left-aligned
        # name sat off to one side of the thing it names. Two Text objects
        # anyway, because one Text cannot carry two sizes: the letter is 1.5x
        # the formula. They share a baseline.
        pos = ax_top.get_position()
        y = pos.y1 + pad_y
        fig.text(x, y, f"({letter_c})", fontsize=FONTS["letter"],
                 fontweight="bold", va="baseline", ha="left")
        wpx, _, _ = rend.get_text_width_height_descent(
            f"({letter_c})", FontProperties(size=FONTS["letter"],
                                            weight="bold"), False)
        fpx, _, _ = rend.get_text_width_height_descent(
            formula, FontProperties(size=FONTS["formula"], weight="bold"),
            False)
        gap = 0.4 * FONTS["formula"] / 72.0 / fig.get_size_inches()[0]
        # ... unless centring would run it into the letter, in which case it is
        # pushed just clear of it.
        x_name = pos.x0 + 0.5 * pos.width
        left = x_name - 0.5 * fpx / fig.bbox.width
        floor = x + wpx / fig.bbox.width + gap
        if left < floor:
            x_name = floor + 0.5 * fpx / fig.bbox.width
        fig.text(x_name, y, _subscripted(formula),
                 fontsize=FONTS["formula"], fontweight="bold", va="baseline",
                 ha="center")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symprec", type=float, default=0.1)
    p.add_argument("--bands_root",
                   default=bands_settings.BANDS_ROOT)
    p.add_argument("--window", nargs=2, type=float, default=None,
                   metavar=("LO", "HI"),
                   help="override EVERY panel; by default each motif uses its "
                        "own window from MOTIF_WINDOWS")
    p.add_argument("--layout", choices=["side", "stack", "both"], default="both",
                   help="side = crystal left of bands (portrait); "
                        "stack = crystal above bands (landscape); both")
    p.add_argument("--out", default=None,
                   help="output path; only valid with a single --layout")
    p.add_argument("--out_dir", default=os.path.join(HERE, "figures"))
    p.add_argument("--dpi", type=int, default=600)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    import analyze_bands as ab
    import plot_crystal as pc

    layouts = ["side", "stack"] if args.layout == "both" else [args.layout]
    if args.out and len(layouts) > 1:
        raise SystemExit("--out takes a single --layout (side or stack)")

    man = load_manifest(args.symprec)
    runs = load_run_index(args.bands_root)
    os.makedirs(args.out_dir, exist_ok=True)

    all_missing = []
    for layout in layouts:
        fig = plt.figure(figsize=GEOMETRY[layout]["figsize"])
        all_missing += build(fig, layout, man, runs, args, ab, pc,
                             Structure, StructureMatcher)
        out = args.out or os.path.join(args.out_dir, OUT_NAME[layout])
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}   ({layout})")

    if all_missing:
        print("\nINCOMPLETE -- these panels are placeholders:")
        for m in sorted(set(all_missing)):
            print(f"   {m}")
        print("Re-run once the jobs finish to fill them in.")

    print("\nCaption (applies to both layouts):")
    print("  The crystal structures and the corresponding band structures of "
          "representative\n  candidates with (a,b) the 2D cuprate, (c,d) the "
          "Lieb (Au), (e,f) the Lieb (Ag),\n  and (g,h) the kagome motifs. The "
          "insets illustrate the corresponding Brillouin\n  zone and the path "
          "of the band structures shown in (b,d,f,h).")


if __name__ == "__main__":
    main()
