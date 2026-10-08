"""Draw a 2D crystal structure from its CIF: top view (ab) and side view (ac).

Both views, because either alone misleads for these materials. A top view hides
the out-of-plane decoration around a motif (apical ligands above a plane, layers
sandwiching a net), and a side view hides the in-plane net that gives the motif
its name.

ELEMENT COLOURS ARE A DOMAIN CONVENTION, not a categorical palette. Chemists
read O as red and halides by family, and substituting a validated categorical
theme here would make the figure harder to read, not easier. The band panels'
orbital series do use the validated categorical theme; these do not, and that
difference is deliberate. Identity is never colour-alone either way: every
species is directly labelled in the panel legend.
"""
import numpy as np

# ONE legend marker size for the whole figure -- the species legends here
# and the orbital legends in analyze_bands.py both use it, so no two
# legends in the same figure show different-sized dots.
LEGEND_MARKERSIZE = 9.0

# VESTA-like element colours.
# Pairs that share a hue in the standard convention are separated: Ba (dark
# green) vs Cl (bright green) by lightness, and Rb (red) vs Cs (purple), so
# structures containing both stay readable in greyscale and under colour vision
# deficiency.
ELEMENT_COLORS = {
    "O": "#ff2f2f", "F": "#90e050", "Cl": "#66e066", "Br": "#a62929",
    "I": "#8f28d1", "Cu": "#c06a1f", "Ag": "#c0c0c0", "Au": "#ffd123",
    "V": "#8f8f96", "Ba": "#137a13", "Sr": "#00ff00", "Ca": "#3dff00",
    "Cs": "#57178f", "Rb": "#cc4433", "K": "#8f40d4", "Na": "#ab5cf2",
    "Pb": "#575961", "Bi": "#9e4fb5", "La": "#70d4ff", "Eu": "#61ffc7",
    "Sm": "#8fffc7", "In": "#d67c1c", "Ga": "#c28f8f", "Te": "#d47a00",
    "Hg": "#b8b8d0", "Sb": "#9e63b5", "P": "#ff8000",
}
FALLBACK_COLOR = "#b0b0b0"

# Display radii (A). Not physical radii -- chosen so cations and anions are
# distinguishable at figure scale.
RADII = {
    "O": 0.55, "F": 0.55, "Cl": 0.80, "Br": 0.88, "I": 1.00,
    "Cu": 0.72, "Ag": 0.85, "Au": 0.88, "V": 0.75,
    "Ba": 1.15, "Sr": 1.05, "Ca": 0.95, "Cs": 1.25, "Rb": 1.15, "K": 1.05,
    "Pb": 1.00, "Bi": 1.00, "La": 1.05, "Eu": 1.05, "Sm": 1.05,
    "In": 0.90, "Ga": 0.85, "Te": 0.95, "Hg": 0.95, "Sb": 0.95, "P": 0.70,
}
FALLBACK_RADIUS = 0.85


def color_of(sym):
    return ELEMENT_COLORS.get(sym, FALLBACK_COLOR)


def radius_of(sym):
    return RADII.get(sym, FALLBACK_RADIUS)


def _unwrapped_frac_z(structure):
    """Fractional z with the slab made contiguous across the cell boundary.

    THE SLAB IS OFTEN SPLIT IN TWO by periodic wrapping: a layer centred at
    z = 0 has its decoration at z ~ 0.05 and z ~ 0.95 -- the same layer,
    expressed on opposite sides of the cell. Plotting the raw coordinates puts
    half the monolayer at the bottom of the figure and half at the top, and
    makes the median z fall in vacuum rather than in the layer.

    Handled by taking the CIRCULAR mean of z (z is an angle on a periodic axis,
    so an arithmetic mean is not defined) and unwrapping every atom to within
    half a cell of it.
    """
    fz = np.array([s.frac_coords[2] for s in structure])
    ang = 2 * np.pi * fz
    zc = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi)
    d = fz - zc
    return zc + (d - np.round(d))


def rotated_in_plane(structure, deg):
    """The same structure, rotated about z, FOR DRAWING ONLY.

    Rotating the lattice and keeping the fractional coordinates rotates every
    cartesian position, the cell outline included, so the drawing turns as a
    whole. Nothing physical changes -- the band structure, the Brillouin zone
    and the k-path are all computed from the unrotated cell.

    WHY IT IS USEFUL. A crystal panel is drawn at true scale, so its Angstroms
    per inch is set by whichever of its two extents runs out of room first. A
    hexagonal cell tiled in its natural orientation leans, spanning far more x
    than y, which can make its panel the only WIDTH-limited one in a figure.
    Turned 90 degrees the block is taller than wide, so it is limited by height
    like the others and scales with them.
    """
    th = np.radians(float(deg))
    R = np.array([[np.cos(th), -np.sin(th), 0.0],
                  [np.sin(th), np.cos(th), 0.0],
                  [0.0, 0.0, 1.0]])
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(structure.lattice.matrix @ R.T),
                     structure.species, structure.frac_coords)


def _tiled(structure, nx=2, ny=2, pad=0.08):
    """(symbol, cartesian) over an nx x ny block of cells, z unwrapped.

    A single cell cuts the net at its edges and makes a kagome or Lieb lattice
    hard to see. Tiling shows the net; the cell itself is outlined separately
    so the periodicity stays unambiguous. `pad` pulls in the atoms just outside
    the block so edges are not visually truncated.

    nx and ny MAY BE FRACTIONAL. A whole number of cells is not always the
    right block: a rhombic cell tiled 2x2 spans far more x than a square one
    of similar size, and since every crystal panel
    gets a similar amount of figure width, that one panel ends up at a smaller
    A-per-inch and its atoms look smaller than the rest. 1.5 x 1.5 still shows
    the net closing on itself while keeping the span, and so the atoms,
    comparable.
    """
    A = structure.lattice.matrix
    fz = _unwrapped_frac_z(structure)
    out = []
    for i in range(-1, int(np.ceil(nx)) + 1):
        for j in range(-1, int(np.ceil(ny)) + 1):
            for k, s in enumerate(structure):
                f = np.array([s.frac_coords[0] + i, s.frac_coords[1] + j, fz[k]])
                if -pad <= f[0] <= nx + pad and -pad <= f[1] <= ny + pad:
                    out.append((s.specie.symbol, f @ A))
    return out


def _layer_z(structure):
    """Cartesian z of the motif plane, from the unwrapped coordinates."""
    A = structure.lattice.matrix
    fz = _unwrapped_frac_z(structure)
    return float(np.median(fz * A[2][2] + 0.0))


def _metallic(ax, x, y, r, base, zorder=3, alpha=1.0, dim=0.0):
    """One atom as a shaded sphere, in DATA units.

    Circle patches rather than scatter markers, so the radius is a real length
    in Angstrom: atoms then scale with the structure and, on an equal-aspect
    axes, the side view's vertical spacing is to the same scale as the top
    view's in-plane spacing. A scatter `s` is an area in points^2 and carries
    no such guarantee.

    Three layers give the metallic read: the full-radius body, a lighter
    off-centre lobe, and a small near-white specular highlight up and to the
    left. `dim` darkens everything for atoms further from the viewer.
    """
    from matplotlib.patches import Circle
    import matplotlib.colors as mc

    rgb = np.array(mc.to_rgb(base))
    body = rgb * (1.0 - 0.45 * dim)
    lobe = body + (1.0 - body) * 0.42
    spec = body + (1.0 - body) * 0.88
    ax.add_patch(Circle((x, y), r, facecolor=body, edgecolor="#1c1c1c",
                        linewidth=0.5, zorder=zorder, alpha=alpha))
    ax.add_patch(Circle((x - 0.17 * r, y + 0.17 * r), 0.62 * r,
                        facecolor=lobe, edgecolor="none",
                        zorder=zorder + 0.01, alpha=alpha * 0.85))
    ax.add_patch(Circle((x - 0.30 * r, y + 0.30 * r), 0.22 * r,
                        facecolor=spec, edgecolor="none",
                        zorder=zorder + 0.02, alpha=alpha * 0.9))


def draw_top(ax, structure, nx=2, ny=2, rscale=0.62, depth_fade=True,
             xlim=None, cell_bar=True, label_fontsize=8, cell_scale="bar"):
    """ab-plane view, with the motif net drawn ON TOP of everything else.

    Naive painter's-algorithm ordering (highest z last) hides exactly the atoms
    that matter: when a cation sits directly below a ligand, a plain top view
    renders the motif net invisible. Atoms are ordered by DISTANCE FROM
    THE LAYER PLANE, furthest first, so in-plane atoms end up on top.

    Returns (xlim, ylim) so the side view can be given the SAME x range.
    """
    A = structure.lattice.matrix
    z0 = _layer_z(structure)
    atoms = _tiled(structure, nx, ny)
    dz = np.array([abs(p[2] - z0) for _, p in atoms])
    span = max(dz.max(), 1e-6)

    for k in np.argsort(-dz):                    # furthest from plane first
        sym, p = atoms[k]
        f = dz[k] / span                         # 0 in-plane, 1 furthest out
        _metallic(ax, p[0], p[1], radius_of(sym) * rscale,
                  color_of(sym), zorder=3 + (1.0 - f),
                  alpha=(1.0 - 0.45 * f) if depth_fade else 1.0,
                  dim=f if depth_fade else 0.0)

    cell = np.array([[0, 0], A[0][:2], A[0][:2] + A[1][:2], A[1][:2], [0, 0]])
    ax.plot(cell[:, 0], cell[:, 1], lw=1.1, color="#0b0b0b", zorder=6)

    xs = np.array([p[0] for _, p in atoms])
    ys = np.array([p[1] for _, p in atoms])
    rmax = max(radius_of(s) for s, _ in atoms) * rscale
    if xlim is None:
        xlim = (xs.min() - rmax * 1.3, xs.max() + rmax * 1.3)
    ylim = (ys.min() - rmax * 1.3, ys.max() + rmax * 1.3)
    if cell_scale == "vectors":
        # Room below for the horizontal-ish arrow; the vertical-ish one lives
        # in the left margin, which the caller has already widened.
        below, _ = _cell_arrow_room(A, rmax)
        ylim = (ylim[0] - below, ylim[1])
        _cell_arrows(ax, A, rmax, xs.min(), ys.min(),
                     fontsize=label_fontsize)
    elif cell_bar and cell_scale == "bar":
        # Room at the BOTTOM of this panel for the cell bar and its number.
        # Returning the enlarged ylim is what makes the caller allocate it:
        # the panel is sized from the data height, so the space is reserved
        # rather than borrowed from the side view below.
        # The number sits between the atoms and the bar, so the bar is dropped
        # far enough to leave a WHOLE text line above it (16 pt is roughly
        # 1.3 * rmax at these panel scales), so the label's ascenders never
        # reach into the lowest row of atoms.
        y_bar = ylim[0] - 3.3 * rmax
        ylim = (y_bar - 0.5 * rmax, ylim[1])
        _cell_bar(ax, A, y_bar, rmax, fontsize=label_fontsize,
                  x_center=0.5 * (xs.min() + xs.max()))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    # Aspect is NOT set here. plot_combined positions the two panels itself so
    # that one data unit is the same length in both, which is what makes them
    # align; letting matplotlib enforce aspect="equal" as well would shrink
    # each axes box independently and undo that alignment.
    _strip(ax)
    return xlim, ylim


def draw_side(ax, structure, nx=2, xlim=None, rscale=0.62, mark_spacing=True,
              label_fontsize=8, ny=1):
    """ac-plane view AT TRUE SCALE, sharing the top view's x range.

    EQUAL ASPECT, deliberately: a free aspect would let the thin slab fill the
    panel and silently exaggerate the out-of-plane spacing -- the one thing
    this panel exists to show. Here 1 A vertical is 1 A horizontal, so the layer reads as the few-Angstrom-thick sheet it is,
    and the panel is correspondingly short. `xlim` is taken from the top view
    so this panel is never wider than it.

    A labelled bar gives the layer thickness, so the vertical scale is readable
    as a number and not only as a proportion.
    """
    atoms = _tiled(structure, nx, ny)
    order = np.argsort([p[1] for _, p in atoms])     # depth along b
    zs = np.array([p[2] for _, p in atoms])
    ds = np.array([p[1] for _, p in atoms])
    dmin = ds.min()
    dspan = max(ds.max() - ds.min(), 1e-6)

    for k in order:
        sym, p = atoms[k]
        f = (p[1] - dmin) / dspan
        _metallic(ax, p[0], p[2], radius_of(sym) * rscale, color_of(sym),
                  zorder=3 + f, alpha=0.75 + 0.25 * f, dim=1.0 - f)

    rmax = max(radius_of(s) for s, _ in atoms) * rscale
    if xlim is None:
        xs = np.array([p[0] for _, p in atoms])
        xlim = (xs.min() - rmax * 1.3, xs.max() + rmax * 1.3)
    ax.set_xlim(*xlim)
    ylim = (zs.min() - rmax * 1.6, zs.max() + rmax * 1.6)
    ax.set_ylim(*ylim)

    if mark_spacing:
        # Anchor to the SIDE view's own leftmost atom, not to the shared xlim.
        # For a hexagonal cell the top view's 2x2 tiling reaches further left
        # than the side view's 2x1 does (a2 has a negative x component), so an
        # xlim-anchored bar would sit in blank space.
        _spacing_bar(ax, zs, xlim, rmax,
                     x_anchor=min(p[0] for _, p in atoms),
                     fontsize=label_fontsize)
    _strip(ax)
    return xlim, ylim


def _spacing_bar(ax, zs, xlim, rmax, x_anchor=None, fontsize=8):
    """Thickness bar just left of the atoms, in a margin of its own.

    `x_anchor` is the leftmost atom centre of THIS panel; the bar goes a little
    to its left and the axes is widened only if that would fall outside the
    current xlim. Anchoring to xlim instead left a gap wherever the side view
    is narrower than the top view.
    """
    lo, hi = float(zs.min()), float(zs.max())
    thick = hi - lo
    if thick < 1e-3:
        return
    x0, x1 = xlim
    anchor = x0 if x_anchor is None else float(x_anchor)
    # NEVER widen the axes here: the two panels share one x scale so they line
    # up, and changing this one's limits would break that. The margin is
    # reserved by the caller instead, and the bar is clamped into it.
    x = max(anchor - 1.35 * rmax, x0 + 0.5 * rmax)
    ax.annotate("", xy=(x, hi), xytext=(x, lo),
                arrowprops=dict(arrowstyle="<->", color="#0b0b0b", lw=0.9,
                                shrinkA=0, shrinkB=0), zorder=9)
    for y in (lo, hi):
        ax.plot([x - 0.22 * rmax, x + 0.22 * rmax], [y, y], lw=0.8,
                color="#0b0b0b", zorder=9)
    # A literal U+00C5, not mathtext \AA: at 16 pt the mathtext version draws
    # its ring as a visibly detached accent floating above the A.
    ax.text(x, hi + 0.42 * rmax, f"{thick:.2f} \u00c5",
            fontsize=fontsize, fontweight="bold", color="#0b0b0b",
            ha="center", va="bottom", zorder=10)


def _cell_bar(ax, A, y, rmax, fontsize=8, x_center=None):
    """Horizontal bar under the top view giving the in-plane cell size.

    IT SPANS THE CELL'S OWN a EDGE, from x = 0 to x = a_x, rather than being a
    free-floating scale bar. That is exact whenever a lies along +x (a_y = 0,
    as in the standardized cells make_structures.py writes), so the bar sits
    directly below the outlined cell's bottom edge and measures it. When
    |a| = |b| one number describes the in-plane cell.

    If a structure ever turns up with a NOT along x, the bar would no longer
    line up with an edge of the drawing, so that case is labelled as a plain
    length instead of as "a".
    """
    a_len = float(np.hypot(A[0][0], A[0][1]))
    b_len = float(np.hypot(A[1][0], A[1][1]))
    # Prefer whichever lattice vector lies along x: then the bar coincides with
    # an edge of the outlined cell and measures it directly.
    edge = None
    for vec, name, ln in ((A[0], "a", a_len), (A[1], "b", b_len)):
        if abs(float(vec[1])) < 1e-6 * max(ln, 1.0):
            edge, x1 = name, float(vec[0])
            break
    if edge is not None:
        # The cell is drawn with one corner at the origin, so this spans the
        # edge itself. x1 may be negative (b pointing along -x); that is
        # correct and still lands under the drawn edge.
        x0 = 0.0
    else:
        # Nothing along x -- the panel is rotated. A hexagonal cell turned 30
        # or 90 degrees has NEITHER vector along x (0/60/120 are lattice
        # symmetries, so the only other orientation is the 30-degree one), and
        # no bar can coincide with an edge. Fall back to a plain horizontal
        # length of |a|, CENTRED ON THE DRAWING: anchored at the origin
        # instead, it landed outside the panel entirely, because a rotated
        # block's cell corner is no longer at its left edge.
        c = 0.0 if x_center is None else float(x_center)
        x0, x1 = c - 0.5 * a_len, c + 0.5 * a_len
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<->", color="#0b0b0b", lw=0.9,
                                shrinkA=0, shrinkB=0), zorder=9)
    for x in (x0, x1):                       # end caps, as on the thickness bar
        ax.plot([x, x], [y - 0.22 * rmax, y + 0.22 * rmax], lw=0.8,
                color="#0b0b0b", zorder=9)
    label = (f"{edge} = {abs(x1):.2f} \u00c5" if edge
             else f"|a| = {a_len:.2f} \u00c5")
    # ABOVE the bar: below it, the number would sit on the line just above the
    # side view's own thickness label and could collide with it. Above the bar
    # it is still below the top view, with the bar separating it from the label
    # underneath.
    ax.text(0.5 * (x0 + x1), y + 0.30 * rmax, label, fontsize=fontsize,
            fontweight="bold", color="#0b0b0b", ha="center", va="bottom",
            zorder=10)


# Clearance between the structure and a cell-length arrow, and the label's
# offset from the arrow -- both in units of rmax, and both matched to the
# horizontal bar on the square-cell panels so the two read the same.
# 2.4, not the 3.3 the horizontal bar uses: these arrows need clearance on the
# LEFT as well, and every rmax there is taken off the panel's width at true
# scale, shrinking the atoms of that panel.
CELL_ARROW_GAP = 2.4
CELL_ARROW_LABEL = 0.45


def _cell_vector_plan(A):
    """[(vector, "below" | "left")] -- where each cell-length arrow goes.

    A near-horizontal vector is laid out BELOW the structure, exactly like the
    bar on a square-cell panel; a near-vertical one goes to its LEFT, since a
    true-length vertical arrow needs height, not width. Anything diagonal goes
    below, that being the direction with room to spare.
    """
    out = []
    for row in (A[0], A[1]):
        v = np.array([float(row[0]), float(row[1])])
        ln = float(np.hypot(*v))
        if ln < 1e-6:
            continue
        u = v / ln
        out.append((v, "left" if abs(u[1]) > abs(u[0]) else "below"))
    return out


def _cell_arrows(ax, A, rmax, x_min, y_min, fontsize=8):
    """Double-headed arrows giving |a| and |b|, PARALLEL to their vectors.

    The same device as the horizontal bar on a square-cell panel -- a
    two-headed arrow at TRUE LENGTH with the number beside it -- only rotated
    to lie parallel to the lattice vector it measures. That is what an oblique
    cell needs: with gamma != 90 deg the two edges are not interchangeable and
    neither need be horizontal.

    Each arrow is TRANSLATED CLEAR OF THE STRUCTURE -- below it, or to its left
    -- rather than drawn on the cell edge. On the edge, arrow and label covered
    the atoms lying along it, since a tiled block has atoms on both sides of
    every edge. The translation is perpendicular to nothing in particular: the
    arrow keeps its direction and length, and only its position changes, so it
    still measures the edge it is parallel to.

    `x_min` / `y_min` are the structure's own bounds, so the clearance is from
    the atoms rather than from the axes limits.
    """
    for v, where in _cell_vector_plan(A):
        ln = float(np.hypot(*v))
        name = "a" if np.allclose(v, [float(A[0][0]), float(A[0][1])]) else "b"
        lo = np.minimum([0.0, 0.0], v)
        hi = np.maximum([0.0, 0.0], v)
        if where == "below":
            # top of the arrow sits one clearance below the lowest atom
            o = np.array([0.0, y_min - CELL_ARROW_GAP * rmax - hi[1]])
        else:
            # right edge of the arrow sits one clearance left of the leftmost
            o = np.array([x_min - CELL_ARROW_GAP * rmax - hi[0], 0.0])
        p0, p1 = o, o + v
        ax.annotate("", xy=tuple(p1), xytext=(tuple(p0)),
                    arrowprops=dict(arrowstyle="<->", color="#0b0b0b", lw=0.9,
                                    shrinkA=0, shrinkB=0), zorder=9)
        u = v / ln
        n = np.array([-u[1], u[0]])            # perpendicular
        # End caps, as on the thickness bar.
        for p in (p0, p1):
            ax.plot([p[0] - 0.22 * rmax * n[0], p[0] + 0.22 * rmax * n[0]],
                    [p[1] - 0.22 * rmax * n[1], p[1] + 0.22 * rmax * n[1]],
                    lw=0.8, color="#0b0b0b", zorder=9)
        # The label goes on the side FACING the structure, as the bar's number
        # does: above a below-arrow, right of a left-arrow.
        facing = (n[1] > 0.0) if where == "below" else (n[0] > 0.0)
        if not facing:
            n = -n
        mid = o + 0.5 * v + n * (CELL_ARROW_LABEL + 0.55) * rmax
        ang = np.degrees(np.arctan2(v[1], v[0]))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        ax.text(mid[0], mid[1], f"{name} = {ln:.2f} \u00c5", fontsize=fontsize,
                fontweight="bold", color="#0b0b0b", ha="center", va="center",
                rotation=ang, rotation_mode="anchor", zorder=11)


def _cell_arrow_room(A, rmax):
    """(below, left) clearance the cell-length arrows need, in data units."""
    below = left = 0.0
    for v, where in _cell_vector_plan(A):
        ext = abs(float(v[1])) if where == "below" else abs(float(v[0]))
        need = CELL_ARROW_GAP * rmax + ext + 1.2 * rmax
        if where == "below":
            below = max(below, need)
        else:
            left = max(left, need)
    return below, left


def _strip(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_alpha(0.0)


def species_legend(ax, structure, fontsize=7, ncol=None, y=-0.02,
                   markersize=None):
    """Direct species labels, so identity is never carried by colour alone.

    `y` is the anchor in the axes' own coordinates. The caller needs it because
    this axes is only as tall as the slab is thick: anchoring the legend just
    below a SHORT side view leaves it floating in the middle of the cell, out
    of line with the legends of thicker slabs beside it. Passing a y computed
    from the leftover slack pins every legend to the same figure height.
    """
    from matplotlib.lines import Line2D
    syms = []
    for s in structure:
        if s.specie.symbol not in syms:
            syms.append(s.specie.symbol)
    handles = [Line2D([], [], marker="o", linestyle="none",
                      markerfacecolor=color_of(s), markeredgecolor="#2b2b2b",
                      markeredgewidth=0.6,
                      markersize=(LEGEND_MARKERSIZE if markersize is None
                                  else markersize),
                      label=s)
               for s in syms]
    leg = ax.legend(handles=handles, loc="upper center",
                    bbox_to_anchor=(0.5, y), frameon=False,
                    fontsize=fontsize, ncol=ncol or min(len(syms), 5),
                    handletextpad=0.3, columnspacing=0.9)
    return leg
