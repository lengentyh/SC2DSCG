"""The 2D Brillouin zone of a layer-group cell, and the path drawn on it.

Used as an inset on every band-structure panel, so a reader can see which lines
of reciprocal space the bands were sampled along without consulting a caption.

THE ZONE IS THE WIGNER-SEITZ CELL OF THE 2D RECIPROCAL LATTICE, computed as a
Voronoi cell rather than assumed. That matters because different layer-group
lattices give different zone shapes, and not all of them are the "obvious" one:

    square (e.g. p4/mmm)            -> square zone
    hexagonal (e.g. p6mm)           -> hexagonal zone
    centred rectangular (e.g. cmm2) -> hexagonal zone, slightly irregular

The last is the reason for computing rather than hard-coding a shape per
crystal system: the primitive cell of a centred rectangular lattice is a
rhombus, so its zone is a hexagon that is NOT the hexagonal-lattice hexagon.

k_z is ignored throughout. With ~25 A of vacuum the slab has no dispersion
along c, so the physical zone is the 2D one; drawing a 3D zone would imply a
periodicity that is an artefact of the supercell.
"""
import numpy as np


def reciprocal_2d(lattice_matrix):
    """In-plane reciprocal basis (2x2, rows = b1, b2), without the 2*pi.

    Taken from the 3D reciprocal lattice restricted to the plane, not from
    inverting the 2x2 real block -- for a cell whose c axis is not exactly
    orthogonal to the plane those differ, and the former is the correct one.
    """
    A = np.asarray(lattice_matrix, float)
    B = np.linalg.inv(A).T          # rows are reciprocal vectors (no 2*pi)
    return B[:2, :2]


def bz_polygon(lattice_matrix):
    """Vertices of the 2D Wigner-Seitz cell, counter-clockwise, closed.

    Built by Voronoi tessellation of the reciprocal lattice points around the
    origin; the cell containing the origin is the first Brillouin zone.
    """
    from scipy.spatial import Voronoi
    B = reciprocal_2d(lattice_matrix)
    pts = [i * B[0] + j * B[1]
           for i in range(-2, 3) for j in range(-2, 3)]
    pts = np.array(pts)
    vor = Voronoi(pts)
    origin = int(np.argmin(np.linalg.norm(pts, axis=1)))
    region = vor.regions[vor.point_region[origin]]
    if not region or -1 in region:
        raise RuntimeError("open Voronoi region -- reciprocal lattice degenerate?")
    v = vor.vertices[region]
    ang = np.arctan2(v[:, 1] - v[:, 1].mean(), v[:, 0] - v[:, 0].mean())
    v = v[np.argsort(ang)]
    return np.vstack([v, v[:1]])


def path_cartesian(points, lattice_matrix):
    """[(label, (kx, ky))] for path points given in fractional reciprocal coords."""
    B = reciprocal_2d(lattice_matrix)
    out = []
    for label, f in points:
        f = np.asarray(f, float)
        out.append((label, f[0] * B[0] + f[1] * B[1]))
    return out


def draw(ax, lattice_matrix, path_points, path_color="#2a78d6",
         zone_color="#898781", label_color="#0b0b0b", fontsize=7,
         base_fontsize=7.0):
    """Draw the zone outline and the path onto `ax`. Returns the axes.

    The axes is stripped of frame and ticks: an inset carries meaning through
    its shape and labels, and a box of tick numbers around a Brillouin zone is
    noise.
    """
    poly = bz_polygon(lattice_matrix)
    ax.plot(poly[:, 0], poly[:, 1], lw=0.9, color=zone_color, zorder=1)
    ax.fill(poly[:, 0], poly[:, 1], color=zone_color, alpha=0.10, zorder=0)

    pts = path_cartesian(path_points, lattice_matrix)
    xy = np.array([p for _, p in pts])
    ax.plot(xy[:, 0], xy[:, 1], lw=1.6, color=path_color, zorder=3,
            solid_capstyle="round")
    ax.scatter(xy[:, 0], xy[:, 1], s=13, color=path_color, zorder=4,
               edgecolors="white", linewidths=0.5)

    # Label each distinct point once; the path returns to Gamma, so dedupe.
    # Offset radially outward so a label never sits on the path line; Gamma is
    # at the origin and has no outward direction, so it goes down-left.
    scale = np.abs(poly).max()
    seen = set()
    for label, p in pts:
        if label in seen:
            continue
        seen.add(label)
        text = r"$\Gamma$" if label.upper() in ("G", "GAMMA") else label
        r = np.linalg.norm(p)
        d = (p / r) if r > 1e-12 else np.array([-0.7, -0.7])
        q = p + d * 0.17 * scale
        ax.text(q[0], q[1], text, fontsize=fontsize, color=label_color,
                zorder=5, ha="center", va="center")
    # The view widens with the LABEL SIZE, not with the zone: larger labels in
    # a fixed 1.30 view would cross the inset's frame, and the inset box itself
    # must not grow, so the zone is drawn smaller within it instead.
    grow = max(1.0, float(fontsize) / float(base_fontsize))
    lim = np.abs(poly).max() * (1.30 + 0.17 * (grow - 1.0) * 2.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_alpha(0.0)
    return ax
