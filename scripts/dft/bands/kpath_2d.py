"""High-symmetry k-paths for 2D layer-group cells.

WHY NOT pymatgen's HighSymmKpath. That builds a 3D path from the space group
of the vacuum-padded slab, so it includes k_z points (Z, A, R, ...) that are
meaningless here: with ~25 A of vacuum there is no dispersion along c, and a
path that leaves the k_z = 0 plane just draws flat noise. Every point below has
k_z = 0 by construction.

THE CLASSIFICATION IS BY LAYER GROUP, not by inspecting the cell metric, so a
cell that is numerically 89.98 degrees does not get mislabelled. Layer-group
crystal systems (Kopsky & Litvin):

    1-7     oblique
    8-48    rectangular   (c-centred when the HM symbol starts with 'c')
    49-64   square
    65-80   hexagonal

PATHS, in fractional coordinates of the CONVENTIONAL 2D reciprocal cell.
The square and hexagonal orders used here are:

    square        G(0,0) - X(1/2,0)   - M(1/2,1/2) - G     "GXMG"
    hexagonal     G(0,0) - K(1/3,1/3) - M(1/2,0)   - G     "GKMG"
    rectangular   G(0,0) - X(1/2,0)   - S(1/2,1/2) - Y(0,1/2) - G   "GXSYG"
    oblique       G(0,0) - X(1/2,0)   - Y(0,1/2)   - G     "GXYG"

Note the hexagonal order is G-K-M-G, NOT the commoner G-M-K-G: same three
lines, traversed in the other direction, so a plot made with one cannot be
laid directly over a plot made with the other.

CENTRED RECTANGULAR. The labels above are defined on the conventional
(rectangular) cell, but a band calculation should use the PRIMITIVE cell, or
every band is folded twice and the orbital character becomes twice as hard to
read. `to_primitive_basis` converts conventional-basis k-points into the
primitive cell's fractional coordinates, so the path keeps its standard labels
while the calculation stays primitive. Points may then fall outside the first
primitive BZ; that is expected and harmless -- the path is a line in reciprocal
space, not a set of BZ-interior labels.
"""
import numpy as np

SQUARE = [("G", (0.0, 0.0)), ("X", (0.5, 0.0)), ("M", (0.5, 0.5)), ("G", (0.0, 0.0))]
HEX = [("G", (0.0, 0.0)), ("K", (1 / 3, 1 / 3)), ("M", (0.5, 0.0)), ("G", (0.0, 0.0))]
RECT = [("G", (0.0, 0.0)), ("X", (0.5, 0.0)), ("S", (0.5, 0.5)),
        ("Y", (0.0, 0.5)), ("G", (0.0, 0.0))]
OBLIQUE = [("G", (0.0, 0.0)), ("X", (0.5, 0.0)), ("Y", (0.0, 0.5)), ("G", (0.0, 0.0))]

# Selectable by name, for the case where the automatic choice is not the one
# wanted -- see PATH_OVERRIDES in make_structures.py.
PATHS_BY_NAME = {"GXMG": SQUARE, "GKMG": HEX, "GXSYG": RECT, "GXYG": OBLIQUE}


def system_of(lg_number, lg_symbol=""):
    """('oblique'|'rectangular'|'square'|'hexagonal', centred?) for a layer group."""
    n = int(lg_number)
    if n <= 7:
        return "oblique", False
    if n <= 48:
        return "rectangular", str(lg_symbol).strip().lower().startswith("c")
    if n <= 64:
        return "square", False
    if n <= 80:
        return "hexagonal", False
    raise ValueError(f"layer group {n} is not in 1-80")


def path_for(lg_number, lg_symbol="", override=None):
    """[(label, (f1, f2)), ...] in CONVENTIONAL 2D reciprocal fractional coords.

    `override` forces a named path from PATHS_BY_NAME regardless of the layer
    group. An overridden path is defined on whatever cell it is applied to, so
    the caller must NOT additionally run it through to_primitive_basis.
    """
    if override is not None:
        if override not in PATHS_BY_NAME:
            raise ValueError(f"unknown path {override!r}; "
                             f"have {sorted(PATHS_BY_NAME)}")
        return PATHS_BY_NAME[override]
    system, _ = system_of(lg_number, lg_symbol)
    return {"square": SQUARE, "hexagonal": HEX,
            "rectangular": RECT, "oblique": OBLIQUE}[system]


def to_primitive_basis(points, conv_lattice, prim_lattice):
    """Conventional-basis k-points -> primitive-cell fractional coordinates.

    With real-space matrices Ac (conventional) and Ap (primitive), rows =
    lattice vectors, a k-point with conventional fractional coords f has
    primitive fractional coords  g = f @ (Ap @ inv(Ac)).T .
    Derivation: k_cart = f @ Bc with Bc = 2*pi*inv(Ac).T, and g = k_cart @
    inv(Bp) with Bp = 2*pi*inv(Ap).T, so g = f @ inv(Ac).T @ Ap.T.
    """
    Ac, Ap = np.asarray(conv_lattice, float), np.asarray(prim_lattice, float)
    T = (Ap @ np.linalg.inv(Ac)).T
    return [(lab, tuple(np.asarray(list(f) + [0.0], float) @ T)) for lab, f in points]


def as_3d(points):
    """[(label, (f1, f2))] -> [(label, (f1, f2, 0.0))]; k_z = 0 always."""
    out = []
    for lab, f in points:
        f = tuple(f)
        out.append((lab, f if len(f) == 3 else (f[0], f[1], 0.0)))
    return out


def segment_lengths(points, lattice_matrix):
    """Cartesian length (1/A) of each segment of the path.

    These are the real distances in reciprocal space, which is what makes
    G-M sqrt(2) times G-X on a square lattice rather than equal to it.
    """
    from numpy.linalg import inv, norm
    A = np.asarray(lattice_matrix, float)
    B = 2 * np.pi * inv(A).T
    pts = as_3d(points)
    return [float(norm((np.array(pts[i + 1][1]) - np.array(pts[i][1])) @ B))
            for i in range(len(pts) - 1)]


def line_mode_kpoints(points, n_per_segment=40, lattice_matrix=None,
                      density=None):
    """Explicit k-point list along the path, plus per-point labels.

    SAMPLING IS PROPORTIONAL TO SEGMENT LENGTH whenever a lattice is given, so
    the k-point spacing is uniform along the whole path. Equal counts per
    segment would put as many points on G-X as on the sqrt(2)-times-longer
    M-G, leaving the long segment visibly sparser once the x axis is drawn to
    scale.

    `density` (points per 1/A) is the preferred control: it gives every
    structure the SAME resolution, and therefore comparable cost. Scaling from
    a fixed count on the shortest segment does not -- a hexagonal path's
    shortest segment (K-M) can be several times shorter than a square one's,
    so equal counts there would multiply its k-density and band-run cost for
    no extra information.

    Without a lattice this falls back to `n_per_segment` on every segment.

    Returns (kpts, labels); consecutive segments share their endpoint exactly
    once, so a plotted path has no duplicated column.
    """
    pts = as_3d(points)
    nseg = len(pts) - 1
    if lattice_matrix is not None:
        lens = segment_lengths(points, lattice_matrix)
        if density is not None:
            counts = [max(2, int(round(density * L))) for L in lens]
        else:
            shortest = min(lens)
            counts = [max(2, int(round(n_per_segment * L / shortest)))
                      for L in lens]
    else:
        counts = [n_per_segment] * nseg

    kpts, labels = [], []
    for i in range(nseg):
        (l0, k0), (l1, k1) = pts[i], pts[i + 1]
        k0, k1 = np.array(k0, float), np.array(k1, float)
        n = counts[i]
        # Every segment includes its start; only the last also includes its end,
        # so shared endpoints are not duplicated.
        last = (i == nseg - 1)
        for j in range(n if last else n - 1):
            t = j / (n - 1)
            kpts.append(tuple(k0 + t * (k1 - k0)))
            labels.append(l0 if j == 0 else (l1 if (last and j == n - 1) else ""))
    return kpts, labels


def path_length_labels(points):
    """'G-X-M-G' for logging/filenames."""
    return "-".join(lab for lab, _ in points)
