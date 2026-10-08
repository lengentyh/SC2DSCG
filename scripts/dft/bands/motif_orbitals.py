"""Which orbitals to draw on each motif's band structure, and why.

Each entry of MOTIF_ORBITALS is a list of (label, species, orbital selector,
colour slot), drawn as separate fatband series. A series whose species is
absent from the structure is dropped; an unknown motif gives plain bands.

    cuprate  Cu d_x2-y2; O p_x + p_y
    lieb_au  Au d_xz; Au d_yz
    lieb_ag  Cl p_x + p_y; I p_z; Ag d_x2-y2; I p_x + p_y
    kagome   V (d_x2-y2 + d_xy); V (d_xz + d_yz); V d_z2

WHY THESE

  cuprate   The CuO2-plane sigma-antibonding band: Cu d_x2-y2 hybridised with
            the O 2p lobes pointing along the Cu-O bonds.
  lieb_au   The Au sublattice is a Lieb net (corner + two edge sites); the Au 5d
            manifold is shown resolved into d_xz and d_yz.
  lieb_ag   Same Lieb net of Ag; halide p components (Cl, I -- series for
            halides absent from the structure are dropped) are drawn alongside
            Ag d_x2-y2. An example selection: adapt it to your structure.
  kagome    The kagome flat bands and Dirac points live in the V d manifold on
            the V kagome net, drawn as its symmetry-adapted parts.

Use plot_species_orbitals.py and plot_lm_panels.py (and plot_kagome_d.py) on
your own structures to choose series, then edit this table.

THE FRAME CAVEAT, which decides what is and is not resolvable per-lm.

VASP's lm decomposition is expressed in the GLOBAL CARTESIAN FRAME of the cell,
not in a local bond frame. An individual component is a physical statement only
if the structure's symmetry does not mix it with another one, and it is
bond-directed only when the bonds lie along the Cartesian axes (as in a square
CuO2 plane with a along x). Under a 3-fold rotation (hexagonal groups) d_x2-y2
mixes with d_xy and d_xz with d_yz, so only the pair sums are meaningful; d_z2
and p_z (z = slab normal) are meaningful in every layer group.
plot_lm_panels.py prints this check for the structure at hand.
"""

# Orbital selectors: "s", "p", "d", "f" mean the total for that l;
# anything else is a literal VASP lm name ("dx2", "px", "py", "dxy", ...).
# A tuple of names is summed.
#
# THE FOURTH FIELD PINS THE COLOUR SLOT, rather than letting it fall out of the
# position in this list. With index-derived colours, removing one series would
# repaint every series below it. Colour follows the series, not its rank, so
# figures stay comparable when the selection changes.
#
# LIST ORDER IS DRAW ORDER: the last entry lands on top, so broad manifolds go
# first and sharp frontier features last.
MOTIF_ORBITALS = {
    "cuprate": [
        ("Cu $d_{x^2-y^2}$", "Cu", ("dx2",), 0),
        ("O $p_x+p_y$", "O", ("px", "py"), 2),
    ],
    # d_xz and d_yz are drawn separately: a 4-fold makes their BZ-integrated
    # weights equal, but it maps k along x to k along y, and G-X samples only
    # x, so along the path they genuinely differ.
    "lieb_au": [
        (r"Au $d_{xz}$", "Au", ("dxz",), 0),
        (r"Au $d_{yz}$", "Au", ("dyz",), 7),
    ],
    "lieb_ag": [
        (r"Cl $p_x+p_y$", "Cl", ("px", "py"), 5),
        (r"I $p_z$", "I", ("pz",), 3),
        (r"Ag $d_{x^2-y^2}$", "Ag", ("dx2",), 0),
        (r"I $p_x+p_y$", "I", ("px", "py"), 1),
    ],
    # The symmetry-adapted parts of V d (see the frame caveat above).
    "kagome": [
        (r"V $d_{x^2-y^2}+d_{xy}$", "V", ("dx2", "dxy"), 1),
        (r"V $d_{xz}+d_{yz}$", "V", ("dxz", "dyz"), 2),
        (r"V $d_{z^2}$", "V", ("dz2",), 0),      # drawn last -> topmost layer
    ],
}

# Categorical slots, assigned in FIXED ORDER and never cycled.
#
# These are the first slots of a validated categorical theme, not a
# hand-picked set; slots 1-4 pass colour-vision checks (worst adjacent pair
# dE 9.1 protan / 22.9 normal).
#
# The aqua and yellow slots fall below 3:1 contrast against a white surface, so
# they require relief: every plot that uses them carries a legend, and no
# series is identified by colour alone.
#
# EIGHT SLOTS, from the same documented categorical theme in its own order.
# The colour-vision figures above are for slots 1-4; slots 5-8 are the theme's
# own continuation. The legend provides the secondary encoding the theme asks
# for when contrast is marginal.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                 "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


def orbitals_for(motif, species_present):
    """[(label, species, selector, colour_index)] for `motif`.

    Drops any series whose species is absent. Returns [] for an unknown motif
    rather than guessing, so a new motif gets a plain band plot instead of a
    silently wrong decomposition.
    """
    out = []
    for label, spec, sel, slot in MOTIF_ORBITALS.get(motif, []):
        want = (spec,) if isinstance(spec, str) else tuple(spec)
        keep = tuple(s for s in want if s in species_present)
        if keep:
            out.append((label, keep, sel, slot))
    return out
