"""lm-resolved band character, one panel per component -- and a check that the
components are meaningful before it draws them.

    # a metal's d into all five, a ligand's p into px/py/pz
    python scripts/dft/bands/plot_lm_panels.py --motif <motif> \\
        --lm <El>:d <El2>:p

    python scripts/dft/bands/plot_lm_panels.py --motif kagome --lm V:d

Writes results/<motif>/lm_panels.png plus a weight table.

*** IT VERIFIES THE FRAME FIRST, AND SAYS SO ***

VASP's lm projections are expressed in the cell's GLOBAL Cartesian frame. An
individual component is only a physical statement if the structure's own
symmetry does not mix it with another. This script therefore takes the layer
group of the as-run cell, converts every operation to Cartesian, and checks
whether any of them mixes x with y. Two outcomes, both reported in the figure:

  NO MIXING -- every component is separately well defined (e.g. a
      rectangular group whose operations E, C2z, sigma_x, sigma_y are all
      diagonal in Cartesian); px != py is then physics, not an artefact.

  MIXING -- the mixed pairs are forced equal and their split carries no
      information. A 4-fold or a diagonal mirror forces p_x/p_y and
      d_xz/d_yz; a 3-fold (hexagonal groups) additionally forces
      d_x2-y2/d_xy, so only the pair sums mean anything there.

z is the slab normal and is never mixed into x or y by a layer-group
operation, so pz and dz2 are meaningful in either case.
"""
import argparse
import json
import os

import bands_settings
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BLUE = "#2a78d6"
# VASP lm names per subshell, in the order they are drawn (readable order,
# not the PROCAR column order).
COMPONENTS = {
    "s": [("s", r"$s$")],
    "p": [("px", r"$p_x$"), ("py", r"$p_y$"), ("pz", r"$p_z$")],
    "d": [("dx2", r"$d_{x^2-y^2}$"), ("dxy", r"$d_{xy}$"), ("dz2", r"$d_{z^2}$"),
          ("dxz", r"$d_{xz}$"), ("dyz", r"$d_{yz}$")],
}
# Which pairs an x<->y symmetry actually forces to be equal.
#
# Under x->y (a 45-degree mirror) or x->y,y->-x (a 4-fold), x^2-y^2 ->
# -(x^2-y^2) and xy -> -xy, i.e. each maps to MINUS ITSELF, so d_x2-y2 and d_xy
# stay separately meaningful even in p4mm; only pairs that map into ONE ANOTHER
# are forced equal. A 3-fold, however, mixes d_x2-y2 with d_xy as well (handled
# in main via frame_check's has_3fold).
XY_FORCED_PAIRS = [("px", "py"), ("dxz", "dyz")]
# Pairs worth comparing but never symmetry-forced; reported for context.
XY_FREE_PAIRS = [("dx2", "dxy")]
# Below this share of the total, a pair's difference is not interpretable: a
# sizeable relative gap on a ~1% weight is a fraction of a percent in absolute
# terms, i.e. noise.
WEIGHT_FLOOR = 0.04


def frame_check(structure, symprec=1e-5):
    """(mixes_xy, layer group symbol, has_3fold). Does any operation send x
    into y, and is there a 3- or 6-fold rotation about z?"""
    import spglib
    L = structure.lattice.matrix
    cell = (L, structure.frac_coords, [s.specie.Z for s in structure])
    ds = spglib.get_layergroup(cell, aperiodic_dir=2, symprec=symprec)
    try:
        R, intl = np.array(ds.rotations), str(ds.international)
    except AttributeError:
        R, intl = np.array(ds["rotations"]), str(ds["international"])
    mixes, c3 = False, False
    I3 = np.eye(3, dtype=int)
    for r in R:
        Rc = L.T @ r @ np.linalg.inv(L.T)
        if abs(Rc[0, 1]) > 1e-6 or abs(Rc[1, 0]) > 1e-6:
            mixes = True
        ri = np.rint(r).astype(int)
        if np.array_equal(np.linalg.matrix_power(ri, 3), I3) and not np.array_equal(ri, I3):
            c3 = True
    return mixes, intl, c3


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motif", required=True)
    p.add_argument("--lm", nargs="+", required=True, metavar="EL:l",
                   help="e.g. <El>:d <El2>:p -- one row per entry")
    p.add_argument("--symprec", type=float, default=0.1)
    p.add_argument("--bands_root",
                   default=bands_settings.BANDS_ROOT)
    p.add_argument("--window", nargs=2, type=float, default=[-4.0, 4.0],
                   metavar=("LO", "HI"))
    p.add_argument("--scale", type=float, default=26.0)
    p.add_argument("--out", default=None)
    p.add_argument("--dpi", type=int, default=600)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pymatgen.io.vasp.outputs import Orbital
    import analyze_bands as ab

    rows = []
    for spec in args.lm:
        if ":" not in spec:
            raise SystemExit(f"--lm wants EL:l, got {spec!r}")
        el, l = spec.split(":", 1)
        if l not in COMPONENTS:
            raise SystemExit(f"unknown subshell {l!r}; have {sorted(COMPONENTS)}")
        rows.append((el, l))

    with open(os.path.join(HERE, "structures",
                           f"manifest_sym{args.symprec:g}.json")) as fh:
        entry = next(e for e in json.load(fh)["structures"]
                     if e["motif"] == args.motif)

    bdir = os.path.join(args.bands_root, args.motif, "bands")
    sdir = os.path.join(args.bands_root, args.motif, "scf")
    vr = ab.load_run(bdir)
    efermi, src = ab.fermi_from(sdir, vr)
    st = vr.final_structure
    lo, hi = args.window
    kpts = entry["kpath_points_used"]

    mixes, lg, c3 = frame_check(st)
    present = {s.specie.symbol for s in st}
    rows = [(el, l) for el, l in rows if el in present]
    if not rows:
        raise SystemExit(f"none of the requested species are in "
                         f"{st.composition.reduced_formula} ({sorted(present)})")

    out = args.out or os.path.join(HERE, "results", args.motif, "lm_panels.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    ncol = max(len(COMPONENTS[l]) for _, l in rows)
    nrow = len(rows)
    fig = plt.figure(figsize=(3.05 * ncol + 0.5, 2.75 * nrow + 1.15))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.40, wspace=0.16,
                          left=0.06, right=0.99, top=0.885, bottom=0.075)

    for r, (el, l) in enumerate(rows):
        for c, (lm, pretty) in enumerate(COMPONENTS[l]):
            ax = fig.add_subplot(gs[r, c])
            title = f"{el} {pretty}"
            ab.draw_bands(ax, vr, efermi, lo, hi, st,
                          series=[(title, (el,), (lm,), 0)],
                          color=BLUE, scale=args.scale, legend=False,
                          ylabel=(c == 0), quiet=True, kpath_points=kpts,
                          title=None)
            ax.set_title(title, fontsize=9)

    # Under a 4-fold or a diagonal mirror d_x2-y2 and d_xy each map to MINUS
    # THEMSELVES, so both survive as separate quantities; a 3-fold mixes them.
    warn = ("" if not mixes else
            "   CAUTION: symmetry maps x into y here, so p_x/p_y and "
            "d_xz/d_yz are equal by symmetry (do not read their split). "
            + ("A 3-fold also mixes d_x2-y2 with d_xy: read only their sum."
               if c3 else "d_x2-y2 vs d_xy IS still meaningful."))
    fig.suptitle(f"{st.composition.reduced_formula} ({args.motif}), layer group "
                 f"{lg} -- lm-resolved character.   $E_F$ from the {src}.   "
                 f"path {entry['kpath']}\n"
                 + ("No symmetry operation mixes x and y in this cell, so every "
                    "component below is separately well defined."
                    if not mixes else warn),
                 fontsize=10, y=0.975)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"wrote {out}")
    print(f"\nframe check: layer group {lg}; mixes x and y: "
          f"{'YES -- see the warning' if mixes else 'no'}")

    # ---- weights, and the equality test for any xy-mixed pair ----
    spin = list(vr.eigenvalues.keys())[0]
    eig = np.array(vr.eigenvalues[spin])[:, :, 0] - efermi
    proj = np.array(vr.projected_eigenvalues[spin])
    names = [o.name for o in Orbital][:proj.shape[3]]
    inwin = np.any((eig >= lo) & (eig <= hi), axis=0)

    vals, total = {}, 0.0
    for el, l in rows:
        for lm, _ in COMPONENTS[l]:
            w = ab.orbital_weight(proj, st, (el,), (lm,), names)
            v = 0.0 if w is None else float(w[:, inwin].sum())
            vals[(el, lm)] = v
            total += v
    print(f"\nShare of the projected weight inside [{lo:+g}, {hi:+g}] eV "
          f"(these panels only):")
    for el, l in rows:
        parts = "  ".join(f"{lm}:{100 * vals[(el, lm)] / total:5.1f}%"
                          for lm, _ in COMPONENTS[l])
        row = sum(vals[(el, lm)] for lm, _ in COMPONENTS[l])
        print(f"   {el:<3} {l}   {parts}   (row {100 * row / total:.1f}%)")

    # The two ways a pair can come out equal are NOT the same thing, and
    # conflating them would mis-advise whoever reads this:
    #   symmetry mixes x,y  -> equality is FORCED, the split is meaningless
    #   symmetry does not   -> a difference is ALLOWED, so near-equality is a
    #                          statement about the structure (e.g. a cell close
    #                          to square), not about the basis
    print("\nequality test on the x/y-related pairs:")
    forced_pairs = XY_FORCED_PAIRS + (XY_FREE_PAIRS if c3 else [])
    free_pairs = [] if c3 else XY_FREE_PAIRS
    for pairs, forced in ((forced_pairs, True), (free_pairs, False)):
        for a, b in pairs:
            for el, l in rows:
                got = [lm for lm, _ in COMPONENTS[l]]
                if a not in got or b not in got:
                    continue
                va, vb = vals[(el, a)], vals[(el, b)]
                if va + vb <= 0:
                    continue
                share = (va + vb) / total
                rel = abs(va - vb) / (va + vb)
                if share < WEIGHT_FLOOR:
                    verdict = (f"combined weight only {100*share:.1f}% -- too "
                               f"small to interpret either way")
                elif forced and mixes:
                    # Symmetry settles this; the measured gap is numerical.
                    verdict = ("symmetry maps these into each other, so they "
                               "ARE equal; the gap is numerical")
                elif rel < 0.02:
                    verdict = ("near-equal although symmetry allows a "
                               "difference -- real but too small to plot apart")
                else:
                    verdict = "clearly different -- a genuine anisotropy"
                print(f"   {el} {a} vs {b}: {100*va/total:5.1f}% vs "
                      f"{100*vb/total:5.1f}%  ({rel*100:.1f}% apart; {verdict})")
    if mixes and not c3:
        print("   note: d_x2-y2 vs d_xy is NOT forced equal here -- each "
              "maps to minus itself\n         under a 4-fold or a 45-degree "
              "mirror, so both are separately meaningful.")
    elif c3:
        print("   note: a 3-fold mixes d_x2-y2 with d_xy (and d_xz with d_yz); "
              "only the pair sums are meaningful.")


if __name__ == "__main__":
    main()
