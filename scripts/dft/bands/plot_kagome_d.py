"""Resolve the kagome V d manifold into its five lm components -- a diagnostic
figure for deciding which of them belongs in the combined figure.

    python scripts/dft/bands/plot_kagome_d.py --bands_root "$BANDS_ROOT"
    python scripts/dft/bands/plot_kagome_d.py --window -10 4 --out scripts/dft/bands/results/kagome/d_orbitals_-10to4.png

Writes results/kagome/d_orbitals.png (or --out) and prints the share of each
component in the window.

SMALL MULTIPLES, NOT FIVE COLOURS ON ONE AXES. Each panel carries ONE series,
so nothing has to be told apart by hue, and "where does this orbital sit" is
read by scanning panels rather than by untangling five overlapping scatters.

*** READ THE FRAME CAVEAT BEFORE CHOOSING FROM THE TOP ROW ***

VASP's lm decomposition is expressed in the GLOBAL CARTESIAN frame of the cell,
not in each V atom's local frame. That makes the five components UNEQUALLY
trustworthy:

  z IS physically meaningful -- it is the slab normal, shared by all three V
  sites. So d_z2 is a genuine, basis-independent quantity.

  x and y ARE NOT. The three V sites of a kagome net are related by the
  3-fold rotation about z, and that rotation MIXES d_x2-y2 with d_xy, and d_xz with d_yz. Summed over the three
  sites, the individual members of each pair are therefore basis-dependent:
  how the weight splits between d_x2-y2 and d_xy depends on where the cell
  axes happen to point, not on the physics. The SUMS are invariant.

  Each V site also has its own in-plane orientation, so no single global
  frame is the local frame of all three sites.

CONSEQUENCE FOR THE CHOICE. The bottom row shows the three SYMMETRY-ADAPTED
combinations, which are the ones safe to put in a published figure:

    d_z2                    invariant under the 3-fold
    d_xz + d_yz             invariant as a pair (the out-of-plane doublet)
    d_x2-y2 + d_xy          invariant as a pair (the in-plane doublet)

Pick from the BOTTOM row for the combined figure. The top row is for seeing
what is inside each doublet, not for quoting.
"""
import argparse
import json
import os

import bands_settings
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# (panel title, VASP lm names summed in that panel)
INDIVIDUAL = [
    (r"V $d_{x^2-y^2}$", ("dx2",)),
    (r"V $d_{xy}$", ("dxy",)),
    (r"V $d_{z^2}$", ("dz2",)),
    (r"V $d_{xz}$", ("dxz",)),
    (r"V $d_{yz}$", ("dyz",)),
]
ADAPTED = [
    (r"V $d_{z^2}$" "\n" r"(invariant)", ("dz2",)),
    (r"V $d_{xz}+d_{yz}$" "\n" r"(out-of-plane doublet)", ("dxz", "dyz")),
    (r"V $d_{x^2-y^2}+d_{xy}$" "\n" r"(in-plane doublet)", ("dx2", "dxy")),
]
BLUE = "#2a78d6"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motif", default="kagome")
    p.add_argument("--element", default="V")
    p.add_argument("--symprec", type=float, default=0.1)
    p.add_argument("--bands_root",
                   default=bands_settings.BANDS_ROOT)
    p.add_argument("--window", nargs=2, type=float, default=[-4.0, 4.0],
                   metavar=("LO", "HI"))
    p.add_argument("--scale", type=float, default=26.0,
                   help="marker area for the projections")
    p.add_argument("--out", default=None)
    p.add_argument("--dpi", type=int, default=600)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import analyze_bands as ab

    man_path = os.path.join(HERE, "structures", f"manifest_sym{args.symprec:g}.json")
    with open(man_path) as fh:
        entry = next(e for e in json.load(fh)["structures"]
                     if e["motif"] == args.motif)

    bdir = os.path.join(args.bands_root, args.motif, "bands")
    sdir = os.path.join(args.bands_root, args.motif, "scf")
    vr = ab.load_run(bdir)
    efermi, src = ab.fermi_from(sdir, vr)
    st = vr.final_structure
    lo, hi = args.window
    kpts = entry["kpath_points_used"]

    out = args.out or os.path.join(HERE, "results", args.motif, "d_orbitals.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig = plt.figure(figsize=(15.0, 7.4))
    gs = fig.add_gridspec(2, 5, hspace=0.42, wspace=0.16,
                          left=0.045, right=0.99, top=0.90, bottom=0.07)

    def panel(ax, title, lms, first):
        # One series per panel -> no legend, so the title carries the identity.
        ab.draw_bands(ax, vr, efermi, lo, hi, st,
                      series=[(title, (args.element,), tuple(lms), 0)],
                      color=BLUE, scale=args.scale, legend=False,
                      ylabel=first, quiet=True, kpath_points=kpts,
                      title=None)
        ax.set_title(title, fontsize=9)

    for c, (title, lms) in enumerate(INDIVIDUAL):
        panel(fig.add_subplot(gs[0, c]), title, lms, c == 0)
    for c, (title, lms) in enumerate(ADAPTED):
        panel(fig.add_subplot(gs[1, c]), title, lms, c == 0)
    # Total d, for scale, and the leftover cell gets the caveat in text.
    panel(fig.add_subplot(gs[1, 3]), r"V $d$ (total)",
          ("dxy", "dyz", "dz2", "dxz", "dx2"), False)

    note = fig.add_subplot(gs[1, 4])
    note.axis("off")
    note.text(0.0, 0.98,
              "TOP ROW: individual lm components,\n"
              "in the cell's GLOBAL Cartesian frame.\n\n"
              "The three V sites are related by the\n"
              "3-fold rotation about z, which MIXES\n"
              "$d_{x^2-y^2}$ with $d_{xy}$ and $d_{xz}$ with $d_{yz}$.\n"
              "How weight splits within either pair\n"
              "depends on where the cell axes point,\n"
              "not on the physics.\n\n"
              "BOTTOM ROW: the symmetry-adapted\n"
              "combinations, which are invariant.\n"
              "CHOOSE FROM THESE for the combined\n"
              "figure. $d_{z^2}$ is safe on its own\n"
              "because z is the slab normal.",
              va="top", ha="left", fontsize=8, color="#0b0b0b",
              transform=note.transAxes)

    fig.suptitle(f"{st.composition.reduced_formula} ({args.motif}) -- V $d$ "
                 f"manifold resolved by lm.   "
                 f"$E_F$ from the {src}.   path {entry['kpath']}",
                 fontsize=10.5, y=0.975)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"wrote {out}")

    # A number per component, so the choice is not made by eye alone.
    import numpy as np
    from pymatgen.io.vasp.outputs import Orbital
    spin = list(vr.eigenvalues.keys())[0]
    eig = np.array(vr.eigenvalues[spin])[:, :, 0] - efermi
    proj = np.array(vr.projected_eigenvalues[spin])
    names = [o.name for o in Orbital][:proj.shape[3]]
    inwin = np.any((eig >= lo) & (eig <= hi), axis=0)
    print(f"\nWeight inside [{lo:+g}, {hi:+g}] eV, summed over the three "
          f"{args.element} sites and the bands in the window:")
    tot = 0.0
    vals = {}
    for label, lms in INDIVIDUAL:
        w = ab.orbital_weight(proj, st, (args.element,), tuple(lms), names)
        v = float(w[:, inwin].sum())
        vals[lms[0]] = v
        tot += v
    for label, lms in INDIVIDUAL:
        v = vals[lms[0]]
        print(f"   {label:<22} {100 * v / tot:5.1f}%")
    print("   -- symmetry-adapted --")
    print(f"   d_z2                   {100 * vals['dz2'] / tot:5.1f}%")
    print(f"   d_xz + d_yz            "
          f"{100 * (vals['dxz'] + vals['dyz']) / tot:5.1f}%")
    print(f"   d_x2-y2 + d_xy         "
          f"{100 * (vals['dx2'] + vals['dxy']) / tot:5.1f}%")


if __name__ == "__main__":
    main()
