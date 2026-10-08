"""Per-species, per-l band character -- the diagnostic for choosing what to put
in the combined figure.

    # every species of a structure, s / p / d each, over a wide window
    python scripts/dft/bands/plot_species_orbitals.py --motif <motif> --species <El1> <El2> <El3> \
        --bands_root "$BANDS_ROOT" --window -10 4 \
        --out scripts/dft/bands/results/<motif>/species_orbitals_-10to4.png

    # any motif, any species, any subshells
    python scripts/dft/bands/plot_species_orbitals.py --motif cuprate \\
        --species Cu O --ls s p d

Writes results/<motif>/species_orbitals.png plus a printed weight table, so
the choice is not made by eye alone.

ONE SERIES PER PANEL (small multiples), so nothing has to be distinguished by
hue and a nine-panel grid needs no legend at all. Each panel's title is its
identity.

WHY l-TOTALS AND NOT lm COMPONENTS. Summing a whole subshell is invariant
under any rotation, so an l-total is a basis-independent statement about the
band. Individual lm components are expressed in the cell's global Cartesian
frame and are only meaningful when the local environment happens to align with
it -- see the discussion in plot_kagome_d.py, where the three V sites are
rotated relative to each other and the individual components are therefore
arbitrary. If you need lm resolution for a specific site, check that alignment
first.

THE d PANELS OF A HALIDE ARE EXPECTED TO BE NEARLY EMPTY. Halides have no
occupied valence d electrons; any weight there is the small d-projected tail of the PAW
sphere, not a chemically meaningful d population. They are drawn anyway,
because "this is empty" is the answer to "should I plot it".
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
SUBSHELL_LABEL = {"s": "s", "p": "p", "d": "d", "f": "f"}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motif", required=True)
    p.add_argument("--species", nargs="+", required=True,
                   help="element symbols, one row of panels each")
    p.add_argument("--ls", nargs="+", default=["s", "p", "d"],
                   help="subshells, one column each (default s p d)")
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

    present = {s.specie.symbol for s in st}
    species = [s for s in args.species if s in present]
    missing = [s for s in args.species if s not in present]
    for m in missing:
        print(f"note: {m} is not in {st.composition.reduced_formula}; skipped")
    if not species:
        raise SystemExit(f"none of {args.species} are in this structure "
                         f"({sorted(present)})")

    out = args.out or os.path.join(HERE, "results", args.motif,
                                   "species_orbitals.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    nr, nc = len(species), len(args.ls)
    fig = plt.figure(figsize=(3.05 * nc + 0.6, 2.75 * nr + 0.9))
    gs = fig.add_gridspec(nr, nc, hspace=0.40, wspace=0.16,
                          left=0.07, right=0.99, top=0.90, bottom=0.08)

    for r, sp in enumerate(species):
        for c, l in enumerate(args.ls):
            ax = fig.add_subplot(gs[r, c])
            title = f"{sp} ${SUBSHELL_LABEL.get(l, l)}$"
            ab.draw_bands(ax, vr, efermi, lo, hi, st,
                          series=[(title, (sp,), l, 0)],
                          color=BLUE, scale=args.scale, legend=False,
                          ylabel=(c == 0), quiet=True, kpath_points=kpts,
                          title=None)
            ax.set_title(title, fontsize=9)

    fig.suptitle(f"{st.composition.reduced_formula} ({args.motif}) -- band "
                 f"character by species and subshell.   $E_F$ from the {src}."
                 f"   path {entry['kpath']}", fontsize=10.5, y=0.972)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"wrote {out}")

    # ---- the numbers behind the panels ----
    spin = list(vr.eigenvalues.keys())[0]
    eig = np.array(vr.eigenvalues[spin])[:, :, 0] - efermi
    proj = np.array(vr.projected_eigenvalues[spin])
    names = [o.name for o in Orbital][:proj.shape[3]]
    inwin = np.any((eig >= lo) & (eig <= hi), axis=0)

    grid, total = {}, 0.0
    for sp in species:
        for l in args.ls:
            w = ab.orbital_weight(proj, st, (sp,), l, names)
            v = 0.0 if w is None else float(w[:, inwin].sum())
            grid[(sp, l)] = v
            total += v
    print(f"\nShare of the projected weight inside [{lo:+g}, {hi:+g}] eV "
          f"(of these {nr * nc} panels only):")
    header = f"   {'':<6}" + "".join(f"{l:>9}" for l in args.ls) + f"{'row':>9}"
    print(header)
    print("   " + "-" * (len(header) - 3))
    for sp in species:
        row = sum(grid[(sp, l)] for l in args.ls)
        cells = "".join(f"{100 * grid[(sp, l)] / total:>8.1f}%" for l in args.ls)
        print(f"   {sp:<6}{cells}{100 * row / total:>8.1f}%")
    col = "".join(f"{100 * sum(grid[(sp, l)] for sp in species) / total:>8.1f}%"
                  for l in args.ls)
    print(f"   {'col':<6}{col}{100.0:>8.1f}%")
    # Only say this when a halide is actually among the species.
    halides = [sp for sp in species if sp in ("F", "Cl", "Br", "I", "At")]
    if halides and "d" in args.ls:
        print(f"\nA near-zero d panel for {', '.join(halides)} is expected -- "
              f"these have no occupied\nd electrons; that weight is the "
              f"PAW-sphere tail, not a d population.")


if __name__ == "__main__":
    main()
