"""Bands in a [-4, 4] eV window and their orbital constitutions.

    python scripts/dft/bands/analyze_bands.py --run_dir <band job dir>
    python scripts/dft/bands/analyze_bands.py --run_dir <dir> --window -4 4 --plot

Reads the non-SCF (line-mode) run written by write_inputs.py and answers, for
every band that enters the energy window: what is it made of?

WHAT "ORBITAL CONSTITUTION" MEANS HERE. VASP with LORBIT = 11 writes, for each
band n, k-point k and ion i, the projection of the wavefunction onto the
spherical harmonics inside that ion's PAW sphere: |<Y_lm^i | psi_nk>|^2. This
script sums those weights two ways, and reports both because they answer
different questions:

    by ELEMENT   Cu 62%, O 31%, ... -- which atoms the band lives on
    by ELEMENT+l Cu-d 58%, O-p 29%, ... -- and in which orbitals

Weights are averaged over the k-points of the path, so a number is "this band's
average character along G-X-M-G", not its character at one point. Per-k values
are kept in the JSON for anything that needs resolving in k.

THE WEIGHTS DO NOT SUM TO 1, and that is not a bug. Charge outside every PAW
sphere (in the vacuum, or in interstitial bonding regions) is projected onto
nothing. Each band's total projected weight is reported as `captured`, so a
band with `captured` = 0.62 is telling you 38% of it is not on any atom --
common and physically meaningful for a 2D slab. Percentages are given BOTH
raw and renormalised to the captured part; the raw ones are the honest
quantity, the renormalised ones are what people usually quote.

THE WINDOW IS RELATIVE TO E_F, taken from the SCF run (the non-SCF run's own
Fermi level is not meaningful at fixed charge density). A band is included if
ANY of its eigenvalues along the path falls inside the window.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

# Tick label size for the band panels.
TICK_LABELSIZE = 11

# VASP's l-decomposition order for LORBIT = 11.
LM_TO_L = {"s": "s", "py": "p", "pz": "p", "px": "p",
           "dxy": "d", "dyz": "d", "dz2": "d", "dxz": "d", "dx2": "d",
           "f_3": "f", "f_2": "f", "f_1": "f", "f0": "f",
           "f1": "f", "f2": "f", "f3": "f"}


def find_vasprun(run_dir):
    """vasprun.xml, else a gzipped copy (vasprun.xml.gz, or the
    vasprun.xml.relax{2,1}.gz names custodian gives a gzipped double
    relaxation).

    pymatgen reads the .gz transparently when handed the .gz name, but not
    when handed a path that does not exist, so resolve it here.
    """
    for name in ("vasprun.xml", "vasprun.xml.gz",
                 "vasprun.xml.relax2.gz", "vasprun.xml.relax1.gz"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            return p
    raise SystemExit(f"ERROR: no vasprun.xml(.gz) in {run_dir}\n"
                     f"  contents: {sorted(os.listdir(run_dir))[:12]} ...")


def load_run(run_dir):
    from pymatgen.io.vasp.outputs import Vasprun
    return Vasprun(find_vasprun(run_dir),
                   parse_projected_eigen=True, parse_potcar_file=False)


def fermi_from(scf_dir, band_vasprun):
    """E_F from the SCF run; fall back to the band run with a loud note.

    At fixed charge density (ICHARG = 11) the non-SCF run's Fermi level is not
    determined self-consistently, so using it silently would shift every
    reported energy.
    """
    if scf_dir:
        from pymatgen.io.vasp.outputs import Vasprun
        scf = Vasprun(find_vasprun(scf_dir),
                      parse_projected_eigen=False, parse_potcar_file=False)
        return float(scf.efermi), "SCF run"
    return float(band_vasprun.efermi), "BAND run (no --scf_dir given -- suspect)"


def band_window(eigenvalues, efermi, lo, hi):
    """Indices of bands with any eigenvalue in [efermi+lo, efermi+hi]."""
    keep = []
    for ib in range(eigenvalues.shape[1]):
        e = eigenvalues[:, ib] - efermi
        if np.any((e >= lo) & (e <= hi)):
            keep.append(ib)
    return keep


def constitutions(proj, structure, band_indices):
    """Per-band orbital weights.

    `proj` has shape (nk, nbands, nions, norbitals). Returns, per band, the
    k-averaged weight by element and by element+l, plus the captured total.
    """
    from pymatgen.io.vasp.outputs import Orbital
    orb_names = [o.name for o in Orbital][:proj.shape[3]]
    species = [s.specie.symbol for s in structure]
    out = {}
    for ib in band_indices:
        w = proj[:, ib, :, :]                      # (nk, nions, norb)
        wk = w.mean(axis=0)                        # k-averaged (nions, norb)
        by_el, by_el_l = defaultdict(float), defaultdict(float)
        for i, el in enumerate(species):
            for j, on in enumerate(orb_names):
                v = float(wk[i, j])
                by_el[el] += v
                by_el_l[f"{el}-{LM_TO_L.get(on, on)}"] += v
        captured = sum(by_el.values())
        out[ib] = {"captured": captured,
                   "by_element": dict(by_el),
                   "by_element_l": dict(by_el_l),
                   "per_k_captured": w.sum(axis=(1, 2)).tolist()}
    return out


def fmt_pct(d, captured, top, renorm):
    items = sorted(d.items(), key=lambda kv: -kv[1])[:top]
    denom = captured if (renorm and captured > 0) else 1.0
    return ", ".join(f"{k} {100 * v / denom:.1f}%" for k, v in items if v > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="the non-SCF band job directory")
    p.add_argument("--scf_dir", default=None,
                   help="the SCF job directory, for E_F (strongly recommended)")
    p.add_argument("--window", nargs=2, type=float, default=[-4.0, 4.0],
                   metavar=("LO", "HI"), help="eV relative to E_F (default -4 4)")
    p.add_argument("--top", type=int, default=6, help="orbitals listed per band")
    p.add_argument("--raw", action="store_true",
                   help="report raw weights instead of renormalising to the "
                        "captured fraction")
    p.add_argument("--plot", action="store_true", help="write a band-structure PNG")
    p.add_argument("--motif", default=None,
                   help="motif name, selecting which orbitals to draw "
                        "on the plot (see motif_orbitals.py). Without it "
                        "the bands are drawn with no decomposition.")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--dpi", type=int, default=600,
                   help="output resolution in dots per inch (default 600)")
    args = p.parse_args()

    lo, hi = args.window
    out_dir = args.out_dir or args.run_dir
    os.makedirs(out_dir, exist_ok=True)

    vr = load_run(args.run_dir)
    efermi, src = fermi_from(args.scf_dir, vr)
    structure = vr.final_structure

    spins = list(vr.eigenvalues.keys())
    if len(spins) > 1:
        print(f"NOTE: spin-polarised run ({len(spins)} spin channels); "
              f"each is reported separately.")

    report = {"run_dir": os.path.abspath(args.run_dir),
              "scf_dir": args.scf_dir, "efermi": efermi, "efermi_source": src,
              "window_eV": [lo, hi], "formula": structure.composition.reduced_formula,
              "n_sites": len(structure), "spins": {}}

    for spin in spins:
        eig = np.array(vr.eigenvalues[spin])[:, :, 0]        # (nk, nbands)
        proj = np.array(vr.projected_eigenvalues[spin])      # (nk, nb, nion, norb)
        keep = band_window(eig, efermi, lo, hi)
        cons = constitutions(proj, structure, keep)

        print(f"\n=== {structure.composition.reduced_formula}  spin {spin}  "
              f"E_F = {efermi:.4f} eV (from {src}) ===")
        print(f"{len(keep)} of {eig.shape[1]} bands enter [{lo:+g}, {hi:+g}] eV")
        # The window is only meaningful if bands actually exist across it. Too
        # few empty bands truncates the top silently, which would read as "no
        # states up there" rather than "not computed".
        top = float((eig - efermi).max())
        bot = float((eig - efermi).min())
        if top < hi:
            print(f"  !! WINDOW NOT COVERED: highest computed band reaches only "
                  f"{top:+.3f} eV, below the requested {hi:+g} eV.\n"
                  f"     Re-run the non-SCF step with a larger "
                  f"--nbands_factor; do not read the top of this window.")
        if bot > lo:
            print(f"  note: lowest band is {bot:+.3f} eV, above the requested "
                  f"{lo:+g} eV -- the window bottom is empty of computed states.")
        print()
        print(f"{'band':>5} {'Emin':>8} {'Emax':>8} {'capt':>6}  orbital constitution "
              f"({'renormalised' if not args.raw else 'raw'})")
        print("-" * 100)
        rows = []
        for ib in keep:
            e = eig[:, ib] - efermi
            c = cons[ib]
            line = fmt_pct(c["by_element_l"], c["captured"], args.top, not args.raw)
            print(f"{ib:>5} {e.min():>8.3f} {e.max():>8.3f} "
                  f"{c['captured']:>6.3f}  {line}")
            rows.append({"band": ib, "e_min": float(e.min()), "e_max": float(e.max()),
                         "captured": c["captured"],
                         "by_element": c["by_element"],
                         "by_element_l": c["by_element_l"]})
        report["spins"][str(spin)] = {"n_bands_total": int(eig.shape[1]),
                                      "bands_in_window": rows,
                                      "eigenvalues_rel_efermi": (eig - efermi).tolist()}

    out = os.path.join(out_dir, "orbital_constitutions.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {out}")

    if args.plot:
        # The BZ inset needs the path in the cell's own basis, which lives in
        # the make_structures.py manifest, not in the vasprun.
        kpts = None
        if args.motif:
            mp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "structures", "manifest_sym0.1.json")
            if os.path.exists(mp):
                with open(mp) as fh:
                    for e in json.load(fh)["structures"]:
                        if e["motif"] == args.motif:
                            kpts = e["kpath_points_used"]
            if kpts is None:
                print(f"  note: no k-path for motif {args.motif} in the "
                      f"manifest; drawing the bands without a BZ inset")
        make_plot(vr, efermi, lo, hi, structure, out_dir, motif=args.motif,
                  kpath_points=kpts, dpi=args.dpi)


def k_distance(vr):
    """Cumulative Cartesian path length (1/A) at each k-point of the run.

    Built from the k-points VASP actually used, so it stays correct even if the
    sampling differs from what was requested. Distances are measured in the
    reciprocal lattice of the run's own cell.
    """
    k = np.array(vr.actual_kpoints, float)
    B = vr.final_structure.lattice.reciprocal_lattice.matrix
    cart = k @ B
    step = np.linalg.norm(np.diff(cart, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def kpath_ticks(vr, kpath_points, x, tol=1e-6):
    """(tick positions in k-distance, labels) for the high-symmetry points.

    NOT taken from the vasprun: pymatgen's Vasprun has no
    `actual_kpoints_labels` for a Reciprocal-mode KPOINTS, so the labels
    written into the KPOINTS file do not survive the round trip. The path points are therefore
    matched back to the k-point list by coordinate.

    Matching walks FORWARD through the list, because Gamma appears twice (the
    path starts and ends there) and a naive nearest-match would put both ticks
    at index 0.
    """
    k = np.array(vr.actual_kpoints, float)
    pos, labels, start = [], [], 0
    for lab, f in kpath_points:
        f = np.asarray(f, float)[:3]
        if start >= len(k):
            break
        d = np.linalg.norm(k[start:] - f, axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol:
            i = start + j
            pos.append(float(x[i]))
            labels.append(lab)
            start = i + 1
    return pos, labels


def orbital_weight(proj, structure, species, selector, orb_names):
    """(nk, nbands) weight on `species` in `selector`.

    `selector` is "s"/"p"/"d"/"f" for an l-total, or a tuple of literal VASP lm
    names ("dx2", "px", ...). Summing lm components is frame-dependent for
    anything but a full l shell -- see motif_orbitals.py for which motifs that
    is safe for.
    """
    sites = [i for i, s in enumerate(structure) if s.specie.symbol in species]
    if not sites:
        return None
    if isinstance(selector, str):
        cols = [j for j, n in enumerate(orb_names)
                if LM_TO_L.get(n, n) == selector]
    else:
        cols = [j for j, n in enumerate(orb_names) if n in selector]
    if not cols:
        return None
    return proj[:, :, :, :][:, :, sites, :][:, :, :, cols].sum(axis=(2, 3))


def draw_bands(ax, vr, efermi, lo, hi, structure, motif=None, scale=22.0,
               legend=True, title=None, ylabel=True, quiet=False,
               kpath_points=None, series=None, color=None,
               tick_fontsize=None, label_fontsize=None, legend_fontsize=8,
               legend_markersize=None):
    """Draw the band structure with orbital character onto an existing axes.

    Separated from make_plot so the standalone per-motif figure and the
    combined multi-panel figure draw the SAME bands from the SAME code, rather
    than two implementations that drift apart.

    Bands are drawn thin and grey; each orbital series is overlaid as a
    scatter whose MARKER AREA is proportional to that orbital's projection on
    that (band, k) point. A fat marker therefore means "this state is mostly
    this orbital", and absence of markers means the state lives somewhere the
    PAW spheres do not capture -- not that it is featureless.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import motif_orbitals as mo
    from pymatgen.io.vasp.outputs import Orbital

    spins = list(vr.eigenvalues.keys())
    eig = np.array(vr.eigenvalues[spins[0]])[:, :, 0] - efermi
    nk, nb = eig.shape
    # X AXIS IS THE TRUE CUMULATIVE DISTANCE IN RECIPROCAL SPACE, not the
    # k-point index. Indexing draws every segment the same width, so on a
    # square lattice G-X and M-G come out equal when M-G is sqrt(2) times
    # longer -- the plot then misrepresents band velocities, which are
    # dE/dk and depend on that scale.
    x = k_distance(vr)

    proj = np.array(vr.projected_eigenvalues[spins[0]])
    orb_names = [o.name for o in Orbital][:proj.shape[3]]
    # `series` lets a caller pass its own decomposition (used by
    # plot_kagome_d.py for the per-lm panels); otherwise it comes from the
    # motif table.
    if series is None:
        present = {s.specie.symbol for s in structure}
        series = mo.orbitals_for(motif, present) if motif else []

    in_win = [ib for ib in range(nb)
              if np.any((eig[:, ib] >= lo) & (eig[:, ib] <= hi))]
    for ib in in_win:
        ax.plot(x, eig[:, ib], lw=0.7, color="#adb5bd", zorder=1)

    # Collect first, so marker AREA can be normalised against the largest
    # weight actually present. A fixed multiplier saturates on a structure
    # with a strong shallow d shell and vanishes on a weakly projected one.
    drawn = []
    for (label, spec, sel, slot) in series:
        w = orbital_weight(proj, structure, spec, sel, orb_names)
        if w is None:
            print(f"  note: no {label} projection available; series skipped")
            continue
        xs, ys, ss = [], [], []
        for ib in in_win:
            m = (eig[:, ib] >= lo) & (eig[:, ib] <= hi)
            xs.append(x[m]); ys.append(eig[m, ib]); ss.append(w[m, ib])
        if xs:
            drawn.append((slot, label, np.concatenate(xs), np.concatenate(ys),
                          np.concatenate(ss)))
    wmax = max((s.max() for *_, s in drawn), default=0.0)
    norm = (scale / wmax) if wmax > 0 else scale
    if wmax > 0 and not quiet:
        print(f"  plot: marker area normalised to the largest weight present "
              f"({wmax:.3f}); areas are comparable BETWEEN series, not absolute")
    # DRAW ORDER IS THE LIST ORDER, colour is the pinned slot -- independent,
    # so a series can go on top without changing its colour. Later in the list
    # = drawn on top.
    for i, (slot, label, xs, ys, ss) in enumerate(drawn):
        col = color or mo.SERIES_COLORS[slot % len(mo.SERIES_COLORS)]
        ax.scatter(xs, ys, s=ss * norm, color=col, alpha=0.60,
                   edgecolors="none", zorder=2 + i, label=label)

    ax.axhline(0.0, ls="--", lw=0.8, color="#52514e")
    ax.set_ylim(lo, hi)
    ax.set_xlim(float(x[0]), float(x[-1]))
    tick_fs = TICK_LABELSIZE if tick_fontsize is None else tick_fontsize
    label_fs = tick_fs if label_fontsize is None else label_fontsize
    if ylabel:
        ax.set_ylabel(r"$E - E_F$ (eV)", fontsize=label_fs)
    if title is not None:
        ax.set_title(title)

    # Ticks sit at the k-DISTANCE of each high-symmetry point, so the spacing
    # between them IS the real segment length. The labels come from the path we
    # asked for, matched back by coordinate -- the vasprun does not carry them.
    if kpath_points:
        pos, labs = kpath_ticks(vr, kpath_points, x)
        if pos:
            ax.set_xticks(pos)
            # \mathbf, not fontweight: a weight set on the Text object does
            # not reach inside mathtext.
            ax.set_xticklabels([r"$\mathbf{\Gamma}$"
                                if l.upper() in ("G", "GAMMA")
                                else l for l in labs],
                               fontweight="bold")
            for t in pos[1:-1]:
                ax.axvline(t, lw=0.6, color="#ced4da", zorder=0)
        elif not quiet:
            print("  note: could not match the k-path to the run's k-points; "
                  "the x axis is left as bare k-distance")
    else:
        ax.set_xlabel(r"$k$ ($\mathrm{\AA}^{-1}$)", fontsize=label_fs * 0.8)
    ax.tick_params(colors="#52514e", labelsize=tick_fs)
    # Bold tick labels on BOTH axes. The x labels are set explicitly above so
    # they keep the weight; the y labels come from an auto-locator, and
    # matplotlib REGENERATES those at draw time, discarding any weight set on
    # the Text objects. So pin the y ticks to their current values first, then
    # label them -- otherwise only the x axis comes out bold.
    yt = [t for t in ax.get_yticks() if lo <= t <= hi]
    if yt:
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{t:g}" for t in yt], fontweight="bold")
    for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lbl.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_color("#898781")
    if series and legend:
        # PROXY HANDLES, not the scatter collections. A scatter legend takes
        # its marker size from the collection's own `sizes`, and these
        # collections carry a DIFFERENT size per point, which would give every
        # series a different legend size however markerscale is set.
        # Fixed-size Line2D proxies make all entries identical, and use the
        # same size as the species legends in plot_crystal.
        from matplotlib.lines import Line2D
        import plot_crystal as _pc
        handles = [Line2D([], [], marker="o", linestyle="none",
                          markerfacecolor=mo.SERIES_COLORS[
                              slot % len(mo.SERIES_COLORS)],
                          markeredgecolor="none",
                          markersize=(_pc.LEGEND_MARKERSIZE
                                      if legend_markersize is None
                                      else legend_markersize),
                          label=label)
                   for slot, label, *_ in drawn]
        leg = ax.legend(handles=handles, loc="upper right", frameon=True,
                        fontsize=legend_fontsize, framealpha=0.9,
                        borderpad=0.4, handletextpad=0.5, labelspacing=0.45)
        leg.set_zorder(20)
    return ax


def add_bz_inset(ax, structure, kpath_points, loc=(0.015, 0.63, 0.30, 0.34),
                 label_fontsize=7):
    """Brillouin zone + path, inset into a band panel.

    Placed top-left because the legend sits top-right and the bands themselves
    are densest in the middle of the window.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plot_bz
    sub = ax.inset_axes(loc)
    plot_bz.draw(sub, structure.lattice.matrix,
                 [(lab, f[:2]) for lab, f in kpath_points],
                 fontsize=label_fontsize)
    # An inset must READ as an inset. Left transparent, the band lines run
    # straight through the zone and the two graphics fight each other; a near
    # opaque surface and a hairline frame separate them.
    sub.patch.set_facecolor("#fcfcfb")
    sub.patch.set_alpha(0.93)
    sub.set_zorder(30)
    for s in sub.spines.values():
        s.set_visible(True)
        s.set_color("#ced4da")
        s.set_linewidth(0.6)
    return sub


def make_plot(vr, efermi, lo, hi, structure, out_dir, motif=None, scale=22.0,
              kpath_points=None, dpi=600):
    """Standalone per-motif band figure (bands + orbital character + BZ inset)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    draw_bands(ax, vr, efermi, lo, hi, structure, motif=motif, scale=scale,
               kpath_points=kpath_points,
               title=structure.composition.reduced_formula
                     + (f"  ({motif})" if motif else ""))
    if kpath_points:
        add_bz_inset(ax, structure, kpath_points)
    fig.tight_layout()
    path = os.path.join(out_dir, "bands.png")
    fig.savefig(path, dpi=dpi)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
