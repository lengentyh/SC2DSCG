"""Build the SYMMETRIZED input structures for the band-structure runs.

    python scripts/dft/bands/make_structures.py \
        --targets <dft_label>:<formula>:<motif> [<dft_label>:<formula>:<motif> ...]
    python scripts/dft/bands/make_structures.py --targets ... --symprec 0.01
    python scripts/dft/bands/make_structures.py --targets ... --conventional

Each target picks one DFT survivor: <dft_label> names the post-DFT file
eval/data/dft_results_<dft_label>_monolayer_dedup_symm_cn.json.gz (the end of
eval/run_post_dft.sh), <formula> is the record's formula_pretty, and <motif>
names the run directory and selects the orbital series (motif_orbitals.py:
cuprate, lieb_au, lieb_ag, kagome; any other name gives plain bands). The
script snaps each relaxed structure onto the ideal positions of its detected
layer group, reduces it to the primitive cell, and writes POSCAR + CIF + a
manifest (structures/manifest_sym<symprec>.json) recording exactly what was
done. Runs no DFT.

WHY SYMMETRIZE AT ALL. A relaxed geometry obeys its layer group only to within
a tolerance. Feeding an almost-symmetric cell to a band calculation gives
almost-degenerate bands, which makes orbital character at high-symmetry points
ambiguous to read. Snapping to the ideal positions removes that ambiguity.

SYMPREC IS A SCIENTIFIC CHOICE, NOT A DETAIL. A structure whose symmetry
changed during relaxation can be assigned different layer groups at different
tolerances. The default, 0.1 A, matches every other post-DFT stage, so the
symmetrized structure carries the layer group the screening reported for it.
The script refuses to trust a snapped cell that does not reproduce the
detected layer group.

PRIMITIVE BY DEFAULT. spglib's standardized cell for a CENTRED group is the
conventional one, with twice the sites. Running that would fold every band in
two for no physical gain, so the cell is reduced to primitive unless
--conventional is given.

K-PATH. Chosen from the layer group (kpath_2d.py): G-X-M-G for square,
G-K-M-G for hexagonal lattices, and the standard paths otherwise. For a centred
cell reduced to primitive, the labels are converted into the primitive basis.
--path_override MOTIF=NAME forces a named path on the as-run cell.

ENVIRONMENT. CIF_ROOT, if set, is the default of --dft_cifs_root (where the
<survivor>_symmetrized.cif copies go; otherwise runs/dft_cifs).
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np
import spglib

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/dft/bands
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from pymatgen.core import Structure  # noqa: E402
import kpath_2d  # noqa: E402

STAGE = "_monolayer_dedup_symm_cn"

# Default k-path overrides per motif (none); see --path_override.
PATH_OVERRIDES = {}


def _f(ds, name):
    try:
        return getattr(ds, name)
    except AttributeError:
        return ds[name]


def layergroup(struct, symprec):
    cell = (struct.lattice.matrix, struct.frac_coords,
            [s.specie.Z for s in struct])
    return spglib.get_layergroup(cell, aperiodic_dir=2, symprec=symprec)


def residual(struct, symprec):
    """Worst cartesian mismatch (A) of the group detected at `symprec`.

    Applies every operation to every atom and measures the distance to the
    nearest atom of the same species, with the minimum image taken in a,b
    only -- c is the vacuum direction and is not periodic.
    """
    ds = layergroup(struct, symprec)
    R, T = np.array(_f(ds, "rotations")), np.array(_f(ds, "translations"))
    X = struct.frac_coords
    Z = np.array([s.specie.Z for s in struct])
    L = struct.lattice.matrix
    worst = 0.0
    for r, t in zip(R, T):
        Y = X @ r.T + t
        for i, y in enumerate(Y):
            d = X[Z == Z[i]] - y
            d[:, :2] -= np.round(d[:, :2])
            worst = max(worst, float(np.min(np.linalg.norm(d @ L, axis=1))))
    return worst


def symmetrize(struct, symprec):
    """Ideal-position cell of the layer group detected at `symprec`."""
    ds = layergroup(struct, symprec)
    return Structure(np.array(_f(ds, "std_lattice")), list(_f(ds, "std_types")),
                     np.array(_f(ds, "std_positions")), coords_are_cartesian=False)


def to_primitive(struct, symprec):
    """Primitive cell, with the vacuum axis preserved as the third vector.

    spglib's find_primitive works on the 3D cell; with ~25 A of vacuum the
    only centring it can find is in-plane, which is exactly what we want to
    remove. Returns the input unchanged if it is already primitive.
    """
    cell = (struct.lattice.matrix, struct.frac_coords,
            [s.specie.Z for s in struct])
    out = spglib.find_primitive(cell, symprec=symprec)
    if out is None:
        return struct, False
    lat, pos, typ = out
    if len(pos) == len(struct):
        return struct, False
    return Structure(np.array(lat), list(typ), np.array(pos),
                     coords_are_cartesian=False), True


def load_target(label, formula):
    path = os.path.join(REPO, "eval", "data", f"dft_results_{label}{STAGE}.json.gz")
    with gzip.open(path, "rt") as fh:
        recs = json.load(fh)["results"]
    hits = [r for r in recs if r.get("formula_pretty") == formula]
    if not hits:
        raise SystemExit(f"ERROR: {label} has no survivor with formula {formula}. "
                         f"Present: {sorted({r.get('formula_pretty') for r in recs})}")
    if len(hits) > 1:
        # Never guess which of two same-composition polymorphs was meant.
        raise SystemExit(
            f"ERROR: {label} has {len(hits)} survivors with formula {formula} "
            f"({[h['job_name'] for h in hits]}). Disambiguate before running.")
    return hits[0], os.path.relpath(path, REPO)


def export_to_dft_cifs(entry, struct, cif_root):
    """Write the symmetrized cell beside its survivor CIF as <stem>_symmetrized.cif.

    The name is taken from the post-DFT exporter's own manifest, matched by
    uuid, so the symmetrized file sits next to the relaxed one it came from and
    carries the same index and formula:

        <tag>_<idx>_<formula>_relaxed.cif
        <tag>_<idx>_<formula>_relaxed_symmetrized.cif

    Returns the path written, or None with a printed reason.
    """
    label = entry["label"]
    man = os.path.join(cif_root, label, "manifest_relaxed.json")
    if not os.path.exists(man):
        print(f"   note: no {man}; skipping the runs/dft_cifs export")
        return None
    with open(man) as fh:
        blob = json.load(fh)
    hit = next((s for s in blob.get("structures", [])
                if s.get("uuid") == entry["uuid"]), None)
    if hit is None:
        print(f"   note: uuid {entry['uuid']} not in {man}; export skipped")
        return None
    stem = os.path.splitext(os.path.basename(hit["cif"]))[0]
    dest_dir = os.path.join(cif_root, label, os.path.dirname(hit["cif"]))
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, f"{stem}_symmetrized.cif")
    struct.to(filename=out, fmt="cif")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symprec", type=float, default=0.1,
                   help="tolerance for detecting AND snapping the layer group "
                        "(default 0.1, the value every other post-DFT stage uses)")
    p.add_argument("--conventional", action="store_true",
                   help="keep spglib's conventional cell instead of reducing to "
                        "primitive; only affects centred layer groups")
    p.add_argument("--out_dir", default=os.path.join(HERE, "structures"))
    p.add_argument("--dft_cifs_root",
                   default=os.environ.get("CIF_ROOT",
                                          os.path.join(REPO, "runs", "dft_cifs")),
                   help="also write <survivor>_symmetrized.cif here, beside the "
                        "post-DFT survivor CIFs (default $CIF_ROOT, else "
                        "runs/dft_cifs)")
    p.add_argument("--no_dft_cifs_export", action="store_true",
                   help="skip the runs/dft_cifs export")
    p.add_argument("--targets", nargs="+", default=None,
                   metavar="LABEL:FORMULA:MOTIF",
                   help="the structures to build, e.g. "
                        "<dft_label>:<formula>:<motif>. FORMULA is the "
                        "record's formula_pretty; MOTIF names the run directory "
                        "and selects the orbital series (motif_orbitals.py).")
    p.add_argument("--path_override", nargs="*", default=None, metavar="MOTIF=NAME",
                   help="force a k-path on the as-run cell, e.g. <motif>=GXSYG. "
                        "Replaces the "
                        f"defaults {PATH_OVERRIDES}; names: "
                        f"{sorted(kpath_2d.PATHS_BY_NAME)}")
    args = p.parse_args()

    overrides = dict(PATH_OVERRIDES)
    for item in (args.path_override or []):
        if "=" not in item:
            raise SystemExit(f"--path_override wants MOTIF=NAME, got {item!r}")
        motif, name = item.split("=", 1)
        overrides[motif] = None if name.lower() in ("", "none", "auto") else name

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = []
    if not args.targets:
        raise SystemExit("give --targets <dft_label>:<formula>:<motif> ... "
                         "(see --help)")
    targets = []
    for item in args.targets:
        parts = item.split(":")
        if len(parts) != 3 or not all(parts):
            raise SystemExit(f"--targets wants LABEL:FORMULA:MOTIF, got {item!r}")
        targets.append(tuple(parts))
    for label, formula, short in targets:
        rec, src = load_target(label, formula)
        relaxed = Structure.from_dict(rec["structure"])

        ds0 = layergroup(relaxed, args.symprec)
        lg0, sym0 = int(_f(ds0, "number")), str(_f(ds0, "international"))
        res_before = residual(relaxed, args.symprec)

        conv = symmetrize(relaxed, args.symprec)
        n_conv = len(conv)
        sym, reduced = (conv, False) if args.conventional \
            else to_primitive(conv, args.symprec)

        # The symmetrized cell must reproduce the SAME layer group at a
        # tolerance far tighter than the one used to find it; if it does not,
        # the snap moved the structure somewhere else and must not be run.
        ds1 = layergroup(sym, 1e-5)
        lg1, sym1 = int(_f(ds1, "number")), str(_f(ds1, "international"))
        res_after = residual(sym, 1e-5)
        ok = (lg1 == lg0)

        system, centred = kpath_2d.system_of(lg1, sym1)
        override = overrides.get(short)
        path = kpath_2d.path_for(lg1, sym1, override=override)
        # The automatic labels are defined on the CONVENTIONAL cell, so when
        # the run uses a primitive cell (the centred case) they must be
        # re-expressed in that cell's basis or the path silently traverses the
        # wrong lines. An OVERRIDE path is defined on the cell being run, so it
        # must NOT be converted -- converting it would move X and M somewhere
        # nobody asked for.
        if override is not None:
            path_used = kpath_2d.as_3d(path)
            basis = f"as-run cell (forced path {override})"
        elif reduced:
            path_used = kpath_2d.to_primitive_basis(path, conv.lattice.matrix,
                                                    sym.lattice.matrix)
            basis = "primitive (converted from conventional labels)"
        else:
            path_used = kpath_2d.as_3d(path)
            basis = "conventional == primitive"

        stem = f"{short}_{formula.replace('(', '').replace(')', '')}_sym{args.symprec:g}"
        sym.to(filename=os.path.join(args.out_dir, stem + ".vasp"), fmt="poscar")
        sym.to(filename=os.path.join(args.out_dir, stem + ".cif"), fmt="cif")
        exported = None
        if not args.no_dft_cifs_export:
            exported = export_to_dft_cifs(
                {"label": label, "uuid": rec.get("uuid")}, sym, args.dft_cifs_root)

        a, b, c = sym.lattice.abc
        entry = {
            "motif": short, "label": label, "formula": formula,
            "job_name": rec.get("job_name"), "uuid": rec.get("uuid"),
            "source": src, "symprec": args.symprec,
            "layer_group_detected": lg0, "layer_group_symbol": sym0,
            "layer_group_after_snap": lg1, "layer_group_symbol_after": sym1,
            "snap_verified": ok,
            "residual_before_A": round(res_before, 6),
            "residual_after_A": round(res_after, 8),
            "n_sites_relaxed": len(relaxed), "n_sites_conventional": n_conv,
            "n_sites_used": len(sym), "reduced_to_primitive": reduced,
            "a": round(a, 6), "b": round(b, 6), "c": round(c, 6),
            "gamma": round(sym.lattice.gamma, 4),
            "crystal_system_2d": system, "centred": centred,
            "kpath": kpath_2d.path_length_labels(path),
            "kpath_points_conventional": [[lab, list(f)] for lab, f in path],
            "kpath_points_used": [[lab, [round(x, 10) for x in f]]
                                  for lab, f in path_used],
            "kpath_basis": basis,
            "kpath_override": override,
            "poscar": os.path.relpath(os.path.join(args.out_dir, stem + ".vasp"), REPO),
            "symmetrized_cif_in_dft_cifs": exported,
        }
        manifest.append(entry)

        flag = "OK " if ok else "!! "
        print(f"{flag}{short:<9} {formula:<12} LG {lg0:>2} {sym0:<7} -> snapped "
              f"LG {lg1:>2} {sym1:<7}  {len(relaxed)} -> {len(sym)} sites"
              f"{' (primitive from ' + str(n_conv) + ')' if reduced else ''}")
        print(f"   {'':9} residual {res_before:.4f} A -> {res_after:.2e} A   "
              f"a={a:.4f} b={b:.4f} gamma={sym.lattice.gamma:.3f}   "
              f"{system}{' centred' if centred else ''}   path {entry['kpath']}")
        if not ok:
            print(f"   {'':9} REFUSING TO TRUST: snapped cell is LG {lg1}, not {lg0}.")

    out = os.path.join(args.out_dir, f"manifest_sym{args.symprec:g}.json")
    with open(out, "w") as fh:
        json.dump({"symprec": args.symprec, "conventional": args.conventional,
                   "structures": manifest}, fh, indent=1)
    print(f"\nwrote {os.path.relpath(out, REPO)}")
    bad = [m for m in manifest if not m["snap_verified"]]
    if bad:
        raise SystemExit(f"\n{len(bad)} structure(s) failed the snap check; "
                         f"do not submit until resolved.")


if __name__ == "__main__":
    main()
