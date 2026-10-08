"""Write complete VASP input directories -- the all-on-cluster path.

    python scripts/dft/bands/write_inputs.py --preview         # inspect only
    python scripts/dft/bands/write_inputs.py                   # write scf/ + bands/
    # then submit run_bands.sbatch (see its header); it calls
    #   write_inputs.py --set_nbands --motif <motif>
    # between the SCF and the band step.

Run in $ENV_DFT (environment_dft.yml), on the cluster that runs VASP, after
make_structures.py. POTCARs come from pymatgen's PMG_VASP_PSP_DIR.

WHY NO JOBFLOW. The band runs need only VASP, the POTCARs and a queue on the
cluster; jobflow-remote would add a second machine and a database round-trip.
This script writes plain VASP input directories and run_bands.sbatch runs VASP
on them directly.

Settings come from bands_settings.py (imported, never copied), which is the
single definition of the INCAR, the k-mesh rule and the k-path.

--preview writes the same INCAR/KPOINTS/POSCAR into scripts/dft/bands/preview/
for inspection, with only the POTCAR *symbols and TITELs* instead of the POTCAR
itself -- POTCARs are licensed and must never enter the repo.

OUTPUT GOES TO $BANDS_ROOT (site.env; default runs/bands inside the
repo, which is gitignored), because a complete input directory
contains a POTCAR and POTCARs are licensed and must never be committed.

TWO STEPS PER STRUCTURE:

    scf/    STATIC, NSW = 0. Writes CHGCAR (LCHARG = True).
    bands/  NON-SCF along the 2D path, ICHARG = 11, reading that CHGCAR.

NBANDS IS SET BETWEEN THEM, not up front. The non-SCF run needs more empty
bands than the SCF to reach +4 eV above E_F, and the right number is a multiple
of what VASP actually chose for the SCF -- which is not known until the SCF has
run. run_bands.sbatch therefore calls this script again with --set_nbands
between the two VASP invocations; it reads NBANDS from the SCF output and
writes NBANDS = ceil(factor x that) into the band INCAR.
"""
import argparse
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bands_settings as wb  # noqa: E402  -- the single source of settings

OUT_ROOT_DEFAULT = wb.BANDS_ROOT


def scf_nbands(scf_dir):
    """NBANDS VASP actually used in the SCF run, from vasprun or OUTCAR."""
    from pymatgen.io.vasp.outputs import Vasprun
    for name in ("vasprun.xml", "vasprun.xml.gz"):
        p = os.path.join(scf_dir, name)
        if os.path.exists(p):
            return int(Vasprun(p, parse_projected_eigen=False,
                               parse_potcar_file=False).parameters["NBANDS"])
    # OUTCAR fallback, so a run whose vasprun is absent is still usable.
    for name in ("OUTCAR", "OUTCAR.gz"):
        p = os.path.join(scf_dir, name)
        if os.path.exists(p):
            opener = __import__("gzip").open if name.endswith(".gz") else open
            with opener(p, "rt", errors="ignore") as fh:
                for line in fh:
                    if "NBANDS=" in line:
                        return int(line.split("NBANDS=")[1].split()[0])
    raise SystemExit(f"ERROR: cannot read NBANDS from {scf_dir} -- did the SCF run?")


def set_nbands(out_root, motif, factor):
    """Write NBANDS into the band INCAR, from the finished SCF."""
    from pymatgen.io.vasp.inputs import Incar
    scf_dir = os.path.join(out_root, motif, "scf")
    bnd_dir = os.path.join(out_root, motif, "bands")
    n = scf_nbands(scf_dir)
    target = int(math.ceil(factor * n))
    incar_path = os.path.join(bnd_dir, "INCAR")
    incar = Incar.from_file(incar_path)
    incar["NBANDS"] = target
    incar.write_file(incar_path)
    print(f"{motif}: SCF NBANDS = {n} -> band NBANDS = {target} "
          f"({factor}x) written to {incar_path}")

    chg = os.path.join(scf_dir, "CHGCAR")
    if not os.path.exists(chg):
        raise SystemExit(f"ERROR: {chg} missing -- the non-SCF step needs it. "
                         f"Was LCHARG = True in the SCF?")
    dest = os.path.join(bnd_dir, "CHGCAR")
    if not os.path.exists(dest):
        # Hard link when possible: a CHGCAR is large and both live on the same
        # filesystem, so copying it twice is wasted space and time.
        try:
            os.link(chg, dest)
        except OSError:
            shutil.copy2(chg, dest)
    print(f"{motif}: CHGCAR in place at {dest}")


def sigma_from_record(entry):
    """SIGMA executed in this structure's screening relaxation, or None.

    Read from incar_of_record of the DFT record the structure came from
    (manifest `source` + `uuid`, written by make_structures.py)."""
    import gzip
    src = entry.get("source")
    if not src:
        return None
    path = src if os.path.isabs(src) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(HERE))), src)
    if not os.path.exists(path):
        print(f"  note: {path} not found; SIGMA not seeded for {entry['motif']}")
        return None
    with gzip.open(path, "rt") as fh:
        recs = json.load(fh)["results"]
    rec = next((r for r in recs if r.get("uuid") == entry.get("uuid")), None)
    sigma = ((rec or {}).get("incar_of_record") or {}).get("SIGMA")
    return round(float(sigma), 4) if sigma else None


def write_one(entry, out_root, args):
    from pymatgen.core import Structure
    from pymatgen.io.vasp.inputs import Incar, Kpoints
    from atomate2.vasp.sets.core import StaticSetGenerator

    motif = entry["motif"]
    st = Structure.from_file(os.path.join(HERE, "structures",
                                          os.path.basename(entry["poscar"])))
    nx, ny, nz = wb.kmesh_2d(st, args.dk)

    static_incar = dict(wb.SCREENING_INCAR)
    static_incar.update(wb.STATIC_OVERRIDES)
    static_incar["ISPIN"] = args.ispin
    static_incar["EDIFF"] = args.ediff
    nonscf_incar = dict(wb.SCREENING_INCAR)
    nonscf_incar.update(wb.NONSCF_OVERRIDES)
    nonscf_incar["ISPIN"] = args.ispin
    nonscf_incar["EDIFF"] = args.ediff
    # Start at the SIGMA custodian already converged on for THIS structure, so
    # LargeSigmaHandler does not fire and restart the run (bands_settings.py,
    # "SIGMA SEED").
    seed = None if args.no_sigma_seed else sigma_from_record(entry)
    if seed:
        static_incar["SIGMA"] = seed
        nonscf_incar["SIGMA"] = seed
    # ICHARG = 11: read the SCF charge density, do not update it.
    nonscf_incar["ICHARG"] = 11

    scf_dir = os.path.join(out_root, motif, "scf")
    bnd_dir = os.path.join(out_root, motif, "bands")
    os.makedirs(scf_dir, exist_ok=True)
    os.makedirs(bnd_dir, exist_ok=True)

    # SCF: let atomate2's StaticSetGenerator build the whole set, so the INCAR
    # carries atomate2's defaults (LASPH, LMAXMIX, ENAUG and the PREC-High
    # ENCUT included), as the screening relaxations' input set does.
    gen = StaticSetGenerator(user_incar_settings=static_incar,
                             user_kpoints_settings=Kpoints.gamma_automatic(
                                 kpts=(nx, ny, nz)))
    vis = gen.get_input_set(st, potcar_spec=False)
    vis.write_input(scf_dir)

    # BANDS: same resolved INCAR plus the non-SCF overrides, the 2D line path,
    # and the same POSCAR/POTCAR. NBANDS is added later by --set_nbands.
    band_incar = Incar.from_file(os.path.join(scf_dir, "INCAR"))
    for k, v in nonscf_incar.items():
        if v is None:
            band_incar.pop(k, None)
        else:
            band_incar[k] = v
    band_incar.write_file(os.path.join(bnd_dir, "INCAR"))
    wb.build_kpoints(entry, args.n_per_segment, st.lattice.matrix,
                     args.k_density).write_file(os.path.join(bnd_dir, "KPOINTS"))
    # POSCAR/POTCAR are identical to the SCF's. VASP needs a POTCAR file in its
    # own working directory, so the band run must have one -- but it need not
    # be a second copy: hard-link it, since both directories are on the same
    # filesystem. Falls back to copying if linking is refused.
    for f in ("POSCAR", "POTCAR"):
        src, dst = os.path.join(scf_dir, f), os.path.join(bnd_dir, f)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    if args.preview:
        # Replace the POTCAR with its identity only. Everything else -- the
        # fully resolved INCAR, the KPOINTS, the POSCAR -- stays byte-identical
        # to what a real run directory would hold.
        for d in (scf_dir, bnd_dir):
            pot = os.path.join(d, "POTCAR")
            if os.path.exists(pot):
                titels = [ln.split("=", 1)[1].strip()
                          for ln in open(pot, errors="ignore") if "TITEL" in ln]
                os.remove(pot)
                with open(os.path.join(d, "POTCAR.symbols"), "w") as fh:
                    fh.write("\n".join(titels) + "\n")

    print(f"{motif:<9} {entry['formula']:<12} {len(st):>2} sites  "
          f"SCF {nx}x{ny}x{nz}={nx*ny*nz:>4} pts  "
          f"bands {entry['kpath']} ({args.n_per_segment}/segment)")
    print(f"          {scf_dir}")
    print(f"          {bnd_dir}")
    return {"motif": motif, "formula": entry["formula"],
            "scf": scf_dir, "bands": bnd_dir,
            "layer_group": entry["layer_group_after_snap"],
            "kpath": entry["kpath"]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symprec", type=float, default=0.1)
    p.add_argument("--dk", type=float, default=0.1)
    p.add_argument("--k_density", type=float, default=50.0,
                   help="band-path k-points per 1/A (default 50). Uniform "
                        "along the path and identical across structures, so "
                        "segment lengths -- and costs -- stay comparable")
    p.add_argument("--n_per_segment", type=int, default=40,
                   help="fallback count per segment when no --k_density")
    p.add_argument("--ispin", type=int, choices=[1, 2], default=1)
    p.add_argument("--ediff", type=float, default=1e-6)
    p.add_argument("--nbands_factor", type=float, default=1.5)
    p.add_argument("--no_sigma_seed", action="store_true",
                   help="do not seed SIGMA per structure; use the "
                        "protocol value and let custodian adjust")
    p.add_argument("--out_root", default=os.environ.get("BANDS_ROOT",
                                                        OUT_ROOT_DEFAULT),
                   help="where the run directories go (default $BANDS_ROOT, "
                        "else runs/bands, which is gitignored). The "
                        "directories contain POTCARs: never a tracked folder.")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--set_nbands", action="store_true",
                   help="post-SCF step: read NBANDS from the SCF and write "
                        "NBANDS + link the CHGCAR into the band directory")
    p.add_argument("--motif", default=None, help="with --set_nbands")
    p.add_argument("--preview", action="store_true",
                   help="write INCAR/KPOINTS/POSCAR + POTCAR.symbols into "
                        "preview/ for inspection; runs nothing, and never "
                        "writes POTCAR content")
    args = p.parse_args()

    if args.preview:
        args.out_root = os.path.join(HERE, "preview")

    out_root = os.path.abspath(args.out_root)
    if args.set_nbands:
        if not args.motif:
            raise SystemExit("--set_nbands needs --motif")
        set_nbands(out_root, args.motif, args.nbands_factor)
        return

    man = wb.load_manifest(args.symprec)
    entries = man["structures"]
    if args.only:
        entries = [e for e in entries if e["motif"] in args.only]
        if not entries:
            raise SystemExit(f"no structures match --only {args.only}")

    # A real run directory contains a POTCAR, so it must not land in the repo.
    # --preview is the one exception: it writes the same files MINUS the POTCAR.
    if not args.preview and os.path.abspath(HERE).startswith(out_root):
        raise SystemExit(f"refusing to write run directories inside the repo "
                         f"({out_root}); they contain POTCARs. Pass --out_root.")
    os.makedirs(out_root, exist_ok=True)
    print(f"writing inputs under {out_root}\n")
    index = [write_one(e, out_root, args) for e in entries]

    idx_path = os.path.join(out_root, "index.json")
    with open(idx_path, "w") as fh:
        json.dump({"out_root": out_root, "symprec": args.symprec,
                   "dk": args.dk, "ispin": args.ispin, "ediff": args.ediff,
                   "nbands_factor": args.nbands_factor,
                   "n_per_segment": args.n_per_segment,
                   "structures": index}, fh, indent=1)
    print(f"\nwrote {idx_path}")
    print("next (from the repo root, after `. site.env`):\n"
          f"  sbatch -p \"$PART_DFT\" -t \"$TIME_DFT\" --array=0-{len(index) - 1} "
          "--export=ALL \\\n"
          "         -o \"$LOG_DIR/bands_%A_%a.log\" scripts/dft/bands/run_bands.sbatch")


if __name__ == "__main__":
    main()
