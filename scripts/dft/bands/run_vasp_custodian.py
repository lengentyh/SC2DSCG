"""Run VASP in one directory under custodian, with atomate2's own handlers.

    python run_vasp_custodian.py --dir <run dir>
    python run_vasp_custodian.py --dir <run dir> --ntasks 128

This is the single VASP invocation used by run_bands.sbatch, in place of a bare
`mpirun`. It calls `atomate2.vasp.run.run_vasp`, the exact function
StaticMaker/NonSCFMaker call inside a jobflow flow, so the error handling here
is identical to the screening relaxations' -- we skip jobflow's orchestration,
not its robustness.

HANDLERS are atomate2's DEFAULT_HANDLERS, unchanged:

    VaspErrorHandler          MeshSymmetryErrorHandler   UnconvergedErrorHandler
    NonConvergingErrorHandler PotimErrorHandler          PositiveEnergyErrorHandler
    FrozenJobErrorHandler     StdErrHandler              LargeSigmaHandler
    IncorrectSmearingHandler  KspacingMetalHandler

Both StaticMaker and NonSCFMaker leave `run_vasp_kwargs` empty, i.e. atomate2
applies this same set to the non-SCF step as well, so applying it to both steps
here is what the jobflow path would have done.

CUSTODIAN CAN CHANGE THE INCAR MID-RUN. That is the point of it: for example
`LargeSigmaHandler` reduces SIGMA when the smearing entropy is too large, and
NBANDS may be rounded to the parallel layout. So the INCAR that runs is not
guaranteed to be the INCAR that was written -- read the executed values from
each run directory's own INCAR, never from preview/.

Handlers that only matter to ionic relaxation (PotimErrorHandler) cannot fire
at NSW = 0, and KspacingMetalHandler is inert because we supply explicit
KPOINTS rather than KSPACING.

VASP_CMD is built from the SLURM allocation (`mpirun -n $SLURM_NTASKS <bin>`)
rather than read from atomate2.yaml, so the rank count always matches the nodes
actually granted.
"""
import argparse
import os

import bands_settings
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True,
                   help="directory holding INCAR/POSCAR/POTCAR/KPOINTS")
    p.add_argument("--ntasks", type=int,
                   default=int(os.environ.get("SLURM_NTASKS", "0")) or None,
                   help="MPI ranks (default $SLURM_NTASKS)")
    p.add_argument("--vasp_bin", default=bands_settings.VASP_BIN)
    p.add_argument("--max_errors", type=int, default=5,
                   help="custodian max_errors (atomate2 default 5)")
    p.add_argument("--vasp_cmd", default=None,
                   help="override the whole command; bypasses --ntasks/--vasp_bin")
    args = p.parse_args()

    run_dir = os.path.abspath(args.dir)
    for f in ("INCAR", "POSCAR", "POTCAR", "KPOINTS"):
        if not os.path.exists(os.path.join(run_dir, f)):
            raise SystemExit(f"ERROR: {run_dir} has no {f}; run write_inputs.py first")

    if args.vasp_cmd:
        vasp_cmd = args.vasp_cmd
    elif not args.ntasks:
        raise SystemExit("ERROR: no --ntasks and no $SLURM_NTASKS; refusing to "
                         "guess the rank count")
    else:
        vasp_cmd = f"mpirun -n {args.ntasks} {args.vasp_bin}"

    from atomate2.vasp.run import run_vasp, DEFAULT_HANDLERS

    os.chdir(run_dir)
    print(f"[custodian] dir      {run_dir}", flush=True)
    print(f"[custodian] command  {vasp_cmd}", flush=True)
    print(f"[custodian] handlers {[type(h).__name__ for h in DEFAULT_HANDLERS]}",
          flush=True)
    print("[custodian] NOTE: handlers may rewrite the INCAR (SIGMA, ISMEAR, ALGO). "
          f"Read the executed values from {run_dir}/INCAR afterwards.", flush=True)

    run_vasp(vasp_cmd=vasp_cmd, max_errors=args.max_errors)

    if not os.path.exists("vasprun.xml"):
        raise SystemExit(f"ERROR: custodian finished but there is no vasprun.xml in "
                         f"{run_dir}; see vasp.out / custodian.json")
    print(f"[custodian] done: {run_dir}/vasprun.xml", flush=True)


if __name__ == "__main__":
    sys.exit(main())
