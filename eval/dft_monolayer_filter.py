"""Drop DFT-relaxed structures that are no longer a single free-standing
monolayer -- the first post-DFT filter, run before the duplicate and symmetry
checks.

WHY THIS IS NEEDED AFTER DFT
    The pre-DFT geometry filter (eval/common.py::single_monolayer at
    MONOLAYER_K, applied by eval/export_valid_structures.py) tests the
    AS-GENERATED geometry. VASP then relaxes it, and relaxation can change the answer: a layer
    can buckle into a 3D-connected network, or split into two pieces. Neither is
    a 2D material any more, so counting it as a novel monolayer would be
    wrong. Same test, applied to the geometry you
    actually ended up with.

    This is a geometry filter only. It does not re-check convergence (that is
    extract_dft_results.py's job) and it does not look at energies.

METHOD -- identical to eval/common.py::single_monolayer
    ASE `isolate_components` bonding-graph dimensionality with pbc=(True,True,
    False): keep the structure only if it decomposes into exactly ONE component
    and that component is 2D. (Larsen, Pandey, Strange & Jacobsen, Phys. Rev.
    Materials 3, 034003 (2019) -- C2DB's own method.)

    --variant selects the bonding cutoff, matching eval/common.py:
      alex2d  (default) k=2.342 (MONOLAYER_K), calibrated on the full Alex2D
                        training set; the cutoff the pre-DFT filter uses
      c2db              k=1.35 (MONOLAYER_K_C2DB), the C2DB literature value;
                        far more aggressive

IN / OUT
    Reads  dft_results_<label>.json.gz   (scripts/dft/extract_dft_results.py)
    Writes dft_results_<label>_monolayer.json.gz, same shape, so the next stage
    consumes it unchanged:

        python dft_monolayer_filter.py --input data/dft_results_<dft_label>.json.gz
        python dft_dedup.py            --input data/dft_results_<dft_label>_monolayer.json.gz

    Every record keeps a `monolayer` block recording the verdict and the cutoff
    used, so a later reader never has to guess which variant was applied.
    --keep_all writes every record with that block but drops nothing, which is
    the way to see the pass rate without committing to the cut.

Run under `sc2dscg-mlip` (needs ase + pymatgen; no torch, no network).
"""
import argparse
import gzip
import json
import os

from ase.geometry.dimensionality import isolate_components
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

# Cutoffs kept in sync with eval/common.py::MONOLAYER_K / MONOLAYER_K_C2DB
# (copied, not imported: common.py needs the main environment).
MONOLAYER_KS = {"c2db": 1.35, "alex2d": 2.342}


def is_single_monolayer(structure, k):
    """True if the bonding graph is exactly one 2D component at cutoff k."""
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.pbc = [True, True, False]
    try:
        comps = isolate_components(atoms, kcutoff=k)
    except Exception:  # noqa: BLE001 -- a degenerate cell is a fail, not a crash
        return False, "isolate_components_failed"
    keys = sorted(comps.keys())
    if keys == ["2D"] and len(comps["2D"]) == 1:
        return True, None
    return False, f"components={ {d: len(v) for d, v in comps.items()} }"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="dft_results_<label>.json.gz from extract_dft_results.py")
    ap.add_argument("--variant", default="alex2d", choices=sorted(MONOLAYER_KS),
                    help="bonding cutoff to use (default: alex2d, k=2.342)")
    ap.add_argument("--out", default=None,
                    help="output path (default: <input>_monolayer.json.gz alongside the input)")
    ap.add_argument("--keep_all", action="store_true",
                    help="annotate every record but drop none -- report the pass rate only")
    ap.add_argument("--progress_every", type=int, default=25)
    args = ap.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"{args.input} not found. Produce it on the local machine with "
            "scripts/dft/extract_dft_results.py, then copy it to eval/data/ "
            "(see scripts/dft/FILTERING.md, stages 7-8).")

    k = MONOLAYER_KS[args.variant]
    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["results"]
    print(f"Read {len(rows)} DFT records from {args.input}", flush=True)
    print(f"Single-monolayer test: variant={args.variant}, kcutoff={k}", flush=True)

    kept, n_pass = [], 0
    for i, r in enumerate(rows, 1):
        sd = r.get("structure")
        if sd is None:
            ok, reason = False, "no_structure_in_record"
        else:
            ok, reason = is_single_monolayer(Structure.from_dict(sd), k)
        r["monolayer"] = {"variant": args.variant, "kcutoff": k,
                          "single_monolayer": ok, "reason": reason}
        n_pass += ok
        if ok or args.keep_all:
            kept.append(r)
        if args.progress_every and i % args.progress_every == 0:
            print(f"  {i}/{len(rows)} checked, {n_pass} still monolayers", flush=True)

    out_path = args.out or (args.input[:-len(".json.gz")] + "_monolayer.json.gz"
                            if args.input.endswith(".json.gz")
                            else args.input + "_monolayer.json.gz")
    payload["results"] = kept
    payload["monolayer_filter"] = {
        "variant": args.variant, "kcutoff": k, "keep_all": bool(args.keep_all),
        "n_in": len(rows), "n_single_monolayer": n_pass, "n_written": len(kept),
        "source": os.path.abspath(args.input),
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)

    frac = f"{100.0 * n_pass / len(rows):.1f}%" if rows else "n/a"
    print(f"\nstill a single monolayer after relaxation: {n_pass}/{len(rows)} ({frac})")
    print(f"written: {len(kept)}" + ("  (--keep_all: nothing dropped)" if args.keep_all else ""))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
