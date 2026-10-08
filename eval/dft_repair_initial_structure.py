"""Stage 7b -- verify (and if needed restore) the SUBMITTED geometry in DFT records.

Run this immediately after extract_dft_results.py, before any post-DFT filter.
It is cheap, it is a no-op when the data is already right, and skipping it can
silently corrupt every initial-vs-relaxed comparison downstream.

THE PROBLEM IT SOLVES
    Each record stores `structure` (DFT-relaxed) and `initial_structure`, and
    the post-DFT chain compares the two: symmetry preservation, how far the
    cell moved, whether the vacuum survived, and the paired
    `*_initial.cif` / `*_relaxed.cif` exports.

    That comparison is only meaningful if `initial_structure` is what you
    SUBMITTED. extract_dft_results.py prefers emmet's `orig_inputs.poscar`,
    which is captured before any correction -- but atomate2 populates that
    field from `POSCAR.orig` files in the run directory, and those often do not
    survive into the jobflow store. It then falls back to
    `task.input.structure`, which is parsed FROM the calculation. When custodian
    hits an error it copies CONTCAR -> POSCAR and reruns, so for every restarted
    job that fallback is a PARTIALLY RELAXED cell.

    The damage is quiet: the measured relaxation (initial vs relaxed cell) is
    understated, the exported `*_initial.cif` shows a half-relaxed cell, and a
    flat layer can appear buckled. Layer-group verdicts may or may not change.

WHAT IT DOES
    The structures that were submitted are still on disk, in the
    `saved_data_before_DFT_<label>/` set that workflow_DFT.py read. This script
    puts them back and records the provenance in `initial_structure_source`.

    Because `structure`, energies and convergence flags are untouched, running
    this changes nothing except the initial-geometry comparison.

HOW RECORDS ARE MATCHED, AND WHY IT IS SAFE
    workflow_DFT.py names each job `<input_set>__<motif>_<i>th_struct`, where `i` enumerates that motif's structures in the
    input set. A prefixed job must belong to the input set it is paired with. The motif and the index therefore
    come straight from the job name -- nothing needs to be configured per
    input set, and a file holding several motifs is handled in one pass.

    The mapping is VERIFIED, not trusted: the reduced formula of input entry
    `i` must equal the record's, for every record, or the file is left
    untouched. A wrong input set fails loudly instead of silently pairing the
    wrong geometries.

USAGE
    # check only -- writes nothing, tells you whether a repair is needed
    python eval/dft_repair_initial_structure.py --check \
        --input eval/data/dft_results_<label>.json.gz

    # repair in place (idempotent; safe to re-run)
    python eval/dft_repair_initial_structure.py \
        --input eval/data/dft_results_<label>.json.gz

    # several files at once
    python eval/dft_repair_initial_structure.py --input eval/data/dft_results_*.json.gz

The input set is the alphabetically last match of the first of these that
matches anything, under --search_root:
    saved_data_for_DFT/saved_data_before_DFT_*
    saved_data_before_DFT_*
    saved_data_*/ holding atoms_list_lattice.pkl
Pass --input_set to pin it.

Run under `sc2dscg-mlip` (pymatgen only; no torch, no network).
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import re
import sys
from collections import Counter

from pymatgen.core import Structure

JOB_NAME_RE = re.compile(r"^(?:(?P<run>.+?)__)?(?P<motif>.+?)_(?P<index>\d+)th_struct$")
REPAIRED_PREFIX = "dft_input_set:"


def find_input_set(search_root, explicit=None):
    """Alphabetically last match of the first pattern that matches (module docstring)."""
    if explicit:
        if not os.path.isdir(explicit):
            raise SystemExit(f"--input_set {explicit} is not a directory")
        return explicit
    hits = sorted(glob.glob(os.path.join(search_root, "saved_data_for_DFT",
                                         "saved_data_before_DFT_*"))) or \
           sorted(glob.glob(os.path.join(search_root, "saved_data_before_DFT_*"))) or \
           sorted(d for d in glob.glob(os.path.join(search_root, "saved_data_*"))
                  if os.path.exists(os.path.join(d, "atoms_list_lattice.pkl")))
    if not hits:
        return None
    return hits[-1]


def load_inputs(input_set):
    pkl = os.path.join(input_set, "atoms_list_lattice.pkl")
    if not os.path.exists(pkl):
        raise SystemExit(f"{pkl} not found -- is {input_set} really a DFT input set?")
    with open(pkl, "rb") as fh:
        return pickle.load(fh)


def parse_job_name(name):
    """(run, motif, index); run is None for job names without an input-set prefix."""
    m = JOB_NAME_RE.match(name or "")
    if not m:
        return None, None, None
    return m.group("run"), m.group("motif"), int(m.group("index"))


def _vacuum(initial, final):
    """Recomputed against the corrected initial: comparing the relaxed c against
    a post-restart cell cannot see a vacuum collapse in the first leg."""
    def _c(d):
        try:
            return float((d or {}).get("lattice", {}).get("c"))
        except Exception:
            return None
    ci, cf = _c(initial), _c(final)
    if ci is None or cf is None:
        return None
    return {"c_initial_A": ci, "c_final_A": cf, "c_change_frac": (cf - ci) / ci,
            "c_preserved": abs(cf - ci) / ci < 1e-4}


def process(path, inputs, input_set, tol, check, verbose):
    """Returns (n_records, n_replaced, n_already, n_unmatched)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    rows = payload.get("results", [])
    motifs = Counter()
    replaced = already = unmatched = 0
    problems = []

    for r in rows:
        run, motif, idx = parse_job_name(r.get("job_name"))
        if motif is None:
            unmatched += 1
            problems.append(f"{r.get('job_name')!r}: does not match [<input_set>__]<motif>_<i>th_struct")
            continue
        if run is not None and os.path.basename(os.path.normpath(input_set)) != f"saved_data_before_DFT_{run}":
            unmatched += 1
            problems.append(f"{r['job_name']}: job of input set '{run}', but paired with {input_set}")
            continue
        motifs[motif] += 1
        if motif not in inputs:
            unmatched += 1
            problems.append(f"{r['job_name']}: motif '{motif}' absent from the input set "
                            f"(has: {sorted(inputs)})")
            continue
        pool = inputs[motif]
        if idx >= len(pool):
            unmatched += 1
            problems.append(f"{r['job_name']}: index {idx} past the end of "
                            f"'{motif}' ({len(pool)} structures)")
            continue

        gen = pool[idx]
        cur = Structure.from_dict(r["initial_structure"]) if r.get("initial_structure") else None
        # VERIFY the mapping before trusting it -- a wrong input set must fail
        # loudly, never pair the wrong geometries together.
        if cur is not None and gen.composition.reduced_formula != cur.composition.reduced_formula:
            raise SystemExit(
                f"REFUSING TO WRITE {path}:\n"
                f"  {r['job_name']} holds {cur.composition.reduced_formula}, but entry "
                f"{idx} of '{motif}' in {input_set} is {gen.composition.reduced_formula}.\n"
                "  The job-name index does not map to this input set. Point --input_set "
                "at the set workflow_DFT.py actually submitted.")

        is_same = cur is not None and \
            abs(gen.lattice.a - cur.lattice.a) < tol and abs(gen.lattice.c - cur.lattice.c) < tol
        if is_same:
            already += 1
        else:
            replaced += 1
            if verbose and replaced <= 5:
                print(f"    {r['job_name']:<24} a {cur.lattice.a:.4f} -> {gen.lattice.a:.4f}")
        if not check:
            r["initial_structure"] = gen.as_dict()
            r["initial_structure_source"] = f"{REPAIRED_PREFIX}{os.path.basename(input_set)}[{idx}]"
            r["vacuum"] = _vacuum(r["initial_structure"], r.get("structure"))

    print(f"  records {len(rows)}  motifs {dict(motifs)}")
    print(f"  already correct: {already}   need repair: {replaced}   unmatched: {unmatched}")
    for p in problems[:5]:
        print(f"    ! {p}")

    if not check and rows:
        payload["initial_structure_repair"] = {
            "input_set": os.path.abspath(input_set),
            "motifs": dict(motifs), "n_records": len(rows),
            "n_replaced": replaced, "n_already_correct": already, "n_unmatched": unmatched,
            "reason": "orig_inputs absent from the TaskDocs, so extraction fell back to "
                      "input.structure, which is a post-custodian-restart geometry for "
                      "any job that was corrected and restarted",
        }
        blob = json.dumps(payload)      # serialise fully before touching the file
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(blob)
        print(f"  wrote {path}")
    return len(rows), replaced, already, unmatched


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+",
                    help="one or more dft_results_<label>.json.gz (globs are fine)")
    ap.add_argument("--input_set", default=None,
                    help="DFT input set dir (default: alphabetically last saved_data_before_DFT_*)")
    ap.add_argument("--search_root", default=None,
                    help="where to look for the input set (default: the repo root)")
    ap.add_argument("--check", action="store_true",
                    help="report only; write nothing")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="lattice tolerance for calling a record already correct")
    ap.add_argument("--skip_missing", action="store_true",
                    help="if the DFT input set cannot be found, say so and exit 0 "
                         "instead of failing -- post-DFT filtering does not need it")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    root = args.search_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_set = find_input_set(root, args.input_set)
    if input_set is None:
        msg = (f"No saved_data_before_DFT_* directory under {root}.\n"
               "This is the set workflow_DFT.py submitted; it is the only source of\n"
               "the geometries that were sent to VASP.")
        if not args.skip_missing:
            raise SystemExit(msg + "\n\nPass --input_set to point at it, or --skip_missing "
                                   "to continue without it.\nWithout it you can still run "
                                   "stages 8, 9 and 10b; see FILTERING.md stage 7b.")
        print(msg)
        print("\n--skip_missing: continuing WITHOUT verifying the submitted geometry.")
        print("  Stages 8, 9 and 10b are unaffected.")
        print("  Stage 10's verdicts and any *_initial.cif compare against whatever the")
        print("  extraction stored, which may be a post-custodian-restart geometry.")
        return
    inputs = load_inputs(input_set)
    print(f"Submitted geometries: {input_set}")
    print(f"  motifs available: { {k: len(v) for k, v in inputs.items()} }")
    print(f"MODE: {'CHECK (no writes)' if args.check else 'REPAIR (in place)'}\n")

    tot = rep = alr = unm = 0
    for path in args.input:
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found")
        print(os.path.basename(path))
        n, a, b, c = process(path, inputs, input_set, args.tol, args.check, not args.quiet)
        tot, rep, alr, unm = tot + n, rep + a, alr + b, unm + c
        print()

    print(f"TOTAL: {tot} records   already correct {alr}   "
          f"{'need repair' if args.check else 'repaired'} {rep}   unmatched {unm}")
    if args.check and rep:
        print("\nA repair IS needed. Re-run without --check, then run the post-DFT chain.")
        sys.exit(1)          # non-zero so a driver script can gate on it
    if unm:
        print("\nSome records could not be matched -- their initial_structure is unchanged "
              "and may still be a post-restart geometry.")


if __name__ == "__main__":
    main()
