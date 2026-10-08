"""Collapse DFT-relaxed structures that are the same material -- the post-DFT
duplicate check, run after the monolayer filter and before the symmetry check.

WHY THIS IS NEEDED AFTER DFT, NOT JUST BEFORE
    Pre-DFT uniqueness (eval/tier1_5_metrics.py) compares the AS-GENERATED
    geometries. Relaxation then pulls structures downhill, and two samples that
    started measurably apart can land in the same minimum. Those are one
    material, and counting them twice inflates any yield you quote.

    Only duplicates WITHIN this set are removed. Novelty against the training
    set is a separate question and is not answered here (see tier1_5_metrics.py
    for the pre-DFT version).

METHOD -- the same convention as the pre-DFT uniqueness check
    pymatgen `StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)`, bucketed by
    reduced formula so only same-composition pairs are compared (this is what
    keeps it tractable; it also means a "duplicate" always shares a formula).
    Tolerances are imported from tier1_5_metrics so the two cannot drift apart.

WHICH MEMBER SURVIVES
    --keep lowest_energy (default): the lowest DFT total energy per atom in each
    duplicate group. After DFT the energies are real, so this is the physically
    meaningful representative. --keep first reproduces the pre-DFT convention
    (first in file order), which is what tier1_5_metrics.py does because it has
    no energies to choose with.

IN / OUT
    Reads  dft_results_<label>_monolayer.json.gz
    Writes dft_results_<label>_monolayer_dedup.json.gz, same shape.

        python dft_dedup.py --input data/dft_results_<dft_label>_monolayer.json.gz

    Each surviving record gets a `dedup` block naming its group and how many
    structures it absorbed; --keep_all annotates without dropping.

Run under `sc2dscg-mlip` (pymatgen only; no torch, no network).
"""
import argparse
import gzip
import json
import os
import sys

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # single source of truth for the tolerances
    from tier1_5_metrics import SM_LTOL, SM_STOL, SM_ANGLE_TOL
except Exception:  # noqa: BLE001 -- tier1_5 needs the heavier env; fall back to its values
    SM_LTOL, SM_STOL, SM_ANGLE_TOL = 0.2, 0.3, 5


def _energy_per_atom(rec, structure):
    e = rec.get("e_dft_eV_atom")
    if e is not None:
        return float(e)
    e = rec.get("energy_eV")
    return float(e) / len(structure) if e is not None else float("inf")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="dft_results_*.json.gz")
    ap.add_argument("--keep", default="lowest_energy", choices=["lowest_energy", "first"],
                    help="which member of a duplicate group survives (default: lowest_energy)")
    ap.add_argument("--out", default=None, help="output path (default: <input>_dedup.json.gz)")
    ap.add_argument("--keep_all", action="store_true",
                    help="annotate every record but drop none -- report the duplicate rate only")
    ap.add_argument("--progress_every", type=int, default=25)
    args = ap.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"{args.input} not found -- see scripts/dft/FILTERING.md stages 7-9.")

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["results"]
    print(f"Read {len(rows)} DFT records from {args.input}", flush=True)
    print(f"StructureMatcher(ltol={SM_LTOL}, stol={SM_STOL}, angle_tol={SM_ANGLE_TOL}); "
          f"keep={args.keep}", flush=True)

    structs, buckets = {}, {}
    for i, r in enumerate(rows):
        if r.get("structure") is None:
            continue
        s = Structure.from_dict(r["structure"])
        structs[i] = s
        buckets.setdefault(s.composition.reduced_formula, []).append(i)

    matcher = StructureMatcher(ltol=SM_LTOL, stol=SM_STOL, angle_tol=SM_ANGLE_TOL)
    group_of = {}          # record index -> group id
    groups = []            # group id -> [record indices]
    done = 0
    for formula, idxs in buckets.items():
        for i in idxs:
            if i in group_of:
                continue
            gid = len(groups)
            group_of[i] = gid
            groups.append([i])
            for j in idxs:
                if j <= i or j in group_of:
                    continue
                try:
                    if matcher.fit(structs[i], structs[j]):
                        group_of[j] = gid
                        groups[gid].append(j)
                except Exception:  # noqa: BLE001 -- an unmatchable pair is simply not a duplicate
                    pass
            done += 1
            if args.progress_every and done % args.progress_every == 0:
                print(f"  {done} groups formed ({len(group_of)}/{len(structs)} records assigned)",
                      flush=True)

    survivors = set()
    for gid, members in enumerate(groups):
        if args.keep == "first":
            survivors.add(min(members))
        else:
            survivors.add(min(members, key=lambda i: _energy_per_atom(rows[i], structs[i])))

    kept = []
    for i, r in enumerate(rows):
        gid = group_of.get(i)
        if gid is None:                       # no structure -> cannot be compared
            r["dedup"] = {"group": None, "group_size": None, "representative": False,
                          "reason": "no_structure_in_record"}
        else:
            r["dedup"] = {"group": gid, "group_size": len(groups[gid]),
                          "representative": i in survivors, "reason": None}
        if (gid is not None and i in survivors) or args.keep_all:
            kept.append(r)

    n_groups = len(groups)
    n_dup = len(structs) - n_groups
    out_path = args.out or (args.input[:-len(".json.gz")] + "_dedup.json.gz"
                            if args.input.endswith(".json.gz") else args.input + "_dedup.json.gz")
    payload["results"] = kept
    payload["dedup"] = {
        "ltol": SM_LTOL, "stol": SM_STOL, "angle_tol": SM_ANGLE_TOL, "keep": args.keep,
        "keep_all": bool(args.keep_all), "n_in": len(rows), "n_comparable": len(structs),
        "n_unique": n_groups, "n_duplicates_removed": n_dup, "n_written": len(kept),
        "source": os.path.abspath(args.input),
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"\nunique materials: {n_groups}/{len(structs)}  ({n_dup} duplicate(s) collapsed)")
    print(f"written: {len(kept)}" + ("  (--keep_all: nothing dropped)" if args.keep_all else ""))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
