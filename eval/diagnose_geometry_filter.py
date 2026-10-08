"""Is the geometry filter removing MLIP artifacts, or removing real candidates?

The geometry filter (eval/common.py) runs on the AS-GENERATED structure, before
relaxation -- that is where the screening protocol places it. But the close-contact
criterion is the binding one in practice, and FIRE relaxes atomic positions, so a
structure rejected for a close contact may well have had that contact healed by the
relaxation it never got to keep.

This script answers the question with the artifacts already on disk. For every
structure that was Stable (E_hull AND Gamma) under the UNFILTERED pipeline but is
rejected by the geometry filter, it recomputes rho on the RELAXED geometry stored in
mlip_energy_<label>.json (`relaxed_structure_cif`) and reports how many the
relaxation lifted back above the threshold.

Reading the output:
  - "healed" high, rho_relaxed comfortably above 0.809 -> the filter is discarding
    structures whose only defect was an as-generated contact that relaxation fixes,
    and which then passed every physical stability check on a clean geometry. The
    pre-relaxation placement is costing real candidates.
  - "still fail" high, rho_relaxed still far below 0.809 -> atoms genuinely overlap
    even after relaxation, the Orb-v3 energy on them is an extrapolation, and the
    "stable" label was an artifact the filter correctly removes.

Either pattern can occur, depending on the motif.

Run under the MLIP env (needs the same pymatgen/ASE as the prescreen):
    python eval/diagnose_geometry_filter.py --labels <label> [<label> ...]
"""
import argparse
import json
import os

import numpy as np
from ase.data import covalent_radii
from pymatgen.core import Structure

import mlip_common as M

K_COLLISION = 0.8093977923245377


def rho(structure):
    atoms = M.structure_to_atoms(structure)
    atoms.pbc = [True, True, False]
    n = len(atoms)
    if n < 2:
        return float("inf")
    d = atoms.get_all_distances(mic=True)
    r = covalent_radii[atoms.numbers]
    np.fill_diagonal(d, np.inf)
    return float((d / (r[:, None] + r[None, :])).min())


def _load(label, name, extra_dir=None):
    p = os.path.join(M.EVAL_RUNS, f"{name}_{label}.json")
    if not os.path.exists(p) and extra_dir:
        p = os.path.join(extra_dir, f"{name}_{label}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def diagnose(label, extra_dir=None):
    pre = _load(label, "prescreen", extra_dir)
    hull = _load(label, "mp_hull", extra_dir)
    phon = _load(label, "mlip_phonon", extra_dir)
    energy = _load(label, "mlip_energy", extra_dir)
    missing = [n for n, v in [("prescreen", pre), ("mp_hull", hull),
                              ("mlip_phonon", phon), ("mlip_energy", energy)] if v is None]
    if missing:
        return {"label": label, "error": f"missing: {', '.join(missing)}"}

    flags = {r["index"]: r for r in pre["results"]}
    ph = {r["index"]: bool(r.get("dynamically_stable"))
          for r in phon["results"] if not r.get("error")}
    en = {r["index"]: r for r in energy["results"]}

    per = []
    for r in hull["results"]:
        i = r["index"]
        f = flags.get(i)
        if r.get("stable") is not True or ph.get(i) is not True:
            continue
        if f is None or f["passes_prescreen_alex2d"]:
            continue
        cif = en.get(i, {}).get("relaxed_structure_cif")
        if not cif:
            continue
        rr = rho(Structure.from_str(cif, fmt="cif"))
        per.append({
            "index": i,
            "rho_generated": f["min_bond_ratio"],
            "rho_relaxed": rr,
            "healed": bool(rr >= K_COLLISION),
            "failed_close_contact": not f["no_close_contact"],
            "failed_monolayer": not f["single_monolayer_alex2d"],
            "e_above_hull_eV_atom": r.get("e_above_hull_eV_atom"),
        })

    n = len(per)
    healed = sum(p["healed"] for p in per)
    out = {
        "label": label,
        "k_collision": K_COLLISION,
        "n_stable_but_rejected": n,
        "n_healed_by_relaxation": healed,
        "n_still_failing_after_relaxation": n - healed,
        "failed_on_close_contact": sum(p["failed_close_contact"] for p in per),
        "failed_on_monolayer": sum(p["failed_monolayer"] for p in per),
        "per_structure": per,
    }
    if n:
        out["rho_generated_median"] = float(np.median([p["rho_generated"] for p in per]))
        out["rho_relaxed_median"] = float(np.median([p["rho_relaxed"] for p in per]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--extra_dir", default=None,
                    help="fallback directory for artifacts not under eval/runs")
    ap.add_argument("--out", default=None, help="write the full JSON here")
    args = ap.parse_args()

    results = [diagnose(l, args.extra_dir) for l in args.labels]
    print(f"{'label':<28}{'stable&rejected':>16}{'healed':>8}{'still fail':>12}"
          f"{'rho_gen':>9}{'rho_relax':>11}")
    print("-" * 84)
    for r in results:
        if r.get("error"):
            print(f"{r['label']:<28}{r['error']}")
            continue
        n = r["n_stable_but_rejected"]
        if not n:
            print(f"{r['label']:<28}{0:>16}{'-':>8}{'-':>12}{'-':>9}{'-':>11}")
            continue
        print(f"{r['label']:<28}{n:>16}{r['n_healed_by_relaxation']:>8}"
              f"{r['n_still_failing_after_relaxation']:>12}"
              f"{r['rho_generated_median']:>9.3f}{r['rho_relaxed_median']:>11.3f}")
    print(f"\nThreshold rho = {K_COLLISION:.4f}. 'healed' = relaxation lifted it above.")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"k_collision": K_COLLISION, "results": results}, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
