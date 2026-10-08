"""SLayerGen-methodology MLIP relaxation + single-point energy (Orb-v3, FIRE,
no DFT) for valid generated structures (see eval/README.md).
Stops at a per-structure Orb-v3 total energy; the E_hull/stability conversion
is done separately by build_mp_hull.py.

Run under the `sc2dscg-mlip` env (torch>=2.6, orb-models, ase):
    python export_valid_structures.py --gen_pt <eval_gen_*.pt> --label X   # (sc2dscg env)
    conda activate sc2dscg-mlip
    python mlip_relax_energy.py --label X

Implementation notes / resolved (documented, not silently assumed) choices:
- SLayerGen (Sec 5 "Metrics"): "MLIP-based relaxations were conducted with a
  force convergence tolerance of 0.005 eV/A using FIRE. To prevent spurious
  interactions between periodic images along the aperiodic direction, we padded
  the lattice c-axis to 25A of vacuum and fixed it during relaxation." The paper
  does not fully specify whether the in-plane cell (a, b, gamma) was also
  allowed to relax alongside atomic positions, or only atomic positions.
  CHOICE MADE HERE: fixed-cell (positions-only) relaxation. Rationale: (1) it
  trivially and unambiguously satisfies "c is fixed" without needing to reason
  about whether c is Cartesian-axis-aligned for every layer-group crystal
  system; (2) our lattice (a, b, c, angles) is itself a direct output of the
  layer-group model's own lattice generation (constrained per Sec 7.2), so
  evaluating the model's OWN generated lattice (rather than letting the MLIP
  additionally refine it) isolates the quality of the generated atomic
  positions. This is a
  documented DEVIATION if the paper in fact relaxed the in-plane cell too --
  flagged here, not silently decided.
- Our data's c is a single global fixed constant (33.5728 A, baked into every
  cached structure at data-prep time -- see prepare_alex2d.py), which mirrors
  what the paper itself does at TRAINING time (Sec 4.2: pad to "25A plus THE
  max empirical layer thickness" -- one dataset-wide constant, same idea as
  our c_fixed). The paper's Metrics section, however, implies that at
  MLIP-relaxation time it re-pads each structure to ITS OWN
  measured thickness + 25A (evidenced by the very next sentence, "before
  computing uniqueness or novelty ... they were all padded to the SAME
  c-axis length, as StructureMatcher is sensitive to variable lengths" --
  that re-padding-to-a-common-length step would be redundant if relaxation
  already used one shared c). This per-structure repad is ON by default
  (`--no_repad_vacuum` disables it) and is done via
  mlip_common.repad_vacuum before relaxation, giving every structure just
  enough vacuum (its own measured thickness + 25A) instead of reusing the
  training-time global constant (which over-pads anything thinner than the
  training set's single thickest example).
"""
import argparse
import json
import os

import numpy as np
from ase.optimize import FIRE

import mlip_common as M

FORCE_TOL = 0.005  # eV/A, SLayerGen Sec 5


def relax_one(atoms, calc, fmax=FORCE_TOL, max_steps=500):
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    dyn = FIRE(atoms, logfile=None)
    converged = dyn.run(fmax=fmax, steps=max_steps)
    e_relaxed = atoms.get_potential_energy()
    return {
        "e_initial_eV": float(e0),
        "e_relaxed_eV": float(e_relaxed),
        "e_per_atom_relaxed_eV": float(e_relaxed / len(atoms)),
        "n_atoms": len(atoms),
        "converged": bool(converged),
        "n_steps": int(dyn.nsteps),
        # Relaxed positions (cell fixed, see module docstring) -- needed
        # downstream so mlip_phonon.py can compute phonons on the RELAXED
        # structure per the paper's protocol, not the as-generated one.
        "relaxed_structure_cif": M.atoms_to_structure(atoms).to(fmt="cif"),
    }


def maybe_repad(structure, repad):
    if not repad:
        return structure, None
    new_structure, info = M.repad_vacuum(structure)
    return new_structure, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=0, help="cap at the first N valid structures from --offset "
                         "(SLayerGen's 1000-structure protocol, or a smoke test)")
    ap.add_argument("--offset", type=int, default=0,
                     help="start index into the (label's) valid-structures list, for "
                          "splitting a large population across parallel array-job shards")
    ap.add_argument("--out_label", default=None,
                     help="label for the OUTPUT file (default: same as --label). Set this "
                          "when sharding, so --label still finds the one shared "
                          "valid_structures_<label>.json but each shard writes its own "
                          "mlip_energy_<out_label>.json -- merge the shards afterward.")
    ap.add_argument("--single_point_only", action="store_true",
                     help="skip FIRE relaxation, just evaluate the as-generated energy")
    # DEFAULT ON (project-wide convention, see
    # mlip_common.VACUUM_ANGSTROM).
    ap.add_argument("--no_repad_vacuum", dest="repad_vacuum", action="store_false",
                     help="DISABLE the default per-structure 25A vacuum repad and reuse the "
                          "training-time global c_fixed constant instead. Results are NOT "
                          "comparable to the default.")
    ap.set_defaults(repad_vacuum=True)
    args = ap.parse_args()
    out_label = args.out_label or args.label

    rows = M.load_valid_structures(args.label)
    rows = rows[args.offset: args.offset + args.limit] if args.limit else rows[args.offset:]
    print(f"Loaded {len(rows)} valid structures for label={args.label}", flush=True)

    calc = M.load_orb_calculator(device=args.device)

    results = []
    for r in rows:
        structure, repad_info = maybe_repad(r["structure"], args.repad_vacuum)
        atoms = M.structure_to_atoms(structure)
        if args.single_point_only:
            atoms.calc = calc
            e = atoms.get_potential_energy()
            res = {"e_relaxed_eV": float(e), "n_atoms": len(atoms), "converged": None, "n_steps": 0,
                   "e_initial_eV": float(e), "e_per_atom_relaxed_eV": float(e / len(atoms)),
                   "relaxed_structure_cif": structure.to(fmt="cif")}
        else:
            res = relax_one(atoms, calc)
        res["index"] = r["index"]
        res["cond_layer_group"] = r["cond_layer_group"]
        res["repad_vacuum"] = repad_info
        results.append(res)
        print(res, flush=True)

    os.makedirs(M.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(M.EVAL_RUNS, f"mlip_energy_{out_label}.json")
    with open(out_path, "w") as f:
        json.dump({"label": out_label, "force_tol_eV_A": FORCE_TOL,
                   "model": M.ORB_MODEL_NAME, "results": results}, f, indent=2)
    print(f"Wrote {out_path}")
    print("NOTE: this step computes energies only; E_hull/stability comes from "
          "build_mp_hull.py (needs MP_API_KEY, see README.md 'One file to configure: site.env')")


if __name__ == "__main__":
    main()
