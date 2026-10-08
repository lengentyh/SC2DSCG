"""Gamma-point phonon dynamical stability (finite-displacement method, harmonic
approximation, forces from Orb-v3 -- no DFT; see eval/README.md 'What
"Stable" means'). Unlike E_hull (build_mp_hull.py), this metric needs NO Materials
Project data at all.

Run under the `sc2dscg-mlip` env (torch>=2.6, orb-models, ase, phonopy):
    python export_valid_structures.py --gen_pt <eval_gen_*.pt> --label X   # (sc2dscg env)
    conda activate sc2dscg-mlip
    python mlip_phonon.py --label X

Method (SLayerGen Sec 5 "Data processing"): finite displacement method under
the harmonic approximation; a structure is dynamically stable if all phonon
frequencies are real except the 3 acoustic modes at Gamma, which may have small
imaginary frequencies down to -50 K (Loew et al. convention) to account for
numerical noise.

Implementation notes / resolved (documented, not silently assumed) choices,
since the paper does not give an exact supercell size or
displacement distance for the finite-displacement calculation:
- Supercell: 2x2x1 (2x2 in-plane, none along the aperiodic c-direction, since
  replicating along c only moves layers further into vacuum and adds no new
  physical coupling). This is a good-faith, reasonable default, not something
  copied directly from the paper.
- Displacement distance: phonopy's default (0.01 A), standard practice.
- We only compute frequencies AT Gamma (q=[0,0,0]), not a full dispersion,
  matching "Gamma-point phonons" in the paper.
"""
import argparse
import json
import os

import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure

import mlip_common as M

SUPERCELL_MATRIX = [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
IMAG_FREQ_TOL_K = -50.0  # Loew et al. convention, cited by SLayerGen Sec 5

# THz -> Kelvin via h*f = k_B*T (f the ordinary frequency phonopy reports)
_H_TIMES_2PI_OVER_KB_THZ_TO_K = 47.9924  # Kelvin per THz of f


def thz_to_kelvin(freq_thz):
    return freq_thz * _H_TIMES_2PI_OVER_KB_THZ_TO_K


def structure_to_phonopy_atoms(structure):
    return PhonopyAtoms(symbols=[str(s.specie) for s in structure],
                         cell=structure.lattice.matrix,
                         scaled_positions=structure.frac_coords)


def gamma_point_stability(structure, calc, supercell_matrix=SUPERCELL_MATRIX):
    unitcell = structure_to_phonopy_atoms(structure)
    # primitive_matrix="P" (phonopy's "restore identity behavior" flag, per its
    # own deprecation warning): this project works in conventional cells
    # throughout (spglib's standardized layer-group cell, see
    # sc2dscg/common/layer_symmetry.py); don't let phonopy silently reduce to a
    # primitive cell underneath us.
    phonon = phonopy.Phonopy(unitcell, supercell_matrix=supercell_matrix,
                              primitive_matrix="P")
    phonon.generate_displacements(distance=0.01)
    supercells = phonon.supercells_with_displacements

    force_sets = []
    for sc in supercells:
        ase_atoms = M.phonopy_atoms_to_ase(sc)
        ase_atoms.calc = calc
        force_sets.append(ase_atoms.get_forces())
    phonon.forces = force_sets
    phonon.produce_force_constants()
    # Enforce the acoustic sum rule (translational invariance) -- without this,
    # even a perfect, fully-relaxed crystal shows spurious (often large,
    # imaginary) acoustic-branch frequencies at Gamma from finite-displacement
    # discretization noise, which would corrupt the acoustic_ok check below.
    phonon.symmetrize_force_constants()

    freqs_thz, _ = phonon.get_frequencies_with_eigenvectors([0, 0, 0])
    freqs_thz = np.sort(freqs_thz)
    freqs_k = thz_to_kelvin(freqs_thz)

    n_acoustic = 3
    acoustic = freqs_k[:n_acoustic]
    optical = freqs_k[n_acoustic:]
    acoustic_ok = bool((acoustic >= IMAG_FREQ_TOL_K).all())
    optical_ok = bool((optical >= 0).all())
    return {
        "freqs_K": freqs_k.tolist(),
        "acoustic_ok": acoustic_ok,
        "optical_ok": optical_ok,
        "dynamically_stable": acoustic_ok and optical_ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0,
                     help="start index into the (label's) valid-structures list, for "
                          "splitting a large population across parallel array-job shards")
    ap.add_argument("--out_label", default=None,
                     help="label for the OUTPUT file (default: same as --label); see "
                          "mlip_relax_energy.py's --out_label for the sharding use case")
    ap.add_argument("--relaxed_energy_json", default=None,
                     help="if given, use the RELAXED structures from mlip_relax_energy.py "
                          "output instead of the as-generated ones")
    # DEFAULT ON (project-wide convention, see
    # mlip_common.VACUUM_ANGSTROM). A
    # relaxed structure coming from mlip_relax_energy.py is
    # already at thickness+25A, so this is a no-op for it; it matters for the
    # as-generated fallback path.
    ap.add_argument("--no_repad_vacuum", dest="repad_vacuum", action="store_false",
                     help="DISABLE the default per-structure 25A vacuum repad "
                          "(ablation).")
    ap.add_argument("--only_hull_stable", action="store_true",
                     help="compute phonons ONLY for structures with E_hull below the "
                          "hull run's threshold (mp_hull_<label>.json, `stable` true). "
                          "A structure that failed E_hull cannot be stable whatever "
                          "its phonons do, so this changes no reported number -- see "
                          "sun_metrics.py, which scores a missing phonon as not-stable "
                          "when E_hull failed (undetermined when E_hull passed). Requires the hull to have run. "
                          "The filter is applied BEFORE --offset/--limit, so shard "
                          "offsets must be built over the same gated population.")
    ap.set_defaults(repad_vacuum=True)
    args = ap.parse_args()
    out_label = args.out_label or args.label

    rows = M.load_valid_structures(args.label)
    if args.only_hull_stable:
        hull_path = os.path.join(M.EVAL_RUNS, f"mp_hull_{args.label}.json")
        if not os.path.exists(hull_path):
            raise SystemExit(f"--only_hull_stable needs {hull_path}; run build_mp_hull.py first")
        with open(hull_path) as f:
            keep = {r["index"] for r in json.load(f)["results"] if r.get("stable") is True}
        n_before = len(rows)
        rows = [r for r in rows if r["index"] in keep]
        print(f"--only_hull_stable: {len(rows)} of {n_before} structures pass E_hull",
              flush=True)
    rows = rows[args.offset: args.offset + args.limit] if args.limit else rows[args.offset:]
    print(f"Loaded {len(rows)} valid structures for label={args.label}", flush=True)

    relaxed_by_index = {}
    if args.relaxed_energy_json:
        with open(args.relaxed_energy_json) as f:
            energy_payload = json.load(f)
        for rec in energy_payload["results"]:
            cif = rec.get("relaxed_structure_cif")
            if cif:
                relaxed_by_index[rec["index"]] = Structure.from_str(cif, fmt="cif")
        print(f"Loaded {len(relaxed_by_index)} relaxed structures from {args.relaxed_energy_json}", flush=True)

    calc = M.load_orb_calculator(device=args.device)

    results = []
    for r in rows:
        used_relaxed = r["index"] in relaxed_by_index
        structure = relaxed_by_index.get(r["index"], r["structure"])
        repad_info = None
        if args.repad_vacuum:
            structure, repad_info = M.repad_vacuum(structure)
        try:
            res = gamma_point_stability(structure, calc)
        except Exception as e:
            res = {"error": str(e)}
        res["index"] = r["index"]
        res["used_relaxed_structure"] = used_relaxed
        res["repad_vacuum"] = repad_info
        results.append(res)
        print(res, flush=True)

    os.makedirs(M.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(M.EVAL_RUNS, f"mlip_phonon_{out_label}.json")
    with open(out_path, "w") as f:
        json.dump({"label": out_label, "supercell_matrix": SUPERCELL_MATRIX,
                   "imag_freq_tol_K": IMAG_FREQ_TOL_K, "model": M.ORB_MODEL_NAME,
                   "results": results}, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
