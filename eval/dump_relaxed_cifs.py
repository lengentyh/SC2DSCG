"""Write the RELAXED geometry of selected structures to CIF.

export_sun_cifs.py writes the AS-GENERATED structure -- the project-wide
convention, and what makes CIFs comparable across motifs -- but that is the INPUT
to the relaxation, not its output, and the two can differ substantially
(including a different layer group). E_hull and the phonons describe the RELAXED structure, so
for anything downstream this is the geometry that was actually screened.

Selection comes from the persisted flags (default `sun_structure`), falling back
to an existing export manifest when no flag store exists.

    python dump_relaxed_cifs.py --label <label> --out_dir ../runs/sun_cifs_relaxed/<label>
"""
import argparse
import json
import os

import flags as FL
import mlip_common as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--flag", default="sun_structure",
                    help="which persisted flag selects the structures")
    ap.add_argument("--manifest", default=None,
                    help="fall back to this export manifest if the flag is empty")
    ap.add_argument("--name_prefix", default=None)
    args = ap.parse_args()

    idxs = sorted(FL.load(args.label).get(args.flag, set()))
    src = f"flags_{args.label}.json [{args.flag}]"
    if not idxs and args.manifest and os.path.exists(args.manifest):
        man = json.load(open(args.manifest))
        idxs = [e["index"] for e in (man.get("structures") or man.get("selected") or [])]
        src = args.manifest
    if not idxs:
        raise SystemExit(f"no structures selected for {args.label} "
                         f"(flag '{args.flag}' empty and no usable manifest)")

    with open(os.path.join(M.EVAL_RUNS, f"mlip_energy_{args.label}.json")) as f:
        energy = {r["index"]: r for r in json.load(f)["results"]}
    sym = {}
    sp = os.path.join(M.EVAL_RUNS, f"relaxed_symmetry_{args.label}.json")
    if os.path.exists(sp):
        sym = {r["index"]: r for r in json.load(open(sp))["results"]}
    hull = {}
    hp = os.path.join(M.EVAL_RUNS, f"mp_hull_{args.label}.json")
    if os.path.exists(hp):
        hull = {r["index"]: r for r in json.load(open(hp))["results"]}

    pre = args.name_prefix or args.label
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for i in idxs:
        cif = energy.get(i, {}).get("relaxed_structure_cif")
        if not cif:
            print(f"  idx {i}: no relaxed CIF stored -- skipped")
            continue
        name = f"{pre}_{i}_relaxed.cif"
        with open(os.path.join(args.out_dir, name), "w") as fh:
            fh.write(cif)
        s, h = sym.get(i, {}), hull.get(i, {})
        rows.append({
            "index": i, "cif": name,
            "reduced_formula": h.get("reduced_formula"),
            "e_above_hull_eV_atom": h.get("e_above_hull_eV_atom"),
            "relax_converged": energy[i].get("converged"),
            "relax_steps": energy[i].get("n_steps"),
            "lg_generated": s.get("lg_generated"),
            "lg_relaxed": s.get("lg_relaxed"),
            "layer_group_preserved": s.get("layer_group_preserved"),
            "lg_relaxed_is_chiral": s.get("lg_relaxed_is_chiral"),
        })
    json.dump({
        "label": args.label, "selected_by": src,
        "geometry": "RELAXED (Orb-v3 FIRE, fixed cell, positions only)",
        "note": ("The as-generated geometry of the same structures is what "
                 "export_sun_cifs.py writes. lg_generated is the layer group every "
                 "other metric reports; lg_relaxed is what the structure is when its "
                 "E_hull and phonons were computed."),
        "n_structures": len(rows), "structures": rows,
    }, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=2)
    print(f"{args.label}: wrote {len(rows)} relaxed CIFs -> {args.out_dir}")


if __name__ == "__main__":
    main()
