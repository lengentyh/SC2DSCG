"""Write the DFT-relaxed geometry of post-DFT survivors to CIF.

The post-DFT chain (monolayer -> dedup -> symmetry -> C_n) ends in a
`.json.gz` of records, not files. This turns that into one CIF per surviving
structure plus a `manifest_relaxed.json` (`manifest_initial.json` with
--initial) carrying the provenance needed to trace each CIF back to its DFT run.

    python eval/dft_survivors_to_cif.py \
        --input eval/data/dft_results_<label>_monolayer_dedup_symm_cn.json.gz \
        --out_dir runs/dft_cifs/<label> --name_prefix <tag>

Writes the RELAXED structure (`record["structure"]`), i.e. the geometry VASP
actually produced. Pass --initial to write the submitted geometry instead; the
status is in every filename, so both runs can share one --out_dir.

Survivors whose LAYER GROUP increased under relaxation (a different group with
more point operations -- see eval/dft_symmetry_check.py) are filed under a
`symmetry_increased/` subdirectory instead, named

    <prefix>_<idx>_<formula>_LGincrease_<from>to<to>_<status>.cif

alongside `symmetry_increased_<status>.json` recording the subset. They stay
listed in the main manifest too, with `cif` giving the path relative to
--out_dir, so the manifest remains a complete index of the survivors.
"""
import argparse
import gzip
import json
import os
import sys

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# The layer-group detector lives in the repo's own `sc2dscg` package, which is
# not installed -- eval/common.py puts the repo root on sys.path for exactly
# this reason. Do the same here so these scripts work from any cwd, without
# importing common.py (which drags in torch + hydra).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Symmetry-increased survivors are filed here, under --out_dir.
SPECIAL_SUBDIR = "symmetry_increased"


def _load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        d = json.load(fh)
    return (d["results"], d) if isinstance(d, dict) and "results" in d else (d, {})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="post-DFT .json.gz")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name_prefix", default=None,
                    help="CIF filename prefix (default: the payload's label)")
    ap.add_argument("--initial", action="store_true",
                    help="write the SUBMITTED geometry instead of the relaxed one")
    ap.add_argument("--allow_unverified", action="store_true",
                    help="with --initial, write even when the submitted geometry was "
                         "never verified by eval/dft_repair_initial_structure.py")
    ap.add_argument("--symprec", type=float, default=0.1,
                    help="symprec for the layer/space group recorded in the manifest")
    args = ap.parse_args()

    records, payload = _load(args.input)
    if args.initial:
        # The submitted geometry is only trustworthy if stage 7b verified it.
        # Writing a post-restart cell as "the unrelaxed structure" is a silent
        # error -- it looks like a valid CIF and is nearly the relaxed one.
        unver = [r for r in records
                 if str(r.get("initial_structure_source", "")).startswith("input.structure")]
        if unver:
            print(f"WARNING: {len(unver)}/{len(records)} record(s) have an UNVERIFIED "
                  "initial geometry\n"
                  "  (initial_structure_source = 'input.structure'), which is a "
                  "post-custodian-restart\n"
                  "  cell for any job that was corrected and restarted -- NOT what was "
                  "submitted.\n"
                  "  Run eval/dft_repair_initial_structure.py first, or treat these "
                  "CIFs as untrusted.\n"
                  "  See FILTERING.md stage 7b.")
            if not args.allow_unverified:
                raise SystemExit("Refusing to write; pass --allow_unverified to override.")
    prefix = args.name_prefix or payload.get("label", "dft")
    os.makedirs(args.out_dir, exist_ok=True)

    key = "initial_structure" if args.initial else "structure"
    manifest, n_bad = [], 0
    for i, r in enumerate(records):
        sd = r.get(key)
        if not sd:
            n_bad += 1
            continue
        st = Structure.from_dict(sd)
        status = "initial" if args.initial else "relaxed"
        sym = r.get("symmetry") or {}
        verdict = sym.get("layer_group_verdict")
        # A structure that relaxed INTO a higher-symmetry layer group is a
        # result worth looking at on its own, not just another survivor: the
        # generated cell was a slightly distorted version of something real.
        # Those get their own subdirectory and carry the transition in the
        # filename, so `ls` alone tells you what happened.
        if verdict == "increased":
            sub = SPECIAL_SUBDIR
            tag = f"_LGincrease_{sym.get('layer_group_initial')}to{sym.get('layer_group_relaxed')}"
        else:
            sub, tag = "", ""
        dest_dir = os.path.join(args.out_dir, sub) if sub else args.out_dir
        os.makedirs(dest_dir, exist_ok=True)

        # status is IN THE FILENAME so both geometries of the same structure can
        # sit side by side in one directory without either overwriting the
        # other; `tag` additionally marks a symmetry increase.
        name = f"{prefix}_{i:04d}_{st.composition.reduced_formula}{tag}_{status}.cif"
        st.to(filename=os.path.join(dest_dir, name), fmt="cif")
        try:
            sga = SpacegroupAnalyzer(st, symprec=args.symprec)
            sg, sgno = sga.get_space_group_symbol(), sga.get_space_group_number()
        except Exception:
            sg, sgno = None, None
        # Layer group of THIS geometry (1-80) -- the descriptor that applies to
        # a 2D material. Measured here rather than copied from the record so
        # the --initial manifest reports the initial cell's own layer group.
        try:
            from sc2dscg.common.layer_symmetry import get_layergroup_symmetry_info
            _, _si, _, _, _ = get_layergroup_symmetry_info(st, symprec=args.symprec,
                                                           num_repr=0)
            lg = int(_si["spacegroup"])
        except Exception:
            lg = None
        conv = r.get("convergence") or {}
        manifest.append({
            "cif": os.path.join(sub, name) if sub else name,
            "job_name": r.get("job_name"),
            "uuid": r.get("uuid"),
            "formula": st.composition.reduced_formula,
            "n_sites": len(st),
            "geometry": "initial" if args.initial else "relaxed",
            "energy_eV": r.get("energy_eV"),
            "energy_per_atom_eV": r.get("energy_per_atom_eV"),
            "layer_group": lg,
            "layer_group_initial": sym.get("layer_group_initial"),
            "layer_group_relaxed": sym.get("layer_group_relaxed"),
            "layer_group_order_initial": sym.get("layer_group_order_initial"),
            "layer_group_order_relaxed": sym.get("layer_group_order_relaxed"),
            "layer_group_verdict": verdict,
            "space_group": sg,
            "space_group_number": sgno,
            "n_ionic_steps": conv.get("n_ionic_steps"),
            "converged": conv.get("converged"),
            "retains_target_cn": r.get("retains_target_cn"),
            "vacuum": r.get("vacuum"),
        })

    mname = f"manifest_{'initial' if args.initial else 'relaxed'}.json"
    with open(os.path.join(args.out_dir, mname), "w") as fh:
        json.dump({"source": args.input,
                   "label": payload.get("label"),
                   "geometry": "initial" if args.initial else "relaxed",
                   "n_written": len(manifest),
                   "structures": manifest}, fh, indent=1)

    # A standalone record of the symmetry increases, so this subset can be
    # cited without re-deriving it from the full manifest. Written next to the
    # CIFs it describes, and only when there is at least one -- an empty file
    # would be indistinguishable from "this stage never ran".
    bumped = [m for m in manifest if m["layer_group_verdict"] == "increased"]
    if bumped:
        rec_dir = os.path.join(args.out_dir, SPECIAL_SUBDIR)
        os.makedirs(rec_dir, exist_ok=True)
        rname = f"symmetry_increased_{'initial' if args.initial else 'relaxed'}.json"
        with open(os.path.join(rec_dir, rname), "w") as fh:
            json.dump({"source": args.input,
                       "label": payload.get("label"),
                       "geometry": "initial" if args.initial else "relaxed",
                       "criterion": "layer group changed under relaxation to a "
                                    "group with MORE symmetry operations",
                       "n_increased": len(bumped),
                       "n_survivors_total": len(manifest),
                       "structures": bumped}, fh, indent=1)

    print(f"wrote {len(manifest)} CIFs + {mname} -> {args.out_dir}")
    for m in bumped:
        print(f"  symmetry INCREASED: {m['job_name']}  layer group "
              f"{m['layer_group_initial']} -> {m['layer_group_relaxed']}  "
              f"(order {m['layer_group_order_initial']} -> "
              f"{m['layer_group_order_relaxed']})  -> {SPECIAL_SUBDIR}/")
    if n_bad:
        print(f"  WARNING: {n_bad} record(s) had no '{key}' and were skipped")


if __name__ == "__main__":
    main()
