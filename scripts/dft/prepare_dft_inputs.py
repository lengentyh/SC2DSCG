"""Write DFT input pickles directly from a chosen set of screened structures.

`workflow_DFT.py` does no filtering: it unpickles `{tag: [pymatgen Structure]}`
and `{tag: [n_atoms]}` and submits each structure. So sending a specific
screened subset to DFT is an input-file question, not a pipeline change.

It selects with the per-structure flags the prescreen already wrote
(eval/runs/flags_<label>.json), so nothing is recomputed or re-filtered.

Geometry source, and this is the important choice:

  --geometry as_generated (DEFAULT) the raw generated structure from the .pt.
                          REQUIRES --gen_pt, and must run in $ENV_MAIN -- the
                          as_generated path imports eval/common.py ->
                          eval_utils -> hydra, which the MLIP env lacks.
  --geometry relaxed      the ML-RELAXED structure, i.e. the geometry whose
                          E_hull and phonons were actually computed, taken from
                          mlip_energy_<label>.json::relaxed_structure_cif.
                          Fewer ionic steps; a different starting point.

DEFAULT SELECTION: `sun` -- S.U.N. (stable, unique and novel). The paper's DFT
set used `--select sun+lg --geometry as_generated` (S.U.N. AND kept its layer
group through the ML relaxation):

    python scripts/dft/prepare_dft_inputs.py --label <label> --tag <tag> \
        --select sun+lg --gen_pt runs/eval_gen_<label>.pt \
        --out_dir saved_data_for_DFT/saved_data_before_DFT_<input_set> [--append]

<label> is the prescreen label (eval/prescreen.sh --label); <tag> is the short
motif name used in the DFT job names. --list shows every selection with live
counts; --require/--exclude take raw flag names for other combinations.

The output directory must be named saved_data_before_DFT_<input_set>, the only
pattern load_lattice_data.py finds (default:
saved_data_for_DFT/saved_data_before_DFT_<label>). Copy it to the machine that
runs workflow_DFT.py (FILTERING.md Part 2) and set special_lattice_list /
input_set there to match.
"""
import argparse
import json
import os
import pickle
import sys
from datetime import datetime

EVAL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "eval")

# Named selections, so nobody has to remember flag names. `stable` means the
# project standard: E_hull < 0.2 AND Gamma-phonon-stable.
#   name -> (require, exclude, one-line description)
PRESETS = {
    "stable":       (["stable_ehull_gamma"], [],
                     "stable: E_hull < 0.2 AND Gamma-phonon-stable"),
    "stable+lg":    (["stable_ehull_gamma", "layer_group_preserved"], [],
                     "stable AND kept its layer group through ML relaxation"),
    "stable-no-lg": (["stable_ehull_gamma"], ["layer_group_preserved"],
                     "stable but LOST its layer group (the control set)"),
    "sun":          (["sun_structure"], [],
                     "S.U.N.: stable, unique and novel"),
    "sun+lg":       (["sun_structure", "layer_group_preserved"], [],
                     "S.U.N. AND kept its layer group"),
    "novel-stable": (["stable_ehull_gamma", "novel"], [],
                     "stable AND novel vs the training set"),
    "screened":     (["geometry_ok"], [],
                     "everything past validity + the geometry filter (large)"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True,
                    help="prescreen label of the generated population")
    ap.add_argument("--tag", required=True,
                    help="key inside the pickles; must match special_lattice_list "
                         "in workflow_DFT.py, e.g. cuprate")
    ap.add_argument("--select", choices=sorted(PRESETS), default="sun",
                    help="named selection; run --list to see them with counts. "
                         "DEFAULT: sun (S.U.N. -- stable, unique and novel), the "
                         "project standard for what goes to DFT.")
    ap.add_argument("--list", action="store_true",
                    help="show the named selections and how many structures each "
                         "would give for --label, then exit")
    ap.add_argument("--require", nargs="+", default=None,
                    help="keep structures passing ALL of these flags "
                         "(eval/flags.py::ORDER), e.g. stable_ehull_gamma "
                         "layer_group_preserved. Overrides --select.")
    ap.add_argument("--exclude", nargs="*", default=None)
    ap.add_argument("--geometry", choices=["relaxed", "as_generated"],
                    default="as_generated",
                    help="DEFAULT as_generated: the raw generated structure. "
                         "Needs --gen_pt and $ENV_MAIN.")
    ap.add_argument("--gen_pt", default=None,
                    help="required only for --geometry as_generated")
    ap.add_argument("--out_dir", default=None,
                    help="must be named saved_data_before_DFT_<input_set> "
                         "(default saved_data_for_DFT/saved_data_before_DFT_<label>)")
    ap.add_argument("--append", action="store_true",
                    help="merge this tag INTO an existing --out_dir instead of "
                         "overwriting it, so several motifs can share one "
                         "submission. Dict order follows the order you run the "
                         "commands in, and workflow_DFT.py submits in that "
                         "order -- so run your motifs in the order you want "
                         "them queued. Re-running the same tag replaces it.")
    ap.add_argument("--eval_dir", default=EVAL,
                    help="the evaluation suite whose flags.py/common.py are imported and "
                         "whose runs/ holds the screening results (default: the repo's eval/)")
    args = ap.parse_args()

    sys.path.insert(0, args.eval_dir)
    import flags as FL
    fl = FL.load(args.label)

    def count(req, exc):
        k = None
        for nm in req:
            sset = set(fl.get(nm, []))
            k = sset if k is None else k & sset
        for nm in exc:
            k -= set(fl.get(nm, []))
        return len(k or ())

    if args.list:
        print(f"selections available for label '{args.label}':\n")
        print(f"  {'--select':<14}{'n':>8}   description")
        print("  " + "-" * 68)
        for nm in sorted(PRESETS):
            req, exc, desc = PRESETS[nm]
            missing = [f for f in req + exc if not fl.get(f)]
            n = count(req, exc) if not missing else None
            shown = f"{n:,}" if n is not None else "n/a"
            print(f"  {nm:<14}{shown:>8}   {desc}")
            if missing:
                print(f"  {'':<14}{'':>8}   (needs flags not yet computed: {', '.join(missing)})")
        print("\n  flags present for this label: "
              + ", ".join(sorted(k for k, v in fl.items() if v)))
        return

    if args.require is None:
        args.require, preset_exc, desc = PRESETS[args.select]
        if args.exclude is None:
            args.exclude = preset_exc
        dflt = "  [DEFAULT]" if args.select == "sun" else ""
        print(f"selection '{args.select}': {desc}{dflt}")
    args.exclude = args.exclude or []

    keep = None
    for name in args.require:
        s = set(fl.get(name, []))
        if not s:
            raise SystemExit(f"flag '{name}' is empty for '{args.label}'. "
                             f"Non-empty flags: {sorted(k for k, v in fl.items() if v)}")
        print(f"  require {name:<26} {len(s):>7,}")
        keep = s if keep is None else keep & s
    for name in args.exclude:
        s = set(fl.get(name, []))
        print(f"  exclude {name:<26} {len(s):>7,}")
        keep -= s
    keep = sorted(keep)
    print(f"  -> selected                    {len(keep):>7,}")
    if not keep:
        raise SystemExit("nothing survives the requested flag combination")

    from pymatgen.core import Structure
    structures, missing = [], []
    if args.geometry == "relaxed":
        path = os.path.join(args.eval_dir, "runs", f"mlip_energy_{args.label}.json")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}; run the MLIP relaxation first")
        cifs = {r["index"]: r.get("relaxed_structure_cif")
                for r in json.load(open(path))["results"]}
        for i in keep:
            cif = cifs.get(i)
            if not cif:
                missing.append(i)
                continue
            structures.append(Structure.from_str(cif, fmt="cif"))
    else:
        if not args.gen_pt:
            raise SystemExit("--geometry as_generated requires --gen_pt")
        sys.path.insert(0, args.eval_dir)
        import common as C
        crys, _ = C.load_generated_pt(args.gen_pt)
        for i in keep:
            st = C.crystal_dict_to_structure(crys[i]) if i < len(crys) else None
            if st is None:
                missing.append(i)
                continue
            structures.append(st)

    if missing:
        print(f"  WARNING: {len(missing)} selected structures had no "
              f"{args.geometry} geometry and were skipped")

    out_dir = args.out_dir or os.path.join("saved_data_for_DFT",
                                           f"saved_data_before_DFT_{args.label}")
    if not os.path.basename(os.path.normpath(out_dir)).startswith("saved_data_before_DFT_"):
        print(f"  WARNING: {out_dir} is not named saved_data_before_DFT_<input_set>; "
              f"load_lattice_data.py / workflow_DFT.py will not find it")
    os.makedirs(out_dir, exist_ok=True)

    def _merge(fname, payload, binary=True):
        """Write {tag: payload}, merging into an existing file under --append.

        dict insertion order is preserved, so the order the commands are run in
        becomes the order workflow_DFT.py iterates special_lattice_list and
        therefore the order jobs are submitted.
        """
        path = os.path.join(out_dir, fname)
        existing = {}
        if args.append and os.path.exists(path):
            if binary:
                with open(path, "rb") as fh:
                    existing = pickle.load(fh)
            else:
                with open(path) as fh:
                    existing = json.load(fh)
            if args.tag in existing:
                print(f"  note: replacing existing tag '{args.tag}' in {fname}")
        existing[args.tag] = payload
        if binary:
            with open(path, "wb") as fh:
                pickle.dump(existing, fh)
        else:
            with open(path, "w") as fh:
                json.dump(existing, fh, indent=1)
        return list(existing)

    _merge("atoms_list_lattice.pkl", structures)
    tags = _merge("num_list_lattice.pkl", [len(s) for s in structures])
    # provenance, so a submitted batch can always be traced back. Keyed by tag,
    # so one directory can carry several motifs.
    _merge("selection.json",
           {"label": args.label, "geometry": args.geometry,
            "require": args.require, "exclude": args.exclude,
            "n_selected": len(keep), "n_written": len(structures),
            "source_indices": keep, "skipped_indices": missing,
            "written_utc": datetime.utcnow().isoformat() + "Z"},
           binary=False)

    print(f"\nWrote {out_dir}/")
    print(f"  atoms_list_lattice.pkl   tags now present, in submission order:")
    for t in tags:
        mark = "  <- just written" if t == args.tag else ""
        print(f"                             {t}{mark}")
    print(f"  num_list_lattice.pkl     matching atom counts")
    print(f"  selection.json           provenance per tag, incl. source_indices")
    print(f"\nGeometry: {args.geometry.upper()}"
          + ("  (the geometry whose E_hull and phonons were computed;"
             " NOT the project default)"
             if args.geometry == "relaxed"
             else "  (raw generated -- the project default)"))
    print(f"Next: copy {out_dir} to the machine running workflow_DFT.py and set")
    print(f"      special_lattice_list = {tags}")
    if len(tags) > 1:
        print(f"      load_lattice_data(data_type=..., input_set=...) must point here")


if __name__ == "__main__":
    main()
