"""Final Stable / S.U.N. combination (see eval/README.md),
matching SLayerGen's own Table 4 (Alex2D dataset) format as closely as
possible (arXiv:2605.08262 Sec 5 "Metrics" + Table 4; see build_mp_hull.py's
docstring for the quoted text).

Combines three already-independently-run pieces (never recomputes their
underlying MLIP calls):
  - tier1_5_metrics.py's uniqueness/novelty machinery, RE-RUN here (not
    reloaded) because tier1_5_metrics.py deliberately does not persist
    per-sample flags to disk (`metrics_<label>.json` only keeps the
    aggregate rate) -- evaluate_generated()/validity are pure/deterministic
    (no RNG), so re-running reproduces the exact same valid-sample set/order.
  - mlip_relax_energy.py -> build_mp_hull.py's mp_hull_<label>.json (E_hull).
  - mlip_phonon.py's mlip_phonon_<label>.json (Gamma-point dynamical
    stability).

Per the paper's exact Sec 5 text: "stability" = (1) E_hull < 200 meV/atom
AND (2) dynamically stable Gamma-point phonons. The paper reports BOTH the
hull-only rate ("Ehull" column) and the hull-AND-phonon rate ("EhullGamma"
column) as separate "Stable (%)" columns, and uses the latter (full AND) to
define "S.U.N." (%) Structure/Template -- reproduced identically here.

Denominator convention: Stable/S.U.N. rates are reported over the structures
whose stability was determined (an E_hull result exists), i.e. the population
`mlip_relax_energy.py` was run on -- every geometry-passing valid structure, or
the first N with the prescreen's --limit (SLayerGen evaluates 1,000 valid
structures per model). This is not the full valid-sample count that
tier1_5_metrics.py's Validity/JSD_G/W_*/U.N. numbers use; the saved output
states the denominator explicitly.

Run under `sc2dscg` (same env as tier1_5_metrics.py):
    python sun_metrics.py --gen_pt <path to eval_gen_*.pt> --label <label>
"""
import argparse
import json
import os

import common as C
import flags as FL
from tier1_5_metrics import (
    apply_geometry_filter,
    evaluate_generated,
    uniqueness_novelty_structure,
    uniqueness_novelty_template,
)


def _rate(flags):
    determined = [f for f in flags if f is not None]
    n_true = sum(1 for f in determined if f)
    return {
        "n_determined": len(determined),
        "n_true": n_true,
        "rate_of_determined_pct": 100.0 * n_true / len(determined) if determined else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--no_geometry_filter", action="store_true",
                    help="do NOT enforce the geometry filter (close contact + single 2D "
                         "component) before dedup/novelty and the stability combination. "
                         "Off by default: the filter IS enforced. Ablation only.")
    args = ap.parse_args()

    print("Recomputing validity + layer-group detection (same as tier1_5_metrics.py) ...", flush=True)
    rows = evaluate_generated(args.gen_pt)
    valid_indices = [i for i, r in enumerate(rows) if r.get("valid")]
    valid_rows = [rows[i] for i in valid_indices]
    print(f"{len(valid_rows)} valid samples (of {len(rows)} generated)", flush=True)

    # Screening stage between validity and dedup. Everything below -- uniqueness,
    # novelty, and the Stable/S.U.N. combination -- is computed on the survivors.
    # U.N. must be RECOMPUTED rather than subsetted from an unfiltered run: dedup
    # is order-dependent, so removing a kept representative promotes the structure
    # that was previously marked its duplicate. The per-structure E_hull/phonon
    # results ARE safely subsetted, since each is independent of the population.
    n_valid_prefilter = len(valid_rows)
    if args.no_geometry_filter:
        geom_counts = None
        print("GEOMETRY FILTER DISABLED (--no_geometry_filter).", flush=True)
    else:
        print("Applying geometry filter (close contact + single 2D component) ...", flush=True)
        screened, geom_counts = apply_geometry_filter(valid_rows)
        keep = {id(r) for r in screened}
        valid_indices = [i for i, r in zip(valid_indices, valid_rows) if id(r) in keep]
        valid_rows = screened
        print(f"  rho>={C.K_COLLISION:.4f}: {geom_counts['n_no_close_contact']}"
              f"/{n_valid_prefilter}   single 2D component @ k={C.MONOLAYER_K}: "
              f"{geom_counts['n_single_monolayer']}/{n_valid_prefilter}   "
              f"both: {geom_counts['n_geometry_ok']}/{n_valid_prefilter}", flush=True)

    print("Loading training set (for U.N. rate) ...", flush=True)
    train_rows = C.load_ground_truth("train")
    print("Computing U.N. Structure/Template flags ...", flush=True)
    un_struct = uniqueness_novelty_structure(valid_rows, train_rows)
    un_templ = uniqueness_novelty_template(valid_rows, train_rows)

    hull_path = os.path.join(C.EVAL_RUNS, f"mp_hull_{args.label}.json")
    phonon_path = os.path.join(C.EVAL_RUNS, f"mlip_phonon_{args.label}.json")
    with open(hull_path) as f:
        hull = json.load(f)
    with open(phonon_path) as f:
        phonon = json.load(f)
    hull_by_index = {r["index"]: r for r in hull["results"]}
    phonon_by_index = {r["index"]: r for r in phonon["results"]}

    ehull_flags, ehullg_flags, sun_struct_flags, sun_templ_flags = [], [], [], []
    for k, orig_idx in enumerate(valid_indices):
        h = hull_by_index.get(orig_idx)
        p = phonon_by_index.get(orig_idx)
        # Only a MISSING HULL makes a structure undetermined. A missing phonon is
        # EXPECTED when phonons are gated on E_hull (mlip_phonon.py
        # --only_hull_stable): a structure that failed E_hull cannot be stable
        # whatever its phonons do, so it scores False without one. Dropping it
        # would shrink the denominator to the hull-passers alone.
        if h is None:
            ehull_flags.append(None)
            ehullg_flags.append(None)
            sun_struct_flags.append(None)
            sun_templ_flags.append(None)
            continue
        eh_stable = h.get("stable")  # True / False / None (None = unconverged relax)
        ph_stable = p.get("dynamically_stable") if p is not None else None
        ehull_flags.append(eh_stable)
        if eh_stable is None:
            ehg = None                    # no E_hull verdict at all
        elif eh_stable is False:
            ehg = False                   # failed E_hull; no phonon needed
        elif ph_stable is None:
            ehg = None                    # passed E_hull but the phonon is missing
        else:
            ehg = ph_stable is True
        ehullg_flags.append(ehg)
        sun_struct_flags.append((ehg is True) and un_struct["un_flags"][k] if ehg is not None else None)
        sun_templ_flags.append((ehg is True) and un_templ["un_flags"][k] if ehg is not None else None)

    n_evaluated = sum(1 for f in ehull_flags if f is not None)
    summary = {
        "label": args.label,
        "gen_pt": args.gen_pt,
        "n_generated": len(rows),
        "n_valid": n_valid_prefilter,
        "geometry_filter": geom_counts,
        "n_screened": len(valid_rows),
        "n_evaluated_for_stability": n_evaluated,
        "note": ("Stable/S.U.N. rates below are over n_evaluated_for_stability "
                 "(structures with an E_hull verdict -- the full screened "
                 "population unless the MLIP relaxation was capped with "
                 "--limit), NOT "
                 "over n_valid. A phonon result is NOT required to be counted: "
                 "when phonons are gated on E_hull, a structure that failed "
                 "E_hull scores not-stable without one, so the denominator "
                 "stays the same gated or ungated. When geometry_filter is "
                 "non-null the population is additionally restricted to the "
                 "n_screened structures that passed it, and U.N. is computed "
                 "on those."),
        "UN_structure_rate_pct": 100.0 * un_struct["un_structure_rate"],
        "UN_template_rate_pct": 100.0 * un_templ["un_template_rate"],
        "Stable_Ehull_pct": _rate(ehull_flags),
        "Stable_EhullGamma_pct": _rate(ehullg_flags),
        "SUN_structure_pct": _rate(sun_struct_flags),
        "SUN_template_pct": _rate(sun_templ_flags),
    }

    # PERSIST THE PER-STRUCTURE FLAGS (eval/flags.py), so export_sun_cifs.py and
    # later stages need not recompute them. Sparse: only passers are recorded.
    passing = {
        "valid": valid_indices if args.no_geometry_filter else [],
        "geometry_ok": [] if args.no_geometry_filter else valid_indices,
        "unique": [valid_indices[k] for k, v in enumerate(un_struct["unique_flags"]) if v],
        "novel": [valid_indices[k] for k, v in enumerate(un_struct["novel_flags"]) if v],
        "un_structure": [valid_indices[k] for k, v in enumerate(un_struct["un_flags"]) if v],
        "un_template": [valid_indices[k] for k, v in enumerate(un_templ["un_flags"]) if v],
        "stability_determined": [valid_indices[k] for k, v in enumerate(ehull_flags)
                                 if v is not None],
        "stable_ehull": [valid_indices[k] for k, v in enumerate(ehull_flags) if v is True],
        "stable_ehull_gamma": [valid_indices[k] for k, v in enumerate(ehullg_flags)
                               if v is True],
        "sun_structure": [valid_indices[k] for k, v in enumerate(sun_struct_flags)
                          if v is True],
        "sun_template": [valid_indices[k] for k, v in enumerate(sun_templ_flags)
                         if v is True],
    }
    counts = FL.update(args.label, passing, n_generated=len(rows))
    print(f"persisted flags -> {FL.path(args.label)}")
    print(f"  {counts}")

    out_path = os.path.join(C.EVAL_RUNS, f"sun_metrics_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
