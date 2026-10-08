"""The complete screening funnel for one run, as counts and as a percentage of
everything generated.

Answers "how many structures survive each filter, out of the N I generated?" in
one place. Every stage is recomputed from the generation .pt where it can be
(construction, validity, geometry filter) so the numbers are authoritative and
match sun_metrics.py by construction; the stages that need expensive artifacts
(relaxation, phonons, hull, uniqueness/novelty) are read from the JSONs those
stages already wrote. The unique and U.N. rows come from metrics_<label>.json
(tier1_5_metrics.py), which prescreen.sh does not run; without that file the
two rows print n/a.

Two caveats the table itself states:

  - Uniqueness/novelty and stability are PARALLEL branches of the funnel, not
    sequential. S.U.N. is their intersection. So the stability rows are not a
    narrowing of the U.N. row, and the "of previous" column is blank from
    "relaxation converged" down.
  - Novelty is only tested on the unique survivors (tier1_5_metrics.py sets
    is_novel = False whenever is_unique is False), so the novel count IS the
    U.N. count. There is no separate "novel but not unique" population.

Run under the main environment:
    python eval/funnel_full.py --gen_pt <eval_gen_*.pt> --label <label>
"""
import argparse
import json
import os

import common as C
from tier1_5_metrics import evaluate_generated


def _load(label, name, extra_dir=None):
    p = os.path.join(C.EVAL_RUNS, f"{name}_{label}.json")
    if not os.path.exists(p) and extra_dir:
        p = os.path.join(extra_dir, f"{name}_{label}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def build(gen_pt, label, extra_dir=None, geometry_filter=True):
    rows = evaluate_generated(gen_pt)
    n_gen = len(rows)

    valid_idx = []
    n_constructed = n_comp = n_struct = 0
    for i, r in enumerate(rows):
        n_constructed += bool(r.get("constructed"))
        n_comp += bool(r.get("comp_valid"))
        n_struct += bool(r.get("struct_valid"))
        if r.get("valid"):
            valid_idx.append(i)

    n_ncc = n_mono = 0
    screened_idx = []
    for i in valid_idx:
        if not geometry_filter:
            screened_idx.append(i)
            continue
        ncc, mono, ok = C.geometry_validity(rows[i]["structure"])
        n_ncc += ncc
        n_mono += mono
        if ok:
            screened_idx.append(i)
    screened = set(screened_idx)

    hull = _load(label, "mp_hull", extra_dir)
    phon = _load(label, "mlip_phonon", extra_dir)
    metrics = _load(label, "metrics", extra_dir)
    sun = _load(label, "sun_metrics", extra_dir)

    n_conv = n_det = n_stable_e = n_stable_eg = 0
    if hull and phon:
        ph = {r["index"]: bool(r.get("dynamically_stable"))
              for r in phon["results"] if not r.get("error")}
        for r in hull["results"]:
            i = r["index"]
            if i not in screened:
                continue
            n_conv += bool(r.get("converged"))
            eh = r.get("stable")
            # A missing phonon must NOT make a structure undetermined. Phonons
            # are gated on E_hull, so every E_hull FAILURE lacks one by design;
            # requiring it here would shrink this denominator to the passers.
            # Same rule as sun_metrics.py -- keep both in step.
            if eh is None:
                continue
            n_det += 1
            if eh:
                n_stable_e += 1
                if ph.get(i):
                    n_stable_eg += 1

    n_unique = n_un = None
    if metrics and metrics.get("UN_structure"):
        u = metrics["UN_structure"]
        base = metrics.get("n_screened") or len(screened)
        n_unique = round(u["unique_rate"] * base)
        n_un = round(u["un_structure_rate"] * base)
    n_sun = sun["SUN_structure_pct"]["n_true"] if sun else None

    return {
        "label": label,
        "gen_pt": gen_pt,
        "geometry_filter_applied": bool(geometry_filter),
        "n_generated": n_gen,
        "n_constructed": n_constructed,
        "n_comp_valid": n_comp,
        "n_struct_valid": n_struct,
        "n_valid": len(valid_idx),
        "n_no_close_contact": n_ncc if geometry_filter else None,
        "n_single_monolayer": n_mono if geometry_filter else None,
        "n_geometry_ok": len(screened),
        "n_unique": n_unique,
        "n_unique_and_novel": n_un,
        "n_relaxation_converged": n_conv,
        "n_stability_determined": n_det,
        "n_stable_ehull": n_stable_e,
        "n_stable_ehull_and_gamma": n_stable_eg,
        "n_sun_structure": n_sun,
        "k_collision": C.K_COLLISION,
        "monolayer_k": C.MONOLAYER_K,
    }


ROWS = [
    ("generated", "n_generated", True),
    ("constructed", "n_constructed", True),
    ("  - composition valid (SMACT)", "n_comp_valid", False),
    ("  - structure valid (NN 0.5-7.5A)", "n_struct_valid", False),
    ("VALID (comp AND struct)", "n_valid", True),
    ("  - no close contact (rho>=0.809)", "n_no_close_contact", False),
    ("  - single 2D component (k=2.342)", "n_single_monolayer", False),
    ("GEOMETRY FILTER (both)", "n_geometry_ok", True),
    ("unique (dedup)", "n_unique", True),
    ("U.N. (unique AND novel)", "n_unique_and_novel", True),
    ("relaxation converged", "n_relaxation_converged", None),
    ("stability determined", "n_stability_determined", None),
    ("STABLE (E_hull<0.2)", "n_stable_ehull", None),
    ("STABLE (E_hull AND Gamma)", "n_stable_ehull_and_gamma", None),
    ("S.U.N. (stable AND U.N.)", "n_sun_structure", None),
]


def table(f):
    n0 = f["n_generated"]
    print(f"\n{f['label']}   (geometry filter "
          f"{'ON' if f['geometry_filter_applied'] else 'OFF'})")
    print(f"  {'stage':36s} {'count':>7s} {'% of generated':>15s} {'% of previous':>14s}")
    print("  " + "-" * 76)
    prev = n0
    for name, key, chain in ROWS:
        v = f.get(key)
        if v is None:
            print(f"  {name:36s} {'n/a':>7s} {'':>15s} {'':>14s}")
            continue
        pct = 100.0 * v / n0 if n0 else 0.0
        if chain is True:
            of_prev = f"{100.0 * v / prev:.2f}%" if prev else "-"
            prev = v
        elif chain is False:
            of_prev = f"{100.0 * v / prev:.2f}%" if prev else "-"
        else:
            of_prev = ""
        print(f"  {name:36s} {v:>7d} {pct:>14.2f}% {of_prev:>14s}")
    print("  " + "-" * 76)
    print("  U.N. and stability are PARALLEL branches; S.U.N. is their intersection,")
    print("  so 'of previous' is blank from 'relaxation converged' down. Novelty is")
    print("  only tested on unique survivors, so the novel count IS the U.N. count.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--extra_dir", default=None,
                    help="fallback directory for artifacts not under eval/runs")
    ap.add_argument("--no_geometry_filter", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    f = build(args.gen_pt, args.label, args.extra_dir,
              geometry_filter=not args.no_geometry_filter)
    table(f)
    out = args.out or os.path.join(C.EVAL_RUNS, f"funnel_full_{args.label}.json")
    with open(out, "w") as fh:
        json.dump(f, fh, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
