"""Layer-group-resolved filtering funnel for a generation run.

Reports every pipeline stage as ``count (percentage)``, both aggregate and
per conditioned layer group. Two percentage bases, because they answer
different questions:

  * **of generated** -- absolute yield of the whole pipeline
  * **of previous**  -- pass rate of that individual filter

Complements ``summarize_constrained_by_lg.py``, which reports stability per
layer group but not the funnel that leads to it.

Validity is recomputed here with ``common.py``'s own functions (the exact
definitions ``tier1_5_metrics.py`` uses), so these are not a re-derivation.
Stability is read from ``mp_hull_<label>.json`` / ``mlip_phonon_<label>.json``
when they exist; stages past validity simply read 0 until those are produced.

    python eval/funnel_by_lg.py --motifs cuprate kagome [--label_prefix t10k_]

IMPORTANT -- matching the official denominator. ``sun_metrics.py`` treats a hull
record's ``stable`` field as True/False/**None**, where None means the Orb-v3
relaxation did not converge, and EXCLUDES those from the stability denominator.
This script does the same. Counting every structure that merely has an
``e_above_hull_eV_atom`` number instead puts the unconverged relaxations back
into the denominator and no longer matches sun_metrics.py. A phonon result
is not required to be stability-determined (phonons may be gated on E_hull);
"stable (E_hull AND Gamma)" needs a passing phonon result.
"""
import argparse
import collections
import json
import os

import common as C
import mlip_common as M

THRESH = 0.2

# chain=True  -> "of previous" is a real funnel step.
# chain=False -> a parallel sub-test of the stage above; "of previous" is its
#                pass rate among that stage, not a sequential narrowing.
STAGES = [
    ("generated", None, True),
    ("constructed", "constructed", True),
    ("  - composition valid", "comp", False),
    ("  - structure valid", "struct", False),
    ("valid (comp AND struct)", "valid", True),
    ("  - no close contact", "ncc", False),
    ("  - single 2D component", "mono", False),
    ("geometry filter (both)", "geom", True),
    ("relaxation converged", "converged", True),
    ("  - E_hull determined", lambda r: r["hstable"] is not None, False),
    ("  - phonon determined", lambda r: r["phon"] is not None, False),
    ("stability determined", "stab_det", True),
    (f"stable (E_hull<{THRESH})", "stable_e", True),
    ("stable (E_hull AND Gamma)", "stable_eg", True),
]


def build_rows(gen_pt, hull_path, phonon_path):
    crys, cond_lg = C.load_generated_pt(gen_pt)
    rows = []
    for i, (cd, lg) in enumerate(zip(crys, cond_lg)):
        st = C.crystal_dict_to_structure(cd)
        r = {"index": i, "lg": int(lg), "constructed": st is not None,
             "comp": False, "struct": False, "valid": False,
             "ncc": False, "mono": False, "geom": False}
        if st is not None:
            r["comp"], r["struct"], r["valid"] = C.validity(
                st, C.crystal_dict_atom_types(cd))
            # Geometry filter -- a real funnel step, and the
            # denominator for everything below it. Only evaluated on valid
            # structures, matching where the filter sits in the protocol.
            if r["valid"]:
                r["ncc"], r["mono"], r["geom"] = C.geometry_validity(st)
        rows.append(r)

    hull, phon, corrected = {}, {}, None
    if os.path.exists(hull_path):
        with open(hull_path) as f:
            h = json.load(f)
        corrected = h.get("mp2020_correction_applied")
        hull = {r["index"]: r for r in h["results"]}
    if os.path.exists(phonon_path):
        with open(phonon_path) as f:
            for r in json.load(f)["results"]:
                if not r.get("error"):
                    phon[r["index"]] = bool(r.get("dynamically_stable"))

    for r in rows:
        hr = hull.get(r["index"])
        # Every stage below the geometry filter is gated on it, so the chain stays
        # a real narrowing: hull/phonon records of structures the filter rejects
        # (if any) must not reappear here.
        r["converged"] = bool(r["geom"]) and (bool(hr.get("converged")) if hr else False)
        r["hstable"] = (hr.get("stable") if hr else None) if r["geom"] else None
        r["phon"] = phon.get(r["index"]) if r["geom"] else None
        # Same rule as sun_metrics.py: only an E_hull verdict is required. A
        # missing phonon is expected when phonons are gated on E_hull, and a
        # structure that failed E_hull scores not-stable without one.
        r["stab_det"] = r["hstable"] is not None
        r["stable_e"] = bool(r["stab_det"] and r["hstable"])
        r["stable_eg"] = bool(r["stable_e"] and r["phon"])
    return rows, corrected


def _get(row, key):
    return row[key] if isinstance(key, str) else key(row)


def table(rows, title):
    n0 = len(rows)
    print(f"\n{title}")
    print(f"  {'stage':28s} {'count':>6s}  {'of generated':>14s}  {'of previous':>13s}")
    print("  " + "-" * 66)
    prev = base_par = n0
    for name, key, chain in STAGES:
        k = n0 if key is None else sum(1 for r in rows if _get(r, key))
        of_gen = f"{k} ({100 * k / n0:.2f}%)" if n0 else "-"
        den = prev if chain else base_par
        of_prev = f"({100 * k / den:.2f}%)" if den else "(n/a)"
        print(f"  {name:28s} {k:>6d}  {of_gen:>14s}  {of_prev:>13s}")
        if chain and k:
            prev = base_par = k


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motifs", nargs="+", required=True)
    ap.add_argument("--label_prefix", default="t10k_",
                    help="label = <prefix><motif> (default: t10k_, the constrained "
                         "campaign's naming in scripts/constrained_campaign.sbatch)")
    ap.add_argument("--gen_dir", default=os.path.join(M.ROOT, "runs"),
                    help="directory holding eval_gen_<label>.pt (campaign) or "
                         "eval_gen_<motif>.pt (single constrained_generation.py run)")
    args = ap.parse_args()

    for motif in args.motifs:
        label = f"{args.label_prefix}{motif}"
        gen_pt = os.path.join(args.gen_dir, f"eval_gen_{label}.pt")
        if not os.path.exists(gen_pt):
            gen_pt = os.path.join(args.gen_dir, f"eval_gen_{motif}.pt")
        if not os.path.exists(gen_pt):
            raise FileNotFoundError(
                f"{gen_pt} not found. Generate it first with "
                f"scripts/constrained_generation.py --motifs {motif}, or point "
                f"--gen_dir at the directory that holds it.")
        rows, corrected = build_rows(
            gen_pt,
            os.path.join(M.EVAL_RUNS, f"mp_hull_{label}.json"),
            os.path.join(M.EVAL_RUNS, f"mlip_phonon_{label}.json"))

        print("=" * 70)
        print(f"MOTIF: {motif}    (MP2020 correction applied: {corrected})")
        if corrected is not True:
            print("  WARNING: this hull JSON was built without the MP2020 correction (or "
                  "there is no hull yet); uncorrected E_hull is biased upward.")
        table(rows, "AGGREGATE")
        by_lg = collections.defaultdict(list)
        for r in rows:
            by_lg[r["lg"]].append(r)
        for lg in sorted(by_lg):
            table(by_lg[lg], f"LAYER GROUP {lg}   (n={len(by_lg[lg])})")
        print()


if __name__ == "__main__":
    main()
