"""Rate table comparing evaluated checkpoints (read-only; uses the screening outputs).

    python scripts/checkpoint_report.py LABEL [LABEL ...] [--ref NAME=EVAL_RUNS_DIR:LABEL ...]
        [--runs_dir eval/runs] [--json OUT.json]

Per label, from <runs_dir>/{sun_metrics,relaxed_symmetry,flags}_<label>.json:
  generated, valid %, screened (valid + geometry filter), stability determined,
  Stable E_hull %, Stable E_hull+Gamma %, S.U.N. structure % and template %, U.N. %,
  relaxed structures: keep their layer group / relax into an excluded group / into p1,
  share of the stable and of the S.U.N. structures that relaxed into an excluded group,
  and Stable / S.U.N. counting only structures that did NOT relax into an excluded group
  (same denominator, so the two variants are directly comparable).
Rates are over the stability-determined structures, as in sun_metrics.json. --ref adds rows
from another evaluation folder (e.g. an earlier model) without recomputing anything.
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def row(name, runs_dir, label):
    j = lambda k: os.path.join(runs_dir, f"{k}_{label}.json")
    m = json.load(open(j("sun_metrics")))
    pct = lambda k: m[k]["rate_of_determined_pct"]
    out = {"name": name, "label": label, "generated": m["n_generated"],
           "valid_pct": 100.0 * m["n_valid"] / m["n_generated"], "screened": m.get("n_screened"),
           "determined": m["n_evaluated_for_stability"],
           "stable_ehull_pct": pct("Stable_Ehull_pct"), "stable_eg_pct": pct("Stable_EhullGamma_pct"),
           "sun_pct": pct("SUN_structure_pct"), "sun_template_pct": pct("SUN_template_pct"),
           "n_stable_eg": m["Stable_EhullGamma_pct"]["n_true"], "n_sun": m["SUN_structure_pct"]["n_true"],
           "n_det_eg": m["Stable_EhullGamma_pct"]["n_determined"], "un_pct": m.get("UN_structure_rate_pct")}
    if os.path.exists(j("relaxed_symmetry")) and os.path.exists(j("flags")):
        rs = json.load(open(j("relaxed_symmetry")))
        F = {k: set(v) for k, v in json.load(open(j("flags")))["flags"].items()}
        excl = F.get("relaxed_to_excluded_lg")
        if excl is None:                       # flag absent from the flags file: derive it
            import yaml
            with open(os.path.join(ROOT, "conf", "data", "alex_2d.yaml")) as f:
                ex_lgs = set(yaml.safe_load(f)["exclude_layer_groups"])
            excl = {r["index"] for r in rs["results"] if r.get("lg_relaxed") in ex_lgs}
        p1 = {r["index"] for r in rs["results"] if r.get("lg_relaxed") == 1}
        st, sun = F.get("stable_ehull_gamma", set()), F.get("sun_structure", set())
        d = out["n_det_eg"] or 1
        out.update({"relaxed": rs["n"], "keep_lg": rs["n_layer_group_preserved"],
                    "to_excluded": len(excl), "to_p1": len(p1),
                    "stable_to_excl_pct": 100.0 * len(st & excl) / max(len(st), 1),
                    "sun_to_excl_pct": 100.0 * len(sun & excl) / max(len(sun), 1),
                    "stable_eg_keep_pct": 100.0 * len(st - excl) / d,
                    "sun_keep_pct": 100.0 * len(sun - excl) / d})
    return out


def fmt(x, nd=1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--runs_dir", default=os.path.join(ROOT, "eval", "runs"))
    ap.add_argument("--ref", action="append", default=[], help="NAME=EVAL_RUNS_DIR:LABEL")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = [row(l, a.runs_dir, l) for l in a.labels]
    for r in a.ref:
        name, rest = r.split("=", 1)
        d, lab = rest.rsplit(":", 1)
        rows.append(row(name, d, lab))
    cols = [("name", "candidate"), ("generated", "gen"), ("valid_pct", "valid%"), ("screened", "screened"),
            ("determined", "det"), ("stable_ehull_pct", "E_hull%"), ("stable_eg_pct", "E+G%"),
            ("sun_pct", "SUN%"), ("sun_template_pct", "SUN-tmpl%"), ("un_pct", "U.N.%"),
            ("relaxed", "relaxed"), ("keep_lg", "keep LG"), ("to_excluded", "to excl."), ("to_p1", "to p1"),
            ("stable_to_excl_pct", "stable->excl%"), ("sun_to_excl_pct", "SUN->excl%"),
            ("stable_eg_keep_pct", "E+G% (no excl.)"), ("sun_keep_pct", "SUN% (no excl.)")]
    print("| " + " | ".join(h for _, h in cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(k)) for k, _ in cols) + " |")
    print("\nRates over stability-determined structures; '(no excl.)' counts only structures that kept "
          "an allowed layer group after relaxation, same denominator.")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
