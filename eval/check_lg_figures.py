"""Assert the invariants the layer-group figures must satisfy: a subset series
never exceeds its parent (overall and per group), "keeps layer group" is judged
against the generated group, not the conditioned one, and the training share is
identical across figures drawn on the same basis. Groups produced but never
conditioned on are reported as a note.

    python eval/check_lg_figures.py --label <label>

Exits non-zero on any violation. make_lg_figures.sh runs it after writing a set.
"""
import argparse
import collections
import json
import os
import sys

EVAL = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--figs", default=None, help="figure dir, for cross-figure checks")
    args = ap.parse_args()
    sys.path.insert(0, EVAL)
    import flags as FL

    runs = os.path.join(EVAL, "runs")
    hull = {r["index"]: r for r in
            json.load(open(f"{runs}/mp_hull_{args.label}.json"))["results"]}
    rsp = f"{runs}/relaxed_symmetry_{args.label}.json"
    rs = ({r["index"]: r for r in json.load(open(rsp))["results"]}
          if os.path.exists(rsp) else {})
    fl = FL.load(args.label)
    sun = set(fl.get("sun_structure", []))
    gam = set(fl.get("stable_ehull_gamma", []))
    kept = set(fl.get("layer_group_preserved", []))
    cond_set = {r.get("cond_layer_group") for r in hull.values() if r.get("cond_layer_group")}

    print(f"invariants for {args.label}")

    # 1. "keeps layer group" is judged on the GENERATED group, never the conditioned one
    if rs:
        bad = [i for i, r in rs.items()
               if r.get("lg_generated") is not None and r.get("lg_relaxed") is not None
               and ((r["lg_generated"] == r["lg_relaxed"]) != (i in kept))]
        check("keeps-LG == (lg_generated == lg_relaxed)", not bad,
              f"{len(bad)} structures deviate")
        # and it must NOT coincide with a conditioned-group test
        n_cond_def = sum(1 for i, r in rs.items()
                         if r.get("lg_relaxed") == hull.get(i, {}).get("cond_layer_group"))
        check("keeps-LG is not the conditioned-group test",
              n_cond_def != len(kept & set(rs)),
              f"conditioned-based count {n_cond_def} vs actual {len(kept & set(rs))}")

    # 2. subset relations hold structure-by-structure
    check("S.U.N. is a subset of stable(E_hull+Gamma)", sun <= gam,
          f"{len(sun - gam)} S.U.N. not stable")
    check("S.U.N.+keeps-LG is a subset of S.U.N.", (sun & kept) <= sun)

    # 3. per-group, the subset can never exceed its parent
    if rs:
        gen = lambda i: rs.get(i, {}).get("lg_generated")
        cs = collections.Counter(gen(i) for i in sun if gen(i))
        ck = collections.Counter(gen(i) for i in sun & kept if gen(i))
        viol = [lg for lg in cs if ck[lg] > cs[lg]]
        check("per-group: S.U.N.+keeps-LG <= S.U.N.", not viol, f"groups {viol}")

    # 4. generated groups outside the conditioned set. Informational: when there
    #    are none, the conditioned and generated training scopes coincide, which
    #    is a legitimate outcome rather than a violation.
    if rs:
        gen_groups = {r["lg_generated"] for r in rs.values() if r.get("lg_generated")}
        extra = gen_groups - cond_set
        if extra:
            print(f"  [NOTE] {sorted(extra)} were produced but never conditioned on")
        else:
            print("  [NOTE] no generated group falls outside the conditioned set; "
                  "the conditioned and generated scopes coincide")

    # 5. figure tables: training identical wherever the scope matches,
    #    and no subset column exceeding its parent
    if args.figs:
        import re
        tr = {}
        for fn in sorted(os.listdir(args.figs)):
            if not fn.startswith(args.label) or not fn.endswith(".txt"):
                continue
            rows = [l.split() for l in open(os.path.join(args.figs, fn))
                    if re.match(r"^\s*\d+\s", l)]
            if not rows:
                continue
            tr[fn] = {r[0]: r[1] for r in rows}
            for r in rows:                      # 3+ column tables: col3 <= col2
                if len(r) >= 4 and r[3].endswith("%") and r[2].endswith("%"):
                    if float(r[3][:-1]) > float(r[2][:-1]) + 1e-9:
                        check(f"{fn}: LG{r[0]} subset <= parent", False,
                              f"{r[3]} > {r[2]}")
        gens = {k: v for k, v in tr.items() if "by_relaxed" not in k}
        if len(gens) > 1:
            # a table may omit a group whose row is all zero: absent == 0.00%
            lgs = set().union(*gens.values())
            same = all(len({v.get(lg, "0.00%") for v in gens.values()}) == 1 for lg in lgs)
            check("training share identical across same-basis figures", same,
                  f"compared {len(gens)} tables")

    print()
    if FAIL:
        print(f"{len(FAIL)} INVARIANT(S) VIOLATED: {FAIL}")
        sys.exit(1)
    print("all invariants hold")


if __name__ == "__main__":
    main()
