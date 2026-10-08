"""Apply the geometric prescreen (eval/prescreen_structures.py) as an actual
FILTER, writing a new ``valid_structures_<label>_prescreen_<variant>*.json``
that every downstream stage (mlip_relax_energy / mlip_phonon / build_mp_hull /
sun_metrics) can consume unchanged by just passing the new label.

The normal pipeline does not need this script: the same criteria are enforced
by default inside ``export_valid_structures.py`` (see eval/README.md, "Which
script does which screening, in order"). Use it to build the ``--variant c2db``
(k=1.35) population for a k-sensitivity study, which the default path does not
produce. Rows are kept in their original order, ``gen_pt`` is carried over, and
``n_valid`` is the kept count.

``--variant`` selects which single-monolayer cutoff to enforce:
  alex2d  (default) k=2.342, this project's own calibration on the full
                    Alex2D training set (eval/monolayer_k_full_train/)
  c2db              k=1.35, the C2DB literature value
Both variants always enforce the same close-contact criterion
(min d_ij/(r_i+r_j) >= 0.8094, the P1 of the real Alex2D training set).

Naming: without ``--limit`` the output label is
``<label>_prescreen_<variant>_full`` (every passing structure); with
``--limit N`` it is ``<label>_prescreen_<variant>`` (the first N passing).

    python filter_prescreen.py --label <label> --variant c2db
    python filter_prescreen.py --label <label> --variant c2db --limit 1000
"""
import argparse
import json
import os

import mlip_common as M

VARIANTS = ("alex2d", "c2db")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True,
                    help="base label, i.e. valid_structures_<label>.json + prescreen_<label>.json")
    ap.add_argument("--variant", default="alex2d", choices=VARIANTS,
                    help="which single-monolayer k to enforce (default: alex2d, k=2.342)")
    ap.add_argument("--limit", type=int, default=None,
                    help="keep only the first N passing structures (default: keep all)")
    ap.add_argument("--out_label", default=None, help="override the output label")
    args = ap.parse_args()

    base_path = os.path.join(M.EVAL_DATA, f"valid_structures_{args.label}.json")
    pre_path = os.path.join(M.EVAL_RUNS, f"prescreen_{args.label}.json")
    with open(base_path) as f:
        base = json.load(f)
    with open(pre_path) as f:
        pre = json.load(f)

    flag = f"passes_prescreen_{args.variant}"
    passing = {r["index"] for r in pre["results"] if r[flag]}
    kept = [r for r in base["structures"] if r["index"] in passing]
    if args.limit is not None:
        kept = kept[:args.limit]

    out_label = args.out_label or (
        f"{args.label}_prescreen_{args.variant}" if args.limit is not None
        else f"{args.label}_prescreen_{args.variant}_full")
    out_path = os.path.join(M.EVAL_DATA, f"valid_structures_{out_label}.json")
    with open(out_path, "w") as f:
        json.dump({"gen_pt": base["gen_pt"], "n_valid": len(kept), "structures": kept}, f)

    n_base = len(base["structures"])
    print(f"label={args.label} variant={args.variant} k_monolayer="
          f"{pre['monolayer_ks'][args.variant]} k_collision={pre['k_collision']:.4f}")
    print(f"  valid                {n_base}")
    print(f"  no_close_contact     {pre['n_no_close_contact']}"
          f" ({100.0 * pre['n_no_close_contact'] / max(n_base, 1):.1f}%)")
    print(f"  single_monolayer     {pre[f'n_single_monolayer_{args.variant}']}"
          f" ({100.0 * pre[f'n_single_monolayer_{args.variant}'] / max(n_base, 1):.1f}%)")
    print(f"  passes both          {pre[f'n_passes_prescreen_{args.variant}']}"
          f" ({100.0 * pre[f'n_passes_prescreen_{args.variant}'] / max(n_base, 1):.1f}%)")
    print(f"  written              {len(kept)} -> {out_path}")
    print(f"  downstream label     {out_label}")


if __name__ == "__main__":
    main()
