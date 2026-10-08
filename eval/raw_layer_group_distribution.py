"""Layer-group distribution of the RAW generated samples (the conditioning
layer group given to the model for every one of the N generated crystals,
before any construction/validity filtering) vs. training data. Cheap: only
needs `spacegroups` from the .pt file, no CIF construction or spglib
detection -- contrast with layer_group_distribution.py, which reports the
layer group actually spglib-detected in the final structure, valid samples
only.

    python raw_layer_group_distribution.py --gen_pt <path to eval_gen_*.pt> --label <name>
"""
import argparse
import json
import os
from collections import Counter

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    crys_list, cond_lg = C.load_generated_pt(args.gen_pt)
    n = len(crys_list)
    n_missing = sum(1 for x in cond_lg if x is None)
    gen_counts = Counter(int(x) for x in cond_lg if x is not None)
    print(f"{n} raw generated samples, {n_missing} missing a conditioning layer group", flush=True)

    train_rows = C.load_ground_truth("train")
    train_counts = Counter(r["layer_group"] for r in train_rows)

    out = {
        "label": args.label,
        "gen_pt": args.gen_pt,
        "n_generated_raw": n,
        "n_train": len(train_rows),
        "gen_counts_raw": {str(k): v for k, v in sorted(gen_counts.items())},
        "train_counts": {str(k): v for k, v in sorted(train_counts.items())},
    }
    os.makedirs(C.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(C.EVAL_RUNS, f"layer_group_dist_raw_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
