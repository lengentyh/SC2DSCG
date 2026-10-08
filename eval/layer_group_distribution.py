"""Layer-group occurrence distribution: generated (valid samples, layer group
detected via spglib at symprec=0.1) vs. training data (cached labels,
symprec=0.1, conf/data/alex_2d.yaml tolerance) -- reuses tier1_5_metrics.py's
evaluate_generated so the population/convention exactly matches this run's
already-reported JSD_G number. Counts only (no plotting) -- see plot_layer_group_distribution.py.

Run under the main environment, from this directory:
    python layer_group_distribution.py --gen_pt <path to eval_gen_*.pt> --label <name>
"""
import argparse
import json
import os
from collections import Counter

import common as C
from tier1_5_metrics import evaluate_generated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    print("Recomputing validity + layer-group detection (same as tier1_5_metrics.py) ...", flush=True)
    rows = evaluate_generated(args.gen_pt)
    valid_rows = [r for r in rows if r.get("valid")]
    gen_counts = Counter(r["detected_lg"] for r in valid_rows if r.get("detected_lg") is not None)
    print(f"{len(valid_rows)} valid samples (of {len(rows)} generated), "
          f"{sum(gen_counts.values())} with a detected layer group", flush=True)

    print("Loading training set ...", flush=True)
    train_rows = C.load_ground_truth("train")
    train_counts = Counter(r["layer_group"] for r in train_rows)

    out = {
        "label": args.label,
        "gen_pt": args.gen_pt,
        "n_generated": len(rows),
        "n_valid_generated": len(valid_rows),
        "n_train": len(train_rows),
        "gen_counts": {str(k): v for k, v in sorted(gen_counts.items())},
        "train_counts": {str(k): v for k, v in sorted(train_counts.items())},
    }
    os.makedirs(C.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(C.EVAL_RUNS, f"layer_group_dist_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
