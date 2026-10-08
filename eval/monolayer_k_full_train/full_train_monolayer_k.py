"""Estimate the single-monolayer k from EVERY training structure.

scripts/find_monolayer_k.py applies the recipe k = round(p99 of k_min x 1.05, 3)
to a seed-0 random sample of 2000 training rows. This applies the same recipe to all
rows, reusing k_min_for_structure / pass_rate_at_k from that script unchanged,
and reports how far a 2000-row sample can stray from the full-set value:

  full_train                   the recipe on all rows (eval/common.py::MONOLAYER_K)
  seed0_2000_subset_recomputed a seed-0 2000-row draw from the --train_pt rows
  k_proposed_over_...          the recipe on 1000 random 2000-row subsets
  train_pass_rate_*            share of training rows that are one 2D component
                               at each k, from k_min and checked directly

CPU only: ~4 min of k_min on 16 cores, plus ~20 min for the direct checks.
Run from the repo root in the `sc2dscg` env, on a CPU node:

    python eval/monolayer_k_full_train/full_train_monolayer_k.py --workers 16 \
        --train_pt training_data/alex_2d/train_ori.pt

Without --train_pt it calibrates on training_data/alex_2d_all80/train_ori.pt,
which does not reproduce MONOLAYER_K.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import find_monolayer_k as F  # noqa: E402
from p_tqdm import p_map  # noqa: E402


def summarize(k):
    v = k[~np.isnan(k)]
    pct = {p: float(np.percentile(v, p)) for p in [50, 90, 95, 99, 100]}
    return {"n_sampled": int(len(k)), "n_never_single_2d": int(np.isnan(k).sum()),
            "k_min_mean": float(v.mean()), "k_min_std": float(v.std()),
            "k_min_percentiles": pct, "k_proposed": round(pct[99] * 1.05, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--train_pt",
                    default=os.path.join(ROOT, "training_data", "alex_2d_all80", "train_ori.pt"),
                    help="training cache to calibrate on. MONOLAYER_K = 2.342 was computed "
                         "on training_data/alex_2d/train_ori.pt (layer groups 1-2 and 8-18 excluded)")
    ap.add_argument("--save_k_min", default=None,
                    help="optional .npy for the per-row k_min (NaN = never one 2D component), "
                         "in train_ori.pt row order")
    args = ap.parse_args()

    t0 = time.time()
    data = torch.load(args.train_pt, map_location="cpu")
    cifs = [r["cif"] for r in data]
    print(f"{len(cifs)} training rows, {args.workers} workers", flush=True)
    km = np.array([np.nan if k is None else k
                   for k in p_map(F.k_min_for_structure, cifs, num_cpus=args.workers)])
    if args.save_k_min:
        np.save(args.save_k_min, km)
    print(f"k_min done in {time.time() - t0:.0f} s", flush=True)

    full = summarize(km)
    random.seed(0)
    # Seed-0 2000-row draw from the --train_pt rows; the same draw as
    # find_monolayer_k.py's sample only when both read the same training cache.
    idx = random.sample(range(len(data)), 2000)
    sub = summarize(km[idx])
    rng = np.random.default_rng(0)
    boot = np.array([summarize(km[rng.choice(len(km), 2000, replace=False)])["k_proposed"]
                     for _ in range(1000)])

    ks = sorted({1.35, full["k_proposed"]})
    valid = ~np.isnan(km)
    pass_from_kmin = {f"{k:.3f}": float(np.mean(valid & (np.nan_to_num(km, nan=np.inf) <= k))) for k in ks}
    pass_direct = {f"{k:.3f}": F.pass_rate_at_k(cifs, k, num_cpus=args.workers) for k in ks}

    res = {"full_train": full, "seed0_2000_subset_recomputed": sub,
           "k_proposed_over_1000_random_2000_subsets": {
               "mean": float(boot.mean()), "std": float(boot.std()),
               "p2.5": float(np.percentile(boot, 2.5)), "p97.5": float(np.percentile(boot, 97.5)),
               "min": float(boot.min()), "max": float(boot.max())},
           "train_pass_rate_from_k_min": pass_from_kmin,
           "train_pass_rate_direct_isolate_components": pass_direct}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"wrote {os.path.relpath(args.out, ROOT)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
