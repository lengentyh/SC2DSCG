"""Re-split the Alex2D data 70/15/15 after removing the excluded layer groups.

    python training_data_prep/resplit_alex2d.py \
        --in_dir training_data/alex_2d_all80 --out_dir training_data/alex_2d

The layer group of a structure is only known once its cache record exists
(build_alex2d_cache.py), so the exclusion (exclude_layer_groups in
conf/data/alex_2d.yaml) cannot be applied by prepare_alex2d.py. This script pools
the records of the three input splits (in train, val, test order), drops the
excluded groups, and splits the rest with the same shuffle as prepare_alex2d.py
(RandomState(seed).permutation, first 70% train, next 15% val, rest test). A
record depends only on its structure, so records are reused as they are. Writes
{split}.csv (the input CSV rows, all columns), {split}_ori.pt and the tables
(sg_info.pt, marginals).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("PROJECT_ROOT", ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from training_data_prep.build_alex2d_cache import build_tables  # noqa: E402

SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", default=os.path.join(ROOT, "training_data", "alex_2d_all80"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "training_data", "alex_2d"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = OmegaConf.load(os.path.join(ROOT, "conf", "data", "alex_2d.yaml"))
    excluded = set(cfg.exclude_layer_groups)
    records, rows = [], []
    for split in SPLITS:
        recs = torch.load(os.path.join(args.in_dir, f"{split}_ori.pt"), map_location="cpu", weights_only=False)
        df = pd.read_csv(os.path.join(args.in_dir, f"{split}.csv")).set_index("material_id", drop=False)
        kept = [r for r in recs if r["spacegroup"] not in excluded]
        print(f"{split}: {len(recs)} records, {len(recs) - len(kept)} in excluded groups", flush=True)
        records += kept
        rows.append(df.loc[[r["mp_id"] for r in kept]])
    rows = pd.concat(rows).reset_index(drop=True)
    assert len(set(rows["material_id"])) == len(records)

    perm = np.random.RandomState(args.seed).permutation(len(records))
    n = len(records)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    parts = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    os.makedirs(args.out_dir, exist_ok=True)
    for split, idx in parts.items():
        rows.iloc[idx].to_csv(os.path.join(args.out_dir, f"{split}.csv"), index=False)
        torch.save([records[i] for i in idx], os.path.join(args.out_dir, f"{split}_ori.pt"))
        print(f"{split}: {len(idx)} ({len(idx) / n:.1%}) -> {args.out_dir}", flush=True)
    print(f"total {n}")
    build_tables(cfg, args.out_dir, args.out_dir)


if __name__ == "__main__":
    main()
