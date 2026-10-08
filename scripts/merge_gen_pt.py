"""Merge N eval_gen_<label>.pt shards (produced by parallel single-GPU
scripts/generation.py array-job tasks) into one file, by concatenating each
tensor field along dim 0. Every field in this format (frac_coords/atom_types/
lengths/angles/num_atoms/spacegroups/site_symmetries) is already a flat
concatenation over crystals/atoms, so plain torch.cat is correct regardless of
per-atom vs. per-crystal granularity -- no batch boundaries need to be tracked.

    python scripts/merge_gen_pt.py --inputs eval_gen_a.pt eval_gen_b.pt --out eval_gen_merged.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payloads = [torch.load(p, map_location="cpu") for p in args.inputs]
    tensor_keys = [k for k, v in payloads[0].items() if torch.is_tensor(v)]
    merged = {k: torch.cat([p[k] for p in payloads], dim=0) for k in tensor_keys}
    merged["eval_setting"] = [p.get("eval_setting") for p in payloads]
    merged["merged_from"] = args.inputs

    n_crys = merged["num_atoms"].shape[0] if "num_atoms" in merged else None
    print(f"Merged {len(args.inputs)} shards -> {n_crys} crystals, keys: {tensor_keys}")
    torch.save(merged, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
