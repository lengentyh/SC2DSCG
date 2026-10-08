"""Subsample a merged eval_gen_*.pt down to EXACTLY n structures per layer group.

Equalises per-group counts: generation allocates round-robin within each
chunk, so a chunk size that is not a multiple of the usable layer-group count
fills groups unevenly. Generating every group past the target and trimming it
here gives exactly n per group; the trim is unbiased, since the chunks are
independent draws from the same conditioned model.

Slices the per-crystal arrays and the per-atom arrays consistently: per-atom
fields are addressed through the cumulative num_atoms offsets, so a crystal's
atoms travel with it.

    python subsample_per_lg.py --in merged.pt --out exact.pt --per_lg 10000
"""
import argparse
import collections

import numpy as np
import torch

PER_CRYSTAL = {"lattices", "num_atoms", "spacegroups", "lengths_known",
               "angles_known", "lengths", "angles"}
PER_ATOM = {"frac_coords", "atom_types", "site_symmetries"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_lg", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0,
                    help="0 keeps the FIRST per_lg of each group in file order "
                         "(deterministic, no RNG). Any other value shuffles "
                         "within each group first.")
    args = ap.parse_args()

    d = torch.load(args.inp, map_location="cpu", weights_only=False)
    n = len(d["num_atoms"])
    lgs = [int(x) for x in d["spacegroups"].tolist()]
    counts = collections.Counter(lgs)
    print(f"input: {n:,} crystals, {len(counts)} groups, "
          f"per-group {min(counts.values())}..{max(counts.values())}")

    short = {lg: c for lg, c in counts.items() if c < args.per_lg}
    if short:
        raise SystemExit(f"cannot subsample: these groups have < {args.per_lg}: {short}")

    by_lg = collections.defaultdict(list)
    for i, lg in enumerate(lgs):
        by_lg[lg].append(i)
    keep = []
    for lg in sorted(by_lg):
        idx = by_lg[lg]
        if args.seed:
            rng = np.random.default_rng(args.seed + lg)
            idx = list(rng.permutation(idx))
        keep.extend(sorted(idx[:args.per_lg]))
    keep = sorted(keep)

    na = d["num_atoms"].tolist()
    off = np.concatenate([[0], np.cumsum(na)]).astype(int)
    atom_idx = np.concatenate([np.arange(off[i], off[i + 1]) for i in keep])
    kt = torch.as_tensor(keep, dtype=torch.long)
    at = torch.as_tensor(atom_idx, dtype=torch.long)

    out = {}
    for k, v in d.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in PER_CRYSTAL:
            out[k] = v[kt]
        elif k in PER_ATOM:
            out[k] = v[at]
        elif v.shape[0] == n:
            out[k] = v[kt]           # unlisted per-crystal field
        elif v.shape[0] == off[-1]:
            out[k] = v[at]           # unlisted per-atom field
        else:
            raise SystemExit(f"cannot classify tensor '{k}' with shape {tuple(v.shape)}")
    out["subsampled_per_lg"] = args.per_lg
    out["subsampled_from"] = args.inp
    out["subsample_seed"] = args.seed

    c2 = collections.Counter(int(x) for x in out["spacegroups"].tolist())
    vals = sorted(set(c2.values()))
    assert int(out["num_atoms"].sum()) == out["frac_coords"].shape[0], "atom slicing inconsistent"
    torch.save(out, args.out)
    print(f"output: {len(out['num_atoms']):,} crystals, {len(c2)} groups, "
          f"per-group {vals} {'EXACT' if vals == [args.per_lg] else 'NOT EXACT -- BUG'}")
    print(f"atoms: {out['frac_coords'].shape[0]:,} (num_atoms sum matches)")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
