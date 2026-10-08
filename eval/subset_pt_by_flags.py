"""Write a new eval_gen_*.pt containing only structures that pass chosen flags.

Useful when a tool should see only a screened subset (e.g. converting the
S.U.N. structures to CIFs). DFT inputs do not need this:
scripts/dft/prepare_dft_inputs.py selects with the same flags directly.

    # stable (E_hull + Gamma) AND kept its layer group through ML relaxation
    python eval/subset_pt_by_flags.py \
        --in  runs/eval_gen_<label>.pt \
        --out runs/eval_gen_<label>_stable_lgkept.pt \
        --label <label> \
        --require stable_ehull_gamma layer_group_preserved

Flag names are those in eval/flags.py::ORDER, e.g. stable_ehull_gamma,
sun_structure, layer_group_preserved, geometry_ok.

INDEX RENUMBERING -- READ THIS. Flags are keyed by position in the ORIGINAL .pt.
The output is renumbered 0..n-1, so the original flag store no longer aligns
with it. That is harmless for DFT (which never reads flags) but means you should
not re-run eval/ stages against the subset expecting old indices to match. The
mapping is saved as `subset_source_indices` inside the output.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

PER_CRYSTAL = {"lattices", "num_atoms", "spacegroups", "lengths_known",
               "angles_known", "lengths", "angles"}
PER_ATOM = {"frac_coords", "atom_types", "site_symmetries"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="source eval_gen_*.pt")
    ap.add_argument("--out", required=True, help="destination .pt")
    ap.add_argument("--label", required=True, help="label whose flag store to read")
    ap.add_argument("--require", nargs="+", required=True,
                    help="keep structures passing ALL of these flags")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="drop structures passing ANY of these flags")
    ap.add_argument("--eval_dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    sys.path.insert(0, args.eval_dir)
    import flags as FL
    fl = FL.load(args.label)

    keep = None
    for name in args.require:
        s = set(fl.get(name, []))
        if not s:
            raise SystemExit(
                f"flag '{name}' is empty for label '{args.label}'. Known flags with "
                f"content: {sorted(k for k, v in fl.items() if v)}")
        print(f"  require {name:<26} {len(s):>7,}")
        keep = s if keep is None else (keep & s)
    for name in args.exclude:
        s = set(fl.get(name, []))
        print(f"  exclude {name:<26} {len(s):>7,}")
        keep -= s
    keep = sorted(keep)
    print(f"  -> intersection                {len(keep):>7,}")
    if not keep:
        raise SystemExit("nothing survives the requested flag combination")

    d = torch.load(args.inp, map_location="cpu", weights_only=False)
    n = len(d["num_atoms"])
    if keep[-1] >= n:
        raise SystemExit(
            f"flag index {keep[-1]} is out of range for {args.inp} ({n} crystals). "
            f"The flag store and the .pt must come from the same run.")

    na = d["num_atoms"].tolist()
    off = np.concatenate([[0], np.cumsum(na)]).astype(int)
    atom_idx = np.concatenate([np.arange(off[i], off[i + 1]) for i in keep])
    kt = torch.as_tensor(keep, dtype=torch.long)
    at = torch.as_tensor(atom_idx, dtype=torch.long)

    out = {}
    for k, v in d.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in PER_CRYSTAL or v.shape[0] == n:
            out[k] = v[kt]
        elif k in PER_ATOM or v.shape[0] == off[-1]:
            out[k] = v[at]
        else:
            raise SystemExit(f"cannot classify tensor '{k}' with shape {tuple(v.shape)}")
    out["subset_source_pt"] = args.inp
    out["subset_source_label"] = args.label
    out["subset_require"] = args.require
    out["subset_exclude"] = args.exclude
    out["subset_source_indices"] = keep          # new position -> original index

    assert int(out["num_atoms"].sum()) == out["frac_coords"].shape[0], "atom slicing inconsistent"
    torch.save(out, args.out)
    c = collections.Counter(int(x) for x in out["spacegroups"].tolist())
    print(f"\nWrote {args.out}")
    print(f"  {len(out['num_atoms']):,} crystals, {out['frac_coords'].shape[0]:,} atoms")
    print(f"  conditioning layer groups: {dict(sorted(c.items()))}")
    print("  NOTE: indices are renumbered 0..n-1; the original mapping is in "
          "`subset_source_indices`.")


if __name__ == "__main__":
    main()
