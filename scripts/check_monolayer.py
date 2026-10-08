"""Post-hoc single-monolayer filter, using C2DB's own
dimensionality-verification method (Crystal.get_dimensionality in
compute_metrics.py -- see that docstring for the method/citation).

Loads an existing eval_gen_<label>.pt (unconstrained generation output, or
constrained inpainting output -- both share the same flattened
tensor layout) and reports struct_valid/comp_valid/valid alongside the
single_monolayer rate, without re-running generation.

Example:
  python scripts/check_monolayer.py --pt_file runs/my_run/eval_gen_my_run.pt
"""
import argparse
import sys

import torch
from p_tqdm import p_map

sys.path.append('.')
from scripts.compute_metrics import Crystal, get_crystal_array_list


def main(args):
    crys_array_list, _ = get_crystal_array_list(args.pt_file, batch_idx=-2, get_true_list=False)
    crys = p_map(lambda x: Crystal(x, monolayer_k=args.monolayer_k), crys_array_list, num_cpus=args.workers)

    n = len(crys)
    struct_valid = sum(c.struct_valid for c in crys)
    comp_valid = sum(c.comp_valid for c in crys)
    valid = sum(c.valid for c in crys)
    single_monolayer = sum(c.single_monolayer for c in crys)
    valid_and_monolayer = sum(c.valid and c.single_monolayer for c in crys)

    print(f"\n[{args.pt_file}] n={n}  monolayer_k={args.monolayer_k}")
    print(f"  struct_valid       = {struct_valid}/{n} ({100*struct_valid/n:.1f}%)")
    print(f"  comp_valid         = {comp_valid}/{n} ({100*comp_valid/n:.1f}%)")
    print(f"  valid              = {valid}/{n} ({100*valid/n:.1f}%)")
    print(f"  single_monolayer   = {single_monolayer}/{n} ({100*single_monolayer/n:.1f}%)")
    print(f"  valid & monolayer  = {valid_and_monolayer}/{n} ({100*valid_and_monolayer/n:.1f}%)")

    if args.save_flags:
        torch.save({'single_monolayer': [c.single_monolayer for c in crys],
                    'valid': [c.valid for c in crys]}, args.save_flags)
        print(f"  saved per-crystal flags -> {args.save_flags}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pt_file', required=True)
    p.add_argument('--save_flags', default=None)
    p.add_argument('--monolayer_k', type=float, default=2.342,
                   help="bond-scale k for the C2DB-style dimensionality check "
                        "(default 2.342=this project's Alex2D calibration, "
                        "matching the enforced eval funnel; 1.35=C2DB "
                        "literature value).")
    p.add_argument('--workers', type=int, default=None,
                   help="num_cpus for p_map; set to match --cpus-per-task under SLURM.")
    args = p.parse_args()
    main(args)
