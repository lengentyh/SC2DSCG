"""Compare the two empirical free-z range tables and the clamp bounds they imply.

    training_data/wp_free_param_ranges.pt
        from training_data_prep/compute_wp_free_param_ranges.py (a training-set
        subsample, labels re-derived with spglib). Not loaded by the sampler.
    training_data/wp_free_param_ranges_full_train.pt
        from scripts/build_full_train_wp_ranges.py (every training row, cached
        labels). LOADED by the sampler (sc2dscg/common/lg_wyckoff.py).

The clamp rule is copied from lg_wyckoff.py (_free_z_clamp_bounds and the
fallback half-width) instead of imported, because importing that module needs
the Volume E Wyckoff table, which is not distributed. Keep the two in step.

Bounds are on the free Wyckoff z-parameter in fractional units of c (the table's
own origin, not the z=0.5 layer centre); widths and shifts are also given in
Angstrom via c_fixed. CPU only, a few seconds.

    python eval/wp_free_z_ranges/compare_wp_free_z_ranges.py [--out results.md]
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OLD = os.path.join(ROOT, "training_data", "wp_free_param_ranges.pt")
FULL = os.path.join(ROOT, "training_data", "wp_free_param_ranges_full_train.pt")
C_FIXED = os.path.join(ROOT, "training_data", "c_fixed.json")

# same values as sc2dscg/common/lg_wyckoff.py
MIN_N_FOR_OWN_RANGE = 8
CLAMP_MARGIN = float(os.environ.get("ASU_CLAMP_MARGIN", 1.3))
BIG_WIDTH_CHANGE = 1.25   # report width ratios outside [1/1.25, 1.25]
BIG_SHIFT_ANG = 0.25      # report centre shifts above this


def half_range(v):
    return max(abs(v["p1"] - v["mean"]), abs(v["p99"] - v["mean"]))


def clamp_bounds(table):
    """{key: (kind, (lo, hi) or None)}, kind in own / fallback / no_mean."""
    pooled = [half_range(v) for v in table.values() if v["n"] >= MIN_N_FOR_OWN_RANGE]
    fallback = float(np.median(pooled)) * CLAMP_MARGIN if pooled else 0.15
    out = {}
    for k, v in table.items():
        if v["n"] == 0 or "mean" not in v:
            out[k] = ("no_mean", None)   # the lg_wyckoff.py loader drops these
            continue
        if v["n"] >= MIN_N_FOR_OWN_RANGE:
            kind, half = "own", half_range(v) * CLAMP_MARGIN
        else:
            kind, half = "fallback", fallback
        out[k] = (kind, (v["mean"] - half, v["mean"] + half))
    return out, fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results.md"))
    args = ap.parse_args()

    old = torch.load(OLD, weights_only=False)
    full = torch.load(FULL, weights_only=False)
    with open(C_FIXED) as f:
        c = float(json.load(f)["c_fixed"])
    A = lambda x: x * c   # fractional -> Angstrom

    L = ["# Free-z range tables: subsample vs full training set (loaded)", "",
         f"`c_fixed` = {c:.4f} A, clamp margin = {CLAMP_MARGIN}, "
         f"own range needs n >= {MIN_N_FOR_OWN_RANGE}.", ""]

    # 1. the tables themselves
    full_pop = {k: v for k, v in full.items() if v["n"] > 0}
    common = set(old) & set(full_pop)
    both8 = [k for k in common if old[k]["n"] >= MIN_N_FOR_OWN_RANGE and full[k]["n"] >= MIN_N_FOR_OWN_RANGE]
    dp = np.array([abs(old[k]["p1"] - full[k]["p1"]) + abs(old[k]["p99"] - full[k]["p99"]) for k in both8])
    L += ["## 1. The tables", "",
          "| | subsample | full training set (loaded) |", "|---|---:|---:|",
          f"| (lg, letter, mult) entries | {len(old)} | {len(full)} ({len(full_pop)} with n > 0) |",
          f"| entries with n >= {MIN_N_FOR_OWN_RANGE} | {sum(v['n'] >= MIN_N_FOR_OWN_RANGE for v in old.values())} "
          f"| {sum(v['n'] >= MIN_N_FOR_OWN_RANGE for v in full.values())} |",
          f"| accepted free-z values | {sum(v['n'] for v in old.values()):,} | {sum(v['n'] for v in full.values()):,} |", "",
          f"{len(set(full_pop) - set(old))} populated "
          f"entries are full-table only. Over the {len(both8)} entries with n >= {MIN_N_FOR_OWN_RANGE} in both, "
          f"|dp1| + |dp99| has median {np.median(dp):.4f} and max {dp.max():.4f} (fractional).", ""]

    # 2. clamp bounds
    bo, fo = clamp_bounds(old)
    bf, ff = clamp_bounds(full)
    keys = sorted(set(bo) | set(bf))
    status = Counter((bo.get(k, ("unclamped", None))[0], bf.get(k, ("unclamped", None))[0]) for k in keys)
    L += ["## 2. Clamp bounds the sampler would build", "",
          f"Fallback half-width: {fo:.4f} ({A(fo):.2f} A) subsample, {ff:.4f} ({A(ff):.2f} A) full.", "",
          "| subsample -> full | entries |", "|---|---:|"]
    L += [f"| {a} -> {b} | {n} |" for (a, b), n in sorted(status.items(), key=lambda x: -x[1])]
    L += ["", "`unclamped`: no entry, so `closest_point` leaves z free. "
          "`no_mean`: n = 0; the loader drops these, leaving z unclamped.", ""]

    rows = [(k, bo[k], bf[k], full[k]["n"]) for k in keys
            if bo.get(k, (0, None))[1] is not None and bf.get(k, (0, None))[1] is not None]
    lo_o = np.array([r[1][1] for r in rows]); lo_f = np.array([r[2][1] for r in rows])
    ctr_o, ctr_f = lo_o.mean(axis=1), lo_f.mean(axis=1)
    hw_o, hw_f = (lo_o[:, 1] - lo_o[:, 0]) / 2, (lo_f[:, 1] - lo_f[:, 0]) / 2
    shift = np.abs(ctr_o - ctr_f)
    n_full = np.array([r[3] for r in rows], float)
    zero_old = hw_o <= 1e-12
    ratio = np.where(zero_old, np.inf, hw_f / np.where(zero_old, 1, hw_o))
    fin = ~zero_old
    big = zero_old | (ratio > BIG_WIDTH_CHANGE) | (ratio < 1 / BIG_WIDTH_CHANGE) | (A(shift) > BIG_SHIFT_ANG)
    L += [f"### Entries clamped under both ({len(rows)})", "",
          f"- centre shift: median {A(np.median(shift)):.3f} A, p90 {A(np.percentile(shift, 90)):.3f} A, "
          f"max {A(shift.max()):.2f} A",
          f"- half-width: median {A(np.median(hw_o)):.2f} A (subsample) vs {A(np.median(hw_f)):.2f} A (full)",
          f"- half-width ratio full/subsample: median {np.median(ratio[fin]):.2f}, "
          f"p10-p90 {np.percentile(ratio[fin], 10):.2f}-{np.percentile(ratio[fin], 90):.2f}; "
          f"{int(zero_old.sum())} subsample entr{'y has' if zero_old.sum() == 1 else 'ies have'} zero width",
          f"- width change > {int((BIG_WIDTH_CHANGE - 1) * 100)}% or shift > {BIG_SHIFT_ANG} A: "
          f"{int(big.sum())} / {len(rows)} entries, holding "
          f"{n_full[big].sum() / n_full.sum() * 100:.1f}% of the full set's accepted free-z values", ""]

    score = np.where(zero_old, np.inf, np.abs(np.log(np.where(fin, ratio, 1)))) + A(shift)
    L += ["### Largest changes", "",
          "| lg | letter | mult | n (full) | subsample | full | half-width A (sub -> full) |",
          "|---:|---|---:|---:|---|---|---|"]
    for i in np.argsort(-score)[:12]:
        (lg, letter, mult), (ko, (a0, a1)), (kf, (b0, b1)), n = rows[i]
        L.append(f"| {lg} | {letter} | {mult} | {n} | {ko} [{a0:.4f}, {a1:.4f}] | {kf} [{b0:.4f}, {b1:.4f}] "
                 f"| {A(hw_o[i]):.2f} -> {A(hw_f[i]):.2f} |")

    only_full = [k for k in keys if k not in bo and bf[k][1] is not None]
    L += ["", "### Entries clamped only under the full table", "",
          f"{len(only_full)} entries, {sum(full[k]['n'] for k in only_full)} accepted free-z values in the full "
          "set. The subsample never saw them, so a sampler using it would leave these z values unclamped.", ""]

    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
