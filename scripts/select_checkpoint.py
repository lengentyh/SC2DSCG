"""Choose a checkpoint of a training run from its train/validation losses.

    python scripts/select_checkpoint.py runs/<run>/<run> [--window LO HI] [--half_window 5] --wandb_run ENTITY/PROJECT/RUN_ID

Candidates are the run's saved checkpoints (periodic-epoch=E-..., and the best-val
epoch=E-... file), restricted to LO <= E < HI with --window. A window's pick is a
candidate for the stability comparison (scripts/evaluate_checkpoint.sh), the way
checkpoints/sc2dscg_ep329 was chosen: the best of four windows (0-200, 200-800,
800-1400, 1400-2000) on stability. Per-epoch losses (train_loss_epoch, val_loss_epoch) are read from the
run's wandb history (online runs). Give the run with --wandb_run ENTITY/PROJECT/RUN_ID;
without it, the id is read from logging.wandb.id in hparams.yaml when that key is present.

For a candidate at epoch E, V and T are the mean validation and training losses over
epochs E-w..E+w (w = --half_window; the per-epoch values are noisy because every step
draws random diffusion timesteps), and gap = |V - T|. The epoch-to-epoch noise s is the
robust (MAD-based) std of val_loss_epoch around its own running mean. Rule:

  1. band = candidates with V <= min(V) + s  (indistinguishable from the lowest loss);
  2. choose the one with the smallest gap in the band (least over/underfitting),
     ties broken by lower V.

Prints a table and writes <run_dir>/checkpoint_selection[_wLO-HI].json.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml


def load_losses(run_path):
    import wandb
    run = wandb.Api().run(run_path)
    out = {}
    for key in ("train_loss_epoch", "val_loss_epoch"):
        h = run.history(keys=["epoch", key], samples=10 ** 6, pandas=True)
        out[key] = h.groupby("epoch")[key].mean()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder with hparams.yaml and the .ckpt files")
    ap.add_argument("--window", type=int, nargs=2, metavar=("LO", "HI"), default=None,
                    help="only checkpoints with LO <= epoch < HI")
    ap.add_argument("--half_window", type=int, default=5)
    ap.add_argument("--wandb_run", default=None,
                    help="ENTITY/PROJECT/RUN_ID or PROJECT/RUN_ID of the training run. RUN_ID is "
                         "the W&B run id, shown in the W&B UI and in the name of the run's "
                         "wandb/run-<date>-<RUN_ID> folder (default: logging.wandb.id in "
                         "hparams.yaml, if present)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if args.wandb_run is None:
        hp = yaml.safe_load((run_dir / "hparams.yaml").read_text()) or {}
        wb = (hp.get("logging") or {}).get("wandb") or {}
        if not wb.get("id"):
            raise SystemExit(f"{run_dir / 'hparams.yaml'} has no logging.wandb.id: pass "
                             "--wandb_run ENTITY/PROJECT/RUN_ID (RUN_ID is the W&B run id, shown "
                             "in the W&B UI and in the name of the run's wandb/run-<date>-<RUN_ID> "
                             "folder)")
        args.wandb_run = f"{wb['project']}/{wb['id']}"
    losses = load_losses(args.wandb_run)
    val, train = losses["val_loss_epoch"], losses["train_loss_epoch"]
    epochs = np.array(sorted(set(val.index) & set(train.index)), dtype=int)
    v = val.reindex(epochs).to_numpy()
    t = train.reindex(epochs).to_numpy()

    w = args.half_window
    def window_mean(x, e):
        m = (epochs >= e - w) & (epochs <= e + w)
        return float(np.nanmean(x[m]))
    running = np.array([window_mean(v, e) for e in epochs])
    resid = v - running
    # robust (MAD) std, so the steep loss drop of the first epochs does not count as noise
    noise = float(1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid))))

    cands = []
    for p in sorted(run_dir.glob("*.ckpt")):
        m = re.match(r"(periodic-)?epoch=(\d+)-", p.name)
        if m:
            e = int(m.group(2))
            if args.window and not (args.window[0] <= e < args.window[1]):
                continue
            V, T = window_mean(v, e), window_mean(t, e)
            cands.append({"checkpoint": p.name, "epoch": e, "val": V, "train": T, "gap": abs(V - T)})
    if not cands:
        raise SystemExit(f"no epoch checkpoints in {run_dir}"
                         + (f" with {args.window[0]} <= epoch < {args.window[1]}" if args.window else ""))
    vmin = min(c["val"] for c in cands)
    band = [c for c in cands if c["val"] <= vmin + noise]
    chosen = min(band, key=lambda c: (c["gap"], c["val"]))

    print(f"wandb run {args.wandb_run}: epochs {epochs.min()}-{epochs.max()}, window +-{w}, "
          f"val noise s = {noise:.4f}, band = min(V) + s = {vmin + noise:.4f}")
    print(f"{'checkpoint':40s} {'epoch':>5s} {'val':>8s} {'train':>8s} {'gap':>8s}  band")
    for c in sorted(cands, key=lambda c: c["epoch"]):
        mark = ("*" if c in band else " ") + ("  <- chosen" if c is chosen else "")
        print(f"{c['checkpoint']:40s} {c['epoch']:5d} {c['val']:8.4f} {c['train']:8.4f} {c['gap']:8.4f}  {mark}")
    res = {"wandb_run": args.wandb_run, "window": args.window, "half_window": w, "val_noise": noise,
           "band_upper": vmin + noise, "chosen": chosen, "candidates": cands}
    out = run_dir / (f"checkpoint_selection_w{args.window[0]}-{args.window[1]}.json" if args.window
                     else "checkpoint_selection.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"chosen: {chosen['checkpoint']} -> {out}")


if __name__ == "__main__":
    main()
