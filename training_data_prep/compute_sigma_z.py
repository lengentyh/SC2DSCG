"""Compute sigma_z_data, the standard deviation of the clean aperiodic z fractional
coordinates of the training set, used by sc2dscg/pl_modules/cspnet.py to rescale z
to unit variance before the Fourier embedding (SLayerGen Sec 7.6.2).

The cache stores every structure with its layer centred at z = 0.5
(sc2dscg/common/lg_frame.py), so the value is the plain population std of
graph_arrays frac_coords[:, 2], aggregated over all atoms of all training rows.

Usage: python training_data_prep/compute_sigma_z.py [--train_pt PATH] [--out PATH] [--force]
"""
import argparse
import json
import os

import numpy as np
import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_TRAIN_PT = os.path.join(REPO, "training_data", "alex_2d_all80", "train_ori.pt")
DEFAULT_OUT = os.path.join(REPO, "training_data", "sigma_z_data.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train_pt", default=DEFAULT_TRAIN_PT,
                    help="training cache (default: training_data/alex_2d_all80/train_ori.pt)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSON (default: training_data/sigma_z_data.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} exists; pass --force to overwrite or --out to write elsewhere")

    rows = torch.load(args.train_pt, weights_only=False)
    z = np.concatenate([np.asarray(r["graph_arrays"][0])[:, 2] for r in rows])
    result = {
        "sigma_z_data": float(z.std()),
        "n_atoms": int(len(z)),
        "source": "train_ori.pt graph_arrays frac_coords[:,2], aggregate std over all atoms",
    }
    print(f"{len(rows)} structures, {len(z)} atoms: sigma_z_data = {result['sigma_z_data']:.10g} "
          f"(mean z = {z.mean():.6f})")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {os.path.normpath(args.out)}")


if __name__ == "__main__":
    main()
