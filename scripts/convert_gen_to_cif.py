"""Convert a scripts/generation.py output (eval_gen_<label>.pt) into individual
.cif files, one per generated crystal, with the layer group recorded in each file.

Standard CIF has no native tag for layer groups (only 3D space groups), so this
adds two custom (non-standard, but valid CIF syntax) data items to each file:
    _layer_group_number   <1-80>
    _layer_group_symbol   '<Hermann-Mauguin symbol from Volume E>'

Usage: python scripts/convert_gen_to_cif.py <label> [--gen_dir DIR] [--out DIR]
e.g.:  python scripts/convert_gen_to_cif.py my_run --gen_dir runs/my_run
reads <gen_dir>/eval_gen_<label>.pt (default gen_dir: $PROJECT_ROOT/runs) and
writes <gen_dir>/cifs_<label>/crystal_<i>_lg<n>.cif unless --out is given.
"""
import argparse
import os
import sys

import torch

sys.path.append("scripts")
sys.path.append(".")
from eval_utils import get_crystals_list
from compute_metrics import Crystal
from sc2dscg.common.layer_symmetry import canonicalize_aperiodic_z

HERE = os.path.dirname(os.path.abspath(__file__))
LG_TABLE_PATH = os.path.join(HERE, "..", "training_data", "lg_wyckoff_tables.pt")


def insert_layer_group_tags(cif_text, lg_number, hm_symbol):
    lines = cif_text.splitlines()
    out = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and line.startswith("data_"):
            out.append(f"_layer_group_number   {lg_number}")
            out.append(f"_layer_group_symbol   '{hm_symbol}'")
            inserted = True
    if not inserted:
        # fall back: prepend if no data_ line was found (shouldn't normally happen)
        out = [f"_layer_group_number   {lg_number}", f"_layer_group_symbol   '{hm_symbol}'"] + out
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label", help="label used with scripts/generation.py --label")
    ap.add_argument("--gen_dir",
                    default=os.path.join(os.environ["PROJECT_ROOT"], "runs"),
                    help="directory holding eval_gen_<label>.pt (default: $PROJECT_ROOT/runs)")
    ap.add_argument("--out", default=None, help="output directory (default: <gen_dir>/cifs_<label>)")
    args = ap.parse_args()

    lg_table = torch.load(LG_TABLE_PATH, weights_only=False)
    hm_symbols = {lg: v["hm_symbol"] for lg, v in lg_table.items()}

    in_path = os.path.join(args.gen_dir, f"eval_gen_{args.label}.pt")
    out_dir = args.out or os.path.join(args.gen_dir, f"cifs_{args.label}")
    os.makedirs(out_dir, exist_ok=True)

    d = torch.load(in_path, map_location="cpu")
    # Aperiodic z is unwrapped internally; a naive `%1` here would split
    # contiguous thin layers across the z=0/1 boundary. Use the shared, gap-aware
    # canonicalization instead -- do not reintroduce a local `%1` here.
    frac_coords, _valid_mask = canonicalize_aperiodic_z(d["frac_coords"], d["num_atoms"])
    crys_list = get_crystals_list(frac_coords, d["atom_types"], d["lengths"], d["angles"], d["num_atoms"])
    lgs = d["spacegroups"].tolist()

    assert len(crys_list) == len(lgs)
    n_written = 0
    for i, (cd, lg) in enumerate(zip(crys_list, lgs)):
        lg = int(lg)
        c = Crystal(cd)
        if not getattr(c, "constructed", False):
            print(f"crystal {i} (lg={lg}): NOT constructed ({getattr(c, 'invalid_reason', '?')}), skipped")
            continue
        cif_text = c.structure.to(fmt="cif")
        hm = hm_symbols.get(lg, "?")
        cif_text = insert_layer_group_tags(cif_text, lg, hm)
        out_path = os.path.join(out_dir, f"crystal_{i:04d}_lg{lg}.cif")
        with open(out_path, "w") as f:
            f.write(cif_text)
        n_written += 1

    print(f"wrote {n_written}/{len(crys_list)} CIFs to {out_dir}")


if __name__ == "__main__":
    main()
