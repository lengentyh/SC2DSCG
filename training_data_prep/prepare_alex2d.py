"""Prepare the Alex2D (Alexandria 2D) dataset for the layer-group model.

Filter (ehull-only): e_above_hull < 0.2 eV/atom AND nsites <= 20 (SLayerGen sets
no explicit Alex2D atom cap; we follow the MP-20 <=20 convention). Standardize every
structure's superficial c-axis to a SINGLE FIXED constant (SLayerGen page 6: "padding the
lattice length in the aperiodic direction to 25A plus the max empirical layer thickness"),
then center the layer's mean at z=0.5 (Sec 7.8.1). c is masked out of generation entirely
(Sec 4.2) -- standardizing it in the data means the model never needs to learn/predict a
per-crystal c at all; see training_data_prep/compute_max_thickness.py for how c_fixed was derived
(max_thickness=8.57A -> c_fixed=33.57A over all 43023 filtered structures) and
training_data/c_fixed.json for the cached value. Write 70/15/15 train/val/test CSVs with columns
[material_id, cif, formation_energy_per_atom], read by build_alex2d_cache.py / CrystDataset.

Usage: python training_data_prep/prepare_alex2d.py [--lim N]
"""
import argparse
import bz2
import json
import os

import numpy as np
from pymatgen.core import Lattice, Structure

RAW = os.path.join(os.path.dirname(__file__), '..', 'training_data', 'alex_2d', 'raw')
OUT = os.path.join(os.path.dirname(__file__), '..', 'training_data', 'alex_2d')
FILES = ['alexandria_2d_000.json.bz2', 'alexandria_2d_001.json.bz2']
EHULL_MAX = 0.2   # eV/atom
MAX_ATOMS = 20
C_FIXED_PATH = os.path.join(os.path.dirname(__file__), '..', 'training_data', 'c_fixed.json')
with open(C_FIXED_PATH) as _f:
    C_FIXED = json.load(_f)['c_fixed']


def layer_center(structure, c_fixed=C_FIXED):
    """Make the layer contiguous along c, standardize c to the SAME fixed length
    for every structure (rescaling only the c-vector's magnitude, so alpha/beta/
    a/b/gamma are all preserved exactly -- correct for every crystal system,
    including monoclinic-rectangular's non-orthogonal c), then center the
    layer's mean at z=0.5 (frac)."""
    frac = structure.frac_coords.copy()
    z = np.sort(frac[:, 2] % 1.0)
    if len(z) > 1:
        gaps = np.diff(np.concatenate([z, [z[0] + 1.0]]))
        cut = (z[np.argmax(gaps)] + 0.5 * gaps.max()) % 1.0  # middle of largest vacuum gap
    else:
        cut = (z[0] + 0.5) % 1.0
    frac[:, 2] = (frac[:, 2] - cut) % 1.0    # atoms now contiguous, under the OLD c

    old_matrix = structure.lattice.matrix.copy()
    c_len = np.linalg.norm(old_matrix[2])
    k = c_fixed / c_len
    frac[:, 2] = frac[:, 2] / k              # re-embed under a c-vector k times longer
    frac[:, 2] = frac[:, 2] - frac[:, 2].mean() + 0.5   # center the layer at z=0.5

    new_matrix = old_matrix
    new_matrix[2] = old_matrix[2] * k        # same direction, new length = c_fixed
    return Structure(Lattice(new_matrix), [s.species for s in structure],
                     frac, coords_are_cartesian=False)


def load_filtered(lim=0):
    rows = []
    for fn in FILES:
        with bz2.open(os.path.join(RAW, fn), 'rt') as f:
            entries = json.load(f)['entries']
        for e in entries:
            d = e['data']
            if d.get('e_above_hull') is None or d['e_above_hull'] >= EHULL_MAX:
                continue
            if d.get('nsites', 999) > MAX_ATOMS:
                continue
            try:
                st = Structure.from_dict(e['structure'])
                st = layer_center(st)
                cif = st.to(fmt='cif')
            except Exception:
                continue
            rows.append({
                'material_id': d.get('mat_id'),
                'cif': cif,
                'formation_energy_per_atom': float(d.get('e_form', 0.0)),
            })
            if lim and len(rows) >= lim:
                return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lim', type=int, default=0, help='cap #structures (smoke tests)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    import pandas as pd
    rows = load_filtered(args.lim)
    df = pd.DataFrame(rows)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)
    n = len(df)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    splits = {'train': df.iloc[:n_tr], 'val': df.iloc[n_tr:n_tr + n_va],
              'test': df.iloc[n_tr + n_va:]}
    os.makedirs(OUT, exist_ok=True)
    for name, part in splits.items():
        path = os.path.join(OUT, f'{name}.csv')
        part.to_csv(path, index=False)
        print(f'{name}: {len(part)} -> {path}')
    print(f'total {n}')


if __name__ == '__main__':
    main()
