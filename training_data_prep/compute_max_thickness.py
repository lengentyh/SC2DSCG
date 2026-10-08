"""Compute the max empirical layer thickness across the filtered Alex2D dataset
(same filter as prepare_alex2d.py: ehull<0.2 eV/atom, <=20 atoms/cell), matching
SLayerGen's exact procedure (page 6): "padding the lattice length in the aperiodic
direction to 25A plus the max empirical layer thickness". Thickness is computed as
the Cartesian z-extent (max-min of cart_coords[:,2]) AFTER making the layer
contiguous (undoing any accidental periodic-boundary cut), which is correct
regardless of crystal system (handles monoclinic-rectangular's non-orthogonal
cells too, unlike a naive fractional-z-times-c calculation).
"""
import bz2
import json
import os

import numpy as np
from pymatgen.core import Structure

RAW = os.path.join(os.path.dirname(__file__), '..', 'training_data', 'alex_2d', 'raw')
FILES = ['alexandria_2d_000.json.bz2', 'alexandria_2d_001.json.bz2']
EHULL_MAX = 0.2
MAX_ATOMS = 20


def make_contiguous_cart_z(structure):
    """Undo periodic-boundary layer-cutting (same gap-finding logic as
    prepare_alex2d.layer_center), then return the Cartesian z coordinates."""
    frac = structure.frac_coords.copy()
    z = np.sort(frac[:, 2] % 1.0)
    if len(z) > 1:
        gaps = np.diff(np.concatenate([z, [z[0] + 1.0]]))
        cut = (z[np.argmax(gaps)] + 0.5 * gaps.max()) % 1.0
    else:
        cut = (z[0] + 0.5) % 1.0
    zc = (frac[:, 2] - cut) % 1.0
    frac_c = frac.copy()
    frac_c[:, 2] = zc
    st = Structure(structure.lattice, [s.species for s in structure], frac_c, coords_are_cartesian=False)
    return st.cart_coords[:, 2]


def main():
    thicknesses = []
    n_seen = n_ok = 0
    for fn in FILES:
        with bz2.open(os.path.join(RAW, fn), 'rt') as f:
            entries = json.load(f)['entries']
        for e in entries:
            d = e['data']
            n_seen += 1
            if d.get('e_above_hull') is None or d['e_above_hull'] >= EHULL_MAX:
                continue
            if d.get('nsites', 999) > MAX_ATOMS:
                continue
            try:
                st = Structure.from_dict(e['structure'])
                z = make_contiguous_cart_z(st)
                thickness = float(z.max() - z.min())
            except Exception:
                continue
            thicknesses.append(thickness)
            n_ok += 1

    thicknesses = np.array(thicknesses)
    print(f"scanned {n_seen} raw entries, {n_ok} passed the filter")
    print(f"thickness (A): min={thicknesses.min():.3f} median={np.median(thicknesses):.3f} "
          f"mean={thicknesses.mean():.3f} p99={np.percentile(thicknesses,99):.3f} max={thicknesses.max():.3f}")
    max_thickness = float(thicknesses.max())
    c_fixed = 25.0 + max_thickness
    print(f"\nmax_thickness = {max_thickness:.4f} A")
    print(f"c_fixed = 25 + max_thickness = {c_fixed:.4f} A")

    out_path = os.path.join(os.path.dirname(__file__), '..', 'training_data', 'c_fixed.json')
    with open(out_path, 'w') as f:
        json.dump({'max_thickness': max_thickness, 'c_fixed': c_fixed,
                   'n_structures': n_ok, 'vacuum': 25.0}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == '__main__':
    main()
