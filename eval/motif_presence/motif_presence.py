"""
Does a prescribed motif occur *spontaneously*?

Scans a set of structures -- Alex2D training data, or unconstrained generated
samples -- for atoms that reproduce a motif's in-plane fractional coordinates
and species, with the motif's atoms confined to one layer (a z-window in
Angstrom). Nothing here is constrained generation: this only *looks* for the
motif in structures that were never told about it.

Both sources are read in the SAME convention, which is why one matcher serves
them: `data_utils.process_one` stores training structures already standardized
into the layer-group standard setting (spglib, symprec=0.1) with the layer
recentred to z~0.5, and `generation.py` emits its samples in that same setting.

Match criterion (see README.md for the full statement and the variants):
  V2 = exact in-plane fractional match, ANY in-plane translation of the motif,
       species as prescribed, |z_j - z_anchor| * c < 0.5 A.
"""

import argparse
import glob
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

# Repo root on sys.path so `eval.common` (the shared generated-output loader)
# is importable no matter where this script is invoked from.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ============================================================
# Motif definitions  (in-plane part of motif_constraints.TEMPLATES)
# ============================================================
#
# sites          : in-plane fractional coordinates, in template order
# species        : the prescribed element per site ('exact' mode)
# pattern        : per-site label; same label => same element, different labels
#                  => different elements ('pattern' mode). For the uniform
#                  motifs this is 'any_uniform'; for cuprate, 'any_pattern'.
# anchor         : index into `sites` of the atom the z-window is measured from
# lgs            : compatible layer groups, filled in below at import time from
#                  sc2dscg.common.lg_motif_constraints (the search constrained
#                  generation uses), never typed in by hand

MOTIFS = {
    "cuprate": {
        "label": "2D cuprate",
        "sites": [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)],
        "species": ["Cu", "O", "O"],
        "pattern": ["A", "B", "B"],
        "pattern_mode_name": "any_pattern",
        "anchor": 0,                       # Cu at (0,0)
        "nn_from_a": 0.5,                  # Cu-O distance = a/2  (a_scale = 2)
    },
    "lieb_tetra_au": {
        "label": "Lieb lattice (Tetragonal, Au)",
        "sites": [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)],
        "species": ["Au", "Au", "Au"],
        "pattern": ["A", "A", "A"],
        "pattern_mode_name": "any_uniform",
        "anchor": 0,
        "nn_from_a": 0.5,
    },
    "lieb_tetra_ag": {
        "label": "Lieb lattice (Tetragonal, Ag)",
        "sites": [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)],
        "species": ["Ag", "Ag", "Ag"],
        "pattern": ["A", "A", "A"],
        "pattern_mode_name": "any_uniform",
        "anchor": 0,
        "nn_from_a": 0.5,
    },
    "kagome": {
        "label": "kagome lattice",
        "sites": [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)],
        "species": ["V", "V", "V"],
        "pattern": ["A", "A", "A"],
        "pattern_mode_name": "any_uniform",
        "anchor": 2,                       # (1/2,1/2)
        "nn_from_a": 0.5,
    },
}

def _compatible_lgs(name):
    """Every layer group the motif template is compatible with -- the same search
    (build_constraint_list_2d) that constrained generation uses."""
    from sc2dscg.common import lg_motif_constraints as mc
    return sorted({c["layergroup"] for c in mc.build_constraint_list_2d(name, verbose=False)})


for _name, _m in MOTIFS.items():
    _m["lgs"] = _compatible_lgs(_name)

# Tolerance/origin variants. V2 is the reported answer; the rest are printed
# alongside it as a sensitivity check.
VARIANTS = {
    "V0": {"translate": False, "xy_tol_frac": 1e-3, "xy_tol_ang": None},
    "V1": {"translate": False, "xy_tol_frac": None, "xy_tol_ang": 0.5},
    "V2": {"translate": True,  "xy_tol_frac": 1e-3, "xy_tol_ang": None},
    "V3": {"translate": True,  "xy_tol_frac": None, "xy_tol_ang": 0.5},
}

Z_WINDOW_ANG = 0.5   # |z_j - z_anchor| * c must stay below this


# ============================================================
# Geometry helpers
# ============================================================

def inplane_metric(a, b, gamma_deg):
    """2x2 matrix mapping an in-plane fractional delta to Cartesian Angstrom.

    alpha = beta = 90 for every layer group used here (the layer-group
    lattice constraint), so the in-plane block decouples from c exactly.
    """
    g = np.deg2rad(gamma_deg)
    return np.array([[a, b * np.cos(g)],
                     [0.0, b * np.sin(g)]], dtype=float)


def wrap_half(d):
    """Reduce a fractional delta to (-0.5, 0.5] (minimum image)."""
    return d - np.round(d)


# ============================================================
# The matcher
# ============================================================

def find_matches(xy, z, elements, cell2d, c, motif, variant, species_mode):
    """Return every distinct set of atoms in one structure realizing the motif.

    xy         (N,2) in-plane fractional coordinates
    z          (N,)  fractional z
    elements   (N,)  element symbols
    cell2d     (2,2) fractional -> Cartesian, in-plane
    c          float c axis in Angstrom
    motif      entry of MOTIFS
    variant    entry of VARIANTS
    species_mode  'exact' | 'pattern'

    Yields tuples of atom indices, one per motif site, in template order.
    """
    S = np.asarray(motif["sites"], dtype=float)
    M = len(S)
    N = len(xy)
    if N < M:
        return []

    # Candidate in-plane translations of the whole motif. Every valid match has
    # SOME atom playing site 0, so enumerating t from site 0 alone is complete
    # -- no need to try the other sites as the translation seed.
    if variant["translate"]:
        translations = xy - S[0]
    else:
        translations = np.zeros((1, 2), dtype=float)

    # Species predicate, evaluated per (site, atom).
    if species_mode == "exact":
        ok_site_atom = np.array(
            [[elements[i] == motif["species"][j] for i in range(N)] for j in range(M)])
    else:
        ok_site_atom = np.ones((M, N), dtype=bool)   # pattern checked after assignment

    pattern = motif["pattern"]
    anchor = motif["anchor"]

    found = set()
    for t in translations:
        targets = S + t                                   # (M,2)
        d = xy[None, :, :] - targets[:, None, :]          # (M,N,2)
        d = wrap_half(d)
        if variant["xy_tol_frac"] is not None:
            close = np.all(np.abs(d) <= variant["xy_tol_frac"], axis=2)
        else:
            dcart = d @ cell2d.T                          # (M,N,2) in Angstrom
            close = np.linalg.norm(dcart, axis=2) <= variant["xy_tol_ang"]
        cand = close & ok_site_atom
        lists = [np.flatnonzero(cand[j]) for j in range(M)]
        if any(len(l) == 0 for l in lists):
            continue

        for combo in itertools.product(*lists):
            if len(set(combo)) != M:                      # atoms must be distinct
                continue
            if species_mode == "pattern":
                by_label = defaultdict(set)
                for j, i in enumerate(combo):
                    by_label[pattern[j]].add(elements[i])
                # same label -> one element; different labels -> disjoint elements
                if any(len(v) != 1 for v in by_label.values()):
                    continue
                picked = [next(iter(v)) for v in by_label.values()]
                if len(set(picked)) != len(picked):
                    continue
            # z-window, measured against the anchor, in Angstrom
            za = z[combo[anchor]]
            if any(abs(wrap_half(z[combo[j]] - za)) * c >= Z_WINDOW_ANG
                   for j in range(M) if j != anchor):
                continue
            found.add(tuple(combo))
    return sorted(found)


# ============================================================
# Structure sources
# ============================================================

Z_TO_SYM = None


def z_to_sym(Z):
    global Z_TO_SYM
    if Z_TO_SYM is None:
        from pymatgen.core.periodic_table import Element
        Z_TO_SYM = {i: Element.from_Z(i).symbol for i in range(1, 104)}
    return Z_TO_SYM[int(Z)]


def load_training(path, keep_lgs):
    """Yield standardized training structures whose layer group is in keep_lgs."""
    data = torch.load(path, weights_only=False)
    for idx, x in enumerate(data):
        lg = int(x["spacegroup"])
        if lg not in keep_lgs:
            continue
        frac, atom_types, lengths, angles = x["graph_arrays"][:4]
        yield {
            "id": x.get("mp_id", f"train_{idx}"),
            "lg": lg,
            "frac": np.asarray(frac, dtype=float),
            "elements": [z_to_sym(t) for t in np.asarray(atom_types)],
            "lengths": np.asarray(lengths, dtype=float),
            "angles": np.asarray(angles, dtype=float),
        }


def load_generated(paths, keep_lgs):
    """Yield generated structures from one or more eval_gen_*.pt files.

    Goes through ``eval/common.py::load_generated_pt`` rather than reading the
    blob directly, because raw generation output needs two transforms that must
    not be re-implemented here:
      * ``atom_types`` is a (N, 94) ONE-HOT, not atomic numbers (argmax + 1);
      * aperiodic z needs the shared gap-aware canonicalization
        (``layer_symmetry.canonicalize_aperiodic_z``) -- a naive ``% 1`` splits
        a contiguous thin layer across the z=0/1 boundary. That function deliberately leaves z RAW for any crystal whose
        raw z-span >= 1, since no bounded representation can encode it; those
        are rejected here exactly as the rest of the eval suite rejects them.
    """
    import eval.common as ec

    for path in paths:
        crys_list, cond_lg = ec.load_generated_pt(path)
        tag = os.path.splitext(os.path.basename(path))[0]
        for k, (cd, lg) in enumerate(zip(crys_list, cond_lg)):
            lg = int(lg)
            if lg not in keep_lgs:
                continue
            frac = np.asarray(cd["frac_coords"], dtype=float)
            # z-span >= 1 crystals were left raw/unwrapped on purpose; skip them.
            if frac.shape[0] == 0 or (frac[:, 2] < 0).any() or (frac[:, 2] >= 1).any():
                yield {"id": f"{tag}#{k}", "lg": lg, "invalid_z": True}
                continue
            Z = ec.crystal_dict_atom_types(cd)
            if (Z < 1).any() or (Z > 94).any():
                yield {"id": f"{tag}#{k}", "lg": lg, "invalid_z": True}
                continue
            yield {
                "id": f"{tag}#{k}",
                "lg": lg,
                "frac": frac,
                "elements": [z_to_sym(t) for t in Z],
                "lengths": np.asarray(cd["lengths"], dtype=float).reshape(-1),
                "angles": np.asarray(cd["angles"], dtype=float).reshape(-1),
            }


# ============================================================
# Driver
# ============================================================

def scan(structures, motif_name, species_mode, variants, hit_limit=None):
    motif = MOTIFS[motif_name]
    per_lg = {v: defaultdict(lambda: {"n": 0, "n_total": 0, "unusable": 0,
                                      "hits": 0, "matches": 0})
              for v in variants}
    hits = {v: [] for v in variants}

    for st in structures:
        # n_total counts EVERY generated structure in this layer group; n counts
        # only the physically usable ones. Both denominators are reported -- the
        # model emits z-span >= 1 garbage at a rate that tracks how little
        # training data a layer group has, so hiding those behind one denominator would misstate the
        # result in either direction.
        if st.get("invalid_z"):
            for v in variants:
                per_lg[v][st["lg"]]["n_total"] += 1
                per_lg[v][st["lg"]]["unusable"] += 1
            continue
        xy = np.mod(st["frac"][:, :2], 1.0)
        z = st["frac"][:, 2]
        a, b, c = st["lengths"]
        cell2d = inplane_metric(a, b, st["angles"][2])
        for v in variants:
            rec = per_lg[v][st["lg"]]
            rec["n"] += 1
            rec["n_total"] += 1
            m = find_matches(xy, z, st["elements"], cell2d, c,
                             motif, VARIANTS[v], species_mode)
            if not m:
                continue
            rec["hits"] += 1
            rec["matches"] += len(m)
            if hit_limit is None or len(hits[v]) < hit_limit:
                first = m[0]
                hits[v].append({
                    "id": st["id"],
                    "lg": st["lg"],
                    "n_matches": len(m),
                    "atom_indices": [int(i) for i in first],
                    "elements": [st["elements"][i] for i in first],
                    "z_frac": [float(z[i]) for i in first],
                    "dz_ang_vs_anchor": [
                        float(abs(wrap_half(z[i] - z[first[motif["anchor"]]])) * c)
                        for i in first],
                    "a": float(a), "b": float(b), "c": float(c),
                    "gamma": float(st["angles"][2]),
                    "implied_nn_ang": float(a * motif["nn_from_a"]),
                    "formula_counts": dict(sorted(
                        {e: st["elements"].count(e) for e in set(st["elements"])}.items())),
                })
    out = {}
    for v in variants:
        lgs = sorted(per_lg[v])
        out[v] = {
            "per_lg": {str(lg): dict(per_lg[v][lg]) for lg in lgs},
            "total_scanned": sum(per_lg[v][lg]["n"] for lg in lgs),
            "total_generated": sum(per_lg[v][lg]["n_total"] for lg in lgs),
            "total_unusable": sum(per_lg[v][lg]["unusable"] for lg in lgs),
            "total_hits": sum(per_lg[v][lg]["hits"] for lg in lgs),
            "total_matches": sum(per_lg[v][lg]["matches"] for lg in lgs),
            "hits": hits[v],
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, choices=["train", "test", "gen"])
    p.add_argument("--train_path", default=os.path.join(_ROOT, "training_data/alex_2d_all80/train_ori.pt"))
    p.add_argument("--test_path", default=os.path.join(_ROOT, "training_data/alex_2d_all80/test_ori.pt"))
    p.add_argument("--gen_glob", default=None,
                   help="glob for eval_gen_*.pt files (--source gen)")
    p.add_argument("--motifs", nargs="+", default=sorted(MOTIFS))
    p.add_argument("--species_modes", nargs="+", default=["exact", "pattern"],
                   choices=["exact", "pattern"])
    p.add_argument("--variants", nargs="+", default=["V0", "V1", "V2", "V3"],
                   choices=sorted(VARIANTS))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--hit_limit", type=int, default=500,
                   help="max hit records kept per (motif, mode, variant)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for motif_name in args.motifs:
        motif = MOTIFS[motif_name]
        keep = set(motif["lgs"])
        for mode in args.species_modes:
            mode_name = "exact" if mode == "exact" else motif["pattern_mode_name"]
            if args.source == "gen":
                paths = sorted(glob.glob(args.gen_glob))
                if not paths:
                    raise SystemExit(f"no files match {args.gen_glob}")
                structures = load_generated(paths, keep)
            else:
                path = args.train_path if args.source == "train" else args.test_path
                structures = load_training(path, keep)

            res = scan(structures, motif_name, mode, args.variants,
                       hit_limit=args.hit_limit)
            res["meta"] = {
                "motif": motif_name,
                "motif_label": motif["label"],
                "sites": motif["sites"],
                "species": motif["species"],
                "pattern": motif["pattern"],
                "anchor_site": motif["sites"][motif["anchor"]],
                "species_mode": mode_name,
                "compatible_lgs": motif["lgs"],
                "z_window_ang": Z_WINDOW_ANG,
                "source": args.source,
                "variant_defs": {v: VARIANTS[v] for v in args.variants},
            }
            out = os.path.join(args.out_dir,
                               f"{args.source}_{motif_name}_{mode_name}.json")
            with open(out, "w") as f:
                json.dump(res, f, indent=2)

            head = res["V2"] if "V2" in res else res[args.variants[0]]
            print(f"[{args.source}] {motif_name:14s} {mode_name:12s} "
                  f"V2: {head['total_hits']:6d} hits / {head['total_scanned']:6d} "
                  f"scanned  ({100.0 * head['total_hits'] / max(head['total_scanned'], 1):.3f}%)"
                  f"  -> {out}")


if __name__ == "__main__":
    main()
