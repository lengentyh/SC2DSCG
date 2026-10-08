"""General, motif-agnostic nearest-neighbour bond-length framework.

Given ANY motif template following ``motif_constraints.py``'s schema
(``target_sites`` / ``target_species`` / ``lattice_constraint``), this module:

  1. auto-detects which species pair the template's own ``d_nn`` parameter
     represents, purely from the template's geometry (no per-motif lookup
     table to maintain -- a brand-new motif added to ``TEMPLATES`` gets this
     for free);
  2. mines the empirical periodic nearest-neighbour distance distribution for
     that species pair from the Alex2D TRAINING split (never val/test, to
     avoid leaking into any downstream evaluation that touches held-out data);
  3. fits a KDE to it (the approach of SCIGEN's default bond-length sampler,
     https://github.com/RyotaroOKabe/SCIGEN), caching both the raw samples (disk) and the fitted KDE
     (in-process); and
  4. exposes ``sample_d_nn(template)``, a single per-call draw from that KDE,
     for wiring into per-crystal constrained-generation sampling.

Species pairs with too few Alex2D samples (``MIN_SAMPLES``) fall back to the
template's own literature ``d_nn``/``dnn_std`` (Gaussian draw), so a future
motif built around an element pair Alex2D barely covers still works, just
without the data-driven refinement.
"""

import functools
import os

import numpy as np
import pandas as pd
from pymatgen.core import Structure

from motif_constraints import lattice_from_template

MIN_SAMPLES = 20        # below this many training NN samples, fall back to lc['d_nn']/dnn_std
NN_CUTOFF = 6.0          # A, periodic-neighbor search radius when mining Alex2D
GEO_TOL = 1e-9           # drop zero-distance degeneracies when inferring the template's NN pair


_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_ALEX2D_TRAIN_CSV = os.path.join(_REPO_ROOT, "training_data", "alex_2d_all80", "train.csv")
_CACHE_DIR = os.path.join(_REPO_ROOT, "eval", "data", "bond_nn_cache")


# ============================================================
# Step 1: auto-detect a template's defining nearest-neighbour species pair
# ============================================================

def infer_nn_pair(template):
    """Return ``(species_a, species_b, geo_scale)`` for a motif template.

    Builds the template's lattice at ``d_nn=1`` and finds the globally
    shortest distance between any two labelled sites (including a site's own
    periodic repeat), over the site pair's species. ``geo_scale`` is that
    shortest distance in "d_nn=1" units -- by construction it should be
    ~1.0 for every template in ``TEMPLATES`` today (that's what ``d_nn`` is
    meant to mean), but is computed rather than assumed so a future template
    that doesn't happen to satisfy that convention still works: the real bond
    length maps to ``d_nn_param = real_bond_length / geo_scale``.
    """
    L = lattice_from_template(template, d_nn=1.0)  # columns = lattice vectors a, b, c
    sites = [np.asarray(x, dtype=float) for x in template["target_sites"]]
    species = template["target_species"]
    n = len(sites)

    shifts = [np.array([i, j, 0.0]) for i in (-1, 0, 1) for j in (-1, 0, 1)]

    best_d, best_pair = None, None
    for i in range(n):
        for j in range(i, n):
            for shift in shifts:
                if i == j and np.allclose(shift, 0.0):
                    continue
                frac_diff = (sites[j] + shift) - sites[i]
                cart_diff = L @ frac_diff
                d = float(np.linalg.norm(cart_diff))
                if d < GEO_TOL:
                    continue
                if best_d is None or d < best_d:
                    best_d = d
                    best_pair = tuple(sorted((species[i], species[j])))

    if best_pair is None:
        raise ValueError(f"Could not infer a nearest-neighbour pair for template '{template['name']}'.")
    return best_pair[0], best_pair[1], best_d


# ============================================================
# Step 2: mine the empirical distribution for a species pair from Alex2D
# ============================================================

@functools.lru_cache(maxsize=1)
def _alex2d_train_cifs():
    df = pd.read_csv(_ALEX2D_TRAIN_CSV)
    return tuple(df["cif"])


def _nn_distances_one_structure(cif_text, species_a, species_b):
    """Shortest A-B separation for each A atom, by RADIAL CUTOFF -- not CrystalNN.

    WHAT THE NEIGHBOUR DEFINITION IS, since "nearest neighbour" is ambiguous and
    this is not documented anywhere else: pymatgen's `get_neighbors` inside
    NN_CUTOFF, filtered to species B, keeping the single MINIMUM distance per A
    atom. One sample per A atom. Purely geometric -- no bonding model, no
    coordination-number determination, no Voronoi weighting.

    *** THIS IS NOT CrystalNN, AND THE DIFFERENCE IS NOT COSMETIC. *** CrystalNN
    (used elsewhere in this project, in scripts/compute_metrics.py, for structure
    fingerprints) decides which contacts are BONDS via Voronoi solid angles and
    electronegativity, and would reject a distant same-species contact that is not
    chemically bonded. The cutoff here does not: it reports the closest A-B pair
    whatever it is. Consequence: a same-species "nearest neighbour" can be several
    angstroms long and not a bond -- an atom's closest same-species partner in a
    structure where those atoms are simply far apart. Those values enter the KDE
    and get drawn with real probability.

    So this KDE models "the distribution of closest A-B SEPARATIONS in Alex2D",
    which is subtly different from "the distribution of A-B BOND LENGTHS". For
    metals with no strong bonding preference (e.g. V-V) the two differ more than
    they would for something like Cu-O.

    The reported results use this definition; a bond-aware neighbour finder
    would be tighter for a bonded motif but would change the sampled d_nn.
    """
    struct = Structure.from_str(cif_text, fmt="cif")
    symbols = [site.specie.symbol for site in struct]
    idx_a = [i for i, s in enumerate(symbols) if s == species_a]
    idx_b = set(i for i, s in enumerate(symbols) if s == species_b)
    if not idx_a or not idx_b:
        return []

    dists = []
    for i in idx_a:
        best = None
        for site, d, j, *_ in struct.get_neighbors(struct[i], NN_CUTOFF):
            if j not in idx_b:
                continue
            if species_a == species_b and j == i:
                continue
            if best is None or d < best:
                best = d
        if best is not None:
            dists.append(best)
    return dists


def _mine_nn_samples(species_a, species_b):
    samples = []
    for cif in _alex2d_train_cifs():
        if species_a not in cif or species_b not in cif:
            continue
        try:
            samples.extend(_nn_distances_one_structure(cif, species_a, species_b))
        except Exception:
            continue  # malformed CIF; skip, don't let one bad row abort the mining pass
    return np.array(samples, dtype=float)


def _cache_path(species_a, species_b):
    a, b = sorted((species_a, species_b))
    return os.path.join(_CACHE_DIR, f"{a}_{b}.npy")


def get_nn_samples(species_a, species_b, use_cache=True):
    """Return cached (or freshly-mined) Alex2D nearest-neighbour distance
    samples for ``species_a``-``species_b``. Order-independent."""
    path = _cache_path(species_a, species_b)
    if use_cache and os.path.exists(path):
        return np.load(path)

    samples = _mine_nn_samples(species_a, species_b)
    if use_cache:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        np.save(path, samples)
    return samples


# ============================================================
# Step 3: KDE fit (in-process cache; disk cache is the samples, not the KDE)
# ============================================================

@functools.lru_cache(maxsize=None)
def get_kde(species_a, species_b):
    """Return (kde, samples) for a species pair, or (None, samples) if there
    aren't enough Alex2D training samples to fit a meaningful KDE."""
    from scipy.stats import gaussian_kde

    a, b = sorted((species_a, species_b))
    samples = get_nn_samples(a, b)
    if len(samples) < MIN_SAMPLES:
        return None, samples
    return gaussian_kde(samples), samples


# ============================================================
# Step 4: per-call d_nn draw for a template (the sampling hook)
# ============================================================

_PAIR_CACHE = {}


def _template_pair(template):
    name = template["name"]
    if name not in _PAIR_CACHE:
        _PAIR_CACHE[name] = infer_nn_pair(template)
    return _PAIR_CACHE[name]


def sample_d_nn(template, rng=None, max_tries=100):
    """Draw one data-driven nearest-neighbour distance for ``template``.

    Auto-detects the template's defining species pair, draws from that
    pair's Alex2D-trained KDE (rejection-sampled to stay within the observed
    min/max -- gaussian_kde has infinite support, and a raw draw can
    occasionally land on a nonphysical short/long tail), and converts back to
    a ``d_nn`` parameter via the template's own geometric scale factor.

    Falls back to the template's literature ``lattice_constraint['d_nn']``
    (Gaussian-jittered by ``dnn_std``) if Alex2D doesn't have enough samples
    for the pair.
    """
    rng = rng or np.random.default_rng()
    species_a, species_b, geo_scale = _template_pair(template)
    kde, samples = get_kde(species_a, species_b)
    lc = template["lattice_constraint"]

    if kde is None:
        print(f"[bond_kde] {species_a}-{species_b}: only {len(samples)} Alex2D training "
              f"samples (< {MIN_SAMPLES}); falling back to literature d_nn="
              f"{lc.get('d_nn', 2.5)} +/- {lc.get('dnn_std', 0.05)}")
        d_nn = rng.normal(lc.get("d_nn", 2.5), lc.get("dnn_std", 0.05))
        return float(max(d_nn, 0.1))

    lo, hi = samples.min(), samples.max()
    for _ in range(max_tries):
        draw = float(kde.resample(1, seed=rng).item())
        if lo <= draw <= hi:
            break
    else:
        draw = float(np.median(samples))

    return draw / geo_scale


if __name__ == "__main__":
    import argparse
    from motif_constraints import TEMPLATES

    parser = argparse.ArgumentParser(
        description="Inspect the auto-detected NN pair + Alex2D bond-length stats for a motif.")
    parser.add_argument("--motif", choices=sorted(TEMPLATES), default=None,
                        help="Show one motif (default: all motifs in TEMPLATES).")
    args = parser.parse_args()

    names = [args.motif] if args.motif else sorted(TEMPLATES)
    for name in names:
        template = TEMPLATES[name]
        a, b, scale = infer_nn_pair(template)
        samples = get_nn_samples(a, b)
        lit_d_nn = template["lattice_constraint"].get("d_nn")
        print(f"\n{name}: pair={a}-{b}  geo_scale={scale:.4f}  literature d_nn={lit_d_nn}")
        print(f"  Alex2D {a}-{b} NN samples: {len(samples)}", end="")
        if len(samples) >= MIN_SAMPLES:
            print(f"  mean={samples.mean():.3f}  std={samples.std():.3f}  "
                  f"median={np.median(samples):.3f}")
            draws = [sample_d_nn(template) for _ in range(5)]
            print(f"  5 example sample_d_nn() draws: {[round(d, 3) for d in draws]}")
        else:
            print("  (below MIN_SAMPLES -- sample_d_nn() falls back to literature d_nn/dnn_std)")
