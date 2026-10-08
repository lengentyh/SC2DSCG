"""SLayerGen-methodology metrics that need no MLIP relaxation: validity, JSD_G
(layer-group distribution), the Wasserstein distances W_Thickness, W_rho and
W_Nel to the test set, and the U.N. (unique + novel) rate. Stability and
S.U.N. are computed by sun_metrics.py.

Run under the main environment, from the repo root:
    python eval/tier1_5_metrics.py --gen_pt <path to eval_gen_*.pt> --label <name>

Each metric is defined by its function below. Differences from the SLayerGen
paper (Sec 5 "Metrics") are listed in README.md, "Conventions that change the
numbers by large factors" and the cautions under "Where the numbers live", and
in eval/README.md, the "Layer groups" note under "What will not reproduce
exactly".
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from tqdm import tqdm

import common as C

# SLayerGen Sec 5 "Metrics": StructureMatcher tolerances used for the U.N. Structure
# rate (novelty vs. training set). The paper does not separately specify tolerances
# for the "uniqueness" half (dedup within the generated set); we use the same
# tolerances for both steps, following the standard CDVAE/DiffCSP-family
# convention (dedup within valid generated samples first, then check survivors against
# the training set). This is an assumption, stated here rather than made silently.
SM_LTOL, SM_STOL, SM_ANGLE_TOL = 0.2, 0.3, 5


def evaluate_generated(gen_pt, symprec_eval=0.1):
    crys_list, cond_lg = C.load_generated_pt(gen_pt)
    rows = []
    for cd, lg_cond in zip(crys_list, cond_lg):
        st = C.crystal_dict_to_structure(cd)
        if st is None:
            rows.append({"constructed": False})
            continue
        atom_types = C.crystal_dict_atom_types(cd)
        comp_valid, struct_valid, valid = C.validity(st, atom_types)
        row = {"constructed": True, "comp_valid": comp_valid, "struct_valid": struct_valid,
               "valid": valid, "structure": st, "cond_lg": int(lg_cond) if lg_cond is not None else None}
        if valid:
            lg, wp = C.detect_layer_group_and_template(st, symprec=symprec_eval)
            row["detected_lg"] = lg
            row["wp_counter"] = wp
        rows.append(row)
    return rows


def apply_geometry_filter(valid_rows):
    """Screening stage between validity and dedup (enforced by default).

    Annotates each valid row with its geometry flags and returns
    (screened_rows, counts). ``screened_rows`` is the population that dedup,
    novelty and the whole stability chain are computed on -- see
    eval/common.py's geometry-filter section for the two criteria.

    Deliberately NOT applied to the distributional metrics (JSD_G, W_Thickness,
    W_rho, W_Nel) or to the reported validity rates, which stay on the full
    valid population so they remain comparable to SLayerGen's Table 4.
    """
    for r in valid_rows:
        ncc, mono, ok = C.geometry_validity(r["structure"])
        r["no_close_contact"] = ncc
        r["single_monolayer"] = mono
        r["geometry_ok"] = ok
    screened = [r for r in valid_rows if r["geometry_ok"]]
    counts = {
        "k_collision": C.K_COLLISION,
        "monolayer_k": C.MONOLAYER_K,
        "n_valid": len(valid_rows),
        "n_no_close_contact": sum(r["no_close_contact"] for r in valid_rows),
        "n_single_monolayer": sum(r["single_monolayer"] for r in valid_rows),
        "n_geometry_ok": len(screened),
    }
    return screened, counts


def layer_group_jsd(valid_rows, gt_rows):
    """JSD_G: Jensen-Shannon divergence over the layer-group histogram of the allowed
    groups (C.ALLOWED_LGS) plus one bin for structures detected in an excluded group.
    The reference data holds none of those, so such structures count against JSD_G
    instead of being dropped. Returns (JSD_G, number of generated structures detected
    in an excluded group)."""
    def hist(lgs):
        idx = {lg: i for i, lg in enumerate(C.ALLOWED_LGS)}
        h = np.zeros(len(C.ALLOWED_LGS) + 1)
        for lg in lgs:
            h[idx.get(lg, len(C.ALLOWED_LGS))] += 1
        return h / max(len(lgs), 1), int(h[-1])
    gen_hist, n_gen_excluded = hist([r["detected_lg"] for r in valid_rows if r.get("detected_lg") is not None])
    gt_hist, _ = hist([r["layer_group"] for r in gt_rows])
    return float(jensenshannon(gt_hist, gen_hist)), n_gen_excluded


def distribution_distances(valid_rows, gt_rows, n_samples=1000, seed=0):
    """W_Thickness, W_rho, W_Nel on a random subset of up to n_samples valid
    structurally+compositionally-valid generated samples, vs. the full test set
    (SLayerGen Sec 5: 'Of 1000 ... valid random samples, we measured goodness-of-fit
    via distributional distances to the test set')."""
    rng = np.random.RandomState(seed)
    idx = [i for i, r in enumerate(valid_rows)]
    if len(idx) > n_samples:
        idx = list(rng.choice(idx, n_samples, replace=False))
    sample = [valid_rows[i] for i in idx]

    gen_thick = [C.monolayer_thickness_angstrom(r["structure"]) for r in sample]
    gen_rho = [C.areal_density_ug_per_cm2(r["structure"]) for r in sample]
    gen_nel = [C.num_unique_elements(r["structure"]) for r in sample]

    gt_thick = [C.monolayer_thickness_angstrom(g["structure"]) for g in gt_rows]
    gt_rho = [C.areal_density_ug_per_cm2(g["structure"]) for g in gt_rows]
    gt_nel = [C.num_unique_elements(g["structure"]) for g in gt_rows]

    return {
        "n_dist_samples": len(sample),
        "W_Thickness": wasserstein_distance(gen_thick, gt_thick),
        "W_rho": wasserstein_distance(gen_rho, gt_rho),
        "W_Nel": wasserstein_distance(gen_nel, gt_nel),
    }


def _reduced_formula_key(structure):
    return structure.composition.reduced_formula


def uniqueness_novelty_structure(valid_rows, train_rows):
    """U.N. Structure rate (CDVAE/DiffCSP convention):
    1) dedup valid generated structures against EACH OTHER (uniqueness),
    2) check survivors against the training set (novelty),
    U.N. rate = fraction of valid generated samples that are both.
    Composition-bucketed (by reduced formula) to keep StructureMatcher calls tractable."""
    matcher = StructureMatcher(ltol=SM_LTOL, stol=SM_STOL, angle_tol=SM_ANGLE_TOL)

    train_by_formula = {}
    for g in train_rows:
        train_by_formula.setdefault(_reduced_formula_key(g["structure"]), []).append(g["structure"])

    n = len(valid_rows)
    is_unique = [True] * n
    for i in range(n):
        if not is_unique[i]:
            continue
        fi = _reduced_formula_key(valid_rows[i]["structure"])
        for j in range(i + 1, n):
            if not is_unique[j]:
                continue
            if _reduced_formula_key(valid_rows[j]["structure"]) != fi:
                continue
            try:
                if matcher.fit(valid_rows[i]["structure"], valid_rows[j]["structure"]):
                    is_unique[j] = False  # duplicate of an earlier (kept) sample
            except Exception:
                pass

    is_novel = [True] * n
    for i in tqdm(range(n), desc="novelty-vs-train"):
        if not is_unique[i]:
            is_novel[i] = False
            continue
        fi = _reduced_formula_key(valid_rows[i]["structure"])
        candidates = train_by_formula.get(fi, [])
        for gt_st in candidates:
            try:
                if matcher.fit(valid_rows[i]["structure"], gt_st):
                    is_novel[i] = False
                    break
            except Exception:
                pass

    un_flags = [u and v for u, v in zip(is_unique, is_novel)]
    return {
        "unique_flags": is_unique, "novel_flags": is_novel, "un_flags": un_flags,
        "unique_rate": float(np.mean(is_unique)) if n else 0.0,
        "novel_rate": float(np.mean(is_novel)) if n else 0.0,
        "un_structure_rate": float(np.mean(un_flags)) if n else 0.0,
    }


def uniqueness_novelty_template(valid_rows, train_rows):
    """U.N. Template rate: chemistry-agnostic, multiset of (layer group, occupied
    Wyckoff positions), following SymmCD's convention as cited by SLayerGen Sec 5."""
    train_templates = Counter(
        C.template_key(g["layer_group"], _train_wp_counter(g)) for g in train_rows)

    keys = []
    for r in valid_rows:
        if r.get("detected_lg") is None:
            keys.append(None)
            continue
        keys.append(C.template_key(r["detected_lg"], r["wp_counter"]))

    gen_key_counts = Counter(k for k in keys if k is not None)
    n = len(valid_rows)
    un_flags, unique_flags, novel_flags = [], [], []
    for k in keys:
        if k is None:
            un_flags.append(False); unique_flags.append(False); novel_flags.append(False)
            continue
        uniq = gen_key_counts[k] == 1  # occurs exactly once among generated valid samples
        novel = k not in train_templates
        unique_flags.append(uniq); novel_flags.append(novel); un_flags.append(uniq and novel)

    return {
        "unique_flags": unique_flags, "novel_flags": novel_flags, "un_flags": un_flags,
        "unique_rate": float(np.mean(unique_flags)) if n else 0.0,
        "novel_rate": float(np.mean(novel_flags)) if n else 0.0,
        "un_template_rate": float(np.mean(un_flags)) if n else 0.0,
    }


_TRAIN_WP_CACHE = {}


def _train_wp_counter(gt_row):
    """Ground-truth Wyckoff-template Counter, computed (and cached) the same way as
    for generated samples -- via spglib layer-group detection -- since train_ori.pt
    doesn't cache per-atom Wyckoff *labels* for the training structures directly."""
    key = id(gt_row)
    if key not in _TRAIN_WP_CACHE:
        _, wp = C.detect_layer_group_and_template(gt_row["structure"], symprec=0.01)
        _TRAIN_WP_CACHE[key] = wp if wp is not None else Counter()
    return _TRAIN_WP_CACHE[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_pt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n_dist_samples", type=int, default=1000)
    ap.add_argument("--skip_un", action="store_true", help="skip the (slow) U.N. rate computation")
    ap.add_argument("--no_geometry_filter", action="store_true",
                    help="do NOT enforce the geometry filter (close contact + single 2D "
                         "component) before dedup/novelty. Off by default: the filter IS "
                         "enforced. Ablation only.")
    args = ap.parse_args()

    os.makedirs(C.EVAL_RUNS, exist_ok=True)

    print("Loading + validating generated samples ...", flush=True)
    rows = evaluate_generated(args.gen_pt)
    n = len(rows)
    n_constructed = sum(r["constructed"] for r in rows)
    n_comp = sum(r.get("comp_valid", False) for r in rows)
    n_struct = sum(r.get("struct_valid", False) for r in rows)
    n_valid = sum(r.get("valid", False) for r in rows)
    valid_rows = [r for r in rows if r.get("valid")]
    print(f"n={n} constructed={n_constructed} comp_valid={n_comp} "
          f"struct_valid(0.5-7.5A)={n_struct} valid={n_valid}", flush=True)

    if args.no_geometry_filter:
        geom_counts = None
        un_rows = valid_rows
        print("GEOMETRY FILTER DISABLED (--no_geometry_filter): U.N. computed on all "
              "valid samples.", flush=True)
    else:
        print("Applying geometry filter (close contact + single 2D component) ...", flush=True)
        un_rows, geom_counts = apply_geometry_filter(valid_rows)
        print(f"  rho>={C.K_COLLISION:.4f}: {geom_counts['n_no_close_contact']}/{n_valid}   "
              f"single 2D component @ k={C.MONOLAYER_K}: "
              f"{geom_counts['n_single_monolayer']}/{n_valid}   "
              f"both: {geom_counts['n_geometry_ok']}/{n_valid}", flush=True)

    print("Loading ground-truth test set ...", flush=True)
    gt_rows = C.load_ground_truth("test")

    print("Computing layer-group JSD ...", flush=True)
    jsd_g, n_detected_excluded = layer_group_jsd(valid_rows, gt_rows)

    print("Computing distributional distances (thickness, areal density, n_elements) ...", flush=True)
    dist = distribution_distances(valid_rows, gt_rows, n_samples=args.n_dist_samples)

    metrics = {
        "label": args.label,
        "gen_pt": args.gen_pt,
        "n_generated": n,
        "n_constructed": n_constructed,
        "comp_valid_rate": n_comp / n,
        "struct_valid_rate": n_struct / n,
        "valid_rate": n_valid / n,
        "JSD_G": jsd_g,
        "JSD_G_layer_groups": f"{len(C.ALLOWED_LGS)} allowed + 1 '{C.EXCLUDED_LABEL}' bin",
        "n_detected_in_excluded_lg": n_detected_excluded,
        **dist,
    }

    metrics["geometry_filter"] = geom_counts  # None when --no_geometry_filter
    metrics["n_screened"] = len(un_rows)

    if not args.skip_un:
        print("Loading training set (for U.N. rate) ...", flush=True)
        train_rows = C.load_ground_truth("train")
        print(f"Computing U.N. Structure rate on {len(un_rows)} screened samples "
              f"vs {len(train_rows)} training structures ...", flush=True)
        un_struct = uniqueness_novelty_structure(un_rows, train_rows)
        print("Computing U.N. Template rate ...", flush=True)
        un_templ = uniqueness_novelty_template(un_rows, train_rows)
        metrics["UN_structure"] = {k: v for k, v in un_struct.items() if not k.endswith("_flags")}
        metrics["UN_template"] = {k: v for k, v in un_templ.items() if not k.endswith("_flags")}

    out_path = os.path.join(C.EVAL_RUNS, f"metrics_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("gen_pt",)}, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
