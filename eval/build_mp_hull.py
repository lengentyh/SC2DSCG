"""E_hull / Stable computation against Materials Project's own convex hull
(see eval/README.md). Needs an MP API key, read from the
MP_API_KEY environment variable (set in site.env; never committed to this
repository and never printed by this script).

For each valid generated structure (mlip_relax_energy.py output), builds a
pymatgen PhaseDiagram from Materials Project's own entries covering that
structure's chemical system, then places the Orb-v3-RELAXED total energy
directly onto that hull as a PDEntry and reads off e_above_hull (eV/atom).

METHODOLOGICAL CHOICES, checked directly against the SLayerGen paper
(arXiv:2605.08262, Sec 5 "Metrics" + Sec 7 Appendix) rather than assumed:

1. Paper's exact protocol (Sec 5, p.7): "we used orb_v3_conservative_inf_mpa
   and defined stability as having (1) an energy above the hull Ehull less
   than 200 meV/atom with respect to the Materials Project v2023.02.07 and
   (2) dynamically stable Gamma-point phonons." **Stability is a TWO-PART AND
   condition.** This script computes only part (1) (E_hull); part (2) is
   `mlip_phonon.py`'s already-computed `dynamically_stable` flag
   (`mlip_phonon_<label>.json`). The paper reports BOTH the hull-only rate
   ("Ehull" column) and the hull-AND-phonon rate ("EhullGamma" column) in its
   Tables 1-5, and uses the latter (full AND) for its S.U.N. rate -- combined
   downstream, not in this script (see `sun_metrics.py`).
2. `thermo_types` is pinned to `["GGA_GGA+U"]`, NOT mp-api's current default
   (which mixes in an r2SCAN-corrected hull). The paper pins the OLD
   `v2023.02.07` MP snapshot, which predates MP's r2SCAN-mixed hull -- so
   GGA_GGA+U-only is the closer match; mixing in r2SCAN here would inject an
   inconsistent-functional energy scale into the hull the paper never used.
3. **MP2020 CORRECTIONS ARE APPLIED TO THE Orb-v3 ENERGY.**
   Orb-v3 is trained on MPtrj, whose energies are MP's *uncorrected* VASP
   energies, so its raw output is on the uncorrected scale while
   `get_entries_in_chemsys` returns MP2020-*corrected* entries. Placing the raw
   energy on MP's hull would therefore bias e_above_hull upward.

   The remedy (standard practice in MLIP benchmarking, e.g. Matbench Discovery) is
   to correct OUR energy and leave MP's published hull untouched: build a
   `ComputedStructureEntry` with MP-like `parameters` and run it through
   `MaterialsProject2020Compatibility`. `mp_like_parameters()` below replicates
   MP's own GGA vs GGA+U decision from pymatgen's OWN `u_settings` table rather
   than hardcoding a transition-metal list, so it cannot drift from pymatgen's
   config.

   Check: feeding real MP entries' UNCORRECTED energy + structure through
   this exact procedure, across chemical systems spanning every correction
   regime (oxides, sulfides, halides, intermetallics), reproduces MP's own
   corrected energies.

   `--no_mp2020_correction` skips the correction (biased; for comparison only).
4. "Stable" threshold: e_above_hull < 0.2 eV/atom (200 meV/atom) -- the
   paper's own literal number (point 1 above), which also happens to match
   this project's own Alex2D training-data curation filter
   (`data.e_above_hull<0.2`, see training_data_prep/prepare_alex2d.py).
5. MP snapshot: the paper pins v2023.02.07; we query whatever is live now
   and document the difference rather than trying to pin an old snapshot
   (not offered by the current API).

Per-chemical-system entries are cached to disk
(eval/data/mp_hull_cache/), so each chemical system is queried once across
structures and reruns; each live query costs a few seconds.

Run under `sc2dscg-mlip` (has mp-api + pymatgen; no torch/hydra needed):
    python build_mp_hull.py --label <label>
"""
import argparse
import json
import os
import time

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry

from pymatgen.core import Structure

import mlip_common as M

def _mp_api_key():
    """Materials Project credential, from the environment only.

    Set MP_API_KEY in site.env (see site.env.template). Returning None lets
    pymatgen fall back to its own ~/.config/.pmgrc.yaml, so an existing local
    setup keeps working -- but no path or key is baked into this repository.
    Get a free key at https://materialsproject.org/api .
    """
    return os.environ.get("MP_API_KEY") or None


THERMO_TYPES = ["GGA_GGA+U"]
STABLE_THRESHOLD_EV_ATOM = 0.2  # 200 meV/atom, see module docstring point 4
CACHE_DIR = os.path.join(M.EVAL_DATA, "mp_hull_cache")


COMPAT = MaterialsProject2020Compatibility(check_potcar=False)


def mp_like_parameters(composition, compat=COMPAT):
    """Synthesize the `parameters` MP2020Compatibility needs, replicating MP's
    own GGA vs GGA+U rule from pymatgen's `u_settings` (keyed by the most
    electronegative element, i.e. O or F). Declaring the wrong run_type would
    add/omit the GGA/GGA+U mixing correction, worth 1-3 eV per transition-metal
    atom -- so this is derived, never hardcoded. `potcar_symbols` is left empty
    and the POTCAR check disabled (COMPAT above): we have no VASP run to check.
    """
    els = sorted((e for e in composition.elements if composition[e] > 0), key=lambda e: e.X)
    u_settings = compat.u_settings.get(els[-1].symbol, {})
    hubbards = {e.symbol: float(u_settings.get(e.symbol, 0)) for e in composition.elements}
    is_hubbard = any(v != 0 for v in hubbards.values())
    return {
        "run_type": "GGA+U" if is_hubbard else "GGA",
        "is_hubbard": is_hubbard,
        "hubbards": hubbards if is_hubbard else {},
        "potcar_symbols": [],
    }


def corrected_entry(structure, uncorrected_energy, compat=COMPAT):
    """Orb-v3 (uncorrected-scale) energy -> MP2020-corrected entry, ready to be
    placed on MP's own corrected hull. Returns (entry, correction_eV) or
    (None, None) if pymatgen declines to correct it."""
    entry = ComputedStructureEntry(
        structure, uncorrected_energy,
        parameters=mp_like_parameters(structure.composition))
    out = compat.process_entry(entry)
    if out is None:
        return None, None
    return out, float(out.energy - uncorrected_energy)


def _chemsys_key(elements):
    return "-".join(sorted(elements))


def _entry_to_plain(entry):
    # Only composition + (already compatibility-corrected) total energy + an
    # identifier are needed to build a PhaseDiagram / compute e_above_hull --
    # deliberately drop entry.data/parameters, which can contain non-string
    # (Element-keyed) dict keys that plain json can't round-trip.
    return {
        "composition": entry.composition.as_dict(),
        "energy": entry.energy,
        "entry_id": str(getattr(entry, "entry_id", None)),
    }


def _plain_to_entry(rec):
    return PDEntry(Composition(rec["composition"]), rec["energy"], name=rec["entry_id"])


def load_entries_cached(mpr, elements, cache_dir=CACHE_DIR, max_retries=3):
    os.makedirs(cache_dir, exist_ok=True)
    key = _chemsys_key(elements)
    path = os.path.join(cache_dir, f"{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            payload = json.load(f)
        return [_plain_to_entry(rec) for rec in payload["entries"]]

    last_exc = None
    for attempt in range(max_retries):
        try:
            entries = mpr.get_entries_in_chemsys(
                sorted(elements), additional_criteria={"thermo_types": THERMO_TYPES}
            )
            break
        except Exception as exc:  # noqa: BLE001 -- transient network/API errors
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"get_entries_in_chemsys failed for {key} after {max_retries} tries") from last_exc

    with open(path, "w") as f:
        json.dump({"elements": sorted(elements), "entries": [_entry_to_plain(e) for e in entries]}, f)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out_label", default=None,
                     help="label for the OUTPUT file (default: same as --label). Use this for "
                          "smoke tests or protocol variants so they cannot overwrite a real "
                          "mp_hull_<label>.json.")
    ap.add_argument("--stable_threshold", type=float, default=STABLE_THRESHOLD_EV_ATOM)
    ap.add_argument("--limit", type=int, default=0, help="cap at the first N valid structures with a relax-energy result "
                         "(SLayerGen's 1000-structure protocol, or a smoke test)")
    ap.add_argument("--progress_every", type=int, default=25)
    ap.add_argument("--no_mp2020_correction", dest="mp2020", action="store_false",
                     help="place the RAW (uncorrected) Orb-v3 energy on MP's corrected hull. "
                          "Biased upward; for comparison only. See module docstring point 3.")
    ap.set_defaults(mp2020=True)
    args = ap.parse_args()

    struct_rows = M.load_valid_structures(args.label)
    energy_path = os.path.join(M.EVAL_RUNS, f"mlip_energy_{args.label}.json")
    with open(energy_path) as f:
        energy_payload = json.load(f)
    energy_by_index = {r["index"]: r for r in energy_payload["results"]}

    rows = []
    for r in struct_rows:
        er = energy_by_index.get(r["index"])
        if er is None:
            continue
        # Prefer the RELAXED structure for the correction step: peroxide/
        # superoxide detection (oxide_type) depends on real O-O distances.
        struct = r["structure"]
        if er.get("relaxed_structure_cif"):
            try:
                struct = Structure.from_str(er["relaxed_structure_cif"], fmt="cif")
            except Exception:  # noqa: BLE001 -- fall back to the as-generated one
                pass
        rows.append({
            "index": r["index"],
            "structure": struct,
            "cond_layer_group": r["cond_layer_group"],
            "e_relaxed_eV": er["e_relaxed_eV"],
            "n_atoms": er["n_atoms"],
            "converged": er["converged"],
        })
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} structures with matched relax-energy for label={args.label}", flush=True)

    chemsys_of = {}
    for r in rows:
        els = frozenset(str(e) for e in r["structure"].composition.elements)
        chemsys_of[r["index"]] = els
    unique_chemsys = sorted({els for els in chemsys_of.values()}, key=lambda s: (len(s), sorted(s)))
    print(f"{len(unique_chemsys)} unique chemical systems to resolve", flush=True)

    from mp_api.client import MPRester

    pd_cache = {}
    db_version = None
    t_start = time.time()
    with MPRester(_mp_api_key()) as mpr:
        # Record which MP release the hull was actually built against. The query
        # is against whatever MP serves live, so without this the release cannot
        # be recovered from the artifact afterwards, and a cached-vs-live
        # mismatch would be invisible.
        try:
            db_version = mpr.get_database_version()
        except Exception as exc:  # noqa: BLE001 -- informational only, never fatal
            db_version = f"unavailable: {exc}"
        print(f"MP database version: {db_version}", flush=True)
        for i, els in enumerate(unique_chemsys):
            key = _chemsys_key(els)
            if key not in pd_cache:
                # A chemsys can be unqueryable rather than merely slow: MP refuses
                # get_entries_in_chemsys past ~9 elements ("Please specify fewer
                # elements to query by"), since it expands to 2^n subsystems. Record
                # that as a per-chemsys failure -- the same way a degenerate entry
                # set is already handled below -- instead of aborting the whole run
                # and losing every other structure in the label.
                try:
                    entries = load_entries_cached(mpr, list(els))
                    pd_cache[key] = PhaseDiagram(entries)
                except Exception as exc:  # noqa: BLE001 -- unqueryable chemsys, or a
                    # degenerate/empty entry set that PhaseDiagram cannot triangulate
                    pd_cache[key] = exc
            if (i + 1) % args.progress_every == 0 or (i + 1) == len(unique_chemsys):
                elapsed = time.time() - t_start
                print(f"  chemsys {i + 1}/{len(unique_chemsys)} resolved ({elapsed:.0f}s elapsed)", flush=True)

    results = []
    for r in rows:
        key = _chemsys_key(chemsys_of[r["index"]])
        pd_or_exc = pd_cache[key]
        rec = {
            "index": r["index"],
            "cond_layer_group": r["cond_layer_group"],
            "reduced_formula": r["structure"].composition.reduced_formula,
            "chemsys": key,
            "n_atoms": r["n_atoms"],
            "e_relaxed_eV": r["e_relaxed_eV"],
            "converged": r["converged"],
        }
        if isinstance(pd_or_exc, Exception):
            rec["e_above_hull_eV_atom"] = None
            rec["stable"] = None
            # Covers both causes: the chemsys could not be fetched from MP
            # (e.g. too many elements), or its entry set could not be
            # triangulated into a PhaseDiagram. The exception text distinguishes them.
            rec["error"] = f"hull_unavailable: {pd_or_exc}"
        else:
            if args.mp2020:
                entry, corr = corrected_entry(r["structure"], r["e_relaxed_eV"])
                rec["mp2020_correction_eV"] = corr
                rec["mp2020_correction_eV_atom"] = (corr / r["n_atoms"]) if corr is not None else None
                if entry is None:
                    rec["e_above_hull_eV_atom"] = None
                    rec["stable"] = None
                    rec["error"] = "mp2020_process_entry_returned_none"
                    results.append(rec)
                    print(rec, flush=True)
                    continue
            else:
                entry = PDEntry(r["structure"].composition, r["e_relaxed_eV"])
                rec["mp2020_correction_eV"] = None
                rec["mp2020_correction_eV_atom"] = None
            try:
                # allow_negative=True: with MP2020 corrections applied, a real
                # stable material can land BELOW MP's hull (MP simply may not
                # contain that phase). Bare get_e_above_hull() raises
                # "No valid decomposition found" in that case, which would drop
                # exactly the most stable structures -- a selection bias.
                # Report the negative value instead.
                _decomp, e_above_hull = pd_or_exc.get_decomp_and_e_above_hull(
                    entry, allow_negative=True)
                rec["e_above_hull_eV_atom"] = float(e_above_hull)
                rec["stable"] = bool(e_above_hull < args.stable_threshold) if r["converged"] else None
                rec["error"] = None
            except Exception as exc:  # noqa: BLE001 -- e.g. degenerate hull point
                rec["e_above_hull_eV_atom"] = None
                rec["stable"] = None
                rec["error"] = f"get_e_above_hull_failed: {exc}"
        results.append(rec)
        print(rec, flush=True)

    n = len(results)
    n_ok = sum(1 for r in results if r["e_above_hull_eV_atom"] is not None)
    n_stable = sum(1 for r in results if r["stable"] is True)
    n_determined = sum(1 for r in results if r["stable"] is not None)

    summary = {
        "label": args.out_label or args.label,
        "source_label": args.label,
        "thermo_types": THERMO_TYPES,
        "mp_database_version": db_version,
        "hull_built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mp2020_correction_applied": bool(args.mp2020),
        "stable_threshold_eV_atom": args.stable_threshold,
        "n_structures": n,
        "n_unique_chemsys": len(unique_chemsys),
        "n_hull_computed": n_ok,
        "n_hull_failed": n - n_ok,
        "n_stable": n_stable,
        "n_stability_determined": n_determined,
        "stable_rate_of_determined": (n_stable / n_determined) if n_determined else None,
        "stable_rate_of_all_valid": (n_stable / n) if n else None,
        "results": results,
    }

    out_path = os.path.join(M.EVAL_RUNS, f"mp_hull_{args.out_label or args.label}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path}")
    print({k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    main()
