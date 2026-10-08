"""E_hull for DFT-relaxed structures, using the SAME method as the MLIP
prescreen (build_mp_hull.py) -- an OPTIONAL tool for MP-compatible DFT runs.

Not part of the post-DFT chain (eval/run_post_dft.sh). The DFT confirmation
runs are non-spin-polarised (ISPIN = 1) and not MP-compatible, so a hull
distance computed from them is not on MP's energy scale; stability in this
pipeline comes from the MLIP prescreen. Use this script only for DFT runs made
with MP-compatible settings (see scripts/dft/FILTERING.md, "No hull filter
here, by design").

Consumes the single `dft_results_<label>.json.gz` written on the local machine
by scripts/dft/extract_dft_results.py, and produces
`eval/runs/dft_hull_<label>.json` in the same shape as `mp_hull_<label>.json`.
Its reader is plot_lg_distribution.py --series dft_stable.

Run under `sc2dscg-mlip` (mp-api + pymatgen; no torch needed here):
    python dft_hull_energy.py --input dft_results_<dft_label>.json.gz

METHOD -- identical to eval/build_mp_hull.py, with one deliberate difference
    1. MP entries for each chemical system, `thermo_types=["GGA_GGA+U"]`,
       fetched via MPRester and cached per-chemsys on disk. This script shares
       build_mp_hull.py's cache (eval/data/mp_hull_cache/), so a system already
       resolved during a prescreen costs zero queries here.
    2. Our entry is corrected with MaterialsProject2020Compatibility and placed
       on MP's own corrected hull via
       `get_decomp_and_e_above_hull(entry, allow_negative=True)`.
       `allow_negative=True` is load-bearing: a genuinely stable material can
       land below MP's hull (MP may simply lack the phase), and the bare call
       raises "No valid decomposition found" there, which would silently drop
       exactly the most stable structures.
    3. Stable := e_above_hull < 0.2 eV/atom (the SLayerGen threshold).

    DIFFERENCE FROM build_mp_hull.py: build_mp_hull.py must *synthesize* `entry.parameters`
    (`mp_like_parameters()`) because an MLIP has no VASP run behind it. Here we
    have one, so run_type / is_hubbard / hubbards / potcar_spec are read off
    the actual calculation. That makes the GGA-vs-GGA+U decision (worth 1-3 eV
    per transition-metal atom) a fact rather than an inference, and lets the
    POTCAR check actually run.

WHY THIS MAY REFUSE TO RUN
    MaterialsProject2020Compatibility accepts only run_type GGA or GGA+U. A
    PBEsol run (INCAR `GGA = PS`, which is what atomate2's default
    RelaxSetGenerator produces -- see atomate2/vasp/sets/base.py) reports
    run_type "PBEsol" and is discarded. Likewise an explicit `GGA = PE` reports
    "PBE", which is ALSO refused; MP's own runs leave the tag unset so VASP
    records `GGA = --` -> "GGA". This script reports that clearly instead of
    emitting a plausible-looking wrong number. `--force_run_type` exists as an
    escape hatch and is loudly marked in the output.

    Similarly the POTCAR check is ON by default here (we have real POTCARs to
    check, unlike the MLIP path which must pass check_potcar=False). Failures
    are recorded per structure, not fatal.

    See scripts/dft/FILTERING.md 'What these energies may not be used for' for the
    settings these energies come from.
"""
import argparse
import gzip
import json
import os
import sys
import time

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Structure
from pymatgen.entries.compatibility import (
    CompatibilityError,
    MaterialsProject2020Compatibility,
)
from pymatgen.entries.computed_entries import ComputedStructureEntry

import mlip_common as M

def _mp_api_key():
    """Materials Project credential, from the environment only.

    Set MP_API_KEY in site.env (see site.env.template). Returning None lets
    pymatgen fall back to its own ~/.config/.pmgrc.yaml, so an existing local
    setup keeps working -- but no path or key is baked into this repository.
    Get a free key at https://materialsproject.org/api .
    """
    return os.environ.get("MP_API_KEY") or None

# Cache helpers are shared verbatim with the MLIP hull path so both write and
# read the same eval/data/mp_hull_cache/<chemsys>.json files.
from build_mp_hull import (
    CACHE_DIR,
    STABLE_THRESHOLD_EV_ATOM,
    THERMO_TYPES,
    _chemsys_key,
    load_entries_cached,
)

MP_COMPATIBLE_RUN_TYPES = ("GGA", "GGA+U")


def derive_run_type(composition, compat):
    """MP's own GGA vs GGA+U rule, from pymatgen's `u_settings` keyed by the
    most electronegative element (O or F). Same derivation build_mp_hull.py's
    `mp_like_parameters()` uses -- only reached here under --force_run_type."""
    els = sorted((e for e in composition.elements if composition[e] > 0), key=lambda e: e.X)
    u_settings = compat.u_settings.get(els[-1].symbol, {})
    hubbards = {e.symbol: float(u_settings.get(e.symbol, 0)) for e in composition.elements}
    is_hubbard = any(v != 0 for v in hubbards.values())
    return ("GGA+U" if is_hubbard else "GGA"), is_hubbard, (hubbards if is_hubbard else {})


def build_entry(rec, structure, compat, force_run_type=False):
    """DFT record -> MP2020-corrected ComputedStructureEntry.

    Returns (entry, correction_eV, note). `entry` is None when pymatgen
    declines, with the reason in `note`."""
    note = None
    run_type = rec.get("run_type") or ""
    is_hubbard = bool(rec.get("is_hubbard", False))
    hubbards = rec.get("hubbards") or {}

    if run_type not in MP_COMPATIBLE_RUN_TYPES:
        if not force_run_type:
            return None, None, (
                f"run_type={run_type!r} rejected by MaterialsProject2020Compatibility "
                f"(accepts only {MP_COMPATIBLE_RUN_TYPES})")
        run_type, is_hubbard, derived_h = derive_run_type(structure.composition, compat)
        # Keep the U values the calculation actually used if it had any;
        # otherwise fall back to MP's table so the correction is at least
        # self-consistent. Either way the number is uncalibrated -- see note.
        hubbards = hubbards or derived_h
        note = (f"FORCED run_type -> {run_type} (original {rec.get('run_type')!r}); "
                "E_hull is UNCALIBRATED, the energies are not on MP's scale")

    params = {
        "run_type": run_type,
        "is_hubbard": is_hubbard,
        "hubbards": hubbards,
        "potcar_spec": rec.get("potcar_spec") or [],
        "potcar_symbols": [d.get("titel", "") for d in (rec.get("potcar_spec") or [])],
    }
    data = {}
    if rec.get("entry"):
        ox = (rec["entry"].get("data") or {}).get("oxide_type")
        if ox:
            data["oxide_type"] = ox

    entry = ComputedStructureEntry(structure, float(rec["energy_eV"]),
                                   parameters=params, data=data,
                                   entry_id=rec.get("uuid") or rec.get("job_name"))
    uncorrected = entry.energy
    try:
        out = compat.process_entry(entry, clean=True)
    except CompatibilityError as exc:
        return None, None, f"process_entry raised: {exc}"
    if out is None:
        # process_entry() swallows the CompatibilityError and just returns None,
        # which tells the user nothing. Re-raise it through get_adjustments() to
        # recover the actual reason (usually "Incompatible POTCAR ..., expected
        # ...", i.e. the POTCAR set does not match MP's).
        try:
            compat.get_adjustments(entry)
            reason = "process_entry returned None (no reason reported)"
        except CompatibilityError as exc:
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 -- diagnostics must not mask the failure
            reason = f"process_entry returned None; get_adjustments raised: {exc}"
        return None, None, reason
    return out, float(out.energy - uncorrected), note


def main():
    ap = argparse.ArgumentParser(
        description="E_hull for DFT structures against MP's hull, matching the MLIP prescreen")
    ap.add_argument("--input", required=True,
                    help="dft_results_<label>.json.gz from scripts/dft/extract_dft_results.py")
    ap.add_argument("--out_label", default=None,
                    help="output label (default: the label stored in the input file)")
    ap.add_argument("--stable_threshold", type=float, default=STABLE_THRESHOLD_EV_ATOM)
    ap.add_argument("--limit", type=int, default=0, help="cap #structures (smoke tests)")
    ap.add_argument("--progress_every", type=int, default=25)
    ap.add_argument("--keep_unconverged", action="store_true",
                    help="also score tasks flagged converged=false (their `stable` stays None)")
    ap.add_argument("--no_check_potcar", dest="check_potcar", action="store_false",
                    help="skip the POTCAR-vs-MP check. ON by default here because we have real "
                         "POTCARs; turning it off hides a genuine incompatibility.")
    ap.add_argument("--force_run_type", action="store_true",
                    help="override a non-GGA run_type (e.g. PBEsol) with MP's derived "
                         "GGA/GGA+U so a number is produced anyway. The result is NOT on MP's "
                         "energy scale. Every affected record is flagged `forced_run_type`.")
    ap.set_defaults(check_potcar=True)
    args = ap.parse_args()

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    label = args.out_label or payload.get("label", "dft")
    rows = payload["results"]
    if not args.keep_unconverged:
        rows = [r for r in rows if r.get("convergence", {}).get("converged")]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} DFT records from {args.input} (label={label})", flush=True)

    run_types = {}
    for r in rows:
        run_types[r.get("run_type")] = run_types.get(r.get("run_type"), 0) + 1
    print(f"run_type counts: {run_types}", flush=True)
    n_bad_rt = sum(1 for r in rows if r.get("run_type") not in MP_COMPATIBLE_RUN_TYPES)
    if n_bad_rt and not args.force_run_type:
        print(f"\n*** {n_bad_rt}/{len(rows)} records have a run_type MP2020 will refuse. ***\n"
              f"    They will be reported with e_above_hull=None and an explicit reason.\n"
              f"    This is the correct behaviour: their energies are not on MP's scale.\n"
              f"    See scripts/dft/FILTERING.md 'What these energies may not be used for'.\n",
              file=sys.stderr)
    if args.force_run_type:
        print("\n*** --force_run_type IS SET: any E_hull below is UNCALIBRATED. ***\n",
              file=sys.stderr)

    compat = MaterialsProject2020Compatibility(check_potcar=args.check_potcar)

    structures, chemsys_of = {}, {}
    for i, r in enumerate(rows):
        s = Structure.from_dict(r["structure"])
        structures[i] = s
        chemsys_of[i] = frozenset(str(e) for e in s.composition.elements)
    unique_chemsys = sorted({els for els in chemsys_of.values()}, key=lambda s: (len(s), sorted(s)))
    print(f"{len(unique_chemsys)} unique chemical systems to resolve", flush=True)

    # Only open an MPRester if something is actually missing from the shared
    # cache -- a rerun over already-prescreened chemistries then needs neither
    # an API key nor network.
    uncached = [els for els in unique_chemsys
                if not os.path.exists(os.path.join(CACHE_DIR, f"{_chemsys_key(els)}.json"))]
    print(f"{len(unique_chemsys) - len(uncached)} of {len(unique_chemsys)} chemical systems "
          f"already cached; {len(uncached)} need an MP query", flush=True)

    pd_cache = {}
    t_start = time.time()

    def _resolve(mpr):
        for i, els in enumerate(unique_chemsys):
            key = _chemsys_key(els)
            if key not in pd_cache:
                # Same failure mode build_mp_hull.py guards: MP refuses
                # get_entries_in_chemsys past ~9 elements, and a raised fetch error
                # would abort the whole label. Record it per-chemsys instead.
                try:
                    entries = load_entries_cached(mpr, list(els), cache_dir=CACHE_DIR)
                    pd_cache[key] = PhaseDiagram(entries)
                except Exception as exc:  # noqa: BLE001 -- unqueryable chemsys, or a
                    # degenerate/empty entry set PhaseDiagram cannot triangulate
                    pd_cache[key] = exc
            if (i + 1) % args.progress_every == 0 or (i + 1) == len(unique_chemsys):
                print(f"  chemsys {i + 1}/{len(unique_chemsys)} resolved "
                      f"({time.time() - t_start:.0f}s elapsed)", flush=True)

    if uncached:
        from mp_api.client import MPRester
        with MPRester(_mp_api_key()) as mpr:
            _resolve(mpr)
    else:
        _resolve(None)

    results = []
    for i, r in enumerate(rows):
        s = structures[i]
        key = _chemsys_key(chemsys_of[i])
        conv = r.get("convergence", {})
        rec = {
            "index": i,
            "uuid": r.get("uuid"),
            "job_name": r.get("job_name"),
            "reduced_formula": s.composition.reduced_formula,
            "chemsys": key,
            "n_atoms": len(s),
            "e_dft_eV": r["energy_eV"],
            "e_dft_eV_atom": r["energy_eV"] / len(s),
            "run_type": r.get("run_type"),
            "converged": bool(conv.get("converged")),
            "forced_run_type": False,
            "mp2020_correction_eV": None,
            "mp2020_correction_eV_atom": None,
            "e_above_hull_eV_atom": None,
            "stable": None,
            "error": None,
            "note": None,
        }
        pd_or_exc = pd_cache[key]
        if isinstance(pd_or_exc, Exception):
            rec["error"] = f"hull_unavailable: {pd_or_exc}"
            results.append(rec)
            continue

        entry, corr, note = build_entry(r, s, compat, force_run_type=args.force_run_type)
        rec["note"] = note
        rec["forced_run_type"] = bool(note and note.startswith("FORCED"))
        if entry is None:
            rec["error"] = note
            results.append(rec)
            continue
        rec["mp2020_correction_eV"] = corr
        rec["mp2020_correction_eV_atom"] = corr / len(s)
        try:
            _decomp, e_hull = pd_or_exc.get_decomp_and_e_above_hull(entry, allow_negative=True)
            rec["e_above_hull_eV_atom"] = float(e_hull)
            rec["stable"] = bool(e_hull < args.stable_threshold) if rec["converged"] else None
        except Exception as exc:  # noqa: BLE001 -- degenerate hull point
            rec["error"] = f"get_e_above_hull_failed: {exc}"
        results.append(rec)
        if (i + 1) % args.progress_every == 0:
            print(f"  scored {i + 1}/{len(rows)}", flush=True)

    n = len(results)
    n_ok = sum(1 for r in results if r["e_above_hull_eV_atom"] is not None)
    n_stable = sum(1 for r in results if r["stable"] is True)
    n_determined = sum(1 for r in results if r["stable"] is not None)
    reasons = {}
    for r in results:
        if r["error"]:
            k = r["error"].split(":")[0].split("(")[0].strip()
            reasons[k] = reasons.get(k, 0) + 1

    summary = {
        "label": label,
        "input": os.path.abspath(args.input),
        "source": "dft",
        "thermo_types": THERMO_TYPES,
        "mp2020_correction_applied": True,
        "check_potcar": args.check_potcar,
        "force_run_type": args.force_run_type,
        "uncalibrated": bool(args.force_run_type),
        "stable_threshold_eV_atom": args.stable_threshold,
        "run_type_counts": run_types,
        "n_structures": n,
        "n_unique_chemsys": len(unique_chemsys),
        "n_hull_computed": n_ok,
        "n_hull_failed": n - n_ok,
        "n_stable": n_stable,
        "n_stability_determined": n_determined,
        "stable_rate_of_determined": (n_stable / n_determined) if n_determined else None,
        "failure_reasons": reasons,
        "results": results,
    }

    os.makedirs(M.EVAL_RUNS, exist_ok=True)
    out_path = os.path.join(M.EVAL_RUNS, f"dft_hull_{label}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path}")
    print({k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    main()
