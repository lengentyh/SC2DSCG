"""Extract converged VASP results + everything needed for an MP hull energy --
LOCAL-MACHINE script.

Runs on the SAME machine as scripts/dft/workflow_DFT.py, i.e. wherever
jobflow-remote and its MongoDB live -- NOT on the cluster. Needs only
jobflow-remote + atomate2 + emmet-core + pymatgen (the same env that submits
the flow); no torch, no orb-models, no mp-api, no network access to Materials
Project. See FILTERING.md Parts 2-3 for the full two-machine recipe, and
FILTERING.md 'What these energies may not be used for' for the settings.

Writes ONE gzipped-JSON file (`dft_results_<label>.json.gz`) holding every
converged relaxation, which is then copied to the cluster's eval/data/ and
screened by eval/run_post_dft.sh (FILTERING.md Part 4). The MP-provenance
fields below are kept so that MP-compatible runs could be scored with
eval/dft_hull_energy.py; the screening runs themselves are not MP-compatible.

WHY .json.gz AND NOT .pt
    A `.pt` needs torch, and the local jobflow-remote env deliberately does
    not have it (workflow_DFT.py's own docstring: "Only needs pymatgen +
    jobflow + jobflow-remote + atomate2 -- NOT torch/..."). One .json.gz is
    one inode either way, is readable without torch on both machines, and is
    the same container Alexandria itself ships its 2D dump in
    (alexandria_2d_*.json.bz2 = a list of ComputedStructureEntry dicts).

WHAT IS EXTRACTED, AND WHY EACH FIELD
    The optional hull step (eval/dft_hull_energy.py, for DFT runs made with
    MP-compatible settings; the screening runs have none) must reproduce the
    prescreen method (eval/build_mp_hull.py): place a
    MaterialsProject2020Compatibility-corrected entry on a PhaseDiagram built
    from MP's own GGA/GGA+U entries. That correction is driven entirely by
    `entry.parameters`, so this script preserves the REAL VASP provenance
    rather than synthesizing it:

      run_type      GGA vs GGA+U decides whether the GGA/GGA+U mixing
                    correction is applied -- worth 1-3 eV per transition-metal
                    atom. build_mp_hull.py has to *derive* this because an
                    MLIP has no VASP run behind it; here we read it off the
                    actual INCAR, which is strictly better.
      is_hubbard,
      hubbards      per-element U actually used.
      potcar_spec   lets the hull step verify the POTCARs against MP's
                    expected set instead of trusting them.
      oxide_type    peroxide/superoxide classification, computed from the
                    RELAXED structure (real O-O distances) -- same reason
                    build_mp_hull.py prefers the relaxed geometry.

    Energies are stored UNCORRECTED (raw VASP total energy). The MP2020
    correction is applied once, by the optional eval/dft_hull_energy.py, for
    MP-compatible runs.

CONVERGENCE
    A record is kept only if the task reached a successful state AND, where
    the data is available, both the electronic and ionic loops converged
    (VASP exits early on success, so n_ionic_steps < NSW and
    n_electronic_steps < NELM in the last ionic step). Unconverged and errored
    tasks are counted and summarized but not written, unless --keep_unconverged.

TWO INPUT MODES
    default (no flag)       query the jobflow-remote JobStore (MongoDB).
    --from_dirs DIR...      parse vasprun.xml(.gz) under the given directories.
                            Fallback for when the DB is unreachable or the runs
                            were done outside jobflow.

Typical use (local machine):
    python extract_dft_results.py --label <dft_label> --name_regex '^<input_set>__<tag>_.*struct'
    python extract_dft_results.py --label <dft_label> --from_dirs /path/to/launch_dirs
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
from datetime import datetime, timezone

# emmet/pymatgen only -- imported lazily inside the two modes so that
# --from_dirs still works on a machine without jobflow-remote configured.


def _timing(calc, conv):
    """Wall time and seconds-per-SCF, from the TaskDoc's run_stats.

    With jobflow/atomate2 the OUTCAR may not survive as a file, so this is the
    only durable record of how long a relaxation actually took. `t_per_scf_s`
    is what you need to size a wall time: total ~= n_scf * t_per_scf_s.
    """
    rs = _get(calc, "output", "run_stats", default=None) or {}
    if hasattr(rs, "model_dump"):
        rs = rs.model_dump()
    elif hasattr(rs, "dict"):
        rs = rs.dict()
    if not isinstance(rs, dict):
        return None
    # run_stats is keyed by node ("core") plus an "overall" entry in atomate2
    ov = rs.get("overall") or rs.get("Overall") or {}
    if hasattr(ov, "model_dump"):
        ov = ov.model_dump()
    pick = lambda d, *k: next((d[x] for x in k if isinstance(d, dict) and d.get(x)), None)
    elapsed = pick(ov, "elapsed_time", "Elapsed time (sec)") or pick(rs, "elapsed_time")
    cores = pick(ov, "cores", "Total CPU time used (sec)") and pick(ov, "cores")
    n_scf = (conv or {}).get("n_electronic_steps_total")
    out = {"elapsed_time_s": _as_plain(elapsed),
           "total_cpu_time_s": _as_plain(pick(ov, "total_cpu_time_used", "user_time")),
           "cores": _as_plain(cores),
           "n_scf_total": n_scf,
           "t_per_scf_s": (float(elapsed) / n_scf) if (elapsed and n_scf) else None,
           "raw": _as_plain(rs)}
    return out


def _submitted_structure(task):
    """The geometry that was actually SUBMITTED, not the last restart's POSCAR.

    `task.input.structure` is parsed from the calculation, so when custodian
    hits an error it copies CONTCAR -> POSCAR and reruns; the surviving
    vasprun then reports a PARTIALLY RELAXED cell as its "initial" structure.
    That silently understates how far relaxation moved the cell and compares
    a nearly-converged geometry against the final one in the symmetry check.

    emmet's `orig_inputs` is captured before any correction is applied, so it
    is the correct source; `input.structure` remains the fallback when it is
    missing (eval/dft_repair_initial_structure.py then restores the
    submitted geometry from the DFT input set).
    """
    for path in (("orig_inputs", "poscar", "structure"),
                 ("orig_inputs", "poscar")):
        st = _get(task, *path, default=None)
        if st is not None:
            plain = _as_plain(st)
            # a Poscar serialises with the structure nested one level down
            if isinstance(plain, dict) and "structure" in plain:
                plain = plain["structure"]
            if isinstance(plain, dict) and ("lattice" in plain or "@class" in plain):
                return plain
    return _as_plain(_get(task, "input", "structure"))


def _submitted_source(task):
    """Which field `initial_structure` came from -- provenance, not decoration.

    Without this a consumer cannot tell a true submitted geometry from a
    post-restart fallback.
    """
    for path in (("orig_inputs", "poscar", "structure"), ("orig_inputs", "poscar")):
        if _get(task, *path, default=None) is not None:
            return "orig_inputs.poscar"
    return "input.structure (FALLBACK: may be a post-restart geometry)"


def _vacuum_check(initial, final):
    """Did the out-of-plane lattice survive? A silent LATTICE_CONSTRAINTS drop
    (VASP < 6) lets ISIF=3 relax c and collapse the vacuum, while the run still
    reports success. Comparing submitted vs relaxed c is the direct test."""
    def _c(d):
        try:
            return float((d or {}).get("lattice", {}).get("c"))
        except Exception:
            return None
    ci, cf = _c(initial), _c(final)
    if ci is None or cf is None:
        return None
    return {"c_initial_A": ci, "c_final_A": cf,
            "c_change_frac": (cf - ci) / ci,
            "c_preserved": abs(cf - ci) / ci < 0.01}


# INCAR tags that decide whether an energy is on MP's scale at all. Recorded
# verbatim so the hull step (and you) can see the provenance without re-opening
# the calculation. See FILTERING.md "What these energies may not be used for".
INCAR_KEYS_OF_RECORD = (
    "GGA", "METAGGA", "ENCUT", "PREC", "ISPIN", "ISMEAR", "SIGMA",
    "LDAU", "LDAUTYPE", "LDAUU", "LDAUJ", "LDAUL", "LASPH", "LMAXMIX",
    "EDIFF", "EDIFFG", "NSW", "NELM", "IBRION", "ISIF", "ISYM", "KSPACING",
    # LATTICE_CONSTRAINTS is what pins the out-of-plane lattice under ISIF=3.
    # It is VASP >= 6 only, and older builds ignore unknown tags SILENTLY --
    # the vacuum then collapses and the run still reports success. Recording it
    # is how you tell, after the fact, whether VASP honoured it: absent here
    # while present in the submitted INCAR means it was dropped.
    "LATTICE_CONSTRAINTS",
    # Parallel layout, so a slow run can be diagnosed later.
    "KPAR", "NCORE", "NPAR",
)

# MaterialsProject2020Compatibility.get_adjustments() accepts only these two.
# Anything else (PBEsol, PBE, R2SCAN, ...) is refused outright -- see
# pymatgen/entries/compatibility.py, "Must be GGA or GGA+U. Discarding."
MP_COMPATIBLE_RUN_TYPES = ("GGA", "GGA+U")


def _utcnow():
    return datetime.now(timezone.utc).isoformat()


def _as_plain(obj):
    """pymatgen/emmet objects -> plain JSON-able dicts, with numpy scalars
    flattened. Deliberately avoids MontyEncoder round-tripping: this file is
    written by pymatgen 2025.x on the local machine and read by pymatgen
    2026.x on the cluster, and only `Structure.as_dict()` /
    `ComputedEntry.as_dict()` are stable enough across that gap to rely on."""
    import numpy as np

    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _as_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_as_plain(v) for v in obj]
    if hasattr(obj, "as_dict"):
        return _as_plain(obj.as_dict())
    return str(obj)


def _get(doc, *path, default=None):
    """Nested lookup tolerant of both dicts and pydantic models."""
    cur = doc
    for key in path:
        if cur is None:
            return default
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return default if cur is None else cur


def _convergence(task):
    """Replicate pymatgen's Vasprun.converged_{electronic,ionic} from a TaskDoc.

    VASP stops the ionic loop as soon as EDIFFG is met, so a converged run has
    fewer ionic steps than NSW; likewise the final ionic step needs fewer
    electronic steps than NELM. atomate2 sometimes strips `ionic_steps` to save
    space, so every field is optional and `converged` falls back to the task
    state when the step data is absent. What was actually used is recorded in
    `basis` so a later reader is never guessing.
    """
    calc = (_get(task, "calcs_reversed", default=[]) or [None])[0]
    params = _get(calc, "input", "parameters", default={}) or {}
    nsw = params.get("NSW")
    nelm = params.get("NELM")
    steps = _get(calc, "output", "ionic_steps", default=None)

    out = {
        "nsw": nsw, "nelm": nelm,
        "n_ionic_steps": len(steps) if steps else None,
        "converged_ionic": None, "converged_electronic": None,
        # emmet types this as `TaskState | bool | None`, and TaskState is a
        # ValueEnum -- NOT a str subclass -- so json.dump raises on it and
        # leaves a truncated file. _as_plain falls back to str(), which for
        # a ValueEnum yields its value ("successful").
        "has_vasp_completed": _as_plain(_get(calc, "has_vasp_completed")),
        "state": str(_get(task, "state", default="")),
        "errors": _as_plain(_get(task, "analysis", "errors", default=[])),
        "warnings": _as_plain(_get(task, "analysis", "warnings", default=[])),
        "max_force": _as_plain(_get(task, "analysis", "max_force")),
        "basis": "task_state_only",
    }

    if steps and nsw:
        # NSW=0 is a static run: nothing to converge ionically.
        out["converged_ionic"] = bool(len(steps) < nsw) if nsw > 0 else True
        last = steps[-1]
        e_steps = last.get("electronic_steps") if isinstance(last, dict) else getattr(last, "electronic_steps", None)
        if e_steps is not None and nelm:
            out["converged_electronic"] = bool(len(e_steps) < nelm)
        # Total SCF iterations over the whole relaxation. Divided into the
        # elapsed wall time this gives seconds-per-SCF, which is the number you
        # need to size a wall time for the remaining structures.
        tot = 0
        for st_ in steps:
            es = st_.get("electronic_steps") if isinstance(st_, dict) else getattr(st_, "electronic_steps", None)
            if es is None:
                tot = None
                break
            tot += len(es)
        out["n_electronic_steps_total"] = tot
        out["basis"] = "ionic_steps"

    state_ok = out["state"].lower().endswith(("successful", "success", "completed"))
    checks = [v for v in (out["converged_ionic"], out["converged_electronic"]) if v is not None]
    out["converged"] = bool(state_ok and all(checks))
    return out


def _record_from_taskdoc(task, uuid=None, job_name=None):
    """One TaskDoc -> one output record. Returns None if there is no usable
    final energy/structure (e.g. the job output is not a VASP task at all)."""
    from emmet.core.tasks import TaskDoc

    if isinstance(task, dict):
        try:
            task = TaskDoc(**task)
        except Exception:  # noqa: BLE001 -- keep the raw dict, _get handles both
            pass

    structure = _get(task, "output", "structure")
    energy = _get(task, "output", "energy")
    if structure is None or energy is None:
        return None

    # TaskDoc.entry already assembles exactly the `parameters` block
    # MaterialsProject2020Compatibility consumes (potcar_spec, run_type,
    # is_hubbard, hubbards) plus data.oxide_type from the relaxed structure.
    entry = None
    try:
        entry = _get(task, "entry")
        if entry is None:
            calcs = _get(task, "calcs_reversed", default=[])
            if calcs:
                entry = TaskDoc.get_entry(calcs, task_id=uuid)
    except Exception:  # noqa: BLE001 -- fall through to the manual block below
        entry = None

    calc = (_get(task, "calcs_reversed", default=[]) or [None])[0]
    params = _get(calc, "input", "parameters", default={}) or {}
    run_type = str(_get(calc, "run_type", default=_get(task, "run_type", default="")))

    entry_d = _as_plain(entry) if entry is not None else None
    if entry_d is not None:
        # ComputedEntry.as_dict() nests the useful bits; hoist run_type so the
        # precheck below and the hull script agree on one source of truth.
        run_type = str(entry_d.get("parameters", {}).get("run_type", run_type))

    conv = _convergence(task)
    struct_d = _as_plain(structure)
    n_sites = len(struct_d.get("sites", [])) if isinstance(struct_d, dict) else None

    return {
        "uuid": uuid,
        "job_name": job_name,
        "task_label": _as_plain(_get(task, "task_label")),
        "dir_name": _as_plain(_get(task, "dir_name")),
        "completed_at": _as_plain(_get(task, "completed_at")),
        "formula_pretty": _as_plain(_get(task, "formula_pretty")),
        "chemsys": _as_plain(_get(task, "chemsys")),
        "nsites": _as_plain(_get(task, "nsites", default=n_sites)),
        # Raw VASP total energy, UNCORRECTED. The optional
        # eval/dft_hull_energy.py applies MP2020 once, for MP-compatible runs.
        "energy_eV": float(energy),
        "energy_per_atom_eV": _as_plain(_get(task, "output", "energy_per_atom")),
        "bandgap_eV": _as_plain(_get(task, "output", "bandgap")),
        "structure": struct_d,
        "initial_structure": _submitted_structure(task),
        "initial_structure_source": _submitted_source(task),
        "entry": entry_d,
        "run_type": run_type,
        "is_hubbard": _as_plain(_get(calc, "input", "is_hubbard", default=params.get("LDAU", False))),
        "hubbards": _as_plain(_get(calc, "input", "hubbards", default={})),
        "potcar_spec": _as_plain(_get(calc, "input", "potcar_spec", default=[])),
        "incar_of_record": {k: _as_plain(params.get(k)) for k in INCAR_KEYS_OF_RECORD if k in params},
        "convergence": conv,
        # Durable substitutes for grepping OUTCAR, which jobflow may not keep.
        "timing": _timing(calc, conv),
        # same source as initial_structure: comparing c against a post-restart
        # geometry would hide a vacuum collapse that happened in the first leg
        "vacuum": _vacuum_check(_submitted_structure(task), struct_d),
        "mp_compat_precheck": {
            "run_type_accepted": run_type in MP_COMPATIBLE_RUN_TYPES,
            "reason": (
                None if run_type in MP_COMPATIBLE_RUN_TYPES
                else f"run_type={run_type!r} is not one of {MP_COMPATIBLE_RUN_TYPES}; "
                     "MaterialsProject2020Compatibility will refuse this entry. "
                     "See FILTERING.md 'What these energies may not be used for'."
            ),
        },
    }


def _from_store(args):
    """Query the jobflow-remote JobStore."""
    from jobflow_remote import get_jobstore

    store = get_jobstore(project_name=args.project)
    store.connect()
    try:
        criteria = json.loads(args.query) if args.query else {}
        if args.name_regex:
            criteria["name"] = {"$regex": args.name_regex}
        print(f"Querying jobstore with criteria={criteria or '{} (all jobs)'}", flush=True)
        # load=True resolves blobs held in additional stores (atomate2 offloads
        # large TaskDoc fields such as ionic_steps there).
        docs = list(store.query(criteria=criteria, load=True, limit=args.limit or 0))
    finally:
        try:
            store.close()
        except Exception:  # noqa: BLE001 -- best-effort
            pass

    print(f"{len(docs)} job documents returned", flush=True)
    if docs and args.verbose:
        print(f"  top-level keys of first doc: {sorted(docs[0])}", flush=True)

    records, skipped = [], []
    for doc in docs:
        uuid = doc.get("uuid")
        name = doc.get("name")
        out = doc.get("output")
        if not isinstance(out, (dict, object)) or out is None:
            skipped.append({"uuid": uuid, "name": name, "reason": "no output"})
            continue
        try:
            rec = _record_from_taskdoc(out, uuid=uuid, job_name=name)
        except Exception as exc:  # noqa: BLE001 -- one bad doc must not kill the run
            skipped.append({"uuid": uuid, "name": name, "reason": f"parse_failed: {exc}"})
            continue
        if rec is None:
            skipped.append({"uuid": uuid, "name": name, "reason": "not a VASP task output"})
            continue
        records.append(rec)
    return records, skipped


def _from_dirs(args):
    """Parse vasprun.xml(.gz) directly -- no database needed."""
    from pymatgen.io.vasp.outputs import Vasprun

    paths = []
    for root in args.from_dirs:
        for pat in ("vasprun.xml", "vasprun.xml.gz", "vasprun.xml.relax*"):
            paths += glob.glob(os.path.join(root, "**", pat), recursive=True)
    paths = sorted(set(paths))
    if args.limit:
        paths = paths[: args.limit]
    print(f"{len(paths)} vasprun files found under {args.from_dirs}", flush=True)

    records, skipped = [], []
    for p in paths:
        try:
            vr = Vasprun(p, parse_dos=False, parse_eigen=False, parse_potcar_file=False)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": p, "reason": f"parse_failed: {exc}"})
            continue

        entry = vr.get_computed_entry(inc_structure=True)
        struct_d = _as_plain(vr.final_structure)
        conv = {
            "nsw": vr.incar.get("NSW"), "nelm": vr.incar.get("NELM"),
            "n_ionic_steps": len(vr.ionic_steps),
            "converged_ionic": bool(vr.converged_ionic),
            "converged_electronic": bool(vr.converged_electronic),
            "has_vasp_completed": True, "state": "successful",
            "errors": [], "warnings": [], "max_force": None,
            "basis": "vasprun", "converged": bool(vr.converged),
        }
        run_type = str(vr.run_type)
        records.append({
            "uuid": None,
            "job_name": os.path.basename(os.path.dirname(p)),
            "task_label": None,
            "dir_name": os.path.dirname(p),
            "completed_at": None,
            "formula_pretty": vr.final_structure.composition.reduced_formula,
            "chemsys": "-".join(sorted(str(e) for e in vr.final_structure.composition.elements)),
            "nsites": len(vr.final_structure),
            "energy_eV": float(vr.final_energy),
            "energy_per_atom_eV": float(vr.final_energy) / len(vr.final_structure),
            "bandgap_eV": None,
            "structure": struct_d,
            "initial_structure": _as_plain(vr.initial_structure),
            "vacuum": _vacuum_check(_as_plain(vr.initial_structure), struct_d),
            "entry": _as_plain(entry),
            "run_type": run_type,
            "is_hubbard": bool(vr.is_hubbard),
            "hubbards": _as_plain(vr.hubbards),
            "potcar_spec": _as_plain(entry.parameters.get("potcar_spec", [])),
            "incar_of_record": {k: _as_plain(vr.incar.get(k)) for k in INCAR_KEYS_OF_RECORD if k in vr.incar},
            "convergence": conv,
            "mp_compat_precheck": {
                "run_type_accepted": run_type in MP_COMPATIBLE_RUN_TYPES,
                "reason": (
                    None if run_type in MP_COMPATIBLE_RUN_TYPES
                    else f"run_type={run_type!r} is not one of {MP_COMPATIBLE_RUN_TYPES}; "
                         "MaterialsProject2020Compatibility will refuse this entry. "
                         "See FILTERING.md 'What these energies may not be used for'."
                ),
            },
        })
    return records, skipped


def main():
    ap = argparse.ArgumentParser(
        description="Extract converged DFT results + hull-energy inputs into one .json.gz")
    ap.add_argument("--label", required=True,
                    help="output label; writes dft_results_<label>.json.gz")
    ap.add_argument("--out_dir", default=".", help="where to write the .json.gz (default: cwd)")
    ap.add_argument("--from_dirs", nargs="+", default=None,
                    help="parse vasprun.xml(.gz) under these directories instead of the jobstore")
    ap.add_argument("--project", default=None,
                    help="jobflow-remote project name (default: the active one)")
    ap.add_argument("--name_regex", default=None,
                    help="only jobs whose name matches, e.g. '^<input_set>__<tag>_.*struct' (anchor on the run prefix)")
    ap.add_argument("--query", default=None,
                    help="raw JSON Mongo criteria, merged with --name_regex")
    ap.add_argument("--limit", type=int, default=0, help="cap #jobs (smoke tests)")
    ap.add_argument("--keep_unconverged", action="store_true",
                    help="also write unconverged tasks (they carry converged=false; the hull "
                         "script skips them unless you pass its --keep_unconverged too)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    records, skipped = (_from_dirs(args) if args.from_dirs else _from_store(args))

    n_total = len(records)
    converged = [r for r in records if r["convergence"]["converged"]]
    if not args.keep_unconverged:
        records = converged

    # Settings audit: a single up-front verdict on whether these energies can
    # reach MP's hull at all, so the failure is visible here rather than as a
    # pile of CompatibilityErrors on the cluster an hour later.
    run_types = {}
    for r in records:
        run_types[r["run_type"]] = run_types.get(r["run_type"], 0) + 1
    n_ok_rt = sum(1 for r in records if r["mp_compat_precheck"]["run_type_accepted"])

    payload = {
        "label": args.label,
        "created_at": _utcnow(),
        "source": "vasprun_dirs" if args.from_dirs else "jobflow_store",
        "source_detail": args.from_dirs or {"project": args.project,
                                            "name_regex": args.name_regex,
                                            "query": args.query},
        "n_tasks_seen": n_total,
        "n_converged": len(converged),
        "n_written": len(records),
        "n_skipped": len(skipped),
        "run_type_counts": run_types,
        "n_mp_run_type_accepted": n_ok_rt,
        "energies_are_uncorrected": True,
        "skipped": skipped,
        "results": records,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"dft_results_{args.label}.json.gz")

    # Serialise FULLY IN MEMORY first, then write. json.dump(payload, f) streams
    # into the open gzip handle, so an unserialisable value part-way through
    # leaves a VALID gzip container holding TRUNCATED json -- `gzip -t` passes,
    # `json.load` fails, and the header's n_written still claims success. Doing
    # it this way means a bad value raises here with nothing written.
    try:
        blob = json.dumps(payload)
    except TypeError as exc:
        raise SystemExit(
            f"Refusing to write a partial file: {exc}\n"
            f"A value in the payload is not JSON-serialisable. Every emmet/pymatgen\n"
            f"object must go through _as_plain() -- note that emmet enums such as\n"
            f"TaskState are NOT str subclasses, so they print fine but do not\n"
            f"serialise. Re-run with --limit 1 to isolate the record."
        ) from exc

    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(blob)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nWrote {out_path} ({size_mb:.1f} MB, 1 file)")
    print({k: v for k, v in payload.items() if k not in ("results", "skipped")})

    if records and n_ok_rt == 0:
        rt = ", ".join(sorted(run_types))
        print(
            f"\n*** WARNING: none of these runs is MP-hull compatible. ***\n"
            f"    run_type(s) found: {rt}\n"
            f"    MaterialsProject2020Compatibility accepts only {MP_COMPATIBLE_RUN_TYPES}\n"
            f"    and will discard every entry. The extraction above is still valid -- but\n"
            f"    eval/dft_hull_energy.py will refuse to produce E_hull unless you pass\n"
            f"    --force_run_type, which yields an UNCALIBRATED number.\n"
            f"    Read FILTERING.md 'What these energies may not be used for' before going further.",
            file=sys.stderr)
    elif n_ok_rt < len(records):
        print(f"\nNote: {len(records) - n_ok_rt}/{len(records)} records have an MP-incompatible "
              f"run_type and would be skipped by eval/dft_hull_energy.py.", file=sys.stderr)


if __name__ == "__main__":
    main()
