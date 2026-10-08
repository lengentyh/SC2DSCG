"""Per-structure filter flags, persisted once and reused.

Every stage of the funnel decides, per structure, whether it passed. Persisting
those decisions lets later stages (e.g. export_sun_cifs.py) select structures
without recomputing validity, the geometry filter, uniqueness and novelty.

SPARSE BY DESIGN, which is what makes it cheap. A structure appears in a flag's
list ONLY IF IT PASSED. Nothing is written for failures, and no stage spends any
compute on a structure that already failed an earlier filter. So:

    index in flags[k]      -> passed filter k
    index absent from k    -> failed k, OR was never evaluated for k because it
                              failed something earlier. The two are
                              indistinguishable BY DESIGN -- distinguishing them
                              would mean evaluating structures we deliberately
                              skip. Use the funnel order to interpret.

With the geometry filter on (the default), valid_structures_<label>.json keeps
only geometry passers, so `valid` lists structures that passed validity AND the
geometry filter and equals `geometry_ok`; a structure that is valid but failed
the geometry filter is absent from both. With --no_geometry_filter, `valid` lists
the valid structures and `geometry_ok` is empty.

Order of the funnel, for that interpretation:
    constructed -> comp_valid, struct_valid -> valid -> no_close_contact,
    single_monolayer -> geometry_ok -> relax_converged -> stability_determined
    -> stable_ehull -> stable_ehull_gamma ;  unique -> novel -> un_structure ;
    sun_structure = stable_ehull_gamma AND un_structure
`constructed`, `comp_valid` and `struct_valid` are reserved names that no stage
writes (funnel_full.py reports those counts); `no_close_contact` and
`single_monolayer` are written only when prescreen_<label>.json exists.

Stored as sorted int lists (JSON), not dicts of bools: for 100k structures with
~2% passing a late filter, a list of the passers is ~50x smaller than a full map.

    import flags
    F = flags.load("<label>")                    # -> dict of name -> set(int)
    flags.update("<label>", {"geometry_ok": passing_indices})
    if flags.has(F, "valid", i): ...
"""
import json
import os

import mlip_common as M

ORDER = [
    "constructed", "comp_valid", "struct_valid", "valid",
    "no_close_contact", "single_monolayer", "geometry_ok",
    "relax_converged", "stability_determined", "stable_ehull",
    "phonon_stable", "stable_ehull_gamma",
    "unique", "novel", "un_structure", "un_template",
    "sun_structure", "sun_template",
    # ANNOTATE-ONLY gate: did the ML relaxation preserve the structure's own
    # measured layer group (lg_generated == lg_relaxed)? Written by
    # relaxed_symmetry.py. It drops nothing during screening; DFT selection uses
    # it only when asked (scripts/dft/prepare_dft_inputs.py --select sun+lg).
    "layer_group_preserved",
    # ANNOTATE-ONLY label, same writer: the relaxed structure's layer group is one of
    # the groups excluded from generation and evaluation (common.EXCLUDED_LGS). Here the
    # list means "carries the label", not "passed"; such structures are kept.
    "relaxed_to_excluded_lg",
]


def path(label):
    return os.path.join(M.EVAL_RUNS, f"flags_{label}.json")


def load(label):
    """name -> set of indices that PASSED. Missing file gives empty sets."""
    p = path(label)
    if not os.path.exists(p):
        return {k: set() for k in ORDER}
    with open(p) as f:
        d = json.load(f)
    out = {k: set(d.get("flags", {}).get(k, [])) for k in ORDER}
    for k, v in d.get("flags", {}).items():          # keep unknown keys too
        out.setdefault(k, set(v))
    return out


def update(label, passing, n_generated=None):
    """Merge {flag_name: iterable_of_passing_indices} into the store on disk.

    Only ever ADDS passers. Never records failures, and never removes anything --
    so a later stage cannot silently un-pass an earlier one, and re-running a
    stage is idempotent.
    """
    cur = load(label)
    for k, idxs in passing.items():
        cur.setdefault(k, set()).update(int(i) for i in idxs)
    meta = {}
    p = path(label)
    if os.path.exists(p):
        with open(p) as f:
            meta = json.load(f).get("meta", {})
    if n_generated is not None:
        meta["n_generated"] = int(n_generated)
    payload = {
        "label": label,
        "meta": meta,
        "note": ("SPARSE: an index appears under a flag ONLY IF IT PASSED. Absence "
                 "means it failed that filter or was never evaluated for it because "
                 "it failed an earlier one -- deliberately indistinguishable, since "
                 "distinguishing them would require evaluating structures we skip. "
                 "See eval/flags.py for the funnel order."),
        "counts": {k: len(v) for k, v in cur.items() if v},
        "flags": {k: sorted(v) for k, v in cur.items() if v},
    }
    os.makedirs(M.EVAL_RUNS, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f)
    return payload["counts"]


def has(F, name, index):
    return index in F.get(name, ())
