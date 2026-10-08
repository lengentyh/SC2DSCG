"""Join post-DFT layer-group verdicts back to generated-structure indices.

    python eval/dft_lg_join.py --motif <tag> --dft_label <dft_label>
    # reads eval/data/dft_results_<dft_label>*.json.gz,
    # writes eval/runs/dft_lg_<generation label>.json

Writes ``eval/runs/dft_lg_<label>.json`` in the exact schema
``plot_lg_distribution.py --series dft_lg_kept --dft_symmetry`` expects:

    [{"index": <same index the MLIP artifacts use>,
      "layer_group_preserved": true|false, ...}, ...]

HOW THE JOIN WORKS. The DFT job name is ``<input_set>__<motif>_<i>th_struct``;
i indexes the submitted set, and ``saved_data_before_DFT_<input_set>/selection.json``
records ``source_indices`` (position i -> generated index). Composing the two
maps each DFT record to the generated structure it came from. The layer-group
verdict itself comes from dft_symmetry_check.py
(``symmetry.layer_group_{initial,relaxed}``, ``symmetry.layer_group_verdict``).

WHAT "KEPT ITS LAYER GROUP" MEANS HERE: ``layer_group_verdict == 'preserved'``,
i.e. the layer group of the DFT-relaxed geometry equals the layer group of the
geometry that was submitted. A verdict of ``increased`` (relaxation found a
SUPERGROUP -- higher symmetry) counts as NOT preserved, because the group
changed; pass --count_increased to fold it in instead. Note this compares
relaxed against SUBMITTED (the as-generated geometry when the input set was
written with --geometry as_generated); it is not a comparison against the
conditioned group.

CONVERGENCE: only records with ``converged_ionic AND converged_electronic``
are emitted, matching "converged DFT relaxation". Non-converged records are
counted and reported, never silently dropped.

THE DENOMINATOR IS NOT THIS FILE'S JOB, and the gap matters: a DFT set
is a partial, late-stage sample of the generated population. This script
prints how many structures were submitted, how many came back, and what the
intervening stages removed, so whoever plots it can state the caveat.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re

EVAL = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL)

STAGES = ["_monolayer_dedup_symm", "_monolayer_dedup", "_monolayer", ""]


def load_stage(dft_label, stage):
    path = os.path.join(EVAL, "data", f"dft_results_{dft_label}{stage}.json.gz")
    if not os.path.exists(path):
        return None, path
    with gzip.open(path, "rt") as fh:
        d = json.load(fh)
    return (d.get("results", d) if isinstance(d, dict) else d), path


SRC_RE = re.compile(r"dft_input_set:([^\[]+)\[(\d+)\]")


def sets_named_by_records(recs):
    """The input-set names the records themselves claim, from
    ``initial_structure_source`` (``dft_input_set:<set>[<i>]``).

    THIS MATTERS: several input sets can contain the same motif, and picking
    the wrong selection.json silently maps every result to the wrong
    generated structure, so prefer what the record recorded over any guess.
    """
    out = collections.Counter()
    for r in recs:
        m = SRC_RE.match(r.get("initial_structure_source") or "")
        if m:
            out[m.group(1)] += 1
        elif "__" in (r.get("job_name") or ""):   # <input_set>__<motif>_<i>th_struct
            out["saved_data_before_DFT_" + r["job_name"].split("__", 1)[0]] += 1
    return out


def find_selection(input_set, motif, prefer=None):
    """Locate the selection.json recording which generated indices were sent."""
    if input_set:
        tiers = [[os.path.join(input_set, "selection.json")] if os.path.isdir(input_set) else [input_set]]
    elif prefer:
        tiers = [[os.path.join(REPO, "saved_data_for_DFT", prefer, "selection.json")],
                 [os.path.join(REPO, prefer, "selection.json")]]
        if not any(os.path.exists(t[0]) for t in tiers):
            raise SystemExit(
                f"The DFT records say they came from input set '{prefer}', but neither "
                f"{tiers[0][0]} nor {tiers[1][0]} exists. Pass --input_set explicitly.")
    else:
        # saved_data_for_DFT/ first; otherwise any input set at the repo root,
        # where prepare_dft_inputs.py writes saved_data_<...>/.
        tiers = [sorted(glob.glob(os.path.join(
                     REPO, "saved_data_for_DFT", "saved_data_before_DFT_*", "selection.json"))),
                 sorted(glob.glob(os.path.join(REPO, "saved_data_*", "selection.json")))]
    cands = [c for t in tiers for c in t]
    hits = []
    for tier in tiers:
        for c in tier:
            if not os.path.exists(c):
                continue
            sel = json.load(open(c))
            if motif in sel and sel[motif].get("source_indices"):
                hits.append((c, sel[motif]))
        if hits:
            break
    if not hits:
        raise SystemExit(
            f"No selection.json with a '{motif}' entry found. Looked at:\n  "
            + "\n  ".join(cands)
            + "\nPass --input_set <dir containing selection.json>.")
    if len(hits) > 1:
        print(f"[dft_lg_join] {len(hits)} selection.json files carry '{motif}'; "
              f"using {hits[-1][0]}. Pass --input_set to pick deliberately:")
        for c, s in hits:
            print(f"    {c}  (n_written={s.get('n_written')}, label={s.get('label')})")
    return hits[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--motif", required=True,
                   help="motif key as used in the DFT job names / selection.json")
    p.add_argument("--input", default=None,
                   help="explicit path to a dft_results_*.json.gz stage file, "
                        "as the sibling dft_* scripts take. Overrides "
                        "--dft_label/--stage lookup.")
    p.add_argument("--dft_label", default=None,
                   help="the extract label <dft_label> -> "
                        "eval/data/dft_results_<dft_label>*.json.gz")
    p.add_argument("--label", default=None,
                   help="generation label for the output name (default: read from "
                        "selection.json, i.e. the label the input set was prepared from)")
    p.add_argument("--input_set", default=None,
                   help="the saved_data_before_DFT_* dir (default: search for one "
                        "containing this motif)")
    p.add_argument("--stage", default=None, choices=STAGES,
                   help="which screening stage to read (default: the most "
                        "filtered one present)")
    p.add_argument("--count_increased", action="store_true",
                   help="count verdict 'increased' (a supergroup) as kept")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if not (a.input or a.dft_label):
        raise SystemExit("give --dft_label (looked up under eval/data/) or --input PATH")
    if a.input:
        import gzip as _gz
        opener = _gz.open if a.input.endswith(".gz") else open
        with opener(a.input, "rt") as fh:
            d = json.load(fh)
        recs = d.get("results", d) if isinstance(d, dict) else d
        stage_used = os.path.basename(a.input)
    else:
        stages = [a.stage] if a.stage is not None else STAGES
        recs = path = None
        for st in stages:
            recs, path = load_stage(a.dft_label, st)
            if recs is not None:
                stage_used = st
                break
        if recs is None:
            raise SystemExit(f"No dft_results_{a.dft_label}*.json.gz under eval/data/.")

    claimed = sets_named_by_records(recs)
    if len(claimed) > 1:
        raise SystemExit(
            f"These records come from MORE THAN ONE DFT input set: {dict(claimed)}. "
            f"One index space per file is assumed; split them or pass --input_set.")
    prefer = next(iter(claimed), None)
    sel_path, sel = find_selection(a.input_set, a.motif, prefer=prefer)
    src = sel["source_indices"]
    label = a.label or sel["label"]
    if prefer:
        print(f"provenance: records name input set '{prefer}' "
              f"({claimed[prefer]} of {len(recs)} records)")
        if a.input_set and prefer not in os.path.abspath(sel_path):
            print(f"  WARNING: --input_set points at {sel_path}, which is NOT the "
                  f"set the records name ('{prefer}'). Using --input_set as told.")
    else:
        print("provenance: records carry no initial_structure_source; falling back "
              "to the job-name index against the selection found below. Verify it "
              "is the right campaign.")

    # Stage attrition, so the caveat can be stated rather than guessed at.
    print(f"selection : {sel_path}")
    print(f"            {len(src)} generated structures submitted "
          f"(require={sel.get('require')}, geometry={sel.get('geometry')})")
    if a.input:
        print(f"stages    : reading {a.input} directly ({len(recs)} records)")
    else:
        print(f"stages    :")
        for st in STAGES:
            r, pth = load_stage(a.dft_label, st)
            mark = "  <- used" if st == stage_used else ""
            print(f"            {(st or '(raw extract)'):24s} "
                  + (f"n={len(r)}" if r is not None else "missing") + mark)

    pat = re.compile(rf"^(?:.+?__)?{re.escape(a.motif)}_(\d+)th_struct$")   # [<input_set>__]<motif>_<i>th_struct
    rows, unconverged, unmatched, no_symmetry = [], 0, [], 0
    for r in recs:
        m = pat.match(r.get("job_name", "") or "")
        if not m:
            unmatched.append(r.get("job_name"))
            continue
        i = int(m.group(1))
        src_m = SRC_RE.match(r.get("initial_structure_source") or "")
        if src_m and int(src_m.group(2)) != i:
            raise SystemExit(
                f"{r['job_name']}: job name says position {i} but "
                f"initial_structure_source says {src_m.group(2)}. Refusing to "
                f"guess which is the real index.")
        if i >= len(src):
            raise SystemExit(
                f"job {r['job_name']} indexes position {i} but the selection only "
                f"has {len(src)} entries -- wrong --input_set for this campaign?")
        conv = r.get("convergence") or {}
        if not (conv.get("converged_ionic") and conv.get("converged_electronic")):
            unconverged += 1
            continue
        sym = r.get("symmetry") or {}
        if not sym or sym.get("layer_group_verdict") is None:
            no_symmetry += 1
            continue
        verdict = sym["layer_group_verdict"]
        kept = verdict == "preserved" or (a.count_increased and verdict == "increased")
        rows.append({
            "index": int(src[i]),
            "layer_group_preserved": bool(kept),
            "layer_group_verdict": verdict,
            "layer_group_submitted": sym.get("layer_group_initial"),
            "layer_group_dft_relaxed": sym.get("layer_group_relaxed"),
            "dft_position": i,
            "job_name": r["job_name"],
            "energy_per_atom_eV": r.get("energy_per_atom_eV"),
        })

    if unmatched:
        print(f"  WARNING: {len(unmatched)} records whose job_name does not match "
              f"'[<input_set>__]{a.motif}_<i>th_struct' were skipped, e.g. {unmatched[:3]}")
    if unconverged:
        print(f"  {unconverged} record(s) dropped: DFT relaxation not converged")
    if no_symmetry:
        print(f"  {no_symmetry} record(s) dropped: no layer-group verdict "
              f"(run dft_symmetry_check.py on this stage)")

    dup = [i for i, c in collections.Counter(r["index"] for r in rows).items() if c > 1]
    if dup:
        raise SystemExit(f"indices {dup} appear twice -- dedup stage not applied?")

    verdicts = collections.Counter(r["layer_group_verdict"] for r in rows)
    n_kept = sum(1 for r in rows if r["layer_group_preserved"])
    print(f"joined    : {len(rows)} converged records -> generated indices")
    print(f"verdicts  : {dict(verdicts)}")
    print(f"kept LG   : {n_kept} of {len(rows)} converged "
          f"({'increased counted as kept' if a.count_increased else 'preserved only'})")
    if len(rows) < len(src):
        print(f"CAVEAT    : only {len(rows)} of {len(src)} submitted structures are "
              f"represented here, so any percentage computed from this is a LOWER "
              f"BOUND until the remaining {len(src) - len(rows)} come back.")
    else:
        print(f"COMPLETE  : all {len(src)} submitted structures are represented "
              f"here; this arm's DFT campaign is finished.")

    out = a.out or os.path.join(EVAL, "runs", f"dft_lg_{label}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "label": label,
            "motif": a.motif,
            "dft_label": a.dft_label or a.input,
            "stage": stage_used or "(raw extract)",
            "selection": sel_path,
            "n_submitted": len(src),
            "n_converged_joined": len(rows),
            "n_kept": n_kept,
            "count_increased": a.count_increased,
            "verdicts": dict(verdicts),
            "results": rows,
        }, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
