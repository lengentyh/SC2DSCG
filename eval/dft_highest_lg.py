"""Rank the DFT survivors of a motif by the symmetry of their relaxed layer group.

    python eval/dft_highest_lg.py --motif cuprate lieb_au lieb_ag kagome --suffix _10k
    python eval/dft_highest_lg.py --label <dft_label> --top 5
    python eval/dft_highest_lg.py --motif kagome --rank_by pointgroup

Answers "of the structures that came through DFT relaxation, which one has the
highest layer-group symmetry?" -- per motif, with the full ranking, not just
the winner.

WHAT IS RANKED. The survivor set is the END of the post-DFT chain,
``dft_results_<label>_monolayer_dedup_symm_cn.json.gz``: converged, still a
single monolayer, deduplicated, and still carrying the motif's targeted C_n.
That is the same set eval/dft_survivors_to_cif.py exports to
runs/dft_cifs/<label>/, so every row here has a CIF on disk. Use --stage to
rank an earlier stage instead (e.g. '' for all converged records, before the
monolayer/dedup/C_n gates removed anything).

WHAT "HIGHEST SYMMETRY" MEANS, AND WHY IT IS NOT THE LAYER-GROUP NUMBER.
Layer-group numbers 1-80 are an enumeration, not a hierarchy -- 77 is not
"more symmetric" than 70. The decidable quantity is the group ORDER, the number
of distinct point operations, and that is what this script sorts on. It is the same
quantity eval/dft_symmetry_check.py already uses to call a relaxation
'increased' or 'lowered', so the two agree by construction.

TWO COLUMNS CARRY THE SAME QUANTITY FROM TWO SOURCES:

  order  the stored ``layer_group_order_relaxed`` from dft_symmetry_check.py:
         the number of distinct point operations (centring not counted). This
         is the default ranking key. With --symprec it is the recomputed value.
  pgord  the number of distinct point operations recomputed here from the
         relaxed structure (= the point-group order), as a cross-check of the
         stored value.

Both count distinct point operations, so they are equal whenever the stored
record and the recomputation detect the same group; a disagreement is reported.
--rank_by order (default) sorts on the stored value, --rank_by pointgroup on the
recomputed one; the other column is the secondary key and stays in the table
either way.

SYMPREC. Detected symmetry depends on the tolerance. Every row is measured at
the symprec stored in its own record (0.1 A, what dft_symmetry_check.py used),
and that value is printed and written to the JSON. --symprec overrides it and
forces a recomputation, which is the honest way to test whether a "highest
symmetry" claim survives a tighter tolerance.

RECOMPUTATION. By default the layer group is recomputed from the relaxed
structure with spglib, to obtain the point group and the HM symbol, which the
stored record does not carry. The recomputed layer-group NUMBER is cross-checked
against the stored one and any disagreement is reported, never hidden. Pass
--no_recompute to read stored fields only (no pymatgen/spglib needed); the
point-group columns are then blank.

OUTPUT. A table per motif on stdout, and eval/runs/highest_lg_<label>.json with
every ranked record. Ties for first place are reported as ties.
"""
import argparse
import gzip
import json
import os

EVAL = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL)
# No sys.path insert here, deliberately: this script imports nothing from the
# repo -- only pymatgen and spglib -- so it runs against any eval/data tree.

# End of the post-DFT chain = the survivors. Ordered most- to least-filtered so
# the default can fall back if a chain was only run part way.
STAGES = ["_monolayer_dedup_symm_cn", "_monolayer_dedup_symm",
          "_monolayer_dedup", "_monolayer", ""]

# Stages BEFORE dft_symmetry_check.py carry no `symmetry` block at all, so
# there is no per-record symprec to inherit. Fall back to the same default
# that stage's --symprec uses, so a pre-gate ranking is measured on the same
# footing as a post-gate one.
DEFAULT_SYMPREC = 0.1


def load_stage(label, stage):
    path = os.path.join(EVAL, "data", f"dft_results_{label}{stage}.json.gz")
    if not os.path.exists(path):
        return None, path
    with gzip.open(path, "rt") as fh:
        blob = json.load(fh)
    recs = blob["results"] if isinstance(blob, dict) and "results" in blob else blob
    return recs, path


def resolve_stage(label, stage):
    """(records, path, stage) for an explicit stage, or the first one present."""
    if stage is not None:
        recs, path = load_stage(label, stage)
        if recs is None:
            raise SystemExit(f"ERROR: no such stage file: {path}")
        return recs, path, stage
    for st in STAGES:
        recs, path = load_stage(label, st)
        if recs is not None:
            if st != STAGES[0]:
                print(f"  note: {label} has no {STAGES[0]} stage; ranking "
                      f"'{st or 'raw converged'}' instead. This set has NOT been "
                      f"through every survivor gate.")
            return recs, path, st
    raise SystemExit(f"ERROR: no dft_results_{label}*.json.gz under eval/data/. "
                     f"Run eval/run_post_dft.sh <motif>:{label} first.")


def converged(rec):
    c = rec.get("convergence") or {}
    return bool(c.get("converged_ionic")) and bool(c.get("converged_electronic"))


def load_cif_map(label, cif_root):
    """uuid -> relaxed CIF path, from the exporter's manifest. {} if absent."""
    man = os.path.join(cif_root, label, "manifest_relaxed.json")
    if not os.path.exists(man):
        return {}, man
    with open(man) as fh:
        blob = json.load(fh)
    out = {}
    for s in blob.get("structures", []):
        if s.get("uuid"):
            out[s["uuid"]] = os.path.join(cif_root, label, s["cif"])
    return out, man


def _f(ds, name):
    """One field of an spglib dataset, new attribute interface or old dict."""
    try:
        return getattr(ds, name)
    except AttributeError:
        return ds[name]


def recompute(rec, symprec):
    """(lg number, group order, point-group order, symbol, pg symbol).

    The group order counts distinct point operations (centring not counted),
    the convention dft_symmetry_check.py stores.

    Measured on the RELAXED geometry with the same spglib layer-group path the
    rest of the pipeline uses, so the number is comparable to the stored one.
    Returns Nones if the cell is undetectable; an ImportError propagates,
    because a broken setup must not look like a set of structures that all
    happen to be unanalysable.
    """
    sd = rec.get("structure")
    if sd is None:
        return (None,) * 5
    from pymatgen.core import Structure
    import spglib
    try:
        st = Structure.from_dict(sd)
        cell = (st.lattice.matrix, st.frac_coords, [s.specie.Z for s in st])
        ds = spglib.get_layergroup(cell, aperiodic_dir=2, symprec=symprec)
        # Re-run on the standardized cell so ops and positions share one basis --
        # the same two-step standardized_layergroup() does.
        std = (_f(ds, "std_lattice"), _f(ds, "std_positions"), _f(ds, "std_types"))
        ds = spglib.get_layergroup(std, aperiodic_dir=2, symprec=symprec)
        rots = [tuple(map(tuple, r)) for r in _f(ds, "rotations")]
        return (int(_f(ds, "number")), len(set(rots)), len(set(rots)),
                str(_f(ds, "international")), str(_f(ds, "pointgroup")))
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, ImportError):
            raise
        return (None,) * 5


def build_rows(recs, label, cif_map, args):
    rows, n_unconverged, n_unknown, mismatches = [], 0, 0, []
    for rec in recs:
        if not converged(rec):
            n_unconverged += 1
            continue
        sym = rec.get("symmetry") or {}
        symprec = args.symprec
        if symprec is None:
            symprec = sym.get("symprec") or DEFAULT_SYMPREC
        lg = sym.get("layer_group_relaxed")
        order = sym.get("layer_group_order_relaxed")
        pg_order = lg_sym = pg_sym = None
        if not args.no_recompute:
            r_lg, r_order, r_pg, r_sym, r_pgsym = recompute(rec, symprec)
            if r_lg is not None:
                if lg is not None and r_lg != lg:
                    mismatches.append((rec.get("job_name"), lg, r_lg))
                # A --symprec override means the recomputed value IS the answer;
                # otherwise it only supplies what the record does not carry.
                if args.symprec is not None or lg is None:
                    lg, order = r_lg, r_order
                pg_order, lg_sym, pg_sym = r_pg, r_sym, r_pgsym
        if lg is None or order is None:
            n_unknown += 1
            continue
        rows.append({
            "label": label,
            "job_name": rec.get("job_name"),
            "uuid": rec.get("uuid"),
            "formula": rec.get("formula_pretty"),
            "n_sites": rec.get("nsites"),
            "layer_group": int(lg),
            "layer_group_symbol": lg_sym,
            "layer_group_order": int(order),
            "point_group": pg_sym,
            "point_group_order": pg_order,
            "layer_group_initial": sym.get("layer_group_initial"),
            "layer_group_order_initial": sym.get("layer_group_order_initial"),
            "layer_group_verdict": sym.get("layer_group_verdict"),
            "space_group_relaxed": sym.get("relaxed_symbol"),
            "energy_per_atom_eV": rec.get("energy_per_atom_eV"),
            "symprec": symprec,
            "cif": cif_map.get(rec.get("uuid")),
        })
    return rows, n_unconverged, n_unknown, mismatches


def show_path(path):
    """Repo-relative when the file is inside the repo, absolute otherwise --
    a --cif_root outside the repository must not print as '../../../runs/...'."""
    rel = os.path.relpath(path, REPO)
    return path if rel.startswith("..") else rel


def sort_key(row, rank_by):
    """Descending symmetry. The secondary key is the OTHER order, so rows that
    tie on the primary key are still separated when they differ elsewhere;
    formula/job_name last only to make the output deterministic, never to imply
    one structure is more symmetric than another it ties with."""
    pg = row["point_group_order"] or 0
    if rank_by == "pointgroup":
        first, second = pg, row["layer_group_order"]
    else:
        first, second = row["layer_group_order"], pg
    return (-first, -second, str(row["formula"]), str(row["job_name"]))


def primary(row, rank_by):
    return (row["point_group_order"] or 0) if rank_by == "pointgroup" \
        else row["layer_group_order"]


def fmt_table(rows, rank_by, top):
    hdr = (f"{'#':>3}  {'LG':>3} {'symbol':<8} {'order':>5} {'pg':<6} {'pgord':>5}  "
           f"{'formula':<14} {'sites':>5}  {'initial LG':>10}  {'verdict':<9} "
           f"{'eV/atom':>9}  job")
    out = [hdr, "-" * len(hdr)]
    shown = rows if top is None else rows[:top]
    best = primary(rows[0], rank_by) if rows else None
    for i, r in enumerate(shown, 1):
        mark = "*" if primary(r, rank_by) == best else " "
        init = (f"{r['layer_group_initial']} ({r['layer_group_order_initial']})"
                if r["layer_group_initial"] is not None else "-")
        e = (f"{r['energy_per_atom_eV']:9.4f}"
             if r["energy_per_atom_eV"] is not None else " " * 9)
        pgo = r["point_group_order"] if r["point_group_order"] is not None else "-"
        out.append(
            f"{i:>3}{mark} {r['layer_group']:>3} "
            f"{str(r['layer_group_symbol'] or '-'):<8} {r['layer_group_order']:>5} "
            f"{str(r['point_group'] or '-'):<6} {str(pgo):>5}  "
            f"{str(r['formula'] or '-'):<14} {str(r['n_sites'] or '-'):>5}  "
            f"{init:>10}  {str(r['layer_group_verdict'] or '-'):<9} {e}  "
            f"{r['job_name']}")
    if top is not None and len(rows) > top:
        out.append(f"     ... {len(rows) - top} more (use --top 0 for all)")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motif", nargs="*", default=[],
                   help="motif/DFT tag(s); resolved to label <motif><suffix> if "
                        "that stage file exists, else <motif>")
    p.add_argument("--suffix", default="_10k",
                   help="appended to each --motif to form the extract label "
                        "(default _10k, i.e. extract labels named <tag>_10k)")
    p.add_argument("--label", nargs="*", default=[],
                   help="extract label(s), used as given")
    p.add_argument("--stage", default=None,
                   help="stage suffix to rank; default = the survivor stage "
                        f"'{STAGES[0]}', falling back through earlier stages. "
                        "Pass '' for all converged records.")
    p.add_argument("--rank_by", choices=["order", "pointgroup"], default="order",
                   help="primary key: stored group order (default) "
                        "or recomputed point-group order")
    p.add_argument("--symprec", type=float, default=None,
                   help="override the stored symprec and recompute every layer "
                        "group at this tolerance")
    p.add_argument("--no_recompute", action="store_true",
                   help="read stored layer-group fields only; no point-group columns")
    p.add_argument("--top", type=int, default=10,
                   help="rows to print per motif (0 = all); the JSON always has all")
    p.add_argument("--cif_root", default=os.environ.get(
        "CIF_ROOT", os.path.join(REPO, "runs", "dft_cifs")),
        help="where run_post_dft.sh wrote the CIFs (default $CIF_ROOT or runs/dft_cifs)")
    p.add_argument("--out_dir", default=os.path.join(EVAL, "runs"))
    args = p.parse_args()

    labels = list(args.label)
    for m in args.motif:
        probe = args.stage if args.stage is not None else STAGES[0]
        recs, _ = load_stage(f"{m}{args.suffix}", probe)
        labels.append(f"{m}{args.suffix}" if recs is not None else m)
    if not labels:
        raise SystemExit("give at least one --motif or --label")

    os.makedirs(args.out_dir, exist_ok=True)
    top = None if args.top == 0 else args.top
    summary = []
    for label in labels:
        print(f"\n=== {label} " + "=" * max(0, 60 - len(label)))
        recs, path, stage = resolve_stage(label, args.stage)
        cif_map, man = load_cif_map(label, args.cif_root)
        if not cif_map:
            print(f"  note: no {man} -- the 'cif' field will be null. "
                  f"Point --cif_root at the directory holding run_post_dft.sh's CIFs.")
        rows, n_unconv, n_unknown, mismatches = build_rows(recs, label, cif_map, args)
        rows.sort(key=lambda r: sort_key(r, args.rank_by))

        print(f"  source     {os.path.relpath(path, REPO)}")
        print(f"  stage      {stage or '(raw converged, pre-gates)'}")
        print(f"  records    {len(recs)} in file, {len(rows)} ranked, "
              f"{n_unconv} not converged, {n_unknown} layer group unavailable")
        if n_unknown and args.no_recompute:
            print("  hint: --no_recompute reads the stored layer group, which only "
                  "exists\n        from the _symm stage onward. Drop the flag to "
                  "measure it here.")
        sp = sorted({str(r["symprec"]) for r in rows})
        print(f"  symprec    {', '.join(sp) if sp else '-'}"
              f"{'  (overridden)' if args.symprec is not None else ''}")
        key_name = ("point-group order" if args.rank_by == "pointgroup"
                    else "group order")
        print(f"  ranked by  {key_name}")
        for jn, stored, got in mismatches:
            print(f"  MISMATCH   {jn}: stored layer group {stored}, recomputed {got}")
        if not rows:
            print("  nothing to rank.")
            summary.append((label, None, 0, 0))
            continue

        print()
        print(fmt_table(rows, args.rank_by, top))

        best = primary(rows[0], args.rank_by)
        tied = [r for r in rows if primary(r, args.rank_by) == best]
        w = rows[0]
        print()
        if len(tied) == 1:
            sym = f" ({w['layer_group_symbol']})" if w["layer_group_symbol"] else ""
            pg = f", point group {w['point_group']}" if w["point_group"] else ""
            print(f"  HIGHEST: {w['formula']} -- layer group {w['layer_group']}{sym}, "
                  f"order {w['layer_group_order']}{pg}")
            if w["cif"]:
                print(f"           {show_path(w['cif'])}")
        else:
            # A MOTIF CONDITIONS ON A LAYER GROUP, so most survivors sitting at
            # the same order is the expected outcome, not a failure to
            # discriminate. Name the tie honestly and offer ONE representative
            # chosen by a stated, non-symmetry criterion (lowest energy per
            # atom) rather than letting the alphabetical sort look like a winner.
            names = [f"{r['formula']} (LG {r['layer_group']})" for r in tied]
            head = ", ".join(names[:8]) + (f", +{len(names) - 8} more"
                                           if len(names) > 8 else "")
            print(f"  HIGHEST: {len(tied)}-WAY TIE at {key_name} {best} -- {head}")
            groups = sorted({r["layer_group"] for r in tied})
            if len(groups) > 1:
                print(f"           the tie spans layer groups {groups}: equal order, "
                      f"different groups, so neither contains the other.")
            scored = [r for r in tied if r["energy_per_atom_eV"] is not None]
            if scored:
                lo = min(scored, key=lambda r: r["energy_per_atom_eV"])
                print(f"           lowest-energy member of the tie: {lo['formula']} "
                      f"({lo['energy_per_atom_eV']:.4f} eV/atom) -- a STABILITY "
                      f"tie-break, not a symmetry one.")
                if lo["cif"]:
                    print(f"           {show_path(lo['cif'])}")
        # If the stored and recomputed orders disagree about the winner, say so
        # instead of letting the default key decide silently.
        other = "pointgroup" if args.rank_by == "order" else "order"
        alt = sorted(rows, key=lambda r: sort_key(r, other))
        if alt and primary(alt[0], other) != primary(rows[0], other):
            print(f"  NOTE: ranking by {other} puts {alt[0]['formula']} "
                  f"(LG {alt[0]['layer_group']}) first instead -- the stored and "
                  f"recomputed orders disagree. Re-run with --rank_by {other}.")

        out = os.path.join(args.out_dir, f"highest_lg_{label}.json")
        with open(out, "w") as fh:
            json.dump({"label": label, "source": os.path.relpath(path, REPO),
                       "stage": stage, "rank_by": args.rank_by,
                       "symprec_override": args.symprec,
                       "n_in_file": len(recs), "n_ranked": len(rows),
                       "n_not_converged": n_unconv, "n_undetectable": n_unknown,
                       "mismatches": [{"job_name": j, "stored": s, "recomputed": g}
                                      for j, s, g in mismatches],
                       "ranking": rows}, fh, indent=1)
        print(f"  wrote {show_path(out)}")
        summary.append((label, w, len(tied), len(rows)))

    if len(summary) > 1:
        print("\n=== highest layer-group symmetry per motif " + "=" * 20)
        for label, w, n_tied, n in summary:
            if w is None:
                print(f"  {label:<16} nothing ranked")
                continue
            tie = f"  (+{n_tied - 1} tied)" if n_tied > 1 else ""
            print(f"  {label:<16} LG {w['layer_group']:>2} "
                  f"{str(w['layer_group_symbol'] or ''):<8} "
                  f"order {w['layer_group_order']:>3}  "
                  f"{str(w['formula'] or '-'):<14} of {n} survivors{tie}")


if __name__ == "__main__":
    main()
