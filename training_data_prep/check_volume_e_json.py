"""Validate a hand-prepared Volume E layer-group JSON before stage 2 consumes it.

The Volume E tables are copyrighted and are NOT distributed with this
repository, so `training_data/volume_e_raw.json` must be transcribed by hand
from your own copy of the book (see training_data_prep/README.md, section
"Preparing training_data/volume_e_raw.json by hand"). This script checks that a
transcription satisfies every structural assumption
`build_lg_wyckoff_tables.py` makes, so mistakes surface here with a precise
message instead of as an opaque failure (or, worse, a silently wrong table)
in stage 2.

Standard library only -- runnable before any conda env is set up:

    python training_data_prep/check_volume_e_json.py
    python training_data_prep/check_volume_e_json.py path/to/volume_e_raw.json

With torch available (the `sc2dscg` env), it additionally cross-checks the
transcription against an already-derived `training_data/lg_wyckoff_tables.pt`,
if you have one (the table is not distributed with this repository) -- the
strongest available check that a hand transcription matches the one this model
was trained with:

    python training_data_prep/check_volume_e_json.py --cross-check

Exit status 0 = usable by stage 2; 1 = at least one ERROR. WARNINGs never fail
the run: they flag data that is accepted but ignored downstream.
"""
import argparse
import json
import os
import re
import string
import sys
from fractions import Fraction

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_JSON = os.environ.get(
    "VOLUME_E_JSON", os.path.join(REPO_ROOT, "training_data", "volume_e_raw.json"))
DEFAULT_TABLE = os.path.join(REPO_ROOT, "training_data", "lg_wyckoff_tables.pt")

N_LAYER_GROUPS = 80
VARS = ("x", "y", "z")
# Layer groups admit only primitive and c-centred lattices, so at most two
# coset-representative translations.
MAX_CENTERING = 2

_TERM_RE = re.compile(r"^([+-]?)(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)?\*?([xyz])?$")


class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, where, msg):
        self.errors.append("ERROR   {}: {}".format(where, msg))

    def warn(self, where, msg):
        self.warnings.append("WARNING {}: {}".format(where, msg))


def split_terms(s):
    """'-x+1/2' -> ['-x', '+1/2'] (a sign only starts a new term at top level)."""
    s = s.replace(" ", "")
    if not s:
        return []
    terms, cur = [], ""
    for i, ch in enumerate(s):
        if ch in "+-" and i > 0 and s[i - 1] not in "*/":
            terms.append(cur)
            cur = ch
        else:
            cur += ch
    terms.append(cur)
    return terms


def parse_field(text):
    """'x+1/2' -> {'x': Fraction(1), 'const': Fraction(1,2)}. Raises ValueError."""
    out = {"x": Fraction(0), "y": Fraction(0), "z": Fraction(0), "const": Fraction(0)}
    terms = split_terms(text)
    if not terms:
        raise ValueError("empty coordinate field")
    for t in terms:
        m = _TERM_RE.match(t)
        if not m:
            raise ValueError("cannot parse term {!r}".format(t))
        sign, num, var = m.group(1), m.group(2), m.group(3)
        if num is None and var is None:
            raise ValueError("empty term in {!r}".format(text))
        coeff = Fraction(1)
        if num is not None:
            coeff = _num_to_fraction(num)
        if sign == "-":
            coeff = -coeff
        out[var if var else "const"] += coeff
    return out


def _num_to_fraction(num):
    if "/" in num:
        a, b = num.split("/")
        return Fraction(a) / Fraction(b)
    return Fraction(num)


def parse_triplet(text, where, rep):
    """'x,y,z' -> [field, field, field], or None if unparseable (reports)."""
    fields = text.split(",")
    if len(fields) != 3:
        rep.error(where, "coordinate triplet {!r} has {} comma-separated fields, expected 3"
                  .format(text, len(fields)))
        return None
    parsed = []
    for i, f in enumerate(fields):
        try:
            parsed.append(parse_field(f))
        except ValueError as e:
            rep.error(where, "coordinate triplet {!r}, field {} ({}): {}"
                      .format(text, i + 1, VARS[i], e))
            return None
    return parsed


def is_identity(triplet):
    for i, v in enumerate(VARS):
        f = triplet[i]
        if f["const"] != 0:
            return False
        for w in VARS:
            if f[w] != (1 if w == v else 0):
                return False
    return True


def check_centering(vecs, where, rep):
    if not isinstance(vecs, list) or not vecs:
        rep.error(where, "'centering_vectors' must be a non-empty list of strings")
        return 0
    for v in vecs:
        if not isinstance(v, str):
            rep.error(where, "centering vector {!r} is not a string".format(v))
            continue
        inner = v.strip()
        if not (inner.startswith("(") and inner.rstrip("+").endswith(")")):
            rep.error(where, "centering vector {!r} must look like '(0,0,0)+'".format(v))
            continue
        body = inner.rstrip("+").strip()[1:-1]
        parts = body.split(",")
        if len(parts) != 3:
            rep.error(where, "centering vector {!r} must have 3 components".format(v))
            continue
        for p in parts:
            try:
                _num_to_fraction(p.strip().lstrip("+"))
            except (ValueError, ZeroDivisionError):
                rep.error(where, "centering vector {!r}: component {!r} is not a number/fraction"
                          .format(v, p))
    if vecs and vecs[0].replace(" ", "") != "(0,0,0)+":
        rep.error(where, "the FIRST centering vector must be the identity '(0,0,0)+', got {!r}"
                  .format(vecs[0]))
    if len(vecs) > MAX_CENTERING:
        rep.warn(where, "{} centering vectors; layer groups have at most {} (p or c lattice)"
                 .format(len(vecs), MAX_CENTERING))
    if len(set(vecs)) != len(vecs):
        rep.error(where, "duplicate centering vectors")
    return len(vecs)


def check_group(lg, g, rep):
    where = "layer group {}".format(lg)
    if not isinstance(g, dict):
        rep.error(where, "value must be an object")
        return
    for key in ("hm_symbol", "centering_vectors", "rows"):
        if key not in g:
            rep.error(where, "missing required key '{}'".format(key))
    if "hm_symbol" in g and (not isinstance(g["hm_symbol"], str) or not g["hm_symbol"].strip()):
        rep.error(where, "'hm_symbol' must be a non-empty string")
    for key in sorted(set(g) - {"hm_symbol", "centering_vectors", "rows"}):
        rep.warn(where, "key '{}' is accepted but never read by build_lg_wyckoff_tables.py "
                        "-- it can be omitted".format(key))
    if "centering_vectors" not in g or "rows" not in g:
        return
    n_cent = check_centering(g["centering_vectors"], where, rep)

    rows = g["rows"]
    if not isinstance(rows, list) or not rows:
        rep.error(where, "'rows' must be a non-empty list")
        return

    general = [r for r in rows if isinstance(r, dict) and r.get("mode") == "general"]
    if len(general) != 1:
        rep.error(where, "expected exactly 1 row with \"mode\": \"general\", found {}"
                  .format(len(general)))
        return
    gen = general[0]

    letters, mults = [], []
    for idx, row in enumerate(rows):
        rwhere = "{} row {}".format(where, idx)
        if not isinstance(row, dict):
            rep.error(rwhere, "row must be an object")
            continue
        for key in ("mode", "mult", "letter", "entries"):
            if key not in row:
                rep.error(rwhere, "missing required key '{}'".format(key))
        if "site_symm" not in row:
            rep.warn(rwhere, "no 'site_symm'; it is optional (carried into the table as "
                             "site_symm_printed, which nothing reads)")
        elif not isinstance(row["site_symm"], str):
            rep.error(rwhere, "'site_symm' must be a string")
        for key in sorted(set(row) - {"mode", "mult", "letter", "site_symm", "entries"}):
            rep.warn(rwhere, "key '{}' is accepted but never read -- it can be omitted".format(key))
        if not all(k in row for k in ("mode", "mult", "letter", "entries")):
            continue
        if row["mode"] not in ("general", "special"):
            rep.error(rwhere, "'mode' must be \"general\" or \"special\", got {!r}".format(row["mode"]))
        if not isinstance(row["mult"], int) or isinstance(row["mult"], bool) or row["mult"] < 1:
            rep.error(rwhere, "'mult' must be a positive integer, got {!r}".format(row["mult"]))
            continue
        if not isinstance(row["letter"], str) or len(row["letter"]) != 1 \
                or row["letter"] not in string.ascii_lowercase:
            rep.error(rwhere, "'letter' must be one lowercase letter a-z, got {!r}".format(row["letter"]))
        rwhere = "{} (letter {}, mult {})".format(where, row.get("letter"), row["mult"])
        letters.append(row["letter"])
        mults.append(row["mult"])

        entries = row["entries"]
        if not isinstance(entries, list) or not entries or not all(isinstance(e, str) for e in entries):
            rep.error(rwhere, "'entries' must be a non-empty list of strings")
            continue
        if row["mode"] == "general":
            parsed = [parse_triplet(e, rwhere, rep) for e in entries]
            if parsed and parsed[0] is not None and not is_identity(parsed[0]):
                rep.error(rwhere, "the FIRST entry of the general position must be the identity "
                                  "'x,y,z' (as printed in Volume E), got {!r}".format(entries[0]))
            norm = [e.replace(" ", "") for e in entries]
            if len(set(norm)) != len(norm):
                rep.error(rwhere, "duplicate coordinate triplets in the general position")
            if n_cent and len(entries) * n_cent != row["mult"]:
                rep.error(rwhere, "general position: len(entries) x len(centering_vectors) = "
                                  "{} x {} = {}, but 'mult' is {}. Transcribe only the coset "
                                  "representatives printed after the '(0,0,0)+ (1/2,1/2,0)+' "
                                  "header, not the centred copies."
                          .format(len(entries), n_cent, len(entries) * n_cent, row["mult"]))
        else:
            parse_triplet(entries[0], rwhere, rep)
            if len(entries) > 1:
                rep.warn(rwhere, "{} coordinate triplets given; stage 2 reads only the FIRST one "
                                 "for a special position (the rest are regenerated from the group "
                                 "operations) -- they can be omitted".format(len(entries)))

    if "mult" in gen and isinstance(gen.get("mult"), int) and mults:
        gmult = gen["mult"]
        if max(mults) != gmult:
            rep.error(where, "the general position must have the LARGEST multiplicity "
                             "({} here), but a special position has {}".format(gmult, max(mults)))
        for row in rows:
            if isinstance(row, dict) and row.get("mode") == "special" \
                    and isinstance(row.get("mult"), int) and row["mult"] > 0:
                if gmult % row["mult"] != 0:
                    rep.error("{} (letter {})".format(where, row.get("letter")),
                              "multiplicity {} does not divide the general multiplicity {} "
                              "(orbit-stabilizer theorem)".format(row["mult"], gmult))
    if len(set(letters)) != len(letters):
        rep.error(where, "duplicate Wyckoff letters: {}".format(
            sorted({l for l in letters if letters.count(l) > 1})))
    elif letters and sorted(letters) != list(string.ascii_lowercase[:len(letters)]):
        rep.warn(where, "Wyckoff letters {} are not the consecutive run a..{}"
                 .format(sorted(letters), string.ascii_lowercase[len(letters) - 1]))
    if letters and letters != sorted(letters, reverse=True):
        rep.warn(where, "rows are not in Volume E's printed order (general position first, then "
                        "decreasing multiplicity down to letter 'a'). This is accepted; it only "
                        "affects tie-breaking in the closest-Wyckoff-position search.")


def symbol_key(s):
    """A printed symbol for comparison: spaces ignored, and a bar typed as the macron
    (U+00AF, '¯4') or as a hyphen ('-4') counts the same."""
    return "".join(str(s or "").split()).replace("¯", "-")


def cross_check(data, table_path, rep):
    try:
        import torch
    except ImportError:
        print("[cross-check skipped: torch is not available in this interpreter; "
              "run with the `sc2dscg` env python to enable it]")
        return
    if not os.path.exists(table_path):
        print("[cross-check skipped: {} not found]".format(table_path))
        return
    table = torch.load(table_path, weights_only=False)
    results = data["results"]
    for lg_str, g in sorted(results.items(), key=lambda kv: int(kv[0])):
        lg = int(lg_str)
        ref = table.get(lg)
        where = "layer group {} [cross-check]".format(lg)
        if ref is None:
            rep.warn(where, "not present in the reference table")
            continue
        if symbol_key(g.get("hm_symbol")) != symbol_key(ref["hm_symbol"]):
            rep.error(where, "hm_symbol {!r} != reference {!r}"
                      .format(g.get("hm_symbol"), ref["hm_symbol"]))
        gen = next((r for r in g.get("rows", []) if r.get("mode") == "general"), None)
        if gen is not None and gen.get("mult") != ref["general_mult"]:
            rep.error(where, "general multiplicity {} != reference {}"
                      .format(gen.get("mult"), ref["general_mult"]))
        got = [(r.get("letter"), r.get("mult")) for r in g.get("rows", [])]
        want = [(p["letter"], p["mult"]) for p in ref["positions"]]
        if sorted(got) != sorted(want):
            rep.error(where, "(letter, mult) set {} != reference {}"
                      .format(sorted(got), sorted(want)))
    print("[cross-checked {} layer groups against {}]".format(len(results), os.path.basename(table_path)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=DEFAULT_JSON,
                    help="JSON to validate (default: $VOLUME_E_JSON or training_data/volume_e_raw.json)")
    ap.add_argument("--cross-check", action="store_true",
                    help="also compare against training_data/lg_wyckoff_tables.pt (needs torch)")
    ap.add_argument("--table", default=DEFAULT_TABLE, help="reference table for --cross-check")
    args = ap.parse_args(argv)

    if not os.path.exists(args.path):
        print("ERROR: {} does not exist.\nTranscribe it by hand from International Tables for "
              "Crystallography, Volume E, 2nd edition (Wiley, 2010) -- see "
              "training_data_prep/README.md.".format(args.path))
        return 1
    try:
        with open(args.path) as f:
            data = json.load(f)
    except ValueError as e:
        print("ERROR: {} is not valid JSON: {}".format(args.path, e))
        return 1

    rep = Report()
    if not isinstance(data, dict) or "results" not in data:
        print("ERROR: top level must be an object with a 'results' key.")
        return 1
    for key in sorted(set(data) - {"results"}):
        rep.warn("top level", "key '{}' is accepted but never read -- it can be omitted".format(key))

    results = data["results"]
    if not isinstance(results, dict):
        print("ERROR: 'results' must be an object keyed by layer-group number.")
        return 1

    nums = []
    for k in results:
        if not isinstance(k, str) or not k.isdigit():
            rep.error("top level", "'results' key {!r} must be a decimal string, e.g. \"17\"".format(k))
            continue
        nums.append(int(k))
    missing = [n for n in range(1, N_LAYER_GROUPS + 1) if n not in nums]
    extra = sorted(n for n in nums if not 1 <= n <= N_LAYER_GROUPS)
    if missing:
        rep.error("top level", "missing layer group(s) {} -- all {} must be present, numbered as "
                               "in Volume E".format(missing, N_LAYER_GROUPS))
    if extra:
        rep.error("top level", "layer-group number(s) {} are outside 1..{}".format(extra, N_LAYER_GROUPS))

    for lg_str, g in sorted(results.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
        check_group(lg_str, g, rep)

    if args.cross_check:
        cross_check(data, args.table, rep)

    for w in rep.warnings:
        print(w)
    for e in rep.errors:
        print(e)
    print("\n{}: {} layer groups, {} errors, {} warnings".format(
        os.path.relpath(args.path, REPO_ROOT), len(results), len(rep.errors), len(rep.warnings)))
    if rep.errors:
        print("NOT usable by build_lg_wyckoff_tables.py -- fix the errors above.")
        return 1
    print("OK -- usable by build_lg_wyckoff_tables.py (stage 2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
