"""Assemble the per-structure filter flags for a label from artifacts already on disk.

Costs nothing: every flag below is read out of a file some stage already wrote.
Nothing is recomputed, and nothing is evaluated for a structure that failed an
earlier filter -- which is the whole point of the sparse scheme (see flags.py).

  valid                                            <- valid_structures_<label>.json
                                                      (only survivors are listed,
                                                       so `valid` is exactly its keys;
                                                       constructed / comp_valid /
                                                       struct_valid are not written)
  no_close_contact / single_monolayer / geometry_ok <- prescreen_<label>.json if it
                                                      exists, else the geometry_filter
                                                      block of valid_structures
  relax_converged                                  <- mlip_energy_<label>.json
  stability_determined / stable_ehull              <- mp_hull_<label>.json
  phonon_stable                                    <- mlip_phonon_<label>.json
  stable_ehull_gamma                               <- hull AND phonon
  unique / novel / un_* / sun_*                    <- written directly by sun_metrics.py

    python build_flags.py --label <label>
"""
import argparse
import json
import os

import flags as FL
import mlip_common as M


def _load(name, label):
    p = os.path.join(M.EVAL_RUNS, f"{name}_{label}.json")
    if not os.path.exists(p):
        p = os.path.join(M.EVAL_DATA, f"{name}_{label}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    lab = args.label
    passing, seen = {}, []

    vs = _load("valid_structures", lab)
    if vs:
        idx = [r["index"] for r in vs["structures"]]
        # export writes only geometry-PASSING rows by default, so these indices
        # passed validity AND the geometry filter
        passing["valid"] = idx
        gf = vs.get("geometry_filter")
        passing["geometry_ok"] = idx if gf else []
        seen.append(f"valid_structures ({len(idx)})")

    pre = _load("prescreen", lab)
    if pre:
        passing["no_close_contact"] = [r["index"] for r in pre["results"]
                                       if r.get("no_close_contact")]
        passing["single_monolayer"] = [r["index"] for r in pre["results"]
                                       if r.get("single_monolayer_alex2d")]
        passing["geometry_ok"] = [r["index"] for r in pre["results"]
                                  if r.get("passes_prescreen_alex2d")]
        seen.append(f"prescreen ({len(pre['results'])})")

    en = _load("mlip_energy", lab)
    if en:
        passing["relax_converged"] = [r["index"] for r in en["results"]
                                      if r.get("converged") is True]
        seen.append(f"mlip_energy ({len(en['results'])})")

    hu = _load("mp_hull", lab)
    ph = _load("mlip_phonon", lab)
    if hu:
        passing["stability_determined"] = [r["index"] for r in hu["results"]
                                           if r.get("stable") is not None]
        passing["stable_ehull"] = [r["index"] for r in hu["results"]
                                   if r.get("stable") is True]
        seen.append(f"mp_hull ({len(hu['results'])})")
    if ph:
        ok = {r["index"] for r in ph["results"]
              if not r.get("error") and r.get("dynamically_stable") is True}
        passing["phonon_stable"] = sorted(ok)
        seen.append(f"mlip_phonon ({len(ph['results'])})")
        if hu:
            passing["stable_ehull_gamma"] = [r["index"] for r in hu["results"]
                                             if r.get("stable") is True
                                             and r["index"] in ok]

    if not passing:
        raise SystemExit(f"no artifacts found for label '{lab}'")
    counts = FL.update(lab, passing)
    print(f"read: {', '.join(seen)}")
    print(f"wrote {FL.path(lab)}")
    for k in FL.ORDER:
        if counts.get(k):
            print(f"   {k:<22}{counts[k]:>7}")
    print("\n(sun_* / unique / novel come from sun_metrics.py, which writes "
          "them itself; re-run it if they are absent above.)")


if __name__ == "__main__":
    main()
