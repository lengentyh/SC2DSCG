"""Merge mlip_energy_/mlip_phonon_ shard JSONs into one file for a label.

mlip_relax_energy.py and mlip_phonon.py both support --offset/--limit/--out_label
so a large label can be sharded across GPUs; this reassembles the shards.
Concatenates the "results" lists, keeps the first shard's top-level
metadata (identical across shards by construction: same model, tolerances and
label), and sorts by index so downstream consumers see the same ordering a
single unsharded run would have produced.

    python merge_mlip_shards.py --kind energy --label <label> \
        --shards eval/runs/mlip_energy_<label>_s0.json eval/runs/mlip_energy_<label>_s1.json
"""
import argparse
import json
import os

import mlip_common as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["energy", "phonon"])
    ap.add_argument("--label", required=True, help="output label")
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--allow_missing", action="store_true",
                    help="skip shards that do not exist instead of failing")
    args = ap.parse_args()

    payloads, used = [], []
    for p in args.shards:
        if not os.path.exists(p):
            if args.allow_missing:
                print(f"  MISSING (skipped): {p}")
                continue
            raise SystemExit(f"missing shard: {p}")
        payloads.append(json.load(open(p)))
        used.append(p)
    if not payloads:
        raise SystemExit("no shards to merge")

    merged = dict(payloads[0])
    merged["label"] = args.label
    results, seen = [], set()
    for pay in payloads:
        for r in pay["results"]:
            i = r.get("index")
            if i in seen:          # a retried shard can overlap; first wins
                continue
            seen.add(i)
            results.append(r)
    results.sort(key=lambda r: (r.get("index") is None, r.get("index")))
    merged["results"] = results
    merged["merged_from"] = used
    merged["n_shards"] = len(used)

    out = os.path.join(M.EVAL_RUNS, f"mlip_{args.kind}_{args.label}.json")
    with open(out, "w") as f:
        json.dump(merged, f)
    print(f"Wrote {out}: {len(results)} results from {len(used)} shards")


if __name__ == "__main__":
    main()
