"""Build the cached training arrays (<split>_ori.pt) and the tables derived from
them (sg_info.pt, train_*_marginals*.pt) from the Alex2D split CSVs.

    python training_data_prep/build_alex2d_cache.py --out_dir training_data/alex_2d_all80
    sbatch: ./submit.sh training_data_prep/build_alex2d_cache.sbatch

Options (niggli, primitive, graph_method, tolerance, use_layer_group,
exclude_layer_groups, prop) are read from conf/data/alex_2d.yaml, so the caches
match what CrystDataset would build itself. Each structure is described in the
frame of the Volume-E Wyckoff table (sc2dscg/common/lg_frame.py) and its lattice
k is computed from S = 1/2 log(L L^T) (data_utils.lattice_to_ks). The caches
keep every layer group; the tables leave out exclude_layer_groups, as the
dataset does. Structures that cannot be expressed in the table frame are skipped
and listed with the reason in <split>_skipped.json.
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("PROJECT_ROOT", ROOT)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from sc2dscg.common.data_utils import (  # noqa: E402
    build_crystal, get_scaler_from_data_list, preprocess, save_site_symm_and_atom_type_marginals)


def build_split(split, cfg, csv_dir, out_dir, workers, limit):
    csv = os.path.join(csv_dir, f"{split}.csv")
    link = os.path.join(out_dir, f"{split}.csv")   # CrystDataset reads <root>/<split>.csv
    if not os.path.exists(link):
        os.symlink(os.path.relpath(os.path.realpath(csv), os.path.realpath(out_dir)), link)
    records = preprocess(csv, workers, niggli=cfg.niggli, primitive=cfg.primitive,
                         graph_method=cfg.graph_method, prop_list=[cfg.prop],
                         use_space_group=cfg.use_space_group, tol=cfg.tolerance,
                         num_repr=cfg.number_representatives, lim=limit,
                         use_layer_group=cfg.use_layer_group)
    torch.save(records, os.path.join(out_dir, f"{split}_ori.pt"))

    # Reasons for the skipped rows (few): rerun the symmetry step on them.
    from sc2dscg.common.lg_frame import table_layergroup_symmetry_info
    df = pd.read_csv(csv)
    if limit:
        df = df[:limit]
    built = {r["mp_id"] for r in records}
    skipped = []
    for _, row in df[~df["material_id"].isin(built)].iterrows():
        try:
            table_layergroup_symmetry_info(build_crystal(row["cif"], niggli=cfg.niggli, primitive=cfg.primitive),
                                           symprec=cfg.tolerance)
            err = "failed after the symmetry step"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        skipped.append({"mp_id": row["material_id"], "error": err})
    with open(os.path.join(out_dir, f"{split}_skipped.json"), "w") as f:
        json.dump(skipped, f, indent=1)
    print(f"{split}: {len(records)} built, {len(skipped)} skipped -> {out_dir}", flush=True)


def build_tables(cfg, csv_dir, out_dir, marginals_all_groups=False):
    """sg_info.pt and the train marginals, from the train cache minus the excluded groups.
    marginals_all_groups: the marginals from every group (a model trained on all 80 groups);
    sg_info.pt (the generation prior) always leaves out the excluded groups."""
    from sc2dscg.pl_data.dataset import CrystDataset
    from scripts.generation import SampleDataset

    ds = CrystDataset(name="train", path=os.path.join(csv_dir, "train.csv"), prop=cfg.prop,
                      niggli=cfg.niggli, primitive=cfg.primitive, graph_method=cfg.graph_method,
                      preprocess_workers=1, lattice_scale_method=cfg.lattice_scale_method,
                      save_path=os.path.join(out_dir, "train_ori.pt"), tolerance=cfg.tolerance,
                      use_space_group=cfg.use_space_group, use_pos_index=cfg.use_pos_index,
                      number_representatives=cfg.number_representatives,
                      use_random_representatives=cfg.use_random_representatives,
                      use_asym_unit=cfg.use_asym_unit, use_layer_group=cfg.use_layer_group,
                      exclude_layer_groups=[] if marginals_all_groups else list(cfg.exclude_layer_groups))
    ds.lattice_scaler = get_scaler_from_data_list(ds.cached_data, key="scaled_lattice")
    ds.scaler = get_scaler_from_data_list(ds.cached_data, key=cfg.prop)
    save_site_symm_and_atom_type_marginals(os.path.join(out_dir, "train_atom_types_marginals.pt"),
                                           os.path.join(out_dir, "train_site_symm_marginals_per_sg.pt"), ds)
    sg_info = os.path.join(out_dir, "sg_info.pt")
    if os.path.exists(sg_info):
        os.remove(sg_info)   # SampleDataset loads an existing file instead of recomputing
    SampleDataset("alex2d", 1, train_ori_path=os.path.join(out_dir, "train_ori.pt"), sg_info_path=sg_info,
                  n_groups=80, exclude_groups=list(cfg.exclude_layer_groups))
    print(f"tables: marginals from {len(ds)} train structures "
          f"({'all groups' if marginals_all_groups else 'allowed groups'}); generation prior over "
          f"{80 - len(cfg.exclude_layer_groups)} allowed groups -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--csv_dir", default=os.path.join(ROOT, "training_data", "alex_2d"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "training_data", "alex_2d_all80"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--limit", type=int, default=0, help="first N rows of each split only (smoke tests)")
    ap.add_argument("--no_tables", action="store_true", help="caches only")
    ap.add_argument("--tables_only", action="store_true", help="tables from existing caches in --out_dir")
    ap.add_argument("--marginals_all_groups", action="store_true",
                    help="marginals from all groups (training on all 80); the generation prior stays restricted")
    args = ap.parse_args()

    cfg = OmegaConf.load(os.path.join(ROOT, "conf", "data", "alex_2d.yaml"))
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.tables_only:
        for split in args.splits:
            build_split(split, cfg, args.csv_dir, args.out_dir, args.workers, args.limit)
    if args.tables_only or (not args.no_tables and "train" in args.splits):
        build_tables(cfg, args.csv_dir, args.out_dir, args.marginals_all_groups)


if __name__ == "__main__":
    main()
