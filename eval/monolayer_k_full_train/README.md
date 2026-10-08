# Single-monolayer k: calibration on the training set

**k = 2.342** (`eval/common.py::MONOLAYER_K`), from the full training set of
`training_data/alex_2d` (the 67-group re-split: layer groups 1-2 and 8-18
excluded), with the recipe below; the run is recorded in
`results_rebuilt_split.json`.

The single-monolayer test (`eval/common.py::single_monolayer`, stage 1d) uses
the Larsen et al. bond-graph dimensionality check at a bond-scale
`k`. `scripts/find_monolayer_k.py` derives k from a sample of training rows: for
each row it finds `k_min`, the smallest k at which the whole structure is one 2D
component, then takes `k = round(p99(k_min) x 1.05, 3)`. It writes
`runs/monolayer_k_training.json`. A 2,000-row sample is only an estimate;
`MONOLAYER_K` above is the full-training-set value the screening uses.

`full_train_monolayer_k.py` applies the same recipe to every training row,
reusing `find_monolayer_k.py`'s functions unchanged, and writes `results.json`
(or `--out`).

```bash
# reproduces MONOLAYER_K = 2.342 (CPU node)
python eval/monolayer_k_full_train/full_train_monolayer_k.py --workers 16 \
    --train_pt training_data/alex_2d/train_ori.pt
```

Without `--train_pt` it calibrates on `training_data/alex_2d_all80/train_ori.pt`.
The tracked `results_rebuilt_split.json` is this command's output (22,210 rows),
saved under that name with `--out eval/monolayer_k_full_train/results_rebuilt_split.json`.

`seed0_2000_subset_recomputed` is a seed-0 2,000-row draw from the `--train_pt`
rows. It is not `find_monolayer_k.py`'s sample unless both read the same
training cache.
