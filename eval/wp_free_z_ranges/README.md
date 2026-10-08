# Free-z range tables: subsample vs full training set

The sampler clamps each free Wyckoff z-parameter to the range real training
structures occupy (`LGWyckoffPosition.closest_point`,
`sc2dscg/common/lg_wyckoff.py`). Two range tables exist:

| file | made by | structures | labels | loaded |
|---|---|---|---|---|
| `training_data/wp_free_param_ranges.pt` | `training_data_prep/compute_wp_free_param_ranges.py` | a subsample | re-derived with spglib | no |
| `training_data/wp_free_param_ranges_full_train.pt` | `scripts/build_full_train_wp_ranges.py` | all training rows | cached | **yes** |

The loaded table skips entries with no statistics (n = 0), which leaves those
positions unclamped. `compare_wp_free_z_ranges.py` measures how far the two tables, and
the clamp bounds the sampler would build from each, differ. It writes its report
to `results.md` next to the script (not tracked: it is run output).

```bash
python eval/wp_free_z_ranges/compare_wp_free_z_ranges.py   # CPU, seconds
```
