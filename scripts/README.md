# `scripts/` — generation, checkpoint choice and utilities

Two generators, the checkpoint-choice scripts, and helpers for inspecting
generated sets. Everything downstream (screening, stability, DFT) lives in
[`../eval/`](../eval/README.md) and [`dft/`](dft/FILTERING.md).

| script | what it does |
|---|---|
| `constrained_generation.py` | **motif inpainting** — pins a motif's atoms and generates the rest (SCIGEN-style RePaint) |
| `generation.py` | unconstrained generation, no motif |
| `unconstrained_10k_sun.sh` | **the unconstrained S.U.N. rate, end to end** — submits 10,000 samples (4 × 2500) and chains `eval/prescreen.sh` behind them with `--dependency=afterok`; one command, two jobs |
| `generate_unconstrained_10k.sbatch` | stage 1 of the above, on its own |
| `submit_screening.sh` | screening of a generated set with its GPU and CPU stages as separate SLURM jobs ([`../eval/README.md`](../eval/README.md)) |
| `train.sbatch` | the training recipe as a SLURM job; resumable, so long runs can be chained or requeued ([README, Training](../README.md#training)) |
| `select_checkpoint.py` | candidate checkpoint of a training window, by validation loss and train/validation gap |
| `evaluate_checkpoint.sh` | one candidate end to end: 10k generation + screening |
| `checkpoint_campaign.sbatch` | the whole checkpoint choice unattended (windows → choice → full 10k screening) |
| `checkpoint_report.py` | rate table comparing evaluated checkpoints (read-only) |
| `constrained_campaign.sbatch` | **the constrained campaign** — `--per_lg` structures for every usable layer group of each motif (plus the motif-occurrence control samples), run by GPU workers (`constrained_worker.sh`), merged into `runs/eval_gen_<PREFIX>_<motif>.pt` with the per-group count checked; restartable |
| `merge_gen_pt.py` | concatenates `eval_gen_*.pt` shards (array tasks, campaign chunks) into one file |
| `convert_gen_to_cif.py` | writes one `.cif` per crystal of `eval_gen_<label>.pt`, with `_layer_group_number` / `_layer_group_symbol` tags |
| `validate_gen_2d.py` | quick check of a small `eval_gen_*.pt`: `Crystal` validity (`Crystal.valid`, not the validity `eval/` reports, `eval/common.py::validity`) and the per-layer-group lattice constraints |
| `check_monolayer.py` | `Crystal` validity (`Crystal.valid`) and single-monolayer rate of an existing `eval_gen_*.pt`, without regenerating |
| `compute_metrics.py` | inherited metrics module: the `Crystal` validity/dimensionality class used by the scripts above, plus a CLI for reconstruction/generation metrics |
| `eval_utils.py` | shared helpers: crystal lists from tensors, validity checks, config/model loading |
| `find_monolayer_k.py` | derives the bond-scale `k` of the single-monolayer check from training structures (`runs/monolayer_k_training.json`) |
| `build_full_train_wp_ranges.py` | builds `training_data/wp_free_param_ranges_full_train.pt`, the per-(layer group, Wyckoff position) free-z ranges the sampler loads, from the cached training labels |
| `smoke_test_standalone.sbatch` | end-to-end smoke test of a fresh clone, after the files in [Files you must supply](../README.md#files-you-must-supply) are in place (checkpoint, `lg_wyckoff_tables.pt`, the CSVs and `_ori.pt` caches): tiny unconstrained and constrained runs, the post-hoc filters and the metrics |
| `dft/` | DFT inputs, the DFT workflow, collection ([`dft/FILTERING.md`](dft/FILTERING.md)); band structures in [`dft/bands/`](dft/bands/README.md) |

The checkpoint scripts are described together in the main README, [Choosing a
checkpoint](../README.md#choosing-a-checkpoint).

Submit with `../submit.sh` (partition and time limit come from `site.env`), or
run directly under the `sc2dscg` env from the repository root:

```bash
conda activate sc2dscg
R=/path/to/repo; cd $R
export PROJECT_ROOT=$R HYDRA_JOBS=$R/runs WANDB_MODE=offline

python scripts/constrained_generation.py \
    --model_path checkpoints/sc2dscg_ep329 \
    --motifs kagome --per_lg 1000 --lg_weighting uniform \
    --bond_source data --batch_size 100 \
    --out_dir runs --label my_run
# -> runs/eval_gen_kagome.pt   (named by MOTIF, not by --label)
```

At campaign scale (10,000 per usable layer group, all motifs) use
`constrained_campaign.sbatch`, which splits the work into chunks, runs them on as
many GPU jobs as you allow and merges them; the command is in the main README,
[Reproducing the results](../README.md#reproducing-the-results), step 6.

## Motif inpainting: the flags, and what they control

### Sample count — pick exactly one

| flag | meaning |
|---|---|
| `--per_lg N` | **N structures for every usable layer group** (compatible with the motif and with room for a free atom; see the README's [Naming](../README.md#naming)). The usable set is discovered internally, so no layer-group list is ever written by hand. **Requires `--lg_weighting uniform`.** Prints `per_lg=N x M usable LGs = N*M crystals; per-group counts [N] (EXACT)`. |
| `--num_crystals T` | T crystals *total*, split across the usable groups. |

**Prefer `--per_lg`.** Under `--num_crystals` the split is round-robin per batch,
so a total that is not a multiple of the group count leaves groups unevenly
filled, and a hand-written group list can silently miss a usable group.
`--per_lg` makes both impossible.

`--per_lg` is refused under `--lg_weighting train`, where groups are drawn
multinomially and a per-group count cannot be guaranteed.

### Layer-group allocation

| `--lg_weighting` | behaviour |
|---|---|
| `uniform` | exact equal counts per usable group, allocated deterministically (`lgs[index % n]`). **Use this**, and required by `--per_lg`. |
| `train` (default) | groups drawn in proportion to Alex2D training frequency. These motifs' compatible groups are mostly rare, so this concentrates most samples in one group and leaves several with very few — too few to rank on stability. |

### Bond lengths

| `--bond_source` | behaviour |
|---|---|
| `data` (default) | each crystal draws its own nearest-neighbour distance from a **KDE fitted to Alex2D's own distribution** for the motif's species pair (`../bond_kde.py`). Bond lengths therefore vary crystal to crystal, and the template's hardcoded `d_nn` is ignored. |
| `literature` | the template's fixed `d_nn`/`dnn_std`, identical in every crystal. |

The KDE is mined by radial cutoff (`bond_kde.NN_CUTOFF = 6.0` Å), **not**
by CrystalNN, so it models closest A–B separations rather than bonds proper.

### The rest

| flag | note |
|---|---|
| `--motifs A B` | one or more registry keys (`TEMPLATES` in `../motif_constraints.py`). One `.pt` per motif. |
| `--model_path` | checkpoint dir (`checkpoints/sc2dscg_ep329`); the `.ckpt` inside is auto-discovered. |
| `--lg_info_path` | layer-group statistics (default `training_data/alex_2d_all80/sg_info.pt`, the model's own). |
| `--ckpt_path` | pin one specific `.ckpt` instead. |
| `--batch_size` | Does not affect results, only speed/memory: larger batches are faster while GPU memory allows. |
| `--out_dir` | where `eval_gen_<motif>.pt` and CIFs land. Defaults to `$PROJECT_ROOT/runs` (gitignored), never the checkpoint directory. **Give each parallel run its own dir** — the filename depends on the motif, not the label, so concurrent runs of one motif overwrite each other. |
| `--label` | tags CIF subdirectory and metadata; does **not** rename the `.pt`. |
| `--timesteps` | shorten the reverse loop for a smoke test only. |
| `--clamp_lattice` | ablation; substitutes the clean lattice each step instead of renoising. Off-distribution under `use_ks`. Leave off. |

Throughput depends on the GPU and the batch size, plus a fixed model-load time
per process; time one chunk before sizing a campaign.

## Unconstrained generation

`generation.py` samples with **no motif**. The end-to-end path, generation
through S.U.N. rate, is one command:

```bash
./scripts/unconstrained_10k_sun.sh      # -> eval/runs/sun_metrics_unconstrained_10k.json
```

It submits two chained SLURM jobs (10,000 samples as 4 × 2500, then
`eval/prescreen.sh`). To generate only, without screening:

```bash
python scripts/generation.py \
    --model_path checkpoints/sc2dscg_ep329 --dataset alex_2d \
    --num_batches_to_samples 10 --batch_size 250 \
    --out_dir runs/my_run --label my_run
# -> runs/my_run/eval_gen_my_run.pt
```

### How the layer group is chosen

**From the training distribution, not uniformly** — this is the default and
needs no flag. `SampleDataset` loads the empirical per-layer-group frequencies
from the `sg_info_path` of the checkpoint's `hparams.yaml`
(`training_data/alex_2d_all80/sg_info.pt`) and draws

```python
spacegroup = np.random.choice(self.n_groups, p=self.sg_dist) + 1   # n_groups = 80
num_atom   = np.random.choice(..., p=self.sg_num_atoms[spacegroup])
```

so the atom count is also drawn from that layer group's own training
distribution. The table covers only the 67 eligible groups — layer groups 1-2 and
8-18 are excluded (`conf/data/alex_2d.yaml` `exclude_layer_groups`) — a group
with no training structures (LG 60 and 76) has zero probability, and a handful of common groups
dominate the prior. Reproducing the training layer-group histogram is the
intended behaviour (SLayerGen Fig. 1).

Pass `--restrict_spacegroups 65 66 67` to sample only from a subset; the
training probabilities are renormalised over it rather than made uniform.

### Screening conventions this uses

Stability is measured on **every** valid structure — no `--limit` — exactly as
for the constrained sets, so the numbers are comparable. Validity is over all
10,000; uniqueness and novelty are over the screened set (valid + geometry
filter), as for every label. Phonons are gated on E_hull (`GATE_PHONONS=1`) by
default in `unconstrained_10k_sun.sh`, `submit_screening.sh` and the full
screening of `checkpoint_campaign.sbatch`; `evaluate_checkpoint.sh` defaults to
`GATE_PHONONS=0` (relaxation and phonons in one GPU job). Gating changes no
reported number and skips work that cannot change any result. `STAB_LIMIT=1000` gives SLayerGen's capped protocol.

## Adding a new motif

Two files must change; everything after that is generic.

### 1. Define and register the template — `../motif_constraints.py`

Add a template dict, then one line in the `TEMPLATES` registry. Copy the
closest existing template; `kagome_template` is the simplest worked example (one
orbit, three sites):

```python
kagome_template = {
    "name": "kagome lattice",              # display name, used in reports
    "target_sites": [...],                 # fractional coords of the pinned atoms
    "target_species": ["V", "V", "V"],     # one per site
    "allowed_reps": None,                  # informational; not read by the code
    "allowed_crystal_systems": ["trigonal", "hexagonal"],
    "required_cn": [3],                    # out-of-plane C_n the motif needs
    "max_num_representatives": 3,
    "lattice_constraint": {
        "mode": "fixed_metric", "k_method": "tag",   # informational
        "crystal_system": "hexagonal",               # informational
        "d_nn": 2.5, "dnn_std": 0.05,      # ignored under --bond_source data
        "a_scale": 2, "b_scale": 2,
        "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 120.0,
        "c": 20.0,                         # not used for generation (c = c_fixed)
    },
}
```

Then in `TEMPLATES`:
```python
TEMPLATES = {
    ...
    "my_motif": my_motif_template,   # <-- add here
}
```

`allowed_crystal_systems` matters more than it looks: it is applied **before**
the `required_cn` test, and is what keeps mirror-only layer groups out of a
C₂ request.

### 2. Declare the motif's target rotation — `REQUIRED_CN` in `../eval/dft_cn_filter.py`

```python
REQUIRED_CN = {
    ...
    "my_motif": [3],     # or [4], [2, 4], or None for "no rotation to preserve"
}
```

This drives the post-DFT filter that **drops** structures which lost the motif's
defining rotation. Miss it and that stage stops with "unknown motif". If the
DFT job tag differs from the motif key (as `lieb_au` for `lieb_tetra_au`), add
the tag as a key too: the post-DFT chain passes the tag as `--motif`. The test requires a
*proper* rotation (`det(R) = +1`): a vertical mirror also fixes the z axis and
has order 2, but it is not a C₂.

### 3. Check the usable layer groups before spending GPU time

```bash
python -c "
import torch, sys; sys.path.insert(0,'.')
import importlib.util as u
s=u.spec_from_file_location('cg','scripts/constrained_generation.py')
cg=u.module_from_spec(s); s.loader.exec_module(cg)
a,b,c = torch.load('training_data/alex_2d_all80/sg_info.pt')
ds = cg.ConstrainedSampleDataset('my_motif', None, a, b, c,
                                 lg_weighting='uniform', per_lg=100)
print(ds.lgs, len(ds))"
```

Read the group list from **this**, never from a previous run's surviving
structures — a group that produced no survivors is invisible in those artifacts.

### 4. Generate, then hand off

```bash
python scripts/constrained_generation.py --model_path checkpoints/sc2dscg_ep329 \
    --motifs my_motif --per_lg 1000 --lg_weighting uniform \
    --bond_source data --batch_size 100 --out_dir runs --label my_motif_1k
```

Then run the whole prescreen in one command:

```bash
./eval/prescreen.sh --gen_pt runs/eval_gen_my_motif.pt --label my_motif_1k --motif my_motif
```

See [`../eval/README.md`](../eval/README.md) for what each stage decides, then
[`dft/FILTERING.md`](dft/FILTERING.md) for DFT. For a full campaign, run the motif
through `constrained_campaign.sbatch` (`MOTIFS=my_motif`) and screen the result
with `LABEL=<PREFIX>_my_motif OUT_DIR=runs scripts/submit_screening.sh`.
