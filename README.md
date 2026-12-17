# 2D-S²CG: Structure- and Symmetry-Constrained Crystal Generation

This repository contains the implementation of 2D-S²CG, originally developed under the name SC2DSCG, and accompanies the paper "2D-S²CG: Structure- and Symmetry-Constrained Crystal Generation for Quantum Materials Design" ([arXiv:2612.26931](https://arxiv.org/abs/2612.26931)).

If you use the code, model, or data, please cite the paper.

Layer-group-equivariant diffusion for 2D (diperiodic) crystals, with
SCIGEN-style **motif inpainting** and a full screening/stability suite.

All **code**, configs and small derived tables live in this directory, and no
script reads a path outside it — everything is addressed relative to the
repository root or through `site.env` (the only exceptions are your conda
install, found through `CONDA_SH`, and pymatgen's own `~/.config/.pmgrc.yaml`,
read for the Materials Project key when `MP_API_KEY` is unset). What the
repository does **not** carry is the bulk data: the model weights, the
Alexandria-2D split and the layer-group Wyckoff table are withheld for size or copyright, so a fresh clone
needs the one-time setup in [Files you must supply](#files-you-must-supply)
before anything will import. The weights, the training data and the generated
structures are archived on [Figshare](https://doi.org/10.6084/m9.figshare.35344378) (see
[Data availability](#data-availability-figshare)). Three things also reach the network: the Materials
Project API for reference hull energies (needs `MP_API_KEY`), a one-off
download of the Orb-v3 weights on first use, and W&B, when a training run logs
online and `scripts/select_checkpoint.py` reads that record back.

**Architecture:** k-representation joint lattice diffusion (`use_ks=True`) — the
lattice is diffused *jointly* with atom types, coordinates and Wyckoff site
symmetry under one shared timestep, in a 6-component logarithmic `k`
parameterization. Derivation of the lattice constraints and implementation
details in [`K_REPRESENTATION_JOINT_DIFFUSION.md`](K_REPRESENTATION_JOINT_DIFFUSION.md).

**Checkpoint:** `checkpoints/sc2dscg_ep329/` — epoch 329 of a 2,000-epoch run
trained on all 80 layer groups (one GPU, batch 256); generation and every
metric use the 67 eligible groups, all but 1-2 and 8-18 (see
[Where the numbers live](#where-the-numbers-live)). How it was chosen:
[Choosing a checkpoint](#choosing-a-checkpoint).

---

## Where to look

| I want to… | go to |
|---|---|
| reproduce every result, step by step | [Reproducing the results](#reproducing-the-results) below |
| generate structures, understand the flags, **add a new motif** | [`scripts/README.md`](scripts/README.md) |
| **screen and score them — one command** | `./eval/prescreen.sh --help`, docs in [`eval/README.md`](eval/README.md) |
| run DFT and the post-DFT filters | [`scripts/dft/FILTERING.md`](scripts/dft/FILTERING.md) |
| band structures of DFT-relaxed candidates | [`scripts/dft/bands/README.md`](scripts/dft/bands/README.md) |
| motif occurrence in training data and unconstrained output | [`eval/motif_presence/README.md`](eval/motif_presence/README.md) |
| rebuild, check or re-split the training data | [`training_data_prep/README.md`](training_data_prep/README.md) |
| retrain the model | [Training](#training) below |
| choose the checkpoint of a new run and compare checkpoints | [Choosing a checkpoint](#choosing-a-checkpoint) below |
| **anything specific to my machine** | `SITE_LOCAL.md` (untracked — copy `SITE_LOCAL.template.md`) |

```
SC2DSCG/
├── sc2dscg/                 model package (diffusion, data utils, layer-group symmetry)
├── conf/                   Hydra configs
├── motif_constraints.py    motif template library + registry  <-- add motifs here
├── bond_kde.py             data-driven per-crystal NN distance
├── scripts/                generation + inpainting  (scripts/dft/ = DFT stage)
├── eval/                   screening, stability, metrics, post-DFT filters, figures
├── training_data_prep/     builds, checks and re-splits the training data and tables
├── training_data/          small tracked tables (*.json, wp_free_param_ranges*.pt)
├── training_data/alex_2d_all80/     training data (all 80 layer groups) + symmetry tables
├── training_data/alex_2d/           the 67-group re-split (used for the monolayer calibration)
├── checkpoints/sc2dscg_ep329/       the model
├── tools/                  optional pre-commit safety check for contributors
└── runs/                   all output (gitignored)
```

## Setup

Two environments, because the model stack pins `torch==2.1.0` while Orb-v3 needs
`torch>=2.6`. You never need both at once.

```bash
conda env create -f environment.yml        # -> sc2dscg       (generation, screening, metrics, figures)
conda env create -f environment_mlip.yml   # -> sc2dscg-mlip  (relax + phonons, MP hull, post-DFT filters)
```

The DFT stage (`scripts/dft/`, including the band structures) runs in a third
environment with atomate2, custodian and jobflow: `conda env create -f
environment_dft.yml`; see [`scripts/dft/FILTERING.md`](scripts/dft/FILTERING.md).

If your site already has equivalent environments under other names, set them in
`site.env` (`ENV_MAIN`, `ENV_MLIP`, `ENV_DFT`) rather than editing the docs.

`environment.yml` targets CUDA 11.8; drop `pytorch-cuda=11.8` and the `nvidia`
channel for CPU-only. Pinned versions: Python 3.9, PyTorch 2.1.0, torch-geometric
2.5.2, pytorch-lightning 2.0.3, hydra/omegaconf 1.3.2/2.3.0, pymatgen 2024.4.13,
pyxtal 0.6.7, spglib 2.4.0, smact 2.5.5, ase 3.22.1. The MLIP env is Python 3.11,
torch 2.6.0, ase 3.29.0, pymatgen 2026.5.4, phonopy 4.4.0, orb-models 0.5.5
(pulls ~100 MB of Orb-v3 weights from HuggingFace on first use).

### Files you must supply

The large files are not tracked (see `.gitignore`). Four come from the [Figshare
record](https://doi.org/10.6084/m9.figshare.35344378) (see [Data availability](#data-availability-figshare)):
the model weights and the three split CSVs. Everything else in this table is
built from them with one command each:

| file | size | needed by | how to get it |
|---|---|---|---|
| `checkpoints/sc2dscg_ep329/periodic-epoch=329-step=38940.ckpt` | 120 MB | generation | Figshare |
| `training_data/alex_2d_all80/{train,val,test}.csv` | 49 MB | building the caches below; `bond_kde.py` (NN-distance KDE, used by `scripts/constrained_generation.py --bond_source data`, the default, and `eval/plot_bond_kde.py`); `eval/plot_lg_bars_grid.py` and `eval/plot_lg_distribution.py` (exact training counts in their tables; the training baseline itself comes from the tracked `sg_info.pt`) | Figshare |
| `training_data/alex_2d_all80/{train,val,test}_ori.pt` | 1.4 GB | training; the novelty check and the JSD/Wasserstein metrics in `eval/` | built from the CSVs (below) |
| `training_data/alex_2d/{train,val,test}{.csv,_ori.pt}` | 0.95 GB | optional: only `eval/monolayer_k_full_train/` and the free-z rebuild | built from the `alex_2d_all80` caches (below) |

```bash
# after the Wyckoff table below exists:
python training_data_prep/build_alex2d_cache.py --csv_dir training_data/alex_2d_all80 \
    --out_dir training_data/alex_2d_all80 --no_tables --workers 16    # -> {train,val,test}_ori.pt
python training_data_prep/resplit_alex2d.py                          # optional: training_data/alex_2d/
                                       # (also rewrites its three tracked tables, sg_info.pt + marginals)
```

The CSVs are the *source* of the `_ori.pt` caches, not a second copy of
the data: `CrystDataset` loads the cache when it exists and only falls back to
the CSV to rebuild it, but the screening code (`eval/common.py`) reads the caches
directly, so build them once with the command above. With the `_ori.pt` files in
place you can train, generate unconstrained structures and screen without the CSVs. Motif inpainting
with the default `--bond_source data` also needs `training_data/alex_2d_all80/train.csv`:
it mines the nearest-neighbour-distance KDE from it on first use and caches it
in `eval/data/bond_nn_cache/`. Without the CSV, pass `--bond_source literature`
(fixed template distances). The bond-length KDE figure also needs it, and the
layer-group bar figures read it for exact training counts in their tables (their
training baseline comes from the tracked `sg_info.pt`).

Generation itself needs only the checkpoint (weights + the tracked
`hparams.yaml`), `training_data/alex_2d_all80/sg_info.pt` (tracked) and
`training_data/lg_wyckoff_tables.pt` (below).

One more file is withheld for a different reason — copyright — and **must be
built once before anything will import**:

| file | needed by | how to get it |
|---|---|---|
| `training_data/lg_wyckoff_tables.pt` | **everything** (`sc2dscg/common/lg_wyckoff.py` loads it at import) | build it yourself from your own copy of *International Tables for Crystallography, Volume E*, 2nd edition (Wiley, 2010) |

It encodes the Wyckoff positions of the 80 layer groups, derived from Volume E,
which is copyrighted — so neither it nor the table it is built from is
distributed here. The one-time build is:

```bash
# 1. transcribe training_data/volume_e_raw.json by hand from your copy of the book
#    (schema + synthetic example: training_data_prep/README.md)
python training_data_prep/check_volume_e_json.py      # validate the transcription
python training_data_prep/build_lg_wyckoff_tables.py  # writes lg_wyckoff_tables.pt
```

Until you do, every entry point fails immediately with a message listing these
steps and pointing to [`training_data_prep/README.md`](training_data_prep/README.md)
for the schema.

#### Where to get each of them, legally

- **Alexandria 2D training data**: the processed split CSVs are on the Figshare
  record (the `_ori.pt` caches are built from them, above). The split is derived
  from the **Alexandria** database, which is
  published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at
  <https://alexandria.icams.rub.de/>. You may redistribute and rebuild it under
  that licence with attribution (see "Data licence and attribution" below). To
  regenerate the split yourself from the upstream dump, follow
  [`training_data_prep/README.md`](training_data_prep/README.md); only the two
  raw `alexandria_2d_{000,001}.json.bz2` files are needed.

- **Orb-v3 MLIP weights** (~100 MB): downloaded automatically by `orb-models`
  on first use from <https://huggingface.co/orbital-materials/orb-models>.
  Nothing to do by hand; the licence terms are stated on that model page. This
  repository ships no MLIP weights.

- **Materials Project data** (the reference hull): fetched live over the MP API.
  Get a free key at <https://materialsproject.org/api> and put it in `site.env`
  as `MP_API_KEY` (see below). No key is stored in this repository.

- **The trained checkpoint**: download it from the [Figshare record](https://doi.org/10.6084/m9.figshare.35344378), or retrain with the recipe in [Training](#training). It is
  model output, not third-party data.

### One file to configure: `site.env`

```bash
cp site.env.template site.env      # already gitignored
$EDITOR site.env
```

It holds the only things that differ between machines: the repo path, your conda
init script and environment names, partitions, time limits, a log directory and
your Materials Project key. Every shell and `.sbatch` script in `scripts/` and
`eval/` sources it (the Python scripts read the environment variables it
exports), and `./submit.sh` reads it to build the `sbatch` line:

```bash
./submit.sh scripts/train.sbatch --export=ALL,RUN_NAME=my_run    # GPU job, profile train
./submit.sh eval/prescreen_unconstrained_10k.sbatch --export=ALL,LABEL=<label>,OUT_DIR=<dir>   # GPU job, profile eval
```

**Per-stage settings.** A script may name its stage with a line
`#SUBMIT profile=train|gen|eval`; `submit.sh` then uses `PART_<STAGE>` and
`TIME_<STAGE>` from `site.env` (training usually needs one long-wall partition,
generation and screening fit short jobs on any GPU partition). An empty value
falls back to `PART_GPU` / `TIME_GPU`, a script without a GPU request uses
`PART_CPU` / `TIME_CPU`, and `SUBMIT_PROFILE=<stage> ./submit.sh ...`
overrides a script's own line.

The tracked `.sbatch` files therefore carry **no partition and (except the
band-structure job's relative log names) no log path**,
and their `#SBATCH -t` is only a fallback — command-line options to `sbatch`
override `#SBATCH` directives, so `submit.sh` supplies the partition, time limit
and log path. A bare `sbatch script.sbatch` also works if
you run it from the repository root and your cluster has a usable default
partition.

### Environment variables

Run from the repository root. `PROJECT_ROOT` is read at import by
`sc2dscg/common/utils.py`, which also `chdir`s into it. The tracked scripts set
these themselves; for interactive use:

```bash
export PROJECT_ROOT=$(pwd)          # required, absolute
export HYDRA_JOBS=$PROJECT_ROOT/runs
export WANDB_MODE=offline           # for generation / evaluation
```

W&B is used for training logging. `site.env` sets `WANDB_MODE=offline` by
default; set it to `online` for a training run whose checkpoint you will select
with `scripts/select_checkpoint.py`, which reads the validation-loss history
from the run's online W&B record (see [Choosing a checkpoint](#choosing-a-checkpoint)).
Generation and evaluation do not need W&B. The hull steps
(`eval/build_mp_hull.py`, `eval/dft_hull_energy.py`) need `MP_API_KEY`; set it
in `site.env` so the credential stays in one untracked file.

---

## The pipeline

```
scripts/constrained_generation.py     motif inpainting        -> runs/eval_gen_<motif>.pt
scripts/generation.py --out_dir runs/<label>  unconstrained sampling -> runs/<label>/eval_gen_<label>.pt
eval/export_valid_structures.py       validity + geometry     -> eval/data/valid_structures_<L>.json
eval/mlip_relax_energy.py             Orb-v3 + FIRE relax     -> eval/runs/mlip_energy_<L>.json
eval/build_mp_hull.py                 MP2020-corrected hull   -> eval/runs/mp_hull_<L>.json
eval/mlip_phonon.py                   Gamma phonons           -> eval/runs/mlip_phonon_<L>.json
eval/sun_metrics.py                   dedup + novelty -> S.U.N.
eval/relaxed_symmetry.py              layer group after relaxation
eval/funnel_full.py, eval/flags.py    counts, per-structure flags
scripts/dft/                          DFT inputs, DFT relaxation, collection
eval/run_post_dft.sh                  post-DFT filters (monolayer, dedup, symmetry, C_n)
eval/dft_lg_join.py                   DFT verdicts joined back to generated indices
eval/make_lg_figures.sh, eval/make_lg_bars.sh, eval/plot_lg_bars_grid.py   figures
scripts/dft/bands/                    band structures of selected DFT-relaxed candidates
```

Minimal end-to-end run, 1,000 structures per usable layer group:

```bash
conda activate sc2dscg
R=$(pwd); export PROJECT_ROOT=$R HYDRA_JOBS=$R/runs WANDB_MODE=offline

python scripts/constrained_generation.py \
    --model_path checkpoints/sc2dscg_ep329 \
    --motifs kagome --per_lg 1000 --lg_weighting uniform \
    --bond_source data --batch_size 100 --out_dir runs --label kagome_1k
```

then run the entire prescreen with one command:

```bash
./eval/prescreen.sh --gen_pt runs/eval_gen_kagome.pt --label kagome_1k --motif kagome
```

It runs all eight screening stages in order, skips any whose output already
exists (so it resumes), and prints the funnel at the end. `--help` documents
every input. See [`eval/README.md`](eval/README.md) for what each stage decides
and why the order matters.

### The generation flags that change results

Full reference in [`scripts/README.md`](scripts/README.md). The three that matter:

| flag | use | why |
|---|---|---|
| `--per_lg N` | **always prefer this** | N structures for *every* usable layer group, set discovered automatically. `--num_crystals` splits a total round-robin and leaves groups unevenly filled if the total is not a multiple of the group count. |
| `--lg_weighting uniform` | **always** | `train` (the default) concentrates most samples in one layer group for these motifs. Required by `--per_lg`. |
| `--bond_source data` | standing default | per-crystal NN distance drawn from a KDE fitted to Alex2D's own distribution for the motif's species pair. `literature` uses the template's fixed `d_nn` instead. |

## Reproducing the results

Every step below uses the tracked scripts and the conventions in
[Naming](#naming). Configure `site.env` first; run everything from the
repository root.

1. **Environments and files** — [Setup](#setup).
2. **Training data** — supplied (see the table above) or rebuilt with
   [`training_data_prep/README.md`](training_data_prep/README.md).
3. **Train** — [Training](#training): 2,000 epochs, one GPU, batch 256, on
   `training_data/alex_2d_all80`.
4. **Choose the checkpoint** — [Choosing a checkpoint](#choosing-a-checkpoint).
   The shipped `checkpoints/sc2dscg_ep329/` is the result of this step.
5. **Unconstrained sample, 10,000 structures, screened in full:**

   ```bash
   CKPT_DIR=checkpoints/sc2dscg_ep329 LABEL=unconstrained_10k ./scripts/unconstrained_10k_sun.sh
   ```

   Generation (4 × 2,500 on one GPU each), then `eval/prescreen.sh` on every
   valid structure (no `--limit`) with phonons computed only for E_hull passers.
6. **Constrained campaign** — 10,000 structures per usable layer group for each
   motif, plus 1,000 unconstrained structures per compatible layer group for the
   motif-occurrence control:

   ```bash
   . ./site.env
   sbatch -p "$PART_CPU" -t 4-00:00:00 \
       --export=ALL,SC2DSCG_ROOT=$PWD,CKPT_DIR=$PWD/checkpoints/sc2dscg_ep329,LG_INFO=$PWD/training_data/alex_2d_all80/sg_info.pt,PER_LG=10000,PREFIX=t10k \
       scripts/constrained_campaign.sbatch
   ```

   `MOTIFS` defaults to `cuprate lieb_tetra_au lieb_tetra_ag kagome`. The driver is
   a light CPU job that keeps `WORKERS` GPU jobs busy (partition `CGEN_GPU_PART`,
   else `PART_GEN`, else `PART_GPU`), is restartable, and writes
   `runs/eval_gen_t10k_<motif>.pt` with exactly 10,000 structures per usable
   layer group (checked). Submit it with plain `sbatch` and a long limit, not
   `./submit.sh`, which would impose `TIME_CPU`; use a CPU partition that
   accepts a multi-day job (replace `$PART_CPU` above if yours does not).
7. **Screen each constrained set** — full population, phonons gated:

   ```bash
   for m in cuprate lieb_tetra_au lieb_tetra_ag kagome; do
     LABEL=t10k_$m OUT_DIR=runs scripts/submit_screening.sh
   done
   ```

   (`STAB_LIMIT=0` and `GATE_PHONONS=1` are the defaults.) Results:
   `eval/runs/{sun_metrics,funnel_full,flags}_t10k_<motif>.json`.
8. **Motif occurrence** in training data and in the unconstrained control
   samples — [`eval/motif_presence/README.md`](eval/motif_presence/README.md).
9. **DFT inputs** — S.U.N. structures that kept their layer group through ML
   relaxation, as generated, all four motifs in one input set:

   ```bash
   conda activate sc2dscg
   S=saved_data_for_DFT/saved_data_before_DFT_<set>
   python scripts/dft/prepare_dft_inputs.py --label t10k_cuprate --tag cuprate --select sun+lg \
       --geometry as_generated --gen_pt runs/eval_gen_t10k_cuprate.pt --out_dir $S
   python scripts/dft/prepare_dft_inputs.py --label t10k_lieb_tetra_au --tag lieb_au --select sun+lg \
       --geometry as_generated --gen_pt runs/eval_gen_t10k_lieb_tetra_au.pt --out_dir $S --append
   # ... likewise lieb_tetra_ag -> lieb_ag and kagome -> kagome, each with --append
   ```

   Then run DFT and collect the results:
   [`scripts/dft/FILTERING.md`](scripts/dft/FILTERING.md) Parts 1–3. Collect each
   tag as `--label <tag>_10k` and put `dft_results_<tag>_10k.json.gz` in
   `eval/data/`.
10. **Post-DFT** (env `sc2dscg-mlip`), then join the verdicts to the generated
    structures:

    ```bash
    ./eval/run_post_dft.sh --input-set $PWD/$S \
        cuprate:cuprate_10k lieb_au:lieb_au_10k lieb_ag:lieb_ag_10k kagome:kagome_10k
    for t in cuprate lieb_au lieb_ag kagome; do
      python eval/dft_lg_join.py --motif $t --dft_label ${t}_10k --input_set $PWD/$S
    done
    ```

    This writes `eval/runs/dft_lg_t10k_<motif>.json`, which the figures read.
11. **Figures** (env `sc2dscg`):

    ```bash
    ./eval/make_lg_figures.sh                     # per-label figures -> runs/figs/
    ./eval/make_lg_bars.sh t10k_cuprate t10k_lieb_tetra_au t10k_lieb_tetra_ag t10k_kagome
    python eval/plot_lg_bars_grid.py              # four panels -> eval/figures/lg_bars_grid.png
    python eval/plot_bond_kde.py --out eval/figures/bond_kde_motifs.png
    python eval/motif_presence/plot_motif_presence.py --out eval/figures/motif_presence_rates.png
    # the unconstrained set: step 5's output, or the Figshare file
    # runs/retrain_all80_1gpu_b256_w200-800_ep329/eval_gen_retrain_all80_1gpu_b256_w200-800_ep329.pt
    G=runs/unconstrained_10k/eval_gen_unconstrained_10k.pt
    (cd eval && python raw_layer_group_distribution.py --gen_pt ../$G --label unconstrained_10k \
             && python layer_group_distribution.py --gen_pt ../$G --label unconstrained_10k \
             && python plot_layer_group_distribution.py --label unconstrained_10k --which both)
    ```

    `make_lg_bars.sh` and `plot_lg_bars_grid.py` include the DFT series only for
    labels that have `eval/runs/dft_lg_<label>.json` (step 10).
12. **Band structures** of chosen DFT-relaxed candidates —
    [`scripts/dft/bands/README.md`](scripts/dft/bands/README.md).

### Naming

| what | form | example |
|---|---|---|
| motif key (generation) | as in `motif_constraints.TEMPLATES` | `cuprate`, `lieb_tetra_au`, `lieb_tetra_ag`, `kagome` |
| constrained generation label | `t10k_<motif key>` | `t10k_kagome` |
| generated structures | `runs/eval_gen_<label>.pt` | `runs/eval_gen_t10k_kagome.pt` |
| screening artifacts | `eval/data/valid_structures_<label>.json`, `eval/runs/<stage>_<label>.json` | `eval/runs/sun_metrics_t10k_kagome.json` |
| DFT tag (job names, pickles, `REQUIRED_CN`) | short motif name | `cuprate`, `lieb_au`, `lieb_ag`, `kagome` |
| DFT input set | `saved_data_for_DFT/saved_data_before_DFT_<set>/` | jobs are named `<set>__<tag>_<i>th_struct` |
| DFT results | `eval/data/dft_results_<tag>_10k[_<stage>].json.gz` | `dft_results_kagome_10k_monolayer.json.gz` |
| DFT join | `eval/runs/dft_lg_<label>.json` | `eval/runs/dft_lg_t10k_kagome.json` |

`runs/eval_gen_<label>.pt` is the campaign's merged output; a direct
`scripts/constrained_generation.py` run is named by motif (`eval_gen_<motif>.pt`).

**Compatible vs usable layer groups.** A motif's *compatible* layer groups are
those whose Wyckoff positions admit the motif template; its *usable* groups are
the compatible ones that are observed in the training data (have training
atom counts) and also leave room for at least one free atom beyond the
motif (e.g. for the tetragonal motifs LG 51 is compatible but not usable).
Generation (`--per_lg`, the campaign's 10,000 per group) runs over the usable
groups; the motif-occurrence control samples every compatible group.

## Training

Not needed to use this repository: everything above runs on the shipped
checkpoint. To retrain you need, in addition to the environment variables above:

- the Alex2D split, `training_data/alex_2d_all80/{train,val,test}_ori.pt`, and the
  layer-group Wyckoff table, `training_data/lg_wyckoff_tables.pt` (see
  [Files you must supply](#files-you-must-supply); the table is loaded when the
  model package is imported, so training fails without it);
- one GPU.

The recipe of the shipped checkpoint, as a SLURM job:

```bash
./submit.sh scripts/train.sbatch --gres=gpu:1 --ntasks-per-node=1 \
    --export=ALL,RUN_NAME=my_run,EXTRA="data.datamodule.batch_size.train=256 data.datamodule.num_workers.train=4 data.datamodule.num_workers.val=4 +train.run_test=false"
```

which runs

```bash
python sc2dscg/run.py \
    model=discrete_diffusion_w_site_symm_2d_kjoint data=alex_2d \
    expname=my_run runname=my_run \
    train.pl_trainer.devices=1 \
    +train.pl_trainer.strategy=ddp_find_unused_parameters_true \
    data.datamodule.batch_size.train=256 \
    data.datamodule.num_workers.train=4 data.datamodule.num_workers.val=4 \
    data.eval_every_epoch=100000000 \
    train.monitor_metric=val_loss train.monitor_metric_mode=min \
    +train.periodic_checkpoint.every_n_epochs=33 \
    +train.periodic_checkpoint.save_top_k=-1 \
    +train.run_test=false \
    hydra.run.dir=$PROJECT_ROOT/runs/my_run
```

`RUN_NAME` names the run folder (`runs/<RUN_NAME>`; checkpoints land in
`runs/<RUN_NAME>/<RUN_NAME>/`). `DATA_ROOT` selects another data folder,
`MAX_EPOCHS` shortens the run, and `EXTRA` appends Hydra overrides.
Resubmitting with the same `RUN_NAME` resumes it, so a long run can be a chain of
shorter jobs (`--dependency=afterany:<previous job>`), or one job that puts itself
back in the queue before its time limit (`--signal=SIGUSR1@90 --requeue`: PyTorch
Lightning's SLURM requeue). Each job of such a chain opens a new W&B run unless
you fix the run id: add `+logging.wandb.id=<id> +logging.wandb.resume=allow` to
`EXTRA` to keep the whole loss history in one W&B run (needed by
`scripts/select_checkpoint.py`, which then also reads the id from `hparams.yaml`). `scripts/train.sbatch` without the overrides
requests four GPUs at 64 per GPU, the same effective batch.

What the settings do:

| setting | why |
|---|---|
| `model=…_2d_kjoint data=alex_2d` | the defaults in `conf/default.yaml`; spelled out so the command says what it trains |
| `data=alex_2d` | data folder `training_data/alex_2d_all80`. The model trains on all 80 layer groups (`datasets.train.exclude_layer_groups: []`); validation, test, generation and evaluation leave out groups 1-2 and 8-18 (`data.exclude_layer_groups`) |
| `strategy=ddp_find_unused_parameters_true` | needed for multi-GPU training: one module never receives a gradient (see the appendix), which plain DDP rejects |
| `batch_size.train=256` | per step |
| `num_workers.train/val=4` | parallel data loading; changes nothing in what the model learns |
| `eval_every_epoch=100000000` | switches off sample generation during training (also the default in `conf/data/alex_2d.yaml`); checkpoints are scored afterwards with the pipeline above |
| `monitor_metric=val_loss` | selects the "best" checkpoint by validation loss |
| `periodic_checkpoint.*` | keeps a checkpoint every 33 epochs; the candidates for the final choice |
| `+train.run_test=false` | skips the test pass after training |

Training runs for 2,000 epochs (`train_max_epochs` in `conf/data/alex_2d.yaml`)
with the warmup + cosine-with-restarts schedule in `conf/optim/default.yaml`.
Expect a statistically similar model, not an identical one: GPU training is not
bit-for-bit reproducible.

**Resuming.** Re-running the same command with the same `hydra.run.dir`
continues from the latest state in that directory: `sc2dscg/run.py` resumes from
`last.ckpt` (rewritten every epoch) if present, otherwise from the highest-epoch
checkpoint. Use a fresh `hydra.run.dir` for a new run, or it will pick up the
old one.

### Choosing a checkpoint

The shipped checkpoint was chosen in two steps: one candidate per training
window by validation loss, then the candidates compared on stability. The
windows are 0-200, 200-800, 800-1400 and 1400-2000 epochs; the shipped epoch
329 (window 200-800) is the candidate with the highest Stable (E_hull + Γ) rate.

1. **Candidate per window**: `python scripts/select_checkpoint.py runs/<run>/<run> --window 200 800 --wandb_run ENTITY/PROJECT/RUN_ID`
   ranks the saved checkpoints with 200 <= epoch < 800 by validation loss (averaged
   over ±5 epochs) and, among those within the epoch-to-epoch noise of the lowest,
   picks the one with the smallest train/validation gap. It reads the loss
   history from the run's **online W&B record**, so the run must have been
   logged online and the job needs network access. Pass the run as
   `--wandb_run ENTITY/PROJECT/RUN_ID` (RUN_ID is the W&B run id, shown in the
   W&B UI and in the name of the run's `wandb/run-<date>-<RUN_ID>` folder);
   `evaluate_checkpoint.sh` and `checkpoint_campaign.sbatch` take it as the
   environment variable `WANDB_RUN`. Without W&B, pick the
   candidates yourself and use `--ckpt_dir` in step 2. The shipped checkpoint is
   distributed (Figshare) and the periodic ones are not, so this choice does not
   need to be repeated to reproduce the results; it is documented here for
   training a model of your own.
2. **Evaluate a candidate**: `WANDB_RUN=ENTITY/PROJECT/RUN_ID scripts/evaluate_checkpoint.sh --run runs/<run>/<run> --window 200 800`
   copies the window's checkpoint into `runs/checkpoint_candidates/<label>/`, generates
   10,000 unconstrained structures and screens the first 1,000 valid,
   geometry-passing ones (`STAB_LIMIT`; GPU and CPU stages as separate jobs, see
   `scripts/submit_screening.sh`). `--ckpt_dir DIR --label L` evaluates any
   checkpoint folder instead.
3. **Compare**: `python scripts/checkpoint_report.py <label> [<label> ...]`
   prints one row per candidate: validity, geometry filter, Stable (E_hull and
   E_hull + Γ), S.U.N., U.N., and how many structures keep their layer group after
   relaxation. The highest Stable (E_hull + Γ) is chosen.
4. **Unattended**: `scripts/checkpoint_campaign.sbatch` runs all of the above as
   SLURM jobs that submit their own follow-ups, and finally screens the chosen
   candidate's 10,000 structures in full (no cap). The windows above are its
   default (`WINDOWS="0 200 200 800 800 1400 1400 2000"`); submit it with
   `--dependency=afterany:<training job>`; the variables are in its header.

**Using a checkpoint.** A checkpoint folder holds `hparams.yaml`,
`lattice_scaler.pt`, `prop_scaler.pt` and one or more `.ckpt` files. Given a
folder, the generation scripts load the best-validation checkpoint
(`epoch=N-step=M.ckpt`) in preference to the periodic ones. To use a particular
periodic snapshot, either pass `--ckpt_path` or copy that one `.ckpt` together
with the three files into a folder of its own — which is how
`checkpoints/sc2dscg_ep329/` is laid out — and pass that as `--model_path`.

## Site-local notes

Everything in this repository and its READMEs is **machine-agnostic**: no
absolute paths, no cluster or partition names, no site-specific environment
names. Anything particular to one machine belongs in **`SITE_LOCAL.md`**, which
is untracked and never pushed.

Two untracked files, with different jobs:

| file | kind | purpose |
|---|---|---|
| `site.env` | machine-readable | sourced by the scripts: paths, env names, partitions, time limits, `MP_API_KEY` |
| `SITE_LOCAL.md` | prose | notes for humans: QOS quirks, queue etiquette, measured throughputs, where the large files came from |

```bash
cp site.env.template site.env
cp SITE_LOCAL.template.md SITE_LOCAL.md    # both already gitignored
```

Your **Materials Project API key** goes in `site.env` as `MP_API_KEY`;
`eval/build_mp_hull.py` and `eval/dft_hull_energy.py` read it from the
environment. (If it is empty they fall back to pymatgen's own
`~/.config/.pmgrc.yaml`.)

## Adding a new motif

Two edits, then the generic pipeline carries it to DFT. Details and a worked
example in [`scripts/README.md`](scripts/README.md#adding-a-new-motif).

1. **`motif_constraints.py`** — define `my_motif_template` (copy
   `kagome_template`, the simplest one) and register it in the `TEMPLATES`
   dict.
2. **`eval/dft_cn_filter.py`** — add `"my_motif": [n]` to `REQUIRED_CN`, the
   out-of-plane rotation the motif must keep. Omit it and the post-DFT C_n stage
   stops with "unknown motif".

Then **print the usable layer groups from the generator** before spending GPU
time (the snippet is in `scripts/README.md`), and run the motif through
`scripts/constrained_campaign.sbatch` (`MOTIFS=my_motif`).

---

## Conventions that change the numbers by large factors

All are implemented in `eval/`; each is a common pitfall.

**1. MP2020 corrections are applied to the Orb-v3 energy**
(`eval/build_mp_hull.py`). `get_entries_in_chemsys()` returns MP2020-*corrected*
entries; Orb-v3 is trained on MPtrj, which is *uncorrected*. Mixing them inflates
E_hull substantially. The pipeline corrects the Orb-v3 energy and leaves MP's hull alone;
`run_type` (GGA vs GGA+U) comes from pymatgen's `u_settings`, and round-tripping
MP's own entries through it reproduces their corrected energies. **Self-check:
nearly all of the training data should score below 0.2 eV/atom; if only a small
fraction does, corrections are not being applied.**

**2. One validity definition: SLayerGen's** (`eval/common.py::validity`). NN
distances in **[0.5, 7.5] Å** — *both* bounds. The widely-inherited CDVAE check
enforces only the lower one, so it accepts an atom floating alone in 25 Å of
vacuum, a real failure mode in 2D.

**3. 25 Å vacuum before any MLIP operation.** Each structure's c-axis is
re-padded to its own measured thickness + 25 Å before relaxation and phonons, per
SLayerGen Sec 5 — not the training-time global `c_fixed`.

**4. Two levels of "stable".** The `stable` field of `mp_hull_<label>.json` is
`E_hull < 0.2` AND the relaxation converged (the interim, E_hull-only verdict);
the headline **Stable** additionally requires Γ-phonon stability
(`stable_ehull_gamma`). Non-converged runs are `None` — *undetermined*, excluded
from the denominator, not counted as failures (`eval/build_mp_hull.py`). Quote
stability rates **of determined**.

**5. `--limit` defaults to 0 (no cap) and is a global prefix slice**, not a
per-layer-group subsample. Do not pass `--limit` at campaign scale: on a file
ordered by layer group it evaluates only the first group or two, and it caps
discovery. The checkpoint comparison (step 2 above) is the one place a cap is
used.

## Where the numbers live

This repository documents *how* to produce results; it does not record them.
Every run writes its own numbers, with full provenance, to `eval/runs/`:

| file | contents |
|---|---|
| `sun_metrics_<label>.json` | **the authoritative rates.** Each metric is a `{n_determined, n_true, rate_of_determined_pct}` triple, so the denominator is always explicit |
| `funnel_full_<label>.json` | every stage as a count and a share of all generated |
| `flags_<label>.json` | per-structure pass/fail for each gate |

Read the denominator before quoting a rate — there is more than one, and they
differ per metric:

- `Stable_Ehull_pct` is over the structures with an **E_hull verdict**.
- `Stable_EhullGamma_pct` and `SUN_structure_pct` are over a **smaller** set: the
  above, minus any structure that passed E_hull but whose phonon calculation
  failed (it has no verdict either way).
- Neither is over `n_generated`. For a share of everything generated, divide
  `n_true` by `n_generated` yourself, or read `funnel_full_<label>.json`.

Further cautions when comparing against SLayerGen's published tables:

- **The geometry filter has no counterpart in the paper.** This pipeline drops
  close-contact and non-monolayer structures between validity and relaxation
  (`n_valid` → `geometry_filter.n_geometry_ok` in the S.U.N. JSON), so its stability population is
  pre-enriched. SLayerGen relaxes 1,000 *valid* structures with no such filter.
- **Validity is reported jointly here**, as `compositional AND structural`
  (`eval/common.py::validity`), whereas the paper reports the two separately.
- **Only 67 of the 80 layer groups are eligible for generation and evaluation.**
  Groups whose lattice does not require α = β = 90° (1-2 and 8-18) are left out
  of generation and every metric and figure (`conf/data/alex_2d.yaml`
  `exclude_layer_groups`); SLayerGen covers all 80. LG 60 and 76 have no
  structures in the training split (`training_data/alex_2d_all80/sg_info.pt`
  gives them zero weight), so unconstrained sampling conditions on 65 groups;
  the 67-group re-split (`training_data/alex_2d`) also has none in LG 39.
  JSD_G is computed over the 67 groups plus one "excluded LG" bin, and a
  generated structure that relaxes into an excluded group is kept, labelled `relaxed_to_excluded_lg`
  (`eval/relaxed_symmetry.py`) and shown as one "excl. LG" bar.

## Known limitations

- **`--bond_source data` needs enough Alex2D samples.** A pair below
  `bond_kde.MIN_SAMPLES` makes `sample_d_nn()` fall back to the literature
  `d_nn` automatically. Run `python bond_kde.py` to print the auto-detected pair
  and sample count for every motif; all four motifs here clear the threshold.
- **The KDE models closest A–B separations, not bonds.** `bond_kde.py` mines by
  radial cutoff (`NN_CUTOFF = 6.0` Å), not CrystalNN, so medians can sit well
  above a template's bond length.
- **SLayerGen's autoregressive Wyckoff/element/atom-count stage is not
  implemented.** This model uses SymmCD's empirical-table + D3PM +
  post-hoc-orbit-projection mechanism instead.
- **The free-height clamp covers only Wyckoff positions seen in training.**
  Bounds are taken from the range each position occupies in the training data,
  so positions never seen get none.
- **The fixed-`c` constraint is exact only where `α = β = 90°` is enforced.**
  `k5 = 2·k4 + log(c_fixed)` pins `c` exactly in layer groups 3–7 and 19–80,
  where the lattice mask also forces `k1 = k2 = 0`. In layer groups 1–2 and
  8–18 the mask leaves the third axis free to tilt, and `c` is then only
  approximately `c_fixed`. Derivation in `K_REPRESENTATION_JOINT_DIFFUSION.md`
  Sec. 4. Those groups are not generated.
- **Per-layer-group tables and `eval/make_lg_bars.sh` are by conditioning group**
  — yield per *conditioning* choice. `eval/plot_lg_distribution.py` and
  `eval/make_lg_figures.sh` default to the as-generated group (`--by generated`);
  `eval/relaxed_symmetry.py` gives the group after relaxation.
- **The uniqueness metric has two order-dependencies.** `StructureMatcher.fit` is
  neither transitive nor symmetric at the tolerance boundary, so S.U.N. counts
  can shift slightly with input order.

## Data availability (Figshare)

The large files are archived on [Figshare](https://doi.org/10.6084/m9.figshare.35344378)

| content | files | where to put them |
|---|---|---|
| the shipped model's weights | `periodic-epoch=329-step=38940.ckpt` | `checkpoints/sc2dscg_ep329/` |
| the training data (Alexandria-2D split, 80 layer groups, CC BY 4.0) | `{train,val,test}.csv` | `training_data/alex_2d_all80/` |
| generated structures, constrained (cuprate, Lieb (Au), Lieb (Ag), kagome; 10,000 per usable layer group) | `eval_gen_t10k_<motif>.pt` | `runs/` |
| generated structures, unconstrained (10,000 samples of the shipped model; the set step 5 regenerates under the label `unconstrained_10k`). Screened under the label `retrain_all80_1gpu_b256_w200-800_ep329_full`, so its prescreen labels are `flags_retrain_all80_1gpu_b256_w200-800_ep329_full.json` | `eval_gen_retrain_all80_1gpu_b256_w200-800_ep329.pt` | `runs/retrain_all80_1gpu_b256_w200-800_ep329/` |
| generated structures, unconstrained, 1,000 per layer group (motif-occurrence scan) | `eval_gen_lg<NN>.pt` | `runs/motif_presence/gen/` |
| **prescreen labels** of every generated set above: for each screening stage, which samples passed it | `flags_<label>.json` (one per `.pt` file) | `eval/runs/` |
| DFT-relaxed structures (the candidates that passed the post-DFT screen) with their post-DFT labels | `<tag>_10k/*_relaxed.cif` + `manifest_relaxed.json` per motif | `runs/dft_cifs/` |
| post-DFT layer-group verdicts joined to the generated-sample indices (the DFT series of the layer-group bar figures) | `dft_lg_t10k_<motif>.json` | `eval/runs/` |
| DFT results of an earlier checkpoint of the same architecture, for comparison (not used for the results of the shipped model): the DFT-relaxed structures and the as-generated structures that were submitted | `<tag>_10k/*_relaxed.cif`, `*_initial.cif` + `manifest_{relaxed,initial}.json` per motif | anywhere (no script reads them) |

Not on Figshare, because the released code recomputes them from the files above:
the `_ori.pt` training caches and the 67-group re-split (commands in
[Files you must supply](#files-you-must-supply)); the screening outputs other
than the labels above (hull, phonon and S.U.N. JSONs, from `eval/prescreen.sh` on
each `.pt`, which also writes the S.U.N. CIFs); the DFT
input set (`scripts/dft/prepare_dft_inputs.py --select sun+lg --geometry as_generated`
on each `.pt` and its `flags_<label>.json`); and the band structures
(`scripts/dft/bands/`, which needs your own VASP). The periodic training checkpoints are
not distributed; the shipped one is.

**Reading the generated structures.** An `eval_gen_<label>.pt` file holds the
raw generator output: for every sample its lattice, fractional coordinates,
atom types, site symmetries and the layer group it was conditioned on (load
with `torch.load`, or convert to CIFs with `scripts/convert_gen_to_cif.py`). It
carries no screening result. The prescreen outcome of each sample is in the
matching `flags_<label>.json` (`eval/flags.py`; for the unconstrained set the
label is `retrain_all80_1gpu_b256_w200-800_ep329_full`): for every stage (valid,
geometry_ok, relax_converged, stability_determined, stable_ehull,
phonon_stable, stable_ehull_gamma, unique, novel, sun_structure,
layer_group_preserved, ...) the list of sample indices that passed it, where an
index is the sample's position in the `.pt` file. The lists are sparse: an
absent index failed that stage or an earlier one. `eval/subset_pt_by_flags.py`
writes the subset that passes any combination of stages.

**Reading the DFT-relaxed structures.** Each `runs/dft_cifs/<tag>_10k/` folder
(`<tag>` = cuprate, lieb_au, lieb_ag, kagome) holds the DFT-relaxed geometry of
every candidate that passed the post-DFT screen (single monolayer, unique,
target C_n kept; [`scripts/dft/FILTERING.md`](scripts/dft/FILTERING.md) Part 4),
one `*_relaxed.cif` per structure. `manifest_relaxed.json` labels each one: CIF
name, formula, DFT energy (total and per atom), convergence, number of ionic
steps, the layer group before and after relaxation with its verdict
(`preserved` / `increased` / `lowered` / `changed`), the space group, and
whether the motif's target C_n rotation was kept. Structures whose layer group
increased are written to the `symmetry_increased/` subfolder instead (still
listed in the manifest, whose `cif` field gives the path). The earlier
checkpoint's folders have the same layout plus `*_initial.cif` and
`manifest_initial.json`: the as-generated geometry that was submitted to DFT.

## Data licence and attribution

The Alex2D training data come from the 2D PBE dataset of the **Alexandria**
database (<https://alexandria.icams.rub.de/>), used under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).
Alexandria is provided as-is, without warranties of any kind (Section 5 of the
licence). The Alexandria authors do not endorse this work.

This covers the train/val/test splits (`training_data/alex_2d_all80/` and `training_data/alex_2d/`, `{train,val,test}.csv`
and their `*_ori.pt` caches; the CSVs are on Figshare and the caches are built from them, see "Files you must supply") and
the tables this repository ships that were computed from it:
`training_data/{alex_2d_all80,alex_2d}/{sg_info,train_atom_types_marginals,train_site_symm_marginals_per_sg}.pt`,
`training_data/{c_fixed,sigma_z_data,lg_z_shift}.json` and
`training_data/wp_free_param_ranges{,_full_train}.pt`. The trained checkpoint is
likewise derived from this data. Pass this section on with any copy of the split.

**Changes were made**: the Alexandria 2D dump was filtered to
`e_above_hull < 0.2` eV/atom and `nsites <= 20`; each structure was made contiguous
along c, its c axis set to one fixed length (33.57 Å) and its layer centred at
z = 0.5; only the material ID, CIF and formation energy were kept; and the result
was split 70/15/15 into train/val/test and converted to the CSV/`.pt` formats
this repository reads. See `training_data_prep/README.md` for the exact pipeline.

The papers describing the Alexandria dataset are listed under "References".

`training_data/lg_wyckoff_tables.pt` is derived from *International Tables for
Crystallography, Volume E*, which is copyrighted; it contains layer-group
Wyckoff positions (mathematical facts of the 80 layer groups, also obtainable
from spglib or the Bilbao Crystallographic Server), not reproduced text. **It is
not distributed with this repository**: `training_data/volume_e_raw.json` (the
hand-transcribed tables) and `training_data/lg_wyckoff_tables.pt` (the product
built from them) are both untracked. Supply them by transcribing from your own
copy of Volume E (**2nd edition, Wiley, 2010**) following the schema in
[`training_data_prep/README.md`](training_data_prep/README.md), validating with
`python training_data_prep/check_volume_e_json.py`, then running
`python training_data_prep/build_lg_wyckoff_tables.py`.

## Data and checkpoint provenance

- `training_data/alex_2d_all80/`: the Alexandria-2D split the model was trained
  and evaluated on — `e_above_hull < 0.2` eV/atom and `nsites <= 20`, all 80
  layer groups, 30,116 train / 6,453 val / 6,454 test (caches built by
  `training_data_prep/build_alex2d_cache.py`; 7,885 / 1,693 / 1,716 of them are
  in groups 1-2 and 8-18, which validation, test, generation and evaluation
  leave out). **No dynamical-stability (phonon) filter was applied.** The
  tracked `training_data/sigma_z_data.json` (the z-embedding scale the shipped
  model was trained with) was computed on an earlier build of this training
  cache with 30,115 structures; see `training_data_prep/README.md`, stage 10.
- `training_data/alex_2d/`: the same data with groups 1-2 and 8-18 removed and
  the remaining 31,729 structures re-split 70/15/15 (22,210 train / 4,759 val /
  4,760 test; `training_data_prep/resplit_alex2d.py`). The single-monolayer
  threshold is calibrated on its training split (below).
- `training_data/lg_wyckoff_tables.pt` and its source
  `training_data/volume_e_raw.json`: the Wyckoff positions of the 80 layer
  groups. **Neither is included here** — you build them once from your own
  copy of the book (see "Files you must supply"). **No script in this repository
  reads the book or any other copyrighted reference text.**
- `training_data/lg_z_shift.json`: measured from the training data by
  `training_data_prep/compute_lg_z_shift.py`; records the per-layer-group offset
  between the Wyckoff tables' origin convention and the z = 0.5 layer centring the
  training data uses. It is distributed.
- `training_data/wp_free_param_ranges_full_train.pt`: empirical free-parameter
  ranges used by the Wyckoff-projection clamp, fit from every structure of the
  `training_data/alex_2d` (67-group re-split) training split
  (`scripts/build_full_train_wp_ranges.py`). `wp_free_param_ranges.pt` is a
  subsample version that the model does not use; `eval/wp_free_z_ranges/`
  compares the two.
- The single-monolayer test's data-derived `k = 2.342` (`eval/common.py`
  `MONOLAYER_K`), used by the screening chain and by `scripts/check_monolayer.py`,
  is calibrated on all 22,210 training structures of `training_data/alex_2d`
  (`eval/monolayer_k_full_train/results_rebuilt_split.json`).
  `scripts/check_monolayer.py --monolayer_k 1.35` applies the C2DB literature
  value; the screening chain always uses `MONOLAYER_K`.
- `checkpoints/sc2dscg_ep329/`: the trained model — Hydra `hparams.yaml`, the
  lattice/property scalers used at training and inference time, and (supplied
  separately) `periodic-epoch=329-step=38940.ckpt`. The model weights are
  released under the same MIT licence as the code ([`LICENSE`](LICENSE)); they
  were trained on Alexandria data (CC BY 4.0, see "Data licence and attribution").

## Appendix — unused lattice-sampler module

This repository has one architecture: **k-representation joint diffusion**
(`use_ks=True`; see
[`K_REPRESENTATION_JOINT_DIFFUSION.md`](K_REPRESENTATION_JOINT_DIFFUSION.md)).

The model also constructs `TelescopingDiscreteLatticeSampler`
(`sc2dscg/pl_modules/lattice_sampler.py`). It is not an option of this
repository: its weights are stored in the checkpoint, and `__init__` reads the
`aperiodic` flag and the length/angle normalization constants from it, but it
receives no gradient and has no effect on training, generation or any reported
number. This is why multi-GPU training needs
`ddp_find_unused_parameters_true`. Parameter breakdown in
`K_REPRESENTATION_JOINT_DIFFUSION.md` Sec. 6.

## Licence

The code in this repository is released under the MIT licence
([`LICENSE`](LICENSE)), and so are the model weights. Portions derive from
SymmCD, DiffCSP, CDVAE and SGEquiDiff (MIT) and, for the learning-rate schedule
in `sc2dscg/common/warmup_cosine.py`, from timm (Apache License 2.0; that file
stays under Apache 2.0). Their copyright and licence notices are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The
training data are CC BY 4.0 (see "Data licence and attribution"). The Volume E
Wyckoff tables are not distributed (see "Files you must supply").

## Acknowledgements

SC2DSCG is built on **SymmCD** (Levy, Panigrahi, Kaba, Zhu, Lee, Galkin, Miret
and Ravanbakhsh, 2025; <https://github.com/sibasmarak/SymmCD>). Its code is the
foundation of this repository's model package: the representation of a crystal
by its asymmetric unit with per-atom site symmetries, the discrete diffusion of
atom types and site symmetries, and the training and sampling framework. We
thank the SymmCD authors for releasing their code under the MIT licence
(Copyright (c) 2026 Daniel Levy). The licence text and the list of files that
derive from SymmCD are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

On top of SymmCD, this repository adds the 2D layer-group adaptation (after
SLayerGen): layer-group symmetry and Wyckoff tables, aperiodic-z diffusion, the
layer-group-constrained k lattice with a fixed c, SCIGEN-style motif
inpainting, and the screening and DFT pipeline. SymmCD itself builds on DiffCSP
and CDVAE, whose notices are in the same file.

**Use of AI tools.** Development of this repository was assisted by Claude Code
(Anthropic), an AI coding assistant, used under the author's direction for
writing, reviewing and testing code and documentation. The author is responsible
for the content.

## References

Code carried over from SymmCD, DiffCSP, CDVAE, SGEquiDiff and timm, and the
licence text each requires, is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

- Chang, R., Novick, A., Adams, R. P., and Ertekin, E. (2026). *SLayerGen: a
  Crystal Generative Model for all Space and Layer Groups*. arXiv:2605.08262.
- Jiao, R., Huang, W., Lin, P., Han, J., Chen, P., Lu, Y., and Liu, Y. (2023).
  *Crystal Structure Prediction by Joint Equivariant Diffusion*. NeurIPS 2023.
  arXiv:2309.04475. (DiffCSP; origin of the CSPNet denoising network)
- Levy, D., Panigrahi, S. S., Kaba, S.-O., Zhu, Q., Lee, K. L. K., Galkin, M.,
  Miret, S., and Ravanbakhsh, S. (2025). *SymmCD: Symmetry-Preserving Crystal
  Generation with Diffusion Models*. arXiv:2502.03638.
  https://github.com/sibasmarak/SymmCD (the model package this repository extends)
- Chang, R., Pak, A., Guerra, A., Zhan, N., Richardson, N., Ertekin, E., and
  Adams, R. P. (2025). *Space Group Equivariant Crystal Diffusion*.
  arXiv:2505.10994. https://github.com/rees-c/sgequidiff (lattice-parameter sampler)
- Okabe, R. *et al.* (2025). *Structural constraint integration in a generative
  model for the discovery of quantum materials*. Nature Materials 25, 223–230.
  doi:10.1038/s41563-025-02355-y. https://github.com/RyotaroOKabe/SCIGEN
  (motif inpainting)
- Xie, T., Fu, X., Ganea, O.-E., Barzilay, R., and Jaakkola, T. (2022).
  *Crystal Diffusion Variational Autoencoder for Periodic Material Generation*.
  ICLR 2022. arXiv:2110.06197. (CDVAE; origin of the data pipeline)
- Larsen, P. M., Pandey, M., Strange, M., and Jacobsen, K. W. (2019).
  *Definition of a scoring parameter to identify low-dimensional materials
  components*. Physical Review Materials, 3(3):034003. (single-monolayer
  connectivity filter)
- International Tables for Crystallography, Volume E: Subperiodic Groups
  (Kopský & Litvin, Eds.), 2nd edition. Wiley, for the International Union of
  Crystallography (2010).
  (Wyckoff-position tables; not distributed -- build
  `training_data/lg_wyckoff_tables.pt` from your own copy, see "Files you must supply")
- Rhodes, B., Vandenhaute, S., Šimkus, V., Gin, J., Godwin, J., Duignan, T., and
  Neumann, M. (2025). *Orb-v3: atomistic simulation at scale*. arXiv:2504.06231.
  https://huggingface.co/orbital-materials/orb-models (relaxation and phonons)
- Jain, A., Ong, S. P., Hautier, G., *et al.* (2013). *Commentary: The Materials
  Project: A materials genome approach to accelerating materials innovation*.
  APL Materials 1, 011002. doi:10.1063/1.4812323. (reference convex hulls)
- Wightman, R. (2019). *PyTorch Image Models (timm)*.
  <https://github.com/huggingface/pytorch-image-models>. (cosine learning-rate
  schedule with warm restarts)
- Cavignac, T. *et al.* (2026). *AI-Driven expansion and application of the
  Alexandria database*. J. Phys. Mater. 9, 025014. doi:10.1088/2515-7639/ae6620.
  (Alexandria; training data, see "Data licence and attribution")
- Wang, H.-C., Schmidt, J., Marques, M. A. L., Wirtz, L., and Romero, A. H. (2023).
  *Symmetry-based computational search for novel binary and ternary 2D materials*.
  2D Mater. 10, 035007. doi:10.1088/2053-1583/accc43. (Alexandria 2D dataset)
- Schmidt, J., Pettersson, L., Verdozzi, C., Botti, S., and Marques, M. A. L. (2021).
  *Crystal graph attention networks for the prediction of stable materials*.
  Sci. Adv. 7, eabi7948. doi:10.1126/sciadv.abi7948. (Alexandria)
