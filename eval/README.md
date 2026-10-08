# `eval/` — the prescreen

Everything between a generated `.pt` and a DFT-ready candidate list. Generation
is in [`../scripts/`](../scripts/README.md); DFT confirmation is in
[`../scripts/dft/FILTERING.md`](../scripts/dft/FILTERING.md).

## Just run it

```bash
./eval/prescreen.sh --gen_pt runs/eval_gen_kagome.pt --label kagome_1k --motif kagome
./eval/prescreen.sh --help        # every input, explained
```

That runs all eight stages below in the correct order. Stages 1-5 and 7 are
skipped when their output already exists, so re-running resumes a partial run
(`--force` to override); stages 6 (funnel report) and 8 (CIF export, flags,
relaxed CIFs) always rerun. Inputs:

| input | required | meaning |
|---|---|---|
| `--gen_pt FILE` | **yes** | the generated structures (`eval_gen_<motif>.pt`) |
| `--label NAME` | **yes** | names every artifact; reuse it to resume |
| `--motif NAME` | no | motif key, for the C_n report only |
| `--device cpu\|cuda` | no | default `cuda` |
| `--workers N` | no | processes for stage 1 (default 1); use more (e.g. 32) for tens of thousands of structures, 1 for small sets |
| `--limit N` | no | caps the stability stages at the first N valid structures (default: no cap). `--limit 1000` is SLayerGen's protocol, used here only to compare checkpoints; it is a **prefix** slice, so it is wrong on a file ordered by layer group |
| `--out_dir DIR` | no | S.U.N. CIF destination |
| `--no_geometry_filter` | no | disables stages 1c/1d (on by default) |
| `--gate_phonons` | no | phonons only for structures that passed E_hull; changes no reported number, saves GPU time |
| `--stages "N ..."` | no | run only these of the 8 stages (default all); see below |

**GPU and CPU stages as separate jobs.** Only stage 2 (relaxation) and the phonon
stage use the GPU. `scripts/submit_screening.sh` runs the screening as a chain of
SLURM jobs, `--stages` "1" (CPU), the GPU stages, then the remaining stages (CPU),
so no GPU is held through the CPU-only work:

```bash
LABEL=t10k_kagome OUT_DIR=runs ./scripts/submit_screening.sh     # reads runs/eval_gen_t10k_kagome.pt
```

Defaults: full population (`STAB_LIMIT=0`) and `GATE_PHONONS=1`, which makes two
GPU jobs (relaxation, then phonons after the hull) and keeps each one short.

**Reference data.** Novelty is checked against the training set and JSD_G / W_*
against the test set, read from `training_data/alex_2d_all80/` (the shipped
model's split) by default. For a model trained on another split, set
`EVAL_GT_ROOT=<data folder>` (environment).

For a set too large for one wall limit, shard the MLIP stages by hand:
`mlip_relax_energy.py` and `mlip_phonon.py` take `--offset/--limit/--out_label`,
and `merge_mlip_shards.py` reassembles them. `prescreen.sh` runs single-process.

## Which script does which screening, in order

| # | stage | script | what it decides | threshold |
|---|---|---|---|---|
| 1a | compositional validity | `export_valid_structures.py` → `common.py` | SMACT charge neutrality + Pauling test | — |
| 1b | structural validity | same | every atom's NN distance in **[0.5, 7.5] Å**, *both* bounds | — |
| 1c | close contact | same → `common.py::min_bond_ratio` | ρ = min d_ij/(r_i+r_j) | **≥ 0.8093978** (`common.py::K_COLLISION`) |
| 1d | single monolayer | same → `common.py::single_monolayer` | bond graph is exactly one component, dimensionality 2D | **k = 2.342** (`common.py::MONOLAYER_K`) |
| 2 | relaxation | `mlip_relax_energy.py` | Orb-v3 + FIRE; records convergence | fmax 0.005, ≤ 500 steps |
| 3 | thermodynamic stability | `build_mp_hull.py` | E_hull against the MP2020-corrected hull | **< 0.2 eV/atom** |
| 4 | dynamic stability | `mlip_phonon.py` | Γ-point phonons | acoustic **≥ −50 K**, optical ≥ 0 |
| 5 | uniqueness + novelty | `sun_metrics.py` | dedup within the set, then against training | `StructureMatcher(0.2, 0.3, 5°)` |
| 6 | reporting | `funnel_full.py` | every stage as a count **and a share of all generated** | — |
| 7 | post-relaxation symmetry | `relaxed_symmetry.py` | the layer group the relaxed structure actually has | symprec 0.1 |
| 8 | export | `export_sun_cifs.py`, `dump_relaxed_cifs.py`, `build_flags.py` | S.U.N. CIFs as-generated and relaxed; per-structure flags | — |

**Order is not arbitrary.** 1 is cheap and runs on everything. 2 feeds both 3
and 4. 3 runs before 4 so the cheaper test filters first. 5 must come after 2–4
because "S.U.N." means stable *and* unique *and* novel. 7 exists because the
conditioning layer group frequently does **not** survive relaxation.

Stages **1c + 1d are the "geometry filter"**, enforced by default: stage 1
writes only passing rows, so everything downstream inherits it with no flag of
its own. It sits between validity and dedup, so `Valid` and the distributional
metrics use the full valid set while U.N./Stable/S.U.N. use the screened one.

The stage-1d `k = 2.342` is calibrated on the 22,210 training structures of
`training_data/alex_2d` (P99 of the per-structure minimal connecting k × 1.05).
See [`monolayer_k_full_train/`](monolayer_k_full_train/).

## The layer-group gate — annotate-only, on by default

Stage 7 of the prescreen records, for every relaxed structure, whether the ML
relaxation **preserved its layer group** (`lg_generated == lg_relaxed`, measured
by `relaxed_symmetry.py` at symprec 0.1). The verdict is stored as the flag
`layer_group_preserved`.

**It drops nothing during screening.** It is used later, when choosing what goes
to DFT: `scripts/dft/prepare_dft_inputs.py --select sun+lg` keeps the S.U.N.
structures whose layer group survived ML relaxation.

That distinction matters because three different layer groups are in play:

| field | meaning | measured? |
|---|---|---|
| `cond_layer_group` | the group the model was **asked** for | no — it is the conditioning label |
| `lg_generated` | the group the as-generated structure **has** | yes |
| `lg_relaxed` | the group the **relaxed** structure has | yes |

Per-layer-group tables and `make_lg_bars.sh` are keyed on `cond_layer_group`, so
they read "conditioning on LG *n* yielded *k* structures" — **not** "*k*
structures are in LG *n*". `plot_lg_distribution.py` and `make_lg_figures.sh`
default to the as-generated group (`--by generated`; `--by conditioned` or
`--by relaxed` on demand). The conditioned group often differs from the
as-generated one, and more often still from the relaxed one.

Plot it with the gate as a third series:

```bash
python eval/plot_lg_distribution.py --label <label> --gen_pt runs/eval_gen_<label>.pt \
    --series training stable stable_lg_kept \
    --out runs/figs/<label>_lg_kept.png --table
```

The third series shows, per group, how many stable structures kept their layer
group. Conditioning on a rare group can produce stable *chemistry* while not
producing stable *symmetry* — visible only because this gate annotates rather
than filters.

### After DFT: `dft_lg_kept`

`eval/dft_lg_join.py` joins the post-DFT layer-group verdicts
(`dft_symmetry_check.py`, run by `eval/run_post_dft.sh`) back to the generated
structure indices, through the DFT job names and the input set's
`selection.json`:

```bash
python eval/dft_lg_join.py --motif kagome --dft_label kagome_10k \
    --input_set $PWD/saved_data_for_DFT/saved_data_before_DFT_<set>
# -> eval/runs/dft_lg_t10k_kagome.json
```

With that file present, `plot_lg_distribution.py --series ... dft_lg_kept
--dft_symmetry eval/runs/dft_lg_<label>.json` adds the DFT series ("kept its layer
group after DFT relaxation"), and `dft_lg_raised` the structures whose layer group
rose to a supergroup; `make_lg_bars.sh` and `plot_lg_bars_grid.py` pick the file up
automatically.

## What "Stable" means

**Standard: `stable` := `E_hull < 0.2 eV/atom` AND
`Γ-phonon-stable`.** Everything that reports or plots a headline "Stable" uses
this. The E_hull-only count is an *interim* diagnostic, labelled as such.

| where | how it appears |
|---|---|
| `funnel_full_*.json` | `n_stable_ehull` (interim) and `n_stable_ehull_and_gamma` (**the standard**) |
| flag store | `stable_ehull` (interim), `stable_ehull_gamma` (**the standard**) |
| `prescreen.sh` summary | rows `E_hull < 0.2 (interim)` and `STABLE = E_hull + Gamma` |
| `plot_lg_distribution.py` | series `stable` (**the standard**); `stable_ehull_only` for the interim |

**One deliberate exception.** The `stable` field inside `mp_hull_<label>.json` is
`E_hull < 0.2 AND converged` and *cannot* include phonons — the hull stage runs
before them. Treat that field as the interim, never as the headline. This is why
`stable_ehull_only` exists as a series.

## Two definitions to know before quoting numbers

- **Undetermined is not unstable.** A relaxation that did not converge gives
  `None` in the hull's `stable` field (the interim, E_hull-only verdict above) —
  *undetermined*, excluded from the denominator, not counted as a failure
  (`build_mp_hull.py`). Quote stability rates **of determined**.
- **`--limit` defaults to 0 (no cap) and is a global prefix slice.** Do not pass
  `--limit 1000` at campaign scale: it caps discovery, and on a file ordered by
  layer group it evaluates only the first group or two.

## Reproducing the unconstrained Stable / S.U.N. rates

Everything needed is in this repository. Two commands, or one.

### Prerequisites

Four inputs are not in git (see the top-level README); without them this will
not run:

| file | needed for |
|---|---|
| `training_data/lg_wyckoff_tables.pt` | everything (loaded when the model package is imported) |
| `checkpoints/sc2dscg_ep329/periodic-epoch=329-step=38940.ckpt` | generation |
| `training_data/alex_2d_all80/train_ori.pt` | the novelty half of U.N. and S.U.N. |
| `MP_API_KEY` in `site.env` | `build_mp_hull.py` |

Both conda environments must exist (`ENV_MAIN`, `ENV_MLIP` in `site.env`);
`prescreen.sh` switches between them itself.

### One command, end to end

```bash
./scripts/unconstrained_10k_sun.sh
```

Submits two chained SLURM jobs — 10,000 samples as 4 × 2500, then the full
screen — and needs nothing else. Defaults: checkpoint `sc2dscg_ep329`, layer
groups drawn from the training prior, **no `--limit`** (full population), phonons
gated on E_hull. Override with `LABEL=`, `CKPT_DIR=`, `STAB_LIMIT=`,
`GATE_PHONONS=`, `OUT_DIR=`, `RESTRICT_LG=`, `SUN_PART=`, `SUN_TIME=` (see the
script header for all).

**Pick a fresh `LABEL`.** `prescreen.sh` resumes by label: a label that already
has artifacts is resumed, and `prescreen.sh` refuses to continue if they were
made from another `--gen_pt` or predate the stage-1 file. A fresh label is still
the safe choice. Check first:

```bash
ls eval/data/*<label>* eval/runs/*<label>*      # must be empty
```

### Or the two steps separately

```bash
# 1. generate (any count; outputs go to runs/ by default)
python scripts/generation.py \
    --model_path checkpoints/sc2dscg_ep329 --dataset alex_2d \
    --num_batches_to_samples 10 --batch_size 250 \
    --out_dir runs/my_run --label my_run

# 2. screen it (merge first with scripts/merge_gen_pt.py if you sharded)
./eval/prescreen.sh --gen_pt runs/my_run/eval_gen_my_run.pt \
    --label my_run --workers 8 --gate_phonons
```

### Which file holds which number

**`eval/runs/sun_metrics_<label>.json` is authoritative.** Read it, not the log:

| field | meaning |
|---|---|
| `n_generated` | everything sampled |
| `n_valid` | passed `compositional AND structural` validity |
| `geometry_filter.n_geometry_ok` | survived the close-contact + monolayer filter |
| `n_evaluated_for_stability` | had an E_hull verdict |
| `Stable_Ehull_pct` | `{n_determined, n_true, rate_of_determined_pct}` |
| `Stable_EhullGamma_pct` | same triple, **smaller** `n_determined` |
| `SUN_structure_pct`, `SUN_template_pct` | same triple |
| `UN_structure_rate_pct` | uniqueness+novelty, over the **screened** set (valid + geometry filter) |

Every rate carries its own `n_determined`, so no denominator has to be inferred.
They are **not all the same**: `Stable_Ehull_pct` is over the structures with an
E_hull verdict, while `Stable_EhullGamma_pct` and `SUN_structure_pct` are over
that set *minus* any structure that passed E_hull but whose phonon calculation
failed. And none of them is over `n_generated` — for a share of everything
generated, compute `n_true / n_generated` yourself.

Supporting artifacts, same label: `mp_hull_` (E_hull per structure, and it
repeats the same stability rate under `stable_rate_of_determined`), `mlip_energy_`,
`mlip_phonon_`, `relaxed_symmetry_`, `flags_` (per-structure pass/fail), and
`funnel_full_` (stage-by-stage counts). S.U.N. structures are exported as CIFs to
`runs/sun_cifs/<label>/` and `runs/sun_cifs_relaxed/<label>/`.

`prescreen.sh` also prints a summary table at the end of its log —
`runs/logs/*_<jobid>.log` — which is convenient but derives from `funnel_full_`,
so prefer the JSON above for anything quoted.

### What will not reproduce exactly

- **Generation is unseeded.** `scripts/generation.py` exposes no seed and sets
  none, so a rerun gives a statistically equivalent sample, not an identical one,
  and the rates move within their sampling error.
- **The hull is built against the live Materials Project API.** Each run records
  the database version it used (`mp_database_version` in `mp_hull_<label>.json`),
  and that changes over time, so E_hull — and therefore Stable and S.U.N. — will
  drift as MP grows. Always report the recorded version alongside a rate.
- A small number of structures fail relaxation or the phonon calculation
  (`n_hull_failed`, and the gap between the two `n_determined` values). Which ones
  fail is not deterministic either.

For the distributional metrics — JSD_G, W_Thickness, W_ρ, W_Nel — run
`eval/tier1_5_metrics.py` separately; `prescreen.sh` does not compute them and
they need `training_data/alex_2d_all80/test_ori.pt`.

**Layer groups.** Metrics and figures cover the 67 layer groups that are
generated and evaluated (the model is trained on all 80): groups 1-2 and 8-18
(lattice does not require α = β = 90°) are excluded (`common.EXCLUDED_LGS`, from
`conf/data/alex_2d.yaml`).
JSD_G uses those 67 groups plus one "excluded LG" bin (`n_detected_in_excluded_lg`
in the metrics JSON). A structure that relaxes into an excluded group is kept and
labelled: `lg_relaxed_excluded` in `relaxed_symmetry_<label>.json`, the
`relaxed_to_excluded_lg` flag, and one "excl. LG" bar in the layer-group figures.
Comparisons with SLayerGen (all 80 groups) should state this.

## Environments

Two are needed, and `prescreen.sh` switches between them using the names in
`site.env`:

| env (`site.env` name) | used by |
|---|---|
| `ENV_MAIN` (`sc2dscg`) | `export_valid_structures`, `sun_metrics`, `tier1_5_metrics`, `funnel_full`, `relaxed_symmetry`, `export_sun_cifs` |
| `ENV_MLIP` (`sc2dscg-mlip`) | `mlip_relax_energy`, `mlip_phonon`, `build_mp_hull`, `dft_*`, `flags`, `build_flags`, `dump_relaxed_cifs` |

`build_mp_hull.py` queries the Materials Project, so it needs `MP_API_KEY`
(`site.env`) and is the one stage not to run many-at-once.

## Also here

| script | purpose |
|---|---|
| `tier1_5_metrics.py` | the SLayerGen distributional metrics (JSD_G, W_Thickness, W_ρ, W_Nel) |
| `merge_mlip_shards.py` | reassemble sharded relax/phonon runs |
| `subsample_per_lg.py` | trim a merged `.pt` to exactly N structures per layer group |
| `prescreen_unconstrained_10k.sbatch` | merge the 4 generation parts (if needed) and screen — stage 2 of [`../scripts/unconstrained_10k_sun.sh`](../scripts/README.md), and the job `scripts/submit_screening.sh` chains |
| `plot_lg_distribution.py` | grouped bar chart comparing layer-group distributions — training vs stable, vs DFT-stable, or any funnel stages |
| `dft_*.py`, `run_post_dft.sh` | the post-DFT filters — see [`../scripts/dft/FILTERING.md`](../scripts/dft/FILTERING.md) |
| `dft_lg_join.py` | post-DFT layer-group verdicts joined to generated indices (above) |
| `flags.py` / `build_flags.py` | sparse per-structure flag store (default fail; only passers recorded) |
| `make_lg_bars.sh`, `plot_lg_bars_grid.py` | per-layer-group bars: training / S.U.N. / S.U.N.+LG (ML) / S.U.N.+LG (DFT), plus an optional bar for structures whose layer group was raised, one figure per label and a multi-panel grid |
| `layer_group_distribution.py`, `raw_layer_group_distribution.py`, `plot_layer_group_distribution.py` | layer-group distribution of a generated set vs training (counts, then the plot; run from `eval/`) |
| `plot_bond_kde.py` | the nearest-neighbour distance KDEs used by `--bond_source data` |
| `motif_presence/` | motif occurrence in training data and unconstrained output — [`motif_presence/README.md`](motif_presence/README.md) |
| `test_z_export_canonicalization.py` | asserts `layer_symmetry.canonicalize_aperiodic_z` — the shared aperiodic-z export transform every consumer of raw generation output goes through. Run it by hand: `python eval/test_z_export_canonicalization.py` (10 checks, exits non-zero on failure) |

## Comparing layer-group distributions

```bash
./eval/make_lg_figures.sh                       # standard set, every t10k_* label
./eval/make_lg_figures.sh --prefix my_prefix_   # every label starting with my_prefix_
./eval/make_lg_figures.sh --labels t10k_kagome --wait 480
```

Labels are discovered from `eval/runs/mp_hull_<prefix>*.json`, so a new motif
needs no edit. Three figures per label, each with its own `.txt` of the numbers:
`_sun`, `_stable`, `_sun_lg_kept`; without `relaxed_symmetry_<label>.json` they
are binned by the conditioned group and carry a `_by_conditioned` suffix. `check_lg_figures.py` then asserts the invariants and
exits non-zero on violation.

**The standard set uses ONE recording convention**: every statistic is keyed to
the layer group a structure *measurably has as generated*. A relaxed-binned
figure is available on demand (`--by relaxed`) but is deliberately not in the
set — mixing conventions makes the same layer group read differently between
figures, which misleads more than it informs.

One-off figures: `plot_lg_distribution.py --help`. Series: `training`,
`generated`, `screened`, `determined`, `stable` (E_hull+Γ), `stable_ehull_only`,
`sun`, `sun_relaxed` (S.U.N. binned by the layer group after ML relaxation),
`lg_kept` (ML-relaxed keeps its layer group), `_lg_kept` variants of
`stable`/`stable_ehull_only`/`sun`, `dft_stable`, `dft_lg_kept` and
`dft_lg_raised`.

### Three layer groups per structure — choose deliberately

| `--by` | x-axis |
|---|---|
| `generated` *(default)* | the group the structure **measurably has** as generated |
| `conditioned` | the group **requested** |
| `relaxed` | the group after **ML relaxation** (LG 1 = p1 → symmetry lost) |

**Conditioning is only a lower bound on symmetry and can be exceeded**, so
`generated` is the honest label. For example, conditioning a cuprate on LG 49
(p4) can give a structure measurably in LG 55 (p4mm) — the 4-fold axis plus
mirrors, so spglib reports the supergroup: a CuO₂ square plane is itself
p4mm-symmetric and sets a floor the conditioning cannot lower.

**"Keeps its layer group" = `lg_generated == lg_relaxed`** — judged on the
generated group, never the conditioned one, and recorded under the generated
group either way. Conditioned 49 / generated 55 / relaxed 55 → keeps LG 55;
conditioned 49 / generated 55 / relaxed 13 → recorded under 55, does not keep.

### Reading the figures

- Each series normalises to 100% of itself. `--denominator sun` makes measured
  series a share of the S.U.N. total, so a subset reads correctly against its
  parent (`sun_lg_kept` then reads as a share of all S.U.N., not of the kept
  subset). `training` always uses its own scope; the legend names each series'
  denominator.
- `--training_scope generation` shows the training share only for conditioned
  groups — under `--by generated` the axis also holds groups produced unasked
  (supergroups the motif forces), where a training share is not like-for-like.
- `--only_nonzero` keeps every conditioned group even at 0%; a group generated
  for that yielded nothing is a result. `--top N` folds the rest into `other`.
- **Each figure is readable from its axes and legend alone.** The x-axis names
  the basis ("layer group measured on the structure AS GENERATED"), the y-axis
  the normalisation, and every legend entry states what its bars are a
  percentage *of*, with the absolute count — "S.U.N. (% of the N S.U.N.)".
  Red outlines and bold red tick labels mark the requested layer groups; they
  have no legend entry (drawn only when some plotted groups were not
  requested). Each `.txt` repeats the basis on line 1.
- `--theme dark`, `--hatch`, `--table`. `runs/figs/` is convention but `runs/`
  is gitignored, so figures are regenerable rather than tracked.
