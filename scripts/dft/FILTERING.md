# DFT confirmation — coarse structural screening of generated candidates

**This is the only file you need.** It runs start to finish: prepare the inputs,
set up and operate the DFT workflow, collect the results, then screen and
analyse them.

Stage numbers (5, 6, 7, 7b, 8, 9, 10, 10b, 11) match the ones several scripts cite
in their error messages.

---

## Contents

| | Section |
|---|---|
| **read first** | [The method, and what it is not](#the-method-and-what-it-is-not) |
| | [Where things run — two machines, three environments](#where-things-run--two-machines-three-environments) |
| | [The map](#the-map) |
| **Part 1** | [Prepare the DFT inputs](#part-1--prepare-the-dft-inputs-stage-5) (stage 5) |
| **Part 2** | [Set up and run the DFT workflow](#part-2--set-up-and-run-the-dft-workflow-stage-6) (stage 6) |
| **Part 3** | [Collect the DFT results](#part-3--collect-the-dft-results-stage-7) (stage 7) |
| **Part 4** | [Post-DFT screening](#part-4--post-dft-screening-stages-7b11) (stages 7b–11) |
| A | [The pre-DFT prescreen (stages 0–4)](#appendix-a--the-pre-dft-prescreen-stages-04) |
| B | [Selection reference](#appendix-b--selection-reference) |
| C | [Troubleshooting](#appendix-c--troubleshooting) |
| D | [Known gaps, and why the NN is not re-run](#appendix-d--known-gaps-and-why-the-nn-is-not-re-run) |

---

## The method, and what it is not

Read this once before your first run. It is short, and it sets the boundary on
what these numbers may be used for.

### The screening protocol

These DFT relaxations are a **deliberately coarse electronic-structure
treatment for high-throughput structural screening**, following the logic used
in SCIGEN. Their job is to identify promising generated candidates for a later,
more rigorous evaluation — not to determine magnetic ground states or final
thermodynamic quantities.

| choice | setting | why |
|---|---|---|
| functional | PBE + PAW (`GGA: None`, PAW PBE POTCARs) | standard, cheap, adequate for geometry |
| cutoff | `ENCUT = 1.3 × max(ENMAX)` via `PREC: High` | scales with the elements present, no per-structure tuning |
| k-mesh | Γ-centred, **~0.15 Å⁻¹ in-plane**, `kz = 1` | coarse but adequate; no dispersion across ~25 Å of vacuum |
| relaxation | positions **and in-plane lattice**; out-of-plane fixed | the 2D cell should relax in-plane only |
| symmetry | `ISYM: -1`, none imposed | conditioning is a lower bound; let the structure find its own |
| spin | **`ISPIN: 1`, non-spin-polarised, transition metals included** | see below |
| omitted | no SOC, no DFT+U, no magnetic-order enumeration | out of scope at screening |

### Why non-spin-polarised, on purpose

`ISPIN: 1` is a **throughput and robustness tradeoff, not an oversight.**

`ISPIN: 2` costs roughly 2–3× and needs a `MAGMOM` starting guess per
structure. For *generated* candidates that guess does not exist — and pymatgen
only writes `MAGMOM` when the input set's config carries an element table, so
setting `ISPIN: 2` naively leaves VASP defaulting to 1.0 μB on every atom. That
is a bad initialisation for transition metals (high-spin Fe/Mn want ~5 μB) and
converges to a spurious low-spin or non-magnetic state — a wrong answer that
looks converged. Getting it right needs a magnetic-order enumeration per
structure, which is precisely the expensive refinement this stage exists to
avoid.

**Consequence, stated plainly:** for magnetic materials these total energies are
too high. They rank geometry, not magnetism.

### What these energies may not be used for

**Not Materials Project's energy scale, and not a hull.** Beyond `ISPIN: 1`, the
cutoff floats with composition (so two structures are not computed at the same
basis size), and no `LDAU` is applied where MP would use GGA+U.
`MaterialsProject2020Compatibility` would refuse these entries outright, and it
is right to.

This is why **the post-DFT chain carries no hull filter** and screens on
structure alone. All reported Stable / S.U.N. numbers come from the MLIP
prescreen ([Appendix A](#appendix-a--the-pre-dft-prescreen-stages-04)), which
*is* MP2020-corrected and on MP's hull.

If you later want DFT-quality thermodynamics, that is a separate, rigorous
stage: MP-matched settings (PBE with the tag unset, `ENCUT: 520`, `ISPIN: 2`
with MP's MAGMOM and U tables, PAW PBE 5.2 POTCARs, and a static after the
relax). Do not retrofit it onto these runs — rerun them.

### One hard version requirement

`LATTICE_CONSTRAINTS: [True, True, False]` is what pins the out-of-plane
lattice while the in-plane one relaxes under `ISIF: 3`. **It is a VASP ≥ 6
tag.** On an older build VASP ignores unrecognised tags silently, the c-axis
relaxes, and your ~25 Å vacuum collapses — the run "converges" and hands you a
compressed slab. Stage 8 would then drop it and the generator would look at
fault.

Verify before you run:

```bash
strings $(which vasp_std) | grep -c LATTICE_CONSTRAINTS   # expect >= 1
```

Two other tags share this trap: `KPAR` needs VASP ≥ 5.3.2 and `NCORE`
≥ 5.2.13; older builds want `NPAR = ranks / NCORE` instead. On a VASP 5 build
there is no per-axis cell constraint at all, so the only faithful option is
`ISIF: 2` (positions only, cell fixed) — which does not satisfy "relax the
in-plane lattice" and is a different calculation, not a drop-in.

---

## Where things run — two machines, three environments

The split exists so the submission host does not need the heavy
torch/matminer/pyxtal stack just to launch a VASP job.

| Environment | Has | Used for |
|---|---|---|
| `$ENV_MAIN` (`sc2dscg`) | `torch`, `torch_geometric`, `hydra`, `matminer`, `pyxtal`, `ase`, `smact`, `pymatgen` | **Part 1** — `prepare_dft_inputs.py` (cluster) |
| `$ENV_MLIP` (`sc2dscg-mlip`) | `orb-models`, `phonopy`, `mp_api`, `pymatgen`, `ase` | **Part 4** — the post-DFT filters (cluster) |
| `$ENV_DFT` (`environment_dft.yml`) | `jobflow`, `jobflow-remote`, `atomate2`, `custodian`, `pymatgen` | **Parts 2–3** — `workflow_DFT.py`, `extract_dft_results.py` (**local**); also the band-structure runs (`bands/`) |

Do **not** cross them. Each script imports only what its own environment
provides; that is the point of the split. If you find yourself wanting to
`pip install torch` into the DFT env to make one script "just work", something
has gone off the rails.

Two specific traps:

- **`prepare_dft_inputs.py --geometry as_generated` needs `$ENV_MAIN`, not
  `$ENV_MLIP`.** It imports `eval/common.py` → `scripts/eval_utils.py` →
  `hydra`, which only the main env has. In the MLIP env it fails with
  `ModuleNotFoundError: No module named 'hydra'`.
- **pymatgen versions may differ** between `$ENV_MAIN` and the DFT env.
  Pickled `Structure` objects are usually readable across nearby versions; if
  `load_lattice_data.py` fails to unpickle on the local machine, check that gap
  first.

Where the files end up:

| File | Written on | Lives at |
|---|---|---|
| `saved_data_before_DFT_<input_set>/{atoms_list_lattice,num_list_lattice}.pkl`, `selection.json` | cluster | `saved_data_for_DFT/` (or wherever you ran Part 1); copy to the local machine |
| `dft_results_<label>.json.gz` | **local**, then copied | `<repo>/eval/data/` on the cluster |
| `dft_results_<label>_monolayer_dedup_symm[_cn].json.gz` | cluster | `<repo>/eval/data/` |

The post-DFT filters read a relative `--input` from `eval/data/`; an absolute
path works from anywhere.

---

## The map

| # | Stage | Script | Env | Machine | Output |
|---|---|---|---|---|---|
| 0 | Generate | `scripts/[constrained_]generation.py` | `$ENV_MAIN` | cluster | `runs/eval_gen_<label>.pt` (campaign; a direct run is named by motif) |
| 1 | Export valid | `eval/export_valid_structures.py` | `$ENV_MAIN` | cluster | `eval/data/valid_structures_<label>.json` |
| 2 | MLIP relax | `eval/mlip_relax_energy.py` | `$ENV_MLIP` | cluster (GPU) | `eval/runs/mlip_energy_<label>.json` |
| 3 | MLIP hull, then Γ phonons | `eval/build_mp_hull.py`, `eval/mlip_phonon.py` | `$ENV_MLIP` | cluster (phonons on GPU) | `eval/runs/{mp_hull,mlip_phonon}_<label>.json` |
| 4 | S.U.N., flags, export | `eval/sun_metrics.py`, `eval/relaxed_symmetry.py`, `eval/export_sun_cifs.py`, … | `$ENV_MAIN` / `$ENV_MLIP` | cluster | `eval/runs/{sun_metrics,flags,…}_<label>.json`, `runs/sun_cifs/<label>/` |
| **5** | **Pick DFT candidates** | `scripts/dft/prepare_dft_inputs.py` | `$ENV_MAIN` | cluster | `saved_data_before_DFT_<input_set>/*.pkl` |
| **6** | **Submit VASP** | `scripts/dft/workflow_DFT.py` | `$ENV_DFT` | **local** | jobs in jobflow-remote |
| **7** | **Collect DFT** | `scripts/dft/extract_dft_results.py` | `$ENV_DFT` | **local** | `dft_results_<label>.json.gz` |
| **7b** | Verify submitted geometry | `eval/dft_repair_initial_structure.py` | `$ENV_MLIP` | cluster | in place |
| **8** | Drop non-monolayers | `eval/dft_monolayer_filter.py` | `$ENV_MLIP` | cluster | `..._monolayer.json.gz` |
| **9** | Duplicates | `eval/dft_dedup.py` | `$ENV_MLIP` | cluster | `..._dedup.json.gz` |
| **10** | Symmetry change | `eval/dft_symmetry_check.py` | `$ENV_MLIP` | cluster | `..._symm.json.gz` |
| **10b** | Targeted C_n retained | `eval/dft_cn_filter.py` | `$ENV_MLIP` | cluster | `..._symm_cn.json.gz` |
| **11** | Survivor CIFs | `eval/dft_survivors_to_cif.py` | `$ENV_MLIP` | cluster | `runs/dft_cifs/<dft_label>/` |
| — | Join to generated indices (figures) | `eval/dft_lg_join.py` | `$ENV_MLIP` | cluster | `eval/runs/dft_lg_<generation label>.json` |

Stages 7b–11 run in one command: `eval/run_post_dft.sh` (Part 4).

Stages 0–4 are the **MLIP prescreen** (rows 1–4 summarise `eval/prescreen.sh`'s
eight stages; its own numbering is in `eval/README.md`) — cheap, and where every reported
Stable/S.U.N. number comes from ([Appendix A](#appendix-a--the-pre-dft-prescreen-stages-04)).
Stages 5–11 are the **DFT structural confirmation** of a chosen subset. Only
the prescreen scores against the Materials Project hull.

---

# Part 1 — Prepare the DFT inputs (stage 5)

Run from the repo root, not `scripts/dft/` — these scripts use relative imports.

`workflow_DFT.py` does no filtering. It unpickles `{tag: [pymatgen Structure]}`
and `{tag: [n_atoms]}` and submits each structure. So choosing what goes to DFT
is an **input-file question, not a pipeline change**, and
`prepare_dft_inputs.py` writes those two files for whatever subset you want.

It selects using the per-structure flags the prescreen already computed, so no
filter is recomputed and nothing is silently re-filtered.

### 1. See what you can choose, with live counts

```bash
conda activate $ENV_MAIN          # sc2dscg
cd <repo>

python scripts/dft/prepare_dft_inputs.py --label <label> --tag <tag> --list
```

`<label>` is the prescreen label of a generated population (the `--label` you
gave `eval/prescreen.sh`, e.g. `t10k_kagome` for the kagome constrained
campaign); `<tag>` is the short motif name used in the DFT job names
(`cuprate`, `lieb_au`, `lieb_ag`, `kagome`).

```
  --select             n   description
  --------------------------------------------------------------------
  novel-stable       300   stable AND novel vs the training set
  screened        20,000   everything past validity + the geometry filter (large)
  stable           1,000   stable: E_hull < 0.2 AND Gamma-phonon-stable
  stable+lg          100   stable AND kept its layer group through ML relaxation
  stable-no-lg       900   stable but LOST its layer group (the control set)
  sun                300   S.U.N.: stable, unique and novel
  sun+lg              30   S.U.N. AND kept its layer group
```

(Illustrative output: the counts are made up; yours come from your own run.
`sun` is the default selection.)

A selection shown as `n/a` is missing a flag, and the message names which one.

### 2. Write the inputs

The default selection is S.U.N. (stable, unique and novel). The paper's DFT
set used **`--select sun+lg --geometry as_generated`**: S.U.N. structures that
also kept their layer group through the ML relaxation, submitted in their
as-generated geometry.

```bash
python scripts/dft/prepare_dft_inputs.py \
    --label <label> --tag <tag> \
    --select sun+lg --geometry as_generated \
    --gen_pt runs/eval_gen_<label>.pt \
    --out_dir saved_data_for_DFT/saved_data_before_DFT_<input_set>
```

**The directory must be named `saved_data_before_DFT_<input_set>`** —
`load_lattice_data.py` only finds that pattern, and `<input_set>` becomes the
prefix of every DFT job name (Part 2).

Writes into `<out_dir>`:

| file | contents |
|---|---|
| `atoms_list_lattice.pkl` | `{tag: [Structure, ...]}` — what `workflow_DFT.py` reads |
| `num_list_lattice.pkl` | `{tag: [n_atoms, ...]}` |
| `selection.json` | the selection, the geometry, and every `source_indices` entry |

Check the printed selected count is not zero.

#### Several motifs in one submission

`--append` merges a tag into an existing `--out_dir` instead of overwriting it,
so one directory — and one submission — can carry every motif. **Dict order is
insertion order, and `workflow_DFT.py` submits in that order**, so run the
motifs in the order you want them queued:

```bash
D=saved_data_for_DFT/saved_data_before_DFT_<input_set>
for spec in cuprate:t10k_cuprate lieb_au:t10k_lieb_tetra_au lieb_ag:t10k_lieb_tetra_ag kagome:t10k_kagome; do
    TAG=${spec%%:*}; LBL=${spec##*:}
    EXTRA=""; [ -d "$D" ] && EXTRA="--append"
    python scripts/dft/prepare_dft_inputs.py \
        --label "$LBL" --tag "$TAG" \
        --select sun+lg --geometry as_generated \
        --gen_pt "runs/eval_gen_${LBL}.pt" --out_dir "$D" $EXTRA
done
```

gives one directory whose `atoms_list_lattice.pkl` holds
`{'cuprate': [...], 'lieb_au': [...], 'lieb_ag': [...], 'kagome': [...]}`. Re-running a tag
replaces it. Each run prints the tags now present, in order.

`selection.json` is **keyed by tag** in this layout, one provenance record each.

> **Keep `selection.json` and the `.pkl` files.** DFT records carry only
> `uuid`/`job_name`, so these are the link from a DFT result back to the
> screened structure it came from: stage 7b and `eval/dft_lg_join.py` both
> read them.

### Which geometry gets submitted

| `--geometry` | what gets DFT-relaxed | use when |
|---|---|---|
| `relaxed` | the **ML-relaxed** structure — the geometry whose E_hull and Γ-phonons were computed, from `mlip_energy_<label>.json` | you want DFT to continue from what the MLIP already relaxed |
| `as_generated` *(default)* | the raw generated structure from the `.pt`. **Requires `--gen_pt`.** | you want DFT to relax the model's own output |

**Selection and geometry are independent.** The filters are always evaluated on
the relaxed geometry — that is where stability was measured — while
`--geometry as_generated` exports the original structure for each selected
index. Indices in the flag files are **global generation indices**, so selected
structure *k* is exactly `gen_pt[source_indices[k]]`.

The two geometries can differ substantially — ML relaxation often changes the
layer group. If you selected on stability and want DFT to confirm *that* verdict, `relaxed`
is what you mean.

Every argument and the raw-flag `--require`/`--exclude` form are in
[Appendix B](#appendix-b--selection-reference).

---

# Part 2 — Set up and run the DFT workflow (stage 6)

## 2.1 Copy to the submitting machine

Copy the whole `<out_dir>` to the local machine, next to `workflow_DFT.py` and
`load_lattice_data.py` — **all three in one directory**, because
`load_lattice_data.py` resolves `saved_data_*` relative to the working
directory.

## 2.2 Edit two lines

In the `USER SETTINGS` block near the top of `workflow_DFT.py`:

```python
special_lattice_list = ['cuprate', 'lieb_au', 'lieb_ag', 'kagome']   # the --tags
input_set = "my_input_set"                    # -> saved_data_before_DFT_my_input_set
```

`special_lattice_list` must be the keys of `atoms_list_lattice.pkl`, and
`input_set` must be your `--out_dir` suffix. **These are the only inputs you need
to change in this file.**

`input_set` does two things. It is passed to the loader (`load_lattice_data`'s
`input_set`), and it prefixes every job name: `<input_set>__<tag>_<i>th_struct`, e.g.
`my_input_set__cuprate_0th_struct`. Two DFT runs therefore never share a job name, and
their results can be collected separately by name (Part 3). Use a new
`input_set` for every run.

Pinning it matters: without an `input_set` the loader globs
`saved_data_before_DFT_*` and takes `sorted(...)[-1]` — the **alphabetically**
last, not the newest — so a stray leftover directory can silently win. Pin it.

**On ordering.** Jobs are built and submitted in `special_lattice_list` order,
so they enter the queue in it and a roughly FIFO scheduler starts them in it —
put your cheapest arm first to validate the chain fast. It is **not a barrier**:
`Flow(all_jobs)` declares no inter-job dependencies, so trailing jobs of one
motif can still be running when the next motif starts. A hard barrier needs
jobflow dependencies (which idle nodes at each boundary) or `jf job
set-priority`, and is usually not worth it.

**The INCAR and k-mesh below `# --- Setup ---` implement the screening
protocol** described in [The method, and what it is not](#the-method-and-what-it-is-not),
and every choice is commented at the setting itself; treat those comments as the
spec. The jobflow-remote `exec_config`/`worker` names are read from
`$JFR_EXEC_CONFIG` / `$JFR_WORKER` (see 2.3).

If you later need MP-comparable energies, do not edit these settings into an
MP-matched set piecemeal: rerun with a proper MP-matched input set. Both are
PBE, but the geometries here were relaxed under different settings (no +U,
`ISPIN: 1`, a floating `ENCUT`, a POTCAR set not pinned to MP's).

## 2.3 Setting the DFT run time (no jobflow-remote experience needed)

### What jobflow-remote is, in one paragraph

`workflow_DFT.py` does not talk to a scheduler. It builds a list of VASP jobs
and hands them to **jobflow-remote**, a tool that keeps its own description of
your cluster in a config file and does the submitting for you. You describe the
cluster *once* in that file; the script only names which description to use. So
**the wall time is a property of your jobflow-remote setup, not of this repo** —
there is no wall time anywhere in `workflow_DFT.py`, and grepping for one will
find nothing.

The last line of the script names two things from that config, both taken
from the environment (set them in `site.env`, or export them by hand on the
machine you submit from):

```python
jobflow_remote.submit_flow(master_flow, exec_config=exec_config,  # $JFR_EXEC_CONFIG, default "VASP_config"
                           worker=worker)                         # $JFR_WORKER, required
```

| name | what it means | wall time here? |
|---|---|---|
| `worker` (`$JFR_WORKER`) | **which machine** to run on, and **what resources** to ask the scheduler for | **yes** |
| `exec_config` (`$JFR_EXEC_CONFIG`) | **how to set up the shell** there — module loads, exports, the VASP executable | no |

Both must already exist in your config; this script never creates them.

### Step 1 — find your config file

The CLI is `jf`. On the machine you run `workflow_DFT.py` from:

```bash
conda activate $ENV_DFT
jf project list      # lists your projects and the file backing each one
```

The file is normally `~/.jfremote/<project-name>.yaml`. If `jf project list`
shows nothing, no project exists yet and DFT submission has never worked from
this machine — that is a setup task, not a wall-time change; `jf project
generate --help` creates a skeleton, and the jobflow-remote docs cover it.

### Step 2 — edit the wall time

Open that YAML and find your worker under `workers:`. Everything under
`resources:` is passed straight to the scheduler, so on SLURM the wall-time key
is `time`, written `HH:MM:SS` or `D-HH:MM:SS`:

```yaml
workers:
  my_cluster:               # <-- this name is what JFR_WORKER must be
    scheduler_type: slurm
    work_dir: /path/on/the/remote/cluster
    resources:
      partition: <your partition>
      nodes: 1
      ntasks: 32
      time: '24:00:00'        # <-- the DFT wall time
```

Only `time` needs changing to give the runs longer. Keep the quotes — bare
`24:00:00` is not a YAML string.

If your file looks different from the above, trust your file: worker layouts
vary between jobflow-remote versions. `jf project show` prints the config as
jobflow-remote actually resolved it, which is the authoritative view.

### Step 3 — make the change take effect

jobflow-remote submits through a background process called the **runner**, which
reads the config at start-up. After editing, restart it, or the old wall time
stays in force:

```bash
jf project check      # validates the config and the connection to the cluster
jf runner stop
jf runner start
```

### Step 4 — choosing a sensible number

**Short answer: 24 hours per structure, one full node each.** Most structures
finish far sooner; the headroom is for the slowest motif (large cells, many
plane waves) and for anything that runs toward the `NSW` ceiling.

#### Why one node per structure

If your partition is **`OverSubscribe=NO`**, a node is never shared between
jobs, so asking for part of a node still blocks all of it. The unit of work is
then **one full node per structure**, and the INCAR's `KPAR: 16` / `NCORE: 4`
are sized for a 128-core node: 128 ranks → 8 per k-group → `NPAR: 2`. Adapt
`KPAR`/`NCORE` (ranks must be a multiple of `KPAR × NCORE`) to your nodes.

Check your partition:

```bash
scontrol show partition <name> | tr ' ' '\n' | grep -E 'OverSubscribe|MaxTime'
```

#### The estimate

Measure before you plan: run a small pilot (a few structures per motif) and read
the per-SCF `LOOP` time and the wall time per ionic step from the VASP output.
Plan with the wall time, which includes setup, I/O and per-ionic overhead.

**Cost differs between motifs more than cell size suggests.** `KPAR: 16`
parallelises the k-loop almost perfectly, so many k-points on a small cell cost
little, while a larger cell with fewer k-points but more plane waves, spread over
fewer ranks per group, can be several times slower. The useful predictor is
`ceil(N_k / KPAR) × N_bands × N_PW`, **not** `N_k × N_bands × N_PW`.

**Loosening the k-spacing helps only up to `KPAR`.** A coarser `dk` reduces
`ceil(N_k / KPAR)`, but once a structure has fewer than 16 k-points it cannot use
all 16 groups, so loosening further buys little and starts idling the node.

**The slowest motif sets the bill.** Multiply each motif's per-structure time by
its number of structures; if the total is too large, measure that motif's
ionic-step count first and treat `EDIFFG` (e.g. −0.05) as the lever, which is
cheap to test on one structure. Trimming its selection (for example from `sun`
to `sun+lg`, the paper's choice) is the other option, at the cost of coverage.

#### Why a too-short wall time is worse than it looks

`NSW: 150` is the ceiling and `LWAVE: False` means **no restart file**, so a
wall-time kill loses the entire run. Worse, it produces an unconverged result
that `extract_dft_results.py` correctly reports as *not converged* — which is
indistinguishable from a structure that genuinely would not relax. A short wall
time quietly converts a scheduling problem into a fake physics result. If
unconverged runs appear, check the wall time before believing the chemistry.

Where the partition's `MaxTime` allows it (check with `sinfo -o "%P %l"`), a
generous request costs only a little backfill priority.

## 2.4 Submit

```bash
conda activate $ENV_DFT
cd /path/to/where/you/copied/everything
export JFR_WORKER=<your worker>          # and JFR_EXEC_CONFIG if not "VASP_config"
python workflow_DFT.py
```

There are no command-line flags — everything is either the `USER SETTINGS`
edit or the DFT/submission settings.

Then monitor:

```bash
jf job list           # your jobs and their states
jf job info <id>      # one job in detail, including the resources it was given
```

Resources are attached to a job **when it is submitted**, so a later wall-time
change does not reach jobs already queued. To extend those without resubmitting:

```bash
jf job set-resources --time 48:00:00 -q '{"state": "READY"}'
```

If a subcommand name differs on your version, `jf --help` and `jf job --help`
list what you actually have.

## 2.5 What submission produces

Written to the current working directory:

- `workflow_DFT_submission_<date>-<time>.log` — full run log, also streamed to
  stdout.
- `DFT_outputs_<date>-<time>.pkl` — a pickled `dict` mapping
  `"<i>th DFT result of <tag> lattice"` → job UUID, for every tag.

The VASP results themselves are tracked by your jobflow-remote project/database,
not written anywhere by this script. Collecting them is Part 3.

---

# Part 3 — Collect the DFT results (stage 7)

```bash
conda activate $ENV_DFT
cd <repo>/scripts/dft

# one file per tag; <dft_label> is your name for it, e.g. <tag>_10k
python extract_dft_results.py --label <dft_label> --name_regex '^<input_set>__<tag>_.*struct'
```

Anchor the pattern on the run prefix (`^<input_set>__`): an unanchored
`'<tag>_.*struct'` also matches the jobs of every other input set.

Queries the jobflow-remote JobStore, keeps only converged tasks, and writes one
`dft_results_<dft_label>.json.gz`. `--from_dirs DIR ...` parses `vasprun.xml(.gz)`
directly instead, if the database is unreachable. Other flags: `--project`,
`--query`, `--limit`, `--out_dir`, `--keep_unconverged`, `--verbose`.

Then copy that one file to the cluster:

```bash
scp dft_results_<dft_label>.json.gz you@cluster:<repo>/eval/data/
```

### Validating a pilot — no OUTCAR needed

Under jobflow/atomate2 the run directory may not survive, and you should not
depend on it. **Everything needed to validate a run is in the TaskDoc**, so
collect with a distinct label and read the JSON:

```bash
conda activate $ENV_DFT
cd ~/dft_pilot
python <repo>/scripts/dft/extract_dft_results.py --label pilot
```

→ `dft_results_pilot.json.gz`. Then:

```python
import json, gzip
for r in json.load(gzip.open("dft_results_pilot.json.gz"))["results"]:
    inc = r["incar_of_record"]
    print(f'{r["formula_pretty"]:>12}  '
          f'c {r["vacuum"]["c_initial_A"]:.2f} -> {r["vacuum"]["c_final_A"]:.2f} A  '
          f'preserved={r["vacuum"]["c_preserved"]}  '
          f'ENCUT={inc.get("ENCUT")}  '
          f'LATTICE_CONSTRAINTS={inc.get("LATTICE_CONSTRAINTS")}  '
          f'ionic={r["convergence"]["n_ionic_steps"]}  '
          f't_scf={(r.get("timing") or {}).get("t_per_scf_s")}s')  # no timing with --from_dirs
```

Check these three, in this order of severity:

**1. Did the vacuum survive?** `vacuum.c_preserved` must be `true`
(`c_change_frac` within ±1%). If `incar_of_record.LATTICE_CONSTRAINTS` is
**absent** even though you submitted it, your VASP is older than 6 and dropped
the tag silently — `ISIF: 3` then relaxed the c-axis and collapsed the vacuum,
while the run still reported success. Stop and fix the VASP version; every
downstream number would be meaningless.

**2. Is ENCUT what the protocol predicts?** `incar_of_record.ENCUT` should be
`1.3 × max(ENMAX)` for that structure's POTCARs — around 520 eV when O/N/C/F is
present, 250–350 eV otherwise. This is the one place `PREC: High` is confirmed
to mean what the protocol claims.

**3. How long will the full set take?** `timing.t_per_scf_s` is the factor that
cannot be predicted from structure alone. Total per structure is roughly

    total ≈ n_scf_total × t_per_scf_s

so **1–2 h per structure needs `t_per_scf_s` ≲ 16 s**. Also watch
`convergence.n_ionic_steps`: heading toward `NSW: 150` rather than 30–40 means
`EDIFFG` is still too tight for these geometries, and −0.05 is the cheap fix.

> **Run and collect the pilot BEFORE submitting the full set.** If the pilot and
> the full run use the same `input_set`, the pilot's `<input_set>__cuprate_0th_struct`
> collides with the full run's first cuprate structure and `--name_regex` cannot
> separate them; give the pilot its own `input_set`.
> Keep the pilot's `DFT_outputs_<date>-<time>.pkl` — it holds the exact job
> UUIDs, which stay unambiguous afterwards.

If the run directories *do* survive on your worker, `jf job info <id>` reports
`dir_name` and the files are usually gzipped, so `zgrep 'LOOP:' OUTCAR.gz`
works too. Prefer the TaskDoc route: run directories get cleaned, the database
does not.

### What convergence means here

A record counts as converged when the task reached a successful state **and**,
where the data survives in the TaskDoc, both loops converged — VASP exits early
on success, so `n_ionic_steps < NSW` and the last ionic step used fewer than
`NELM` electronic steps. atomate2 sometimes strips `ionic_steps`; when that
happens the check falls back to the task state and records which basis it used
in `convergence.basis`, so a later reader is never guessing.

### What gets stored

Per structure: the relaxed structure, the **uncorrected** VASP total energy, and
the real provenance the correction needs — `run_type`, `is_hubbard`, `hubbards`,
`potcar_spec`, `oxide_type`, plus an `incar_of_record` block (GGA, ENCUT, ISPIN,
LDAU*, …) so you can inspect any run later without reopening it. The MP2020
correction is applied only by the optional `eval/dft_hull_energy.py`, for
MP-compatible runs (see [No hull filter here, by design](#no-hull-filter-here-by-design)).

### Why `.json.gz` and not `.pt`

A `.pt` needs torch, and the local jobflow-remote env deliberately has none. One
`.json.gz` is one inode either way, opens on both machines without torch, and is
the same container Alexandria ships its own 2D dump in
(`alexandria_2d_*.json.bz2`).

---

# Part 4 — Post-DFT screening (stages 7b–11)

The intended order is:

    collect (7) -> VERIFY SUBMITTED GEOMETRY (7b) -> non-monolayers (8)
      -> duplicates (9) -> layer group (10) -> C_n (10b) -> CIFs (11)

Each stage reads the previous stage's `.json.gz` and writes the same shape, so
the chain composes and any stage can be skipped.

**Stage 7b needs the DFT input set; nothing else does.** If you only have the
extracted results — a published checkout, someone else's data — you can still
run the whole screen:

| you want | needs the DFT input set? |
|---|---|
| stage 8 (monolayer), 9 (dedup), 10b (C_n) | no |
| every `*_relaxed.cif` | no |
| stage 10 verdicts you can **trust** | yes |
| `*_initial.cif`, i.e. unrelaxed vs relaxed | yes |

Without it the driver says so, runs everything unaffected, and skips the
`*_initial.cif` exports rather than writing geometries it cannot vouch for.

## Run it in one command

Everything in Part 4, for any number of motifs:

```bash
conda activate $ENV_MLIP
./eval/run_post_dft.sh --input-set saved_data_for_DFT/saved_data_before_DFT_<input_set> \
    cuprate:<dft_label_cuprate> lieb_au:<dft_label_lieb_au> \
    lieb_ag:<dft_label_lieb_ag> kagome:<dft_label_kagome>
```

Each argument is `<tag>:<dft_label>`, where `<dft_label>` is what you gave
`extract_dft_results.py --label`, so it reads
`eval/data/dft_results_<dft_label>.json.gz`. The tag selects the targeted C_n from
`REQUIRED_CN` in `../../eval/dft_cn_filter.py`; **any motif in that table works
with no edit to any script.**

Options:

| flag | effect |
|---|---|
| `--input-set DIR` | the `saved_data_before_DFT_<input_set>` set that was submitted (relative or absolute) |
| `--skip-verify` | skip stage 7b entirely |

Without `--input-set` the alphabetically last `saved_data_before_DFT_*` under
the repo is used if one exists, so pass it explicitly. **It is optional** — see the table above
for exactly what you lose without it.

You get, under `runs/dft_cifs/<dft_label>/`:

    <tag>_<idx>_<formula>_initial.cif     the geometry submitted to VASP
    <tag>_<idx>_<formula>_relaxed.cif     what VASP produced
    manifest_initial.json, manifest_relaxed.json
    symmetry_increased/                   structures that gained symmetry

The rest of Part 4 explains each stage. Read it if a number looks wrong, or if
you want to run the stages individually.

## Stage 7b — verify the geometry you actually submitted

```bash
# check only, writes nothing; exits non-zero if a repair is needed
python eval/dft_repair_initial_structure.py --check \
    --input eval/data/dft_results_<label>.json.gz

# repair in place (idempotent, safe to re-run)
python eval/dft_repair_initial_structure.py \
    --input eval/data/dft_results_<label>.json.gz
```

**Optional, but run it every time you can.** It is cheap and a no-op when the
data is already correct. It needs the DFT input set; if you do not have that,
pass `--skip_missing` (the driver does this for you) and the run continues —
stages 8, 9 and 10b are unaffected, and so is every `*_relaxed.cif`. What you
give up is the unrelaxed-vs-relaxed comparison: stage 10's verdicts become
unverified, and `*_initial.cif` is not written.

When the input set *is* available, skipping 7b corrupts stages 10 and 11 in a
way that is invisible in their output.

**What goes wrong.** Every record holds `structure` (DFT-relaxed) and
`initial_structure`, and the whole point of stages 10 and 11 is to compare
them. That comparison is meaningful only if `initial_structure` is what you
submitted. `extract_dft_results.py` prefers emmet's `orig_inputs.poscar`, which
is captured *before* any correction — but atomate2 fills that field from
`POSCAR.orig` files in the run directory, and **those frequently do not survive
into the jobflow store.** It then falls back to `task.input.structure`, which is
parsed *from the calculation*: when custodian hits an error it copies
`CONTCAR` → `POSCAR` and reruns, so for every restarted job that fallback is a
**partially relaxed** cell.

Every job custodian restarted is affected, and the symptoms are quiet: the
in-plane change on relaxation looks much smaller than it really is, and a flat
submitted plane appears already buckled. Layer-group verdicts may happen to
survive, but that is luck, not a guarantee.

**How it is fixed, and why that is safe.** The structures you submitted are
still on disk, in the `saved_data_before_DFT_<input_set>/` set that
`workflow_DFT.py` read. `workflow_DFT.py` names each job
`<input_set>__<tag>_<i>th_struct`, where `i` enumerates that tag's structures in
that set — so the tag and the index come straight from the job name, and
nothing needs configuring per input set. A file holding several tags is handled
in one pass.

The mapping is **verified, not trusted**: the reduced formula of input entry `i`
must equal the record's, for every record, or the file is left untouched.
Pointing it at the wrong input set fails loudly:

    REFUSING TO WRITE ...: <input_set>__cuprate_2th_struct holds <formula A>, but
    entry 2 of 'cuprate' in saved_data_before_DFT_<other_set> is <formula B>.

Only `initial_structure`, `initial_structure_source` and the `vacuum` check
change. `structure`, energies and convergence flags are never touched.

**Check `initial_structure_source` if you are unsure.** It records where the
geometry came from:

    dft_input_set:saved_data_before_DFT_<input_set>[<i>]   <- repaired, trustworthy
    orig_inputs.poscar                                <- correct as extracted
    input.structure (FALLBACK: may be a post-restart geometry)   <- NOT verified

**One thing 7b cannot fix:** `n_ionic_steps` still counts only the final VASP
leg, so a restarted job under-reports how many steps it really took. That
information is not in the store.

## Stage 8 — drop structures that stopped being monolayers

The prescreen tested the *as-generated* geometry. VASP then moved the atoms, and
relaxation can change the answer — a layer can buckle into a 3D-connected
network or split in two. Neither is a 2D material, so re-apply the same test to
the geometry you actually got, before anything downstream trusts it.

```bash
conda activate $ENV_MLIP
cd <repo>/eval

python dft_monolayer_filter.py --input data/dft_results_<dft_label>.json.gz
```

→ `data/dft_results_<dft_label>_monolayer.json.gz`, same shape as the input. Every
record keeps a `monolayer` block recording the verdict and cutoff, so a later
reader never has to guess.

`--variant alex2d` (default, k=2.342) matches the prescreen's own recalibration;
`--variant c2db` uses the literature k=1.35 and is far more aggressive. Use
`--keep_all` to annotate without dropping, i.e. to see the pass rate first.

## Stage 9 — collapse duplicates

Pre-DFT uniqueness compared the *as-generated* geometries. Relaxation pulls
structures downhill, so two samples that started apart can land in the same
minimum — one material counted twice.

```bash
python dft_dedup.py --input data/dft_results_<dft_label>_monolayer.json.gz
```

Same convention as the pre-DFT check — `StructureMatcher(ltol=0.2, stol=0.3,
angle_tol=5)`, bucketed by reduced formula — with the tolerances imported from
`tier1_5_metrics.py` so the two cannot drift apart. `--keep lowest_energy`
(default) keeps the lowest DFT energy per atom in each group, which is the
meaningful representative now that the energies are real; `--keep first`
reproduces the pre-DFT convention. Only duplicates *within* this set are
removed — novelty against the training set is a separate question, not answered
here.

## Stage 10 — did relaxation change the symmetry?

Each record carries both the submitted and the relaxed geometry, so this needs
no extra input — **provided stage 7b has run**, or the "submitted" side may be
a half-relaxed cell.

```bash
python dft_symmetry_check.py --input data/dft_results_<dft_label>_monolayer_dedup.json.gz
```

Two descriptors are measured on each geometry.

**Layer group (1–80) — the primary answer,** because these are 2D materials.
Detected with spglib via `sc2dscg.common.layer_symmetry`, the same call the
pre-DFT stage (`eval/relaxed_symmetry.py`) uses, so pre- and post-DFT numbers
are directly comparable. Classified:

| verdict | meaning |
|---|---|
| `preserved` | same layer group |
| `increased` | different group with **more** point operations |
| `lowered` | different group with **fewer** point operations |
| `changed` | different group, same number of point operations — a sideways move |
| `unknown` | one side could not be analysed |

Layer-group *numbers* carry no hierarchy — 77 is not "more" than 70 — so the
direction is decided by the group **order**, the number of distinct point
operations (centring vectors are not counted, so p4 → cmm2 is 4 → 4,
`changed`). A larger order does not by itself prove a supergroup.

**Space group — secondary, reference only.** It is the 3D group of the
vacuum-padded slab, hence a proxy. It is still reported because stage 10b
operates on 3D operations and because `raised`/`lowered` is well defined for it.

**It annotates by default and drops nothing.** Symmetry lowering under
relaxation is usually real physics — Jahn-Teller and Peierls distortions are
exactly this — so discarding it would throw away the interesting cases. Use
`--drop_lg_changed` to keep only `preserved` + `increased` (the 2D-appropriate
filter), or `--drop_changed` / `--drop_lowered` to filter on the space group.
The three are mutually exclusive.

**An increase is a result, not a failure.** Relaxing into a more symmetric cell
means the generated structure was a slightly distorted version of something
real and DFT found the real thing. Those records are kept even under
`--drop_lg_changed`, and stage 11 files them separately.

**Preserved symmetry does not mean a preserved motif.** Two traps worth knowing:

- A structure can stay in layer group 55 (`p4mm`) while its CuO₂ plane
  **buckles**: `p4mm` is polar and has no horizontal mirror, so buckling costs no
  symmetry. If a flat plane is what you want, test flatness directly.
- A structure that is `P-4m2` (#115) before *and* after makes stage 10 say
  `preserved` — but `P-4m2`'s highest rotation is the **improper S₄**
  (det = −1), never a proper C₄. This is exactly why stage 10b scans operations
  explicitly instead of trusting a symmetry label.

The layer group measured here is the one the submitted geometry actually has,
not the one the sample was **conditioned on** at generation. Those usually agree
but need not. DFT records carry no conditioning metadata; `eval/dft_lg_join.py`
maps each record back to its generated index (and hence its conditioned group)
through the input set's `selection.json`. The pre-DFT equivalent is
`eval/relaxed_symmetry.py`, which measures the layer group after the ML
relaxation and compares it with the generated structure's.

> **Ordering caveat.** Stage 9's `StructureMatcher` tolerance is
> looser than stage 10's `symprec`, so two structures that differ in space group
> can still be collapsed as duplicates before the symmetry check sees them.
> For example, a pair that stage 10 would report as P4/m and Pm can be a single
> group for stage 9. If you care about symmetry-distinct near-duplicates, run stage 10
> first (stage 9's tolerances are fixed to `tier1_5_metrics.py`'s `SM_*` values).

## Stage 10b — did the motif keep its targeted rotation? (**drops by default**)

```bash
conda activate $ENV_MLIP           # from eval/, like stages 8-10
python dft_cn_filter.py \
    --input data/dft_results_<dft_label>_monolayer_dedup_symm.json.gz \
    --motif <tag>
```

Stage 10 compares layer groups and only annotates. This stage asks the
narrower question the motif actually cares about — **is the out-of-plane C_n
rotation the motif was built around still present?** A kagome sample that has
lost its three-fold axis is no longer a kagome motif, whatever else it became.
So unlike stage 10, **this one drops by default**; pass `--keep_all` to annotate
only.

It needs no conditioning metadata — only the motif's `required_cn`, a property
of the template:

| motif | required C_n |
|---|---|
| `cuprate` | 2 or 4 |
| `kagome` | 3 |
| `lieb_tetra_au`/`lieb_au`, `lieb_tetra_ag`/`lieb_ag` | 2 or 4 |

The values are the templates' `required_cn` in `motif_constraints.py`.

The test requires a **proper** rotation (`det(R) = +1`): a vertical mirror σ_v
also fixes the z axis and has order 2, but it is not a C₂.

Every record gains `retains_target_cn` (`true`/`false`/`null` when undetermined)
and the output carries a `cn_filter` block with the counts. Stage 10b needs the
motif in `REQUIRED_CN` (in `eval/dft_cn_filter.py`).

**Why this filter exists at all:** relaxation can remove the targeted rotation.
Without this stage, structures that no longer carry the motif's defining
symmetry would be reported as motif results.

## Stage 11 — export the survivors as CIFs, both geometries

The chain ends in a `.json.gz` of records, not files. This turns it into one
CIF per surviving structure, for **both** geometries, so you can look at what
DFT actually did.

```bash
# the DFT-relaxed geometry
python dft_survivors_to_cif.py \
    --input data/dft_results_<dft_label>_monolayer_dedup_symm_cn.json.gz \
    --out_dir ../runs/dft_cifs/<dft_label> --name_prefix <tag>

# the geometry that was submitted (same --out_dir; they do not collide)
python dft_survivors_to_cif.py \
    --input data/dft_results_<dft_label>_monolayer_dedup_symm_cn.json.gz \
    --out_dir ../runs/dft_cifs/<dft_label> --name_prefix <tag> --initial
```

The status is part of every filename, so both geometries of one structure sit
side by side and neither overwrites the other:

    <tag>_<index>_<formula>_initial.cif    <- submitted, unrelaxed
    <tag>_<index>_<formula>_relaxed.cif    <- DFT-relaxed

**Comparing them.** The index and formula are shared, so the pairing is by
filename. `manifest_initial.json` and `manifest_relaxed.json` index every file
with `job_name`, `uuid`, layer group and verdict, energy, convergence,
`retains_target_cn` and the vacuum check — enough to trace any CIF back to its
DFT run without reopening the `.json.gz`.

> **If `_initial.cif` looks suspiciously close to `_relaxed.cif`, stage 7b did
> not run.** That is the signature of the fallback geometry.

`--initial` **refuses to write** when the records were never verified, rather
than producing plausible-looking CIFs of a half-relaxed cell:

    WARNING: <n>/<n> record(s) have an UNVERIFIED initial geometry
    Refusing to write; pass --allow_unverified to override.

`--allow_unverified` overrides it, keeping the warning. The relaxed export is
never affected — it does not depend on the submitted geometry at all.

**Structures that gained symmetry get their own subdirectory.** Anything stage
10 marked `increased` is filed under `symmetry_increased/` with the transition
in the name, plus a `symmetry_increased_<status>.json` recording the subset:

    symmetry_increased/<tag>_<index>_<formula>_LGincrease_<from>to<to>_relaxed.cif

They remain listed in the main manifest, with `cif` giving the path relative to
`--out_dir`, so the manifest stays a complete index.

**Why the motif plane is often not at z = 0.5.** The motif template fixes it
there, but the export **centres the layer's atom centroid** at z = 0.5 so the
slab sits in the middle of the vacuum. When the decoration is symmetric about
the plane the two coincide and you get exactly 0.5 — the common case. When it
is not (say a cation and a halide both above the plane), centring pushes the
plane off 0.5. This is correct behaviour, not a broken constraint.

## Which survivor has the highest layer-group symmetry?

`eval/dft_highest_lg.py` ranks the stage-11 survivors of a motif by the
symmetry of their **relaxed** layer group. It reads the same
`_monolayer_dedup_symm_cn` file stage 11 exports, so every row has a CIF.

```bash
python eval/dft_highest_lg.py --motif cuprate lieb_au lieb_ag kagome --suffix _10k
python eval/dft_highest_lg.py --label <dft_label> --symprec 0.01   # tolerance check
```

**It does not rank by layer-group number.** 1–80 is an enumeration, not a
hierarchy — 77 is not "more" than 70. It sorts on the group **order**, the
number of distinct point operations, which is the same quantity stage 10 uses
to call a relaxation `increased` or `lowered`. `--motif <tag> --suffix <s>`
reads the extract label `<tag><s>`; `--label` takes extract labels as given.

**Ties are the normal result**, because a motif conditions on a layer group, so
many survivors share the highest order. The tie is reported as a tie,
with the lowest-energy member offered as a representative and labelled a
*stability* tie-break, not a symmetry one.

**Check the tolerance before quoting a winner.** Detected symmetry depends on
`symprec`; rows are measured at the value stored in each record (0.1 Å) and
`--symprec` re-measures. That matters: a winner can read a higher layer group at
0.1 Å than at 0.01 Å, in which case its symmetry *increase* is a loose-tolerance
result. Re-measure at a tight tolerance before quoting it.

Writes `eval/runs/highest_lg_<dft_label>.json` with the full ranking.

## No hull filter here, by design

There is deliberately **no DFT hull stage**. These energies are not on MP's
scale (see [The method, and what it is not](#the-method-and-what-it-is-not)),
so an E_hull computed from them would be a plausible-looking wrong number.

Energetic screening lives entirely in the **MLIP prescreen**, which is
MP2020-corrected and scored on MP's own `GGA_GGA+U` hull — that is where every
reported Stable / S.U.N. figure comes from
([Appendix A](#appendix-a--the-pre-dft-prescreen-stages-04)).

What you get out of Part 4 is a set of candidates that survived DFT relaxation
**as 2D materials**: still monolayers, mutually distinct, with their symmetry
change recorded and the motif's defining rotation intact.

`eval/dft_hull_energy.py` is an optional tool for DFT runs made with
MP-compatible settings, not part of this pipeline. Running it on these outputs
is only meaningful after the settings are changed to MP-matched ones, which
means rerunning the DFT.

The per-structure **uncorrected VASP total energies are still recorded** by
Stage 7, so relative comparisons within one chemistry (for example ranking
polymorphs of the same composition, all at the same cutoff) remain available if
you want them — just not formation energies or hull distances.

---

# Appendix A — the pre-DFT prescreen (stages 0–4)

Cheap, runs entirely on the cluster, and produces every reported Stable/S.U.N.
number. All eight stages are wrapped by one command:

```bash
./eval/prescreen.sh --gen_pt <file.pt> --label <name> --motif <motif>
```

It skips stages whose output already exists; `--help` documents every input.
See `eval/README.md` for which script performs which screening, how the
generated populations are produced (unconstrained and the constrained
campaign), and why the order matters. Prefer it over hand-running the chain.
The manual form of the screening, for one generated file:

```bash
conda activate $ENV_MAIN
cd <repo>
python eval/export_valid_structures.py --gen_pt <eval_gen_*.pt> --label <label>

conda activate $ENV_MLIP
cd eval
python mlip_relax_energy.py --label <label> --device cuda
python build_mp_hull.py --label <label>
python mlip_phonon.py --label <label> --device cuda \
    --relaxed_energy_json runs/mlip_energy_<label>.json --only_hull_stable

conda activate $ENV_MAIN
python tier1_5_metrics.py --gen_pt <eval_gen_*.pt> --label <label>
python sun_metrics.py     --gen_pt <eval_gen_*.pt> --label <label>
python funnel_full.py     --gen_pt <eval_gen_*.pt> --label <label>
python relaxed_symmetry.py --gen_pt <eval_gen_*.pt> --label <label>   # flag layer_group_preserved (--select sun+lg)
python export_sun_cifs.py --gen_pt <eval_gen_*.pt> --label <label> \
    --hull_json runs/mp_hull_<label>.json --phonon_json runs/mlip_phonon_<label>.json \
    --out_dir ../runs/sun_cifs/<label>

conda activate $ENV_MLIP
python build_flags.py --label <label>        # per-structure flags read by prepare_dft_inputs.py
```

`eval/prescreen.sh` runs exactly this chain (plus the relaxed-CIF export) and is
the easier route.

`build_mp_hull.py` must run before `mlip_phonon.py --only_hull_stable`, which
reads its output.

Stability follows SLayerGen: `E_hull < 0.2 eV/atom` **and** Γ-phonon-stable.
The MP2020 hull correction and the 25 Å per-structure vacuum repad are **on by
default** (`--no_mp2020_correction` / `--no_repad_vacuum` disable them).

**Phonon gating** (`mlip_phonon.py --only_hull_stable`, or `prescreen.sh
--gate_phonons`) computes phonons only for structures that passed E_hull: a
structure that failed E_hull cannot be stable whatever its phonons do, so this
removes most of the phonon compute and changes no stability count. It is off by
default in `prescreen.sh`. `sun_metrics.py` scores a missing phonon on an
E_hull *failure* as not-stable (an E_hull passer whose phonon calculation failed
is undetermined), which is what keeps the denominator identical gated or
ungated.

### Filter reference

| # | Filter | File | Checks | Persists a subset? |
|---|---|---|---|---|
| 1 | Structural + compositional validity (repo-native) | `scripts/compute_metrics.py` (`Crystal`) | one-sided NN-distance lower bound + `smact` charge-neutrality/electronegativity | No — reporting only |
| 2 | Single-monolayer | `scripts/check_monolayer.py` | C2DB-style bonded-graph dimensionality, `pbc=(True,True,False)`: exactly one 2D component | No; `--save_flags out.pt` saves booleans |
| 3 | SLayerGen-parity validity | `eval/common.py` | **two-sided** NN-distance bound (0.5–7.5 Å, SLayerGen Sec. 5) + `smact` | No — used by filter 4 |
| 4 | Valid-structure export | `eval/export_valid_structures.py` | filter 3 | **Yes** — `eval/data/valid_structures_<label>.json` |
| 5 | S.U.N. export | `eval/export_sun_cifs.py` | filter 3 + MP2020 `E_hull < 0.2` + Γ-stability (read, never recomputed) + uniqueness + novelty | **Yes** — `--out_dir` + `manifest.json` |

**Gotcha:** filters 1 and 3 are two *different* validity implementations
(one-sided vs two-sided NN bound), kept deliberately separate. Do not conflate
`Crystal.valid` with `eval/common.py`'s `validity()`; they disagree on edge
cases.

`scripts/convert_gen_to_cif.py` is a format converter, not a filter.

---

# Appendix B — selection reference

## Every argument of `prepare_dft_inputs.py`

| argument | meaning |
|---|---|
| `--label` | which population's screening results to read (the prescreen `--label`) |
| `--tag` | the key inside the pickles; must match `special_lattice_list` |
| `--select` | a named selection from `--list`. **Default `sun`**; the paper used `sun+lg`. |
| `--out_dir` | destination; must be named `saved_data_before_DFT_<input_set>` (default `saved_data_for_DFT/saved_data_before_DFT_<label>`) |
| `--append` | merge this tag into an existing `--out_dir` (several motifs, one submission) |
| `--geometry` | `as_generated` (default; needs `--gen_pt`) or `relaxed` |
| `--gen_pt` | the generation `.pt`; required only for `--geometry as_generated` |
| `--require` / `--exclude` | raw flag names, for combinations no preset covers |
| `--list` | print the selection table with live counts, and exit |
| `--eval_dir` | the evaluation suite whose `flags.py`/`common.py` are imported and whose `runs/` holds the screening results (default: the repo's `eval/`) |

## Combinations without a preset

`--require` intersects (AND), `--exclude` subtracts (ANY). Flag names come from
`eval/flags.py::ORDER`:

```bash
# stable, symmetry-preserving, novel, and unique
--require stable_ehull_gamma layer_group_preserved novel unique

# everything screened except what is already stable
--require geometry_ok --exclude stable_ehull_gamma
```

Useful flags: `geometry_ok`, `stability_determined`, `stable_ehull` (interim, no
phonons), `stable_ehull_gamma` (**the standard "stable"**),
`layer_group_preserved`, `unique`, `novel`, `sun_structure`.

## Two things to check before trusting a selection

**`layer_group_preserved` must have been computed.** It comes from
`eval/relaxed_symmetry.py`, stage 7 of `eval/prescreen.sh`. `--list` shows `n/a`
and names the missing flag if it has not run.

**Check `only_flag` in `relaxed_symmetry_<label>.json`.** If it is set, the flag
covers only that subset, so `stable+lg` means "among that subset" rather than
population-wide — and the two are not comparable across labels that used
different scopes. `sun+lg` is unaffected when the scope is
`stable_ehull_gamma`, since S.U.N. is a subset of it.

---

# Appendix C — troubleshooting

### Preparing inputs (Part 1)

- **`ModuleNotFoundError: No module named 'hydra'`** — you are in `$ENV_MLIP`.
  `--geometry as_generated` needs `$ENV_MAIN`.
- **`nothing survives the requested flag combination`** — your `--require`/
  `--exclude` set is empty. Run `--list` to see what is actually populated.
- **a selection shows `n/a`** — a flag it needs was never computed; the message
  names it. Usually `layer_group_preserved`, from `eval/relaxed_symmetry.py`.

### Submitting (Part 2)

- **`FileNotFoundError: Data directory saved_data_before_DFT_<input_set> not found`**
  (with `input_set` pinned, as `workflow_DFT.py` does; unpinned, the message is
  `No saved_data_before_DFT_* directories found`) — you are not in the directory
  you copied `<out_dir>` into, the directory is not named
  `saved_data_before_DFT_<input_set>`, or Part 1 was not completed.
- **`ModuleNotFoundError: No module named 'torch'`** running `workflow_DFT.py` —
  wrong environment; use `$ENV_DFT`. This script should never need torch.
- **`ModuleNotFoundError: No module named 'jobflow_remote'`** running
  `prepare_dft_inputs.py` — also the wrong environment; it never needs
  `jobflow_remote`.
- **`KeyError` on a tag in `atoms_list_lattice[special_lattice]`** —
  `special_lattice_list` does not match the keys actually in the pickle. Print
  `list(atoms_list_lattice.keys())`.
- **jobs run with the old wall time** — the runner caches the config; `jf runner
  stop && jf runner start`. Already-queued jobs keep their original resources.

### Collecting (Part 3)

- **`n_written: 0`** — your `--name_regex` matched nothing. Rerun without it, or
  with `--verbose` to print the top-level keys of the first job document.
- **`n_written: 0` after `--from_dirs`** — the path had no `vasprun.xml(.gz)`.
  The search recurses, so point it at the parent of your run folders.
- **`ModuleNotFoundError: No module named 'jobflow_remote'`** — wrong machine or
  env; use `$ENV_DFT` locally. Or fall back to `--from_dirs`, which needs only
  pymatgen.

### Post-DFT screening (Part 4)

- **the relaxed cell lost its vacuum / c shrank** — your VASP ignored
  `LATTICE_CONSTRAINTS`, so `ISIF: 3` relaxed the c-axis. Check the version;
  see [the version requirement](#one-hard-version-requirement).
- **`ModuleNotFoundError: No module named 'mp_api'`** — that is a prescreen
  script (`build_mp_hull.py`), not a post-DFT one; use `$ENV_MLIP` on the
  cluster.
- **MP2020 / `run_type` errors from `dft_hull_energy.py`** — expected. That
  script is not part of this pipeline; these settings are not MP-compatible by
  design.

---

# Appendix D — known gaps, and why the NN is not re-run

## Energetics stay with the MLIP prescreen

Both halves of the stability criterion — `E_hull < 0.2 eV/atom` **and**
Γ-phonon-stable — come from the prescreen (Orb-v3 + MP2020 on MP's hull). The
DFT stage deliberately contributes neither, because at these settings its
energies are not on MP's scale. DFT contributes *structural* confirmation.

If you later want DFT thermodynamics, rerun with MP-matched settings; do not
post-process these outputs into a hull.

`mlip_phonon.py --label L` reads `eval/data/valid_structures_L.json`, shaped:

```json
{"structures": [{"index": 0, "cif": "...", "cond_layer_group": 65}]}
```

**Gap:** nothing writes that file from DFT output, so Γ-phonons on DFT-relaxed
geometries require a small converter you would have to add. Until then the honest
options are to reuse the pre-DFT Orb-v3 phonon verdict (the geometry has moved,
so it is an approximation) or to run DFT phonons yourself.

## DFT results are not a S.U.N. input

`sun_metrics.py` reads `eval/runs/mp_hull_<label>.json`, keyed by generation
`index`; DFT records are keyed by `uuid`/`job_name`, and their energies are not
on MP's scale anyway. `eval/dft_lg_join.py` maps each DFT record back to its
generation index through `selection.json` (`source_indices`) for the figures,
but no DFT energy enters a S.U.N. count. **Keep each submission's
`selection.json` and pickles** — they are the only link from a DFT record back to
its generated structure.

So the DFT stage confirms that a candidate survives relaxation **as a 2D
material carrying its motif** — it does not produce a DFT S.U.N. number, and is
not meant to.
