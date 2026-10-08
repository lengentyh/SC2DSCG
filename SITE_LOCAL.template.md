# Site-local notes — TEMPLATE

Copy to `SITE_LOCAL.md` (already gitignored) and fill in. Nothing here is
pushed, so it is the right place for anything that would be false or
meaningless on another machine.

**This file is prose, for humans.** The machine-readable settings the scripts
actually source live in `site.env` (copy `site.env.template`). Put paths,
environment names, partitions and time limits there; put explanations, quirks
and measured numbers here.

The tracked READMEs are deliberately machine-agnostic. If you find yourself
wanting to edit one to name your cluster, a partition, an absolute path or a
local environment name — put it here instead.

## Paths

```
repo root:          /absolute/path/to/SC2DSCG
scratch/output:     (if runs/ is a symlink or a different filesystem)
```

## Conda environments

The shipped ymls create `sc2dscg`, `sc2dscg-mlip` and (for the DFT stage)
`sc2dscg-dft`. If your site already has
equivalents, record the mapping and use it when reading the READMEs:

| README says | on this machine |
|---|---|
| `sc2dscg` | |
| `sc2dscg-mlip` | |
| DFT env (`ENV_DFT`) | |

Activation, if not plain `conda activate`:

```bash
# e.g. source /path/to/conda/etc/profile.d/conda.sh
```

## Large files

The files too big for git (the checkpoint and the CSVs come from the Figshare
record, the `_ori.pt` caches are built from the CSVs; see the root README,
"Files you must supply" and "Data availability"). Where they are here:

```
checkpoints/sc2dscg_ep329/periodic-epoch=329-step=38940.ckpt   (Figshare)
training_data/alex_2d_all80/{train,val,test}.csv               (Figshare)
training_data/alex_2d_all80/{train,val,test}_ori.pt            (built locally)
```

## Materials Project API key

`eval/build_mp_hull.py` and `eval/dft_hull_energy.py` need one. It is read from
the `MP_API_KEY` environment variable, which you set in `site.env` (also
gitignored). Record here only *how* it is provisioned on this machine — never
the key itself.

## Scheduler

Partitions available to you, their time limits, and what GPUs they carry:

| partition | MaxTime | GPUs | notes |
|---|---|---|---|
| | | | |

Any QOS caps on concurrent or submitted jobs — these decide how wide the
pipeline can fan out:

| QOS | max submitted | max running | max GPUs | max wall |
|---|---|---|---|---|
| | | | | |

Two portable rules worth re-checking locally:

- A job is rejected if its time limit exceeds **any** listed partition's
  MaxTime, so group partitions by ceiling and submit one class per ceiling.
- Ask for `gpu:1` rather than pinning a GPU model, or the queue estimate can
  blow up.

## Measured throughputs on this hardware

Fill in from your own smoke test; they drive every cost estimate.

```
generation:      __ crystals/GPU-min   (GPU model: ____)
MLIP relaxation: __ s/structure
Gamma phonons:   __ s/structure
validity+geometry: __ ms/structure     (CPU, single core)
```

## Anything else local

Queue etiquette, shared-node conventions, group-specific storage quotas, etc.
