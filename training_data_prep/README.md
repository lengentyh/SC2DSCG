# `training_data_prep/` — layer-group data-preparation and provenance chain

Standalone scripts that build `training_data/`: the layer-group Wyckoff table
from your own Volume E transcription, the Alex2D preprocessing, and the training
caches. `check_volume_e_json.py` validates the hand-prepared Volume E input
(see below).

This directory is deliberately **not** a Python package (no `__init__.py`), is not on
`sys.path`, and nothing outside this directory imports it (within it,
`resplit_alex2d.py` imports `build_alex2d_cache.build_tables`). Every script locates the
repository as `<this file>/..` and resolves its inputs and outputs from there;
`build_lg_wyckoff_tables.py` also reads `$VOLUME_E_JSON` (default
`training_data/volume_e_raw.json`) and takes an optional output path as `argv[1]`,
so a rebuild can be checked without overwriting an existing table.

## Preparing `training_data/volume_e_raw.json` by hand

Stage 1 of the chain below consumes the layer-group Wyckoff tables of
*International Tables for Crystallography*, **Volume E: Subperiodic Groups,
2nd edition, edited by V. Kopský and D. B. Litvin, Wiley (2010)**. That book is
copyrighted, so **no part of it is distributed with this repository**, and no
script here reads the book. If you want to rebuild
`training_data/lg_wyckoff_tables.pt` from source, transcribe the tables by hand
from your own copy of that edition into the JSON described below.

**This is a required one-time setup step, not an optional one.** The derived
product `training_data/lg_wyckoff_tables.pt` is withheld for the same copyright
reason, and `sc2dscg/common/lg_wyckoff.py` loads it *at import*, so until you
have built it every training, generation and evaluation entry point in the
repository stops immediately with a message pointing here. Everything else in
`training_data/` ships normally.

### Where the file goes

    training_data/volume_e_raw.json          <- default location, repo-relative

Override with the `VOLUME_E_JSON` environment variable to keep the
transcription outside the repository:

    export VOLUME_E_JSON=/path/to/my/volume_e.json
    python training_data_prep/check_volume_e_json.py "$VOLUME_E_JSON"
    python training_data_prep/build_lg_wyckoff_tables.py

### Validate before building

    python training_data_prep/check_volume_e_json.py            # stdlib only
    python training_data_prep/check_volume_e_json.py --cross-check   # `sc2dscg` env

`check_volume_e_json.py` enforces every structural assumption
`build_lg_wyckoff_tables.py` makes (exit 0 = usable). `WARNING`s are
informational and never fail the run. `--cross-check` additionally compares
your transcription's H-M symbols, Wyckoff letters and multiplicities against an
existing `lg_wyckoff_tables.pt` — useful once you have built one, or if someone
shared theirs, to confirm a re-transcription still agrees. It is skipped with a
message when no table is present.

### What to read off each layer-group page

Each of the 80 layer groups occupies its own page(s), headed by its sequential
number (`No. 1` … `No. 80`) and its Hermann-Mauguin symbol. The block you need
is **Positions**, whose columns are *Multiplicity*, *Wyckoff letter*, *Site
symmetry*, *Coordinates* (and *Reflection conditions*, which is **not** needed).
Where the coordinate block is preceded by centring cosets — printed as
`(0,0,0)+ (1/2,1/2,0)+` — those go in `centering_vectors`, and the coordinate
triplets printed below them are the **coset representatives only** (do not
write out the centred copies yourself; stage 2 forms them).

### Schema

Top level is an object with a single required key, `results`, mapping a
layer-group number (a **decimal string**) to that group's data:

```json
{
  "results": {
    "<layer-group number 1..80, as a string>": {
      "hm_symbol": "<Hermann-Mauguin symbol as printed>",
      "centering_vectors": ["(0,0,0)+"],
      "rows": [
        {
          "mode": "general",
          "mult": 4,
          "letter": "c",
          "site_symm": "1",
          "entries": ["x,y,z", "-x,-y,z", "-x,y,-z", "x,-y,-z"]
        },
        {
          "mode": "special",
          "mult": 2,
          "letter": "b",
          "site_symm": "..2",
          "entries": ["0,y,0"]
        },
        {
          "mode": "special",
          "mult": 1,
          "letter": "a",
          "site_symm": "222",
          "entries": ["0,0,0"]
        }
      ]
    }
  }
}
```

> The example above is **synthetic** — an illustrative, internally consistent
> group, not a transcription of any actual entry in Volume E. Its only purpose
> is to show the shape of the data and how the multiplicities must agree
> (4 general-position triplets x 1 centring vector = general multiplicity 4;
> the special positions' multiplicities 2 and 1 both divide 4). Take the real
> symbols, letters and coordinates from the book.

#### Fields

| field | required | type | meaning |
|---|---|---|---|
| `results` | yes | object | keyed by layer-group number, as a **string** |
| `results.<n>.hm_symbol` | yes | string | Hermann-Mauguin symbol as printed (bars: see [Typing a bar over a digit](#typing-a-bar-over-a-digit)). Stored in the table; written into exported CIFs as `_layer_group_symbol` |
| `results.<n>.centering_vectors` | yes | list of strings | centring cosets, format `"(a,b,c)+"`, components are integers/decimals/fractions. **The first must be `"(0,0,0)+"`.** A primitive (`p`) lattice has exactly this one entry; a `c`-centred lattice adds `"(1/2,1/2,0)+"` |
| `results.<n>.rows` | yes | list of objects | one per Wyckoff position, including the general position |
| `rows[].mode` | yes | `"general"` or `"special"` | **exactly one** row per group must be `"general"` |
| `rows[].mult` | yes | positive int | printed multiplicity |
| `rows[].letter` | yes | single lowercase letter | printed Wyckoff letter; unique within the group |
| `rows[].entries` | yes | list of strings | coordinate triplets, `"x,y,z"` style — see the rules below |
| `rows[].site_symm` | **no** | string | printed site-symmetry symbol. Carried into the table as `site_symm_printed`, which **no code reads**; omit it if you prefer |

Coordinate-triplet syntax: three comma-separated fields, each a sum of terms
over `x`, `y`, `z` and rational constants — e.g. `x,y,z`, `-x,-y,z`,
`x-y,x,z+1/2`, `2x,x,1/2`, `0,1/2,0`. Whitespace is ignored; `1/2` and `0.5`
are both accepted.

#### Typing a bar over a digit

The book prints rotoinversions with a bar over the digit (p4̄, p4̄2m, site
symmetry 4̄.., 1̄). In both `hm_symbol` and `site_symm`, **type the bar as an
ASCII hyphen immediately before the digit**:

| printed | type | not |
|---|---|---|
| p4̄ | `"p-4"` | `"p\bar{4}"`, `"p4-"`, `"p4̄"` (combining overline) |
| p4̄2m | `"p-42m"` | |
| p3̄m1 | `"p-3m1"` | |
| site symmetry 4̄.. | `"-4.."` | |
| site symmetry 1̄ | `"-1"` | |

The macron character `¯` (U+00AF) before the digit is also accepted, typed
directly (`"p ¯4"`) or as the JSON escape `"p\u00af4"`.
`check_volume_e_json.py --cross-check` treats `-4` and
`¯4` as the same symbol and ignores spaces. Prefer the hyphen anyway: pymatgen
drops the non-ASCII `¯` when it reads an exported CIF back (`'p ¯4'` returns as
`'p 4'`), while `'p-4'` survives intact.

Neither field changes the model. Both are stored only as text: the group symbol
labels exported CIFs, and `site_symm_printed` is unread. Everything the model
uses is computed from the coordinate triplets, so the bar style does not change
the built table.

#### Rules the builder relies on

1. **All 80 layer groups must be present**, keyed by their Volume E number as a
   decimal string (`"1"` … `"80"`).
2. **The numbering must be Volume E's standard sequence.** The crystal system
   and the canonical lattice metric are inferred from the *number alone*
   (1–2 triclinic; 3–7 monoclinic/oblique; 8–18 monoclinic/rectangular;
   19–48 orthorhombic; 49–64 tetragonal; 65–80 hexagonal — see
   `canonical_lengths_angles` in `build_lg_wyckoff_tables.py` and `LATTICE_TYPE`
   in `sc2dscg/common/layer_symmetry.py`). A group filed under the wrong number
   is silently given the wrong lattice, with no error.
3. **The order of the group keys in the file does not matter** (it is a JSON
   object, read into a dict and keyed by integer). Only presence and correct
   numbering matter.
4. **The first entry of the general position must be the identity, `"x,y,z"`**,
   as printed. The general position's entries, crossed with
   `centering_vectors`, *are* the group's symmetry operations, in that order.
5. `len(general entries) x len(centering_vectors)` **must equal** the general
   position's `mult`. Stage 2 asserts this.
6. Every special position's `mult` must divide the general `mult`
   (orbit-stabilizer). Stage 2 independently verifies
   `mult x |stabilizer| == general mult` for all 477 positions. A group with an
   inconsistent transcription is reported on its own `LG <n> FAILED: ...` line
   and left out of the table; the script still writes the table, prints
   `built <n_ok>/80 layer groups OK, <n_fail> failed` and exits 0, so read its
   output and check that the failure count is 0.
7. **Row order within a group is not load-bearing**, but keeping Volume E's
   printed order — general position first, then decreasing multiplicity down to
   letter `a` — reproduces the reference table exactly. Order affects only
   tie-breaking among equidistant candidates in the closest-Wyckoff-position
   search.

#### What you do *not* need to transcribe

Checked against the only consumer, `build_lg_wyckoff_tables.py` (apart from the
validator `check_volume_e_json.py`, no other file in this repository reads this JSON):

- **For a special position, only the FIRST coordinate triplet is read.** The
  remaining orbit members are regenerated from the group operations.
- **`site_symm` is optional** (see the table above): it reaches the built table
  as `site_symm_printed` and nothing reads it; every functional field
  (rotations, translations, `field_coeffs`, `site_symm_onehot`, multiplicities,
  letters, stabilizer orders) is computed without it. It is still a useful
  cross-check.
- The *Reflection conditions* column is never used.
- Any other key is ignored (the validator warns about it).

## The chain

| stage | script | in | out | env |
|---|---|---|---|---|
| 1 | *(manual)* + `check_volume_e_json.py` | your own copy of Volume E, 2nd ed. (Wiley, 2010) | `training_data/volume_e_raw.json` (**not distributed** — see above) | base (stdlib only) |
| 2 | `build_lg_wyckoff_tables.py` | `training_data/volume_e_raw.json` | `training_data/lg_wyckoff_tables.pt` (**not distributed** — build it) | `sc2dscg` |
| 3 | `compute_max_thickness.py` | `training_data/alex_2d/raw/*.json.bz2` | `training_data/c_fixed.json` | `sc2dscg` |
| 4 | `prepare_alex2d.py` | `training_data/alex_2d/raw/*.json.bz2`, `training_data/c_fixed.json` | `training_data/alex_2d/{train,val,test}.csv` | `sc2dscg` |
| 5 | `compute_lg_z_shift.py` | `training_data/alex_2d/{train,val,test}.csv` of stage 4 (all 80 groups; run before stage 8 overwrites them) | `training_data/lg_z_shift.json` | `sc2dscg` |
| 6 | `build_alex2d_cache.py` (`.sbatch`) | `{train,val,test}.csv`, the Wyckoff table | `{split}_ori.pt`, `sg_info.pt`, marginals, `{split}_skipped.json` | `sc2dscg` |
| 7 | `check_alex2d_cache.py` (`.sbatch`) | the new caches (optionally another build of the same split, `--old`) | `check_report.json` | `sc2dscg` |
| 8 | `resplit_alex2d.py` | the caches of stage 6 | `{split}.csv`, `{split}_ori.pt` without LG 1-2/8-18, re-split 70/15/15, and their tables | `sc2dscg` |
| 9 | `scripts/build_full_train_wp_ranges.py` | `train_ori.pt` | `wp_free_param_ranges_full_train.pt` | `sc2dscg` |
| 10 | `compute_sigma_z.py` | `training_data/alex_2d_all80/train_ori.pt` (stage 6) | `training_data/sigma_z_data.json` | `sc2dscg` |

Stage 5 must run on the 80-group CSVs of stage 4, before stage 6 (the cache build
loads `lg_z_shift.json` through `sc2dscg/common/lg_wyckoff.py`) and before stage 8
replaces `training_data/alex_2d/` with the 67-group re-split; `lg_z_shift.json`
therefore has values for every layer group, including 1-2 and 8-18.

`sigma_z_data.json` (stage 10) is the std of the cached z fractional coordinates
over all training atoms, used by `sc2dscg/pl_modules/cspnet.py` to rescale z before
the Fourier embedding. The tracked file (`sigma_z_data = 0.0450965`, 278,540 atoms)
is the value `checkpoints/sc2dscg_ep329` was trained with; it comes from an 80-group
training cache of 30,115 structures. `training_data/alex_2d_all80/train_ori.pt` as
built by stage 6 (30,116 structures, 281,907 atoms) gives 0.0451159. Keep the tracked
file to use the shipped checkpoint; `compute_sigma_z.py` refuses to overwrite it
unless given `--force` (use `--out` to write elsewhere).

### Rebuilding the two data folders (stages 4, 6-9)

The model is trained on `training_data/alex_2d_all80/` (all 80 layer groups, the
80-group 70/15/15 split). `training_data/alex_2d/` is the re-split without layer
groups 1-2 and 8-18; the free-z table and the monolayer k are calibrated on it.
Run these in order (CPU jobs; `./submit.sh` reads `site.env`):

```bash
# stage 4: the 80-group 70/15/15 split -> training_data/alex_2d/{train,val,test}.csv
python training_data_prep/prepare_alex2d.py

# stage 5 (only if you also rebuild the tracked lg_z_shift.json): run it here,
# on these 80-group CSVs, before stage 6
# python training_data_prep/compute_lg_z_shift.py

# stage 6: caches of every split + tables -> training_data/alex_2d_all80/
./submit.sh training_data_prep/build_alex2d_cache.sbatch \
    --export=ALL,OUT_DIR=training_data/alex_2d_all80,STEPS=cache,BUILD_ARGS=--marginals_all_groups
# the cache step links the CSVs from training_data/alex_2d/; replace the links by
# copies, because the next step overwrites training_data/alex_2d/*.csv
cp --remove-destination training_data/alex_2d/{train,val,test}.csv training_data/alex_2d_all80/

# stages 8-9: re-split without LG 1-2/8-18 -> training_data/alex_2d/, then the
# free-z table from its train cache; copy that table to where the sampler loads it
./submit.sh training_data_prep/build_alex2d_cache.sbatch \
    --export=ALL,OUT_DIR=training_data/alex_2d_all80,RESPLIT_DIR=training_data/alex_2d,STEPS="resplit freez"
cp training_data/alex_2d/wp_free_param_ranges_full_train.pt training_data/

# stage 7 (optional): checks -- composition = CIF, orbit expansion by the
# generation code, k; with OLD set, also a row-by-row comparison (by mp_id) with
# another build of the same split
./submit.sh training_data_prep/check_alex2d_cache.sbatch \
    --export=ALL,NEW=training_data/alex_2d_all80          # optionally ,OLD=<other build>
```

Each `build_alex2d_cache.sbatch` job writes `DONE` (or `FAILED`) into the last folder it
wrote.

- Every structure is described in the frame of the Volume-E table
  (`sc2dscg/common/lg_frame.py`): table multiplicities, representatives and
  site-symmetry one-hots, so the training orbits are exactly those generation expands.
  The lattice k is computed from S = ½ log(L Lᵀ).
- `resplit_alex2d.py` drops groups 1-2 and 8-18 from all splits and re-splits the
  rest 70/15/15 with the same seeded shuffle as `prepare_alex2d.py`.
- `--marginals_all_groups` makes the type/site-symmetry marginals come from every
  group (the model is trained on all 80), while `sg_info.pt` (what generation
  samples from) keeps only the allowed ones.
- Tables only, from existing caches: `build_alex2d_cache.py --tables_only --out_dir DIR
  --csv_dir DIR` (in the sbatch: `STEPS=cache BUILD_ARGS="--tables_only ..."`).
- To use another data folder, point training at it (`DATA_ROOT` in `scripts/train.sbatch`,
  or `data.root_path=...`) and evaluation at it (`EVAL_GT_ROOT`, `eval/README.md`).

`diagnose_z_score_vs_t.py` is a diagnostic, not part of the chain: it sweeps a trained
checkpoint's forward pass over fixed timesteps to show where the aperiodic-z score collapses
(the measurement behind `z_freeze_above_t`). Defaults to `checkpoints/sc2dscg_ep329`; pass a
model directory as `argv[1]`. Uses a GPU if one is available, otherwise the CPU (slower).

`compute_wp_free_param_ranges.py` builds `training_data/wp_free_param_ranges.pt`, free-z
ranges from a training-set subsample with layer-group/Wyckoff labels re-derived by a fresh
spglib call (which can disagree with the cached label a structure was trained under). The
sampler does not load it.
`scripts/build_full_train_wp_ranges.py` recomputes the ranges from every training row with the
cached labels (`training_data/wp_free_param_ranges_full_train.pt`); this is the table
`sc2dscg/common/lg_wyckoff.py` loads (entries with n = 0 are skipped). The two agree closely
for common Wyckoff positions and differ for
a few rare ones: see `eval/wp_free_z_ranges/`.

## Inputs not distributed with this repository

- `training_data/alex_2d/raw/alexandria_2d_{000,001}.json.bz2` — 77 MB, the Alexandria 2D dump.
  Needed only for stages 3–4. Download it from Alexandria upstream,
  <https://alexandria.icams.rub.de/>.
- `training_data/volume_e_raw.json` — the layer-group Wyckoff tables of *International
  Tables for Crystallography, Volume E, 2nd edition* (Wiley, 2010). Copyrighted, so neither
  the book nor any transcription of it is included here. Transcribe it by hand (schema
  above).
- `training_data/lg_wyckoff_tables.pt` — what stage 2 builds from that JSON. Also withheld,
  being a derived form of the same copyrighted tables. **Required:** it is loaded at import
  by `sc2dscg/common/lg_wyckoff.py`, so stages 1–2 must be run once before any training,
  generation or evaluation entry point works.

`training_data/c_fixed.json`, `training_data/lg_z_shift.json`,
`training_data/sigma_z_data.json`, the free-z tables and the `sg_info.pt` / marginal
tables are tracked, and they are the values the shipped checkpoint was trained with.
The split CSVs and `*_ori.pt` caches are not: download the CSVs of `alex_2d_all80/` from
the Figshare record and build the caches from them (root README, "Files you must supply").
Stages 3-10 above rebuild the whole chain from the raw dump, for training a model of your
own; they overwrite the tracked tables (stage 10 only with `--force`). Stages 1-2 are always required.

## Verified

`build_lg_wyckoff_tables.py`, run against this repository's
`sc2dscg/common/layer_symmetry.py` on a transcription following the schema above
(including the reduced form: first triplet of each special position only),
reproduces the `training_data/lg_wyckoff_tables.pt` the model was trained with
**exactly**: 80 layer groups, 477 Wyckoff positions, all rotations/translations/
site-symmetry one-hots/field coefficients identical.

## Caution

Stages 2–10 write into `training_data/`, overwriting existing artifacts in place unless
redirected (`build_lg_wyckoff_tables.py` via `argv[1]`, the cache stages via their
output-directory options, `scripts/build_full_train_wp_ranges.py` via `--out_path`,
`compute_sigma_z.py` via `--out`; stages 3–5 cannot be redirected). Do not run them while
generation or evaluation jobs are reading `training_data/`.
