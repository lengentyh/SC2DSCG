# `eval/motif_presence/` — does a motif occur *spontaneously*?

Answers one question, for four motifs:

> Within a motif's compatible layer groups, do atoms matching its in-plane
> fractional coordinates **and** its species already occur — in the Alex2D
> **training data**, and in **unconstrained** generated structures (which were
> never told about the motif)?

This is the control for constrained generation: if a motif is common in
unconstrained output, inpainting it is not buying much.

## The criterion

A structure is a **HIT** iff it contains three *distinct* atoms `A, B, C` with

1. **layer group** in the motif's compatible set (below);
2. **species** matching the motif (see modes);
3. **in-plane** `(xᵢ, yᵢ) ≡ sᵢ + t (mod 1)` exactly (1e-3 frac) for a common
   in-plane translation `t`;
4. **z-window** `|z_j − z_anchor|·c < 0.5 Å` for each non-anchor `j`, minimum
   image, using each structure's own `c`.

`t` is free (**variant V2**): the motif counts wherever it sits in the cell,
not only at the standard origin. V0/V1/V3 are also written to the JSON as a
sensitivity check:

| variant | in-plane tolerance | origin |
|---|---|---|
| V0 | exact (1e-3 frac) | fixed at the standard origin |
| V1 | 0.5 Å Cartesian | fixed |
| **V2** (reported) | exact (1e-3 frac) | any translation |
| V3 | 0.5 Å Cartesian | any translation |

## Motifs

In-plane coordinates are the in-plane part of `motif_constraints.TEMPLATES`,
verbatim. Compatible layer groups are computed at run time with
`sc2dscg.common.lg_motif_constraints` (the search constrained generation uses);
the table shows what that gives.

| motif | sites (in-plane) | anchor | compatible layer groups |
|---|---|---|---|
| `cuprate` | Cu (0,0), O (½,0), O (0,½) | Cu (0,0) | 49 50 51 53 55 57 59 61 |
| `lieb_tetra_au` | Au (0,0), Au (½,0), Au (0,½) | (0,0) | 49 50 51 53 55 57 59 61 |
| `lieb_tetra_ag` | Ag (0,0), Ag (½,0), Ag (0,½) | (0,0) | 49 50 51 53 55 57 59 61 |
| `kagome` | V (½,0), V (0,½), V (½,½) | **(½,½)** | 65 66 67 68 69 70 71 72 73 74 75 77 78 79 80 |

LG 51 is compatible but is *not* in constrained generation's "usable" set — it
admits ≤2 Wyckoff representatives in training, leaving no room for a free atom
beyond the 2 motif orbits. Unconstrained generation has no such restriction, so
it is kept here (8 tetragonal groups here, 7 in constrained generation).

### Species modes

| mode | rule |
|---|---|
| `exact` | the literal prescribed elements (Cu+O+O, Au, Ag, V) |
| `any_uniform` (lieb_tetra_au / lieb_tetra_ag / kagome) | all three atoms the **same** element, any element — isolates *geometry* from *chemistry* |
| `any_pattern` (cuprate) | any A at (0,0) and a single, different B at both (½,0) and (0,½) — an arbitrary-chemistry AB₂ net |

On the command line the permissive mode is `--species_modes pattern`; the
result files and tables name it `any_uniform` (Lieb, kagome) or `any_pattern`
(cuprate), as above.

`lieb_tetra_au` and `lieb_tetra_ag` necessarily give **identical**
`any_uniform` numbers: same geometry, same layer groups. That is the point —
comparing them against their `exact` columns separates "this element is absent"
from "this geometry is absent".

## Conventions this relies on

Training structures are stored **already standardized into the layer-group
standard setting** (spglib, `symprec=0.1`, layer recentred to z≈0.5) by
`data_utils.process_one`; `generation.py` emits samples in the same setting.
One matcher therefore serves both sources.

Generated files are read through **`eval/common.py::load_generated_pt`**, never
directly, because raw output needs two transforms: `atom_types` is a (N,94)
one-hot (argmax+1), and aperiodic z needs the shared gap-aware
`layer_symmetry.canonicalize_aperiodic_z` (a naive `%1` splits thin layers
across the z=0/1 boundary). Crystals whose raw
z-span ≥ 1 are left unwrapped by that function and are **excluded from the
denominator** here, exactly as the rest of the eval suite rejects them; the
count is reported as `skipped_unusable`.

## Running it

```bash
conda activate sc2dscg            # ENV_MAIN in site.env
export PROJECT_ROOT=$PWD

# 0. tests (synthetic; every criterion must be able to fail)
python eval/motif_presence/test_motif_presence.py

# 1. training data — CPU
python eval/motif_presence/motif_presence.py --source train \
    --out_dir runs/motif_presence/results

# 2. unconstrained generation — 1000 per compatible layer group, one array task each
#    (or PRESENCE_N in scripts/constrained_campaign.sbatch, which does the same)
./submit.sh eval/motif_presence/gen_per_lg.sbatch     # GPU array, profile gen

# 3. scan the generated structures
python eval/motif_presence/motif_presence.py --source gen \
    --gen_glob 'runs/motif_presence/gen/eval_gen_lg*.pt' \
    --out_dir runs/motif_presence/results

# 4. summary table -> runs/motif_presence/summary.md (run output, not tracked)
python eval/motif_presence/summarize.py
```

In step 2, `./submit.sh` reads `site.env` itself: the script's `#SUBMIT
profile=gen` line selects `PART_GEN` / `TIME_GEN`, falling back to `PART_GPU` /
`TIME_GPU` when those are unset (the site.env time limit replaces the
script's own `-t 04:00:00`).

The groups are the **union** of the four compatible sets, with no
duplication: the three tetragonal motifs share an identical set, so it is
generated once and all three reuse it (8 + 15 = 23 groups, 23,000 structures —
not 3×8 + 15).

## The figure

```bash
python eval/motif_presence/plot_motif_presence.py \
    --out eval/figures/motif_presence_rates.png       # 600 dpi, also writes .pdf
```

`plot_motif_presence.py` -> **`eval/figures/motif_presence_rates.png`** (+ `.pdf`).
Grouped bars, (A) training and (B) unconstrained generation, rate in % against
layer group. `--dpi` defaults to 600 via `plot_lg_distribution.DEFAULT_DPI`;
`--mode dark` uses the dark theme; `--no_pdf` skips the vector copy. The script
cross-checks every plotted value against the JSONs on each run (it prints
`verify: N (hits, n) pairs match the JSONs exactly`) so the figure and
the summary cannot silently disagree. It does **not** print or draw a caption.

Six things about the figure that are deliberate:

* **Bar style is the SUN-rate style, reused not re-invented** -- the same
  grouped-bar geometry, the same `edgecolor=surface, linewidth=1.2` separation,
  the same recessive y grid and the same log-axis floor rule (smallest positive
  value / 3) as `eval/plot_lg_distribution.py`. One floor serves both panels so
  A and B stay directly comparable.
* **The x axis is constrained generation's USABLE set**, so this figure shares
  an axis with the S.U.N.-rate figures group-for-group: tetragonal 49 50 53 55
  57 59 61, hexagonal 65–80 except 76. It is derived at run time by reapplying
  `constrained_generation.py`'s own filter (`usable_lgs()`), not typed in.
  **LG 51 is therefore absent** -- its Alex2D representative counts are only
  {1, 2} against the cuprate/Lieb `nk = 2`, so there is no room for a free atom
  and the sampler never generates it. That is a different thing from an empty
  bar: unconstrained generation *does* produce LG 51 and simply finds no match. `--groups compatible` puts it back; `--groups
  nonempty` keeps only groups that have at least one bar.
* **Zero bars are not drawn.** An absent bar means nothing matched; a group
  outside a motif's compatible range has no bars at all by construction
  (cuprate/Lieb tetragonal-only, kagome hexagonal-only), which the divider and
  the two region labels make explicit.
* **Six series, not seven.** `pattern (Lieb)` is drawn once: the Au and Ag
  templates are the same geometry in the same layer groups and differ only in
  the pinned element, so their pattern numbers are identical by construction.
  The two `exact` Lieb series stay separate, because that is where Au and Ag
  actually differ.
* **Every bar carries its percentage**, rotated (a grouped bar across the
  22 x-slots of the default `--groups usable`, 7 tetragonal + 15 hexagonal, is
  far narrower than "100") and with precision following magnitude --
  the values span several decades, so a fixed format would print either "0%" for
  the rare series or five digits for the common ones. The legend puts every
  `exact` on the top row and every `pattern` on the bottom; since matplotlib
  fills a legend column-major, the handle order is interleaved per motif with a
  blank slot where Lieb Ag's pattern would be, which also makes each column one
  motif.
* **No per-group n on the axis.** The denominators are very uneven (some groups
  have over a thousand training structures, others one), so read a single-group rate
  against the `n` column in `runs/motif_presence/summary.md` before quoting it.

Palette: hue = motif, lightness = mode, from the project's validated slots
(`plot_lg_distribution.THEME`). Bars have no shape channel, so the colours were
checked on an ALL-PAIRS basis per region -- the two regions never share an x
position, so only within-region pairs can be confused -- against a worst-case
CVD dE target of 8 and a normal-vision floor of 15.

## Output

```
runs/motif_presence/gen/eval_gen_lg<NN>.pt             1000 samples per layer group
runs/motif_presence/results/<source>_<motif>_<mode>.json
runs/motif_presence/summary.md                          the summary table (run output, not tracked)
```

Each JSON holds, per variant: per-layer-group `n` scanned / `hits` /
`matches` (a structure can contain several copies of the motif), and up to
`--hit_limit` hit records with the matched elements, the anchor-relative Δz in
Å, the cell, and the implied nearest-neighbour distance `a/2`.
