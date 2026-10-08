# Making the band-structure figures

How to make every figure in `scripts/dft/bands/` from finished band runs, and
how to change what they show. For running the calculations see
[README.md](README.md); this file starts where the runs exist.

All commands run from the repo root in `$ENV_DFT` (or `$ENV_MLIP`; both have
pymatgen, spglib and matplotlib). Plotting is cheap; the login node is fine.
The figure scripts (`plot_combined.py`, `plot_lm_panels.py`,
`plot_species_orbitals.py`, `plot_kagome_d.py`) take `--bands_root` (default
`$BANDS_ROOT`, else `runs/bands`) and `--dpi` (default 600), and find the runs
through `$BANDS_ROOT/index.json` and the structures through
`structures/manifest_sym0.1.json`. `analyze_bands.py` takes `--dpi` and is
pointed at one run directory instead; `plot_bz.py` and `plot_crystal.py` are
modules the figure scripts import, not commands. If a run or structure is missing, the
scripts say which rather than drawing a wrong figure.

## The combined figure

```bash
python scripts/dft/bands/plot_combined.py --bands_root "$BANDS_ROOT"
```

writes both layouts of the eight-panel figure into `scripts/dft/bands/figures/`:

| file | layout | shape |
|---|---|---|
| `combined.png` | crystal **left**, bands **right**; 4 rows × 2 cols | portrait, 11.0 × 18.0 in |
| `combined_landscape.png` | crystal **above** bands, one motif per column; 2 rows × 4 cols | landscape, 19.0 × 12.3 in |

`--layout side` or `--layout stack` makes just one. Both carry the same panels
with the same lettering, so one caption describes either file — the script
prints it:

> The crystal structures and the corresponding band structures of
> representative candidates with (a,b) the 2D cuprate, (c,d) the Lieb (Au),
> (e,f) the Lieb (Ag), and (g,h) the kagome motifs. The insets illustrate the
> corresponding Brillouin zone and the path of the band structures shown in
> (b,d,f,h).

The panels are the structures built under the motif names `cuprate`, `lieb_au`,
`lieb_ag` and `kagome` (README step 1). A motif with no run is drawn as an
empty, labelled panel and the lettering is kept.

## Per-structure band plots and the orbital table

`run_bands.sbatch` already writes `results/<motif>/bands.png` and
`orbital_constitutions.json` over ±4 eV. To redo one, or use another window:

```bash
python scripts/dft/bands/analyze_bands.py \
    --run_dir "$BANDS_ROOT/<motif>/bands" --scf_dir "$BANDS_ROOT/<motif>/scf" \
    --motif <motif> --window -4 4 --plot --out_dir scripts/dft/bands/results/<motif>
```

`--motif` selects the orbital series from `motif_orbitals.py`; without it you get
plain bands. `--scf_dir` matters: E_F is taken from the SCF run.

## Detailed orbital decomposition (any window)

Three diagnostics resolve the band character in detail. Each writes a figure
and prints a weight table, so a choice is never made by eye alone. For a wide
window, e.g. −10 to +4 eV, pass `--window -10 4` and an `--out` with the
window in its name so the default ±4 eV figure is kept:

```bash
R=scripts/dft/bands/results
# species x subshell (l-totals, always basis-independent)
python scripts/dft/bands/plot_species_orbitals.py --motif <motif> \
    --species <El1> <El2> ... --ls s p d --window -10 4 \
    --out $R/<motif>/species_orbitals_-10to4.png

# one panel per lm component, with a symmetry-frame check
python scripts/dft/bands/plot_lm_panels.py --motif <motif> \
    --lm <El1>:d <El2>:p ... --window -10 4 --out $R/<motif>/lm_panels_-10to4.png

# kagome V d as 5 lm components + the 3 symmetry-adapted groups
python scripts/dft/bands/plot_kagome_d.py --window -10 4 \
    --out $R/kagome/d_orbitals_-10to4.png

# the bands themselves over the same window, with the motif's series
python scripts/dft/bands/analyze_bands.py \
    --run_dir "$BANDS_ROOT/<motif>/bands" --scf_dir "$BANDS_ROOT/<motif>/scf" \
    --motif <motif> --window -10 4 --plot --out_dir runs/bands_wide
```

(`analyze_bands.py` names its outputs `bands.png` / `orbital_constitutions.json`,
so give it its own `--out_dir` and rename.) The upper end of any window is
limited by the bands computed; `analyze_bands.py` warns if the window is not
covered.

**Marker sizes are normalised per panel**, so a weak channel can look as heavy
as a strong one; read magnitudes from the printed tables.

### Read the frame check before trusting a single lm component

VASP's lm projections are written in the cell's **global Cartesian frame**. An
individual component is a physical statement only if the structure's own
symmetry does not mix it with another. `plot_lm_panels.py` computes the layer
group of the as-run cell, converts every operation to Cartesian, and prints the
verdict on the figure and in the table:

- no operation mixes x and y — every p and d component is separately meaningful;
- a 4-fold or diagonal mirror — p_x/p_y and d_xz/d_yz are equal by symmetry
  (d_x²−y² and d_xy each map to minus themselves and stay meaningful);
- a 3-fold (hexagonal groups) — d_x²−y²/d_xy are mixed as well; only the pair
  sums mean anything, which is why kagome is drawn as d_z², (d_x²−y² + d_xy),
  (d_xz + d_yz).

z is the slab normal, so p_z and d_z² are meaningful in every layer group.

A symmetry that equates two components equates their **BZ-integrated**
weights; along a path that distinguishes the directions it relates (Γ–X samples
only x), they can still differ at each k.

## Changing the figures

Each is a small edit to a named table.

| what | where |
|---|---|
| orbital series per motif (label, species, lm selector, colour slot; list order = draw order) | `MOTIF_ORBITALS` in `motif_orbitals.py` |
| energy window per panel (`--window LO HI` overrides all) | `MOTIF_WINDOWS` in `plot_combined.py` |
| type sizes | `FONTS` in `plot_combined.py` |
| cells tiled per crystal panel / side view / drawing rotation | `TILING`, `SIDE_TILING`, `ROTATE_DEG` in `plot_combined.py` |
| in-plane cell measure ("bar" or per-vector arrows) | `CELL_SCALE` in `plot_combined.py` |
| marker area per motif | `MOTIF_SCALE` in `plot_combined.py` |
| layout geometry of each file | `GEOMETRY` in `plot_combined.py` |
| element colours, radii and crystal-view details | `ELEMENT_COLORS`, `RADII` in `plot_crystal.py` |

Notes:

- Colour slots are pinned per series (`SERIES_COLORS` in `motif_orbitals.py`),
  so removing a series never repaints the others. Keep new colours inside that
  palette.
- A window that excludes E_F has no dashed E_F line.
- Crystal panels are drawn at true scale, so a panel's Å-per-inch is set by
  whichever extent runs out of room first; that is what `TILING` and
  `ROTATE_DEG` trade against.
- Formulae are rendered with subscripts and bold mathtext by `_subscripted()`.
