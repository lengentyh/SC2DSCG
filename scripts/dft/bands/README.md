# Band structures and orbital constitutions of DFT survivors

For a few chosen structures that came through the post-DFT screen
(`scripts/dft/FILTERING.md` Part 4), this directory runs an SCF at fixed
geometry (no relaxation), a non-SCF band calculation along a 2D high-symmetry
path, and the orbital constitution of every band in an energy window. The
figures are described in [FIGURES.md](FIGURES.md).

Everything runs on the cluster that runs VASP, in `$ENV_DFT`
(`environment_dft.yml`: atomate2, custodian, pymatgen). jobflow-remote is not
used: `run_bands.sbatch` launches VASP directly.

## Before you start

| you need | where it comes from |
|---|---|
| post-DFT survivor files `eval/data/dft_results_<dft_label>_monolayer_dedup_symm_cn.json.gz` | `eval/run_post_dft.sh` (FILTERING.md Part 4) |
| VASP ≥ 6 and its POTCAR library | your site; set `VASP_BIN`, `DFT_MODULES` in `site.env`, and pymatgen's `PMG_VASP_PSP_DIR` |
| `BANDS_ROOT` | `site.env`; default `runs/bands` (git-ignored). Run directories contain POTCARs, which are licensed: never commit or redistribute them |
| `PART_DFT`, `TIME_DFT`, `LOG_DIR` | `site.env` |

## Step 1 — choose and symmetrize the structures

```bash
conda activate $ENV_DFT         # or $ENV_MLIP; needs pymatgen + spglib
python scripts/dft/bands/make_structures.py --targets \
    <dft_label>:<formula>:cuprate  <dft_label>:<formula>:lieb_au \
    <dft_label>:<formula>:lieb_ag  <dft_label>:<formula>:kagome
```

Each target is `<dft_label>:<formula>:<motif>`: the extract label of the
post-DFT file, the record's `formula_pretty`, and a motif name. The motif names
the run directory and selects the orbital series drawn on the bands
(`motif_orbitals.py`: `cuprate`, `lieb_au`, `lieb_ag`, `kagome`; any other name
gives plain bands). `plot_combined.py` shows the four motifs above.

The script snaps each DFT-relaxed geometry onto the ideal positions of its
detected layer group (`--symprec`, default 0.1 Å, the tolerance of every other
post-DFT stage), reduces it to the primitive cell, verifies that the snapped
cell reproduces the same layer group at 10⁻⁵ Å, and writes
`structures/<motif>_<formula>_sym0.1.{vasp,cif}` and
`structures/manifest_sym0.1.json` (git-ignored, regenerated on demand). It also
writes `<survivor>_symmetrized.cif` next to the survivor CIF in
`runs/dft_cifs/<dft_label>/`.

The k-path follows from the layer group: Γ–X–M–Γ for square, Γ–K–M–Γ for
hexagonal lattices; `--path_override MOTIF=NAME` forces one.

## Step 2 — write the VASP inputs

```bash
conda activate $ENV_DFT
python scripts/dft/bands/write_inputs.py            # --preview to inspect only
```

Writes `$BANDS_ROOT/<motif>/{scf,bands}/` and `$BANDS_ROOT/index.json` (one entry
per structure; the array index of step 3). `--preview` writes the same INCAR,
KPOINTS and POSCAR into `scripts/dft/bands/preview/` with only the POTCAR
symbols.

## Step 3 — run them

```bash
. site.env
N=$(python -c "import json;print(len(json.load(open('$BANDS_ROOT/index.json'))['structures']))")
sbatch -p "$PART_DFT" -t "$TIME_DFT" --array=0-$((N-1)) --export=ALL \
       -o "$LOG_DIR/bands_%A_%a.log" scripts/dft/bands/run_bands.sbatch
```

One array task per structure, one whole node each. Each task runs the SCF, sets
NBANDS (`nbands_factor` × the SCF's NBANDS, default 1.5) and links the CHGCAR,
runs the band step, checks that the band path was not folded, and finally calls
`analyze_bands.py` over ±4 eV. VASP runs under custodian with atomate2's
default handlers, so the INCAR may be adjusted mid-run (e.g. SIGMA reduced);
read executed values from each run directory's own INCAR. Steps already done
(a `vasprun.xml` present) are skipped on resubmission.

## Step 4 — figures and decompositions

```bash
conda activate $ENV_DFT
python scripts/dft/bands/plot_combined.py --bands_root "$BANDS_ROOT"
```

writes `figures/combined.png` and `figures/combined_landscape.png`. The
per-structure plots, the wide-window decomposition and every option are in
[FIGURES.md](FIGURES.md).

## What you get per structure

```
results/<motif>/bands.png                    bands over the window, with the motif's orbital series
results/<motif>/orbital_constitutions.json   per-band constitutions, incl. per-k eigenvalues
```

plus a printed table, one row per band in the window:

```
 band     Emin     Emax   capt   orbital constitution (renormalised)
   n     -3.98    -3.43   0.96   <El>-d 99.8%, <El>-p 0.1%, ...
```

`capt` is the fraction of the band captured inside the PAW spheres; the
percentages are renormalised to it (`--raw` for unnormalised).

## Settings

`bands_settings.py` is the single definition of the INCAR, the k-mesh rule and
the k-path construction. The INCAR is the screening relaxation's
(`scripts/dft/workflow_DFT.py`), with these deliberate deviations:

| tag | screening | here | why |
|---|---|---|---|
| k-spacing | 0.15 Å⁻¹ | **0.10 Å⁻¹** (SCF mesh, `--dk`) | a converged density for the band step |
| `EDIFF` | 1e-5 | **1e-6** | the non-SCF run reads this density |
| `NSW`/`IBRION` | 150 / 2 | **0 / −1** | no relaxation; `ISIF`, `POTIM`, `EDIFFG`, `LATTICE_CONSTRAINTS` dropped |
| `ISYM` | −1 | **2** (SCF), −1 (bands) | the snapped structures are exactly symmetric, so the SCF mesh can be reduced; the band path is run in full |
| `LCHARG` | False | **True** (SCF) | the non-SCF step reads this CHGCAR |
| `LORBIT` | unset | **11** | writes the projected weights |
| `NEDOS` | unset | **3001** | usable DOS resolution |
| `SIGMA` | 0.1 | the value custodian settled on in that structure's own relaxation (`--no_sigma_seed` keeps 0.1) | avoids a custodian restart |

The band `KPOINTS` is an explicit line through the 2D Brillouin zone with
`k_z = 0`, sampled at a uniform density along the path (`--k_density`); with
~25 Å of vacuum there is no dispersion along c, which is why pymatgen's 3D
`HighSymmKpath` is not used.

## Caveats

- **`ISPIN = 1`**, as in the screening: magnetic structures show no exchange
  splitting. These are not magnetic-ground-state band structures.
- **E_F comes from the SCF run**, not the band run — at fixed charge density the
  non-SCF Fermi level is not self-consistent.
- **Projected weights do not sum to 1.** Charge in the vacuum or between PAW
  spheres projects onto nothing; `analyze_bands.py` reports the captured
  fraction per band.
- **Window coverage is checked.** If the highest computed band falls below the
  top of the requested window, `analyze_bands.py` says so; rerun only the band
  step with a larger `--nbands_factor` (the SCF stays valid).
- **Primitive cells.** A centred layer group is run in its primitive cell
  (`--conventional` keeps the centred one, which folds every band in two).
