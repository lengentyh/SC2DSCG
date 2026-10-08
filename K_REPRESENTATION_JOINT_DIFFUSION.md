# The k-representation and joint lattice diffusion

How this model represents and generates the unit cell. The rest of the
architecture — discrete atom-type and site-symmetry diffusion over 80 layer
groups — follows SymmCD (the SymmCD paper is listed under References in the
README; see also the README's Acknowledgements).

The short version: the lattice is diffused **jointly** with every other channel,
in a 6-component logarithmic parameterization `k`, under one shared timestep.
The mechanism is inherited essentially verbatim from SymmCD; what is new here is
the pair of projections that constrain `k` to 2D layer groups and to a fixed
aperiodic axis.

## 1. What `k` is

Write the lattice matrix as `L = exp(S)` with `S = ½·logm(G)`, where `G = L·Lᵀ`
is the metric tensor. `k` is the 6-vector of `S`'s coordinates in a fixed
symmetric-matrix basis (`B_MATRICES` in `sc2dscg/common/data_utils.py`);
`lattice_params_to_ks_torch` and `lattice_ks_to_matrix_torch` convert both ways.

Written out, the basis gives

```
      ⎡ k3 + k4 + k5      k0             k1       ⎤
  S = ⎢ k0               −k3 + k4 + k5   k2       ⎥
      ⎣ k1                k2            −2k4 + k5 ⎦
```

The six basis matrices are mutually orthogonal under the Frobenius product, so
`k_i = ⟨S, B_i⟩ / ⟨B_i, B_i⟩`. Because `S` is symmetric, `G = L·Lᵀ = exp(2S)`,
which is why `S = ½·logm(G)`. The rows of `L` are the lattice vectors.

The useful property is that `det(exp(S)) = exp(tr S) > 0` always, so any `k`
maps to a right-handed cell. The positive-determinant requirement is satisfied
by construction, with no rejection sampling or extra machinery.

## 2. The diffusion loop

`k` is an ordinary DDPM channel sharing the timestep and `c0`/`c1`
(`√ᾱ`) coefficients with everything else — there is no separate lattice
schedule and no separate sampling stage.

**Training** (`discrete_diffusion_w_site_symm.py::forward`):

```python
ks_mask, ks_add = self.ks_constraint(batch.spacegroup) # sg_to_ks_mask_2d, plus k5 masked
rand_ks   = torch.randn_like(ks)
input_ks  = c0[:, None] * ks + c1[:, None] * rand_ks
input_ks  = self.project_ks(input_ks, ks_mask, ks_add) # re-project after noising
...
loss_lattice = F.mse_loss(pred_lattice, ks_mask * rand_ks)
```

`ks_constraint` returns `sg_to_ks_mask_2d`'s mask with `k5` also zeroed, since
`k5` is set from `k4` by the Section 4 projection. Constrained components get a
zero target and contribute zero loss.

**Generation** (`sample`): `k_T ~ N(0, I)`, projected immediately, then
`k_{t-1} = c0·(k_t − c1·pred_lattice) + σ·rand_k`, re-projected **every step**,
inside the same reverse loop as the coordinate predictor–corrector and the
discrete type/site-symmetry transitions.

`project_ks` applies the two projections in Sections 3 and 4. They are the only
substantive departure from SymmCD's own k pathway.

## 3. Layer-group constraint (`sg_to_ks_mask_2d`)

SymmCD's `sg_to_ks_mask` thresholds on 3D space-group numbers (≤2, ≤15, ≤74,
≤142, ≤194, ≤230). Those ranges are meaningless for a 1–80 layer-group index, so
a 2D version is used instead:

| Layer group | Crystal system | `k` components forced |
|---|---|---|
| 1–2 | triclinic | none (all 6 free) |
| 3–7 | monoclinic/oblique | k1, k2 = 0 |
| 8–18 | monoclinic/rectangular | k0, k1 = 0 |
| 19–48 | orthorhombic | k0, k1, k2 = 0 |
| 49–64 | tetragonal | k0, k1, k2, k3 = 0 |
| 65–80 | hexagonal | k1, k2, k3 = 0; k0 pinned to **−log(3)/4 ≈ −0.27465** |

**Why these components.** `G = exp(2S)`, and a matrix exponential or logarithm
preserves any block structure and any symmetry of its argument. Each lattice
equality therefore maps onto components of `S`:

- `α = β = 90°` means `G13 = G23 = 0`, so `G` is block-diagonal (in-plane 2×2
  block ⊕ `G33`), so `S` is too: **`k1 = k2 = 0`**.
- `γ = 90°` as well makes `G` diagonal, so **`k0 = 0`**.
- `β = γ = 90°` (the rectangular setting, `α` free) makes `G12 = G13 = 0`:
  **`k0 = k1 = 0`**, with `k2` free.
- `a = b` with the two in-plane axes interchangeable makes the in-plane block
  symmetric under swapping them, so its two diagonal entries are equal:
  **`k3 = 0`**.

**The hexagonal constant.** With `a = b`, `γ = 120°` and `α = β = 90°`, the
in-plane metric block is `a²·[[1, −½], [−½, 1]]`. Its eigenvectors are
`(1, 1)/√2` with eigenvalue `a²/2` and `(1, −1)/√2` with eigenvalue `3a²/2`. The
off-diagonal entry of `½·logm` of this block is therefore

```
k0 = ½ · ½ · (log(a²/2) − log(3a²/2)) = ¼ · log(1/3) = −log(3)/4 ≈ −0.27465,
```

independent of `a`. `lattice_params_to_ks_torch` reproduces it to machine
precision.

The orthorhombic, tetragonal and hexagonal index sets — and the hexagonal
constant — are identical to the 3D function's, as expected: these constraints
depend only on equalities in the metric tensor, not on whether the third axis
is periodic.

**Monoclinic is the one genuine 2D difference.** It splits into two layer-group
subtypes with *different* index pairs (`k1,k2` for oblique, `k0,k1` for
rectangular), where 3D has a single monoclinic case (`k0,k2`). This is new
logic, not a re-ranged copy.

## 4. Aperiodic-axis constraint (`mask_ks_aperiodic`)

Following SLayerGen Sec 4.2, `c` is fixed to a dataset constant
(`c_fixed = 33.5728 Å`) and masked out of generation. Under joint diffusion
there is no "convert from sampled lengths" step where this could be imposed, so
it becomes an explicit projection on `k`.

**Derivation.** If `k1 = k2 = 0`, `S` is block-diagonal, so `L = exp(S)` is
too. Its third row is then `(0, 0, exp(S33))`: the third lattice vector is
perpendicular to the layer and has length

```
c = exp(S33) = exp(−2·k4 + k5),   i.e.   −2·k4 + k5 = log(c),
```

whatever `a`, `b` and `γ` are. Imposing `c = c_fixed` is therefore the linear
relation

```python
ks[:, 5] = 2 * ks[:, 4] + log_c_fixed     # k4 free, k5 determined
```

Unlike Section 3's elementwise mask-and-add, this is a **linear relation between
two components**; the choice of which one stays free is arbitrary.

**It is exact only when `k1 = k2 = 0`, i.e. `α = β = 90°`.** If either is
nonzero, the third row of `L` also has in-plane components, and `c` is no longer
`exp(S33)`. The Section 3 masks force `k1 = k2 = 0` in layer groups 3–7 and
19–80, so there the constraint gives exactly `c = c_fixed`. They leave `k1`, `k2`
free in layer groups 1–2 (triclinic) and `k2` free in 8–18 (rectangular), so a
generated cell there can have a slightly tilted third axis and `c` only
approximately equal to `c_fixed`. Measured with `lattice_params_to_ks_torch` at
`c = 33.5728 Å`, the gap in `log c` is 2×10⁻⁴ to 6×10⁻⁴ for axis tilts of 5–9°
(`c` off by roughly 0.008–0.02 Å), growing with the tilt. The projection is
still applied in every group; only its exactness differs.

## 5. Provenance: what is SymmCD and what is not

For the **k pathway**, this is SymmCD essentially line for line — forward
noising, the MSE lattice loss, the reverse step, and the decoder's lattice
feature all match, including `cost_lattice: 5`.

Under `use_ks` the lattice loss is MSE-scale, so SymmCD's `cost_lattice: 5`
applies unchanged (a discretized lattice sampler, whose loss is NLL-scale, would
need a different weight).

For the **architecture as a whole**, no:

| | SymmCD | Here |
|---|---|---|
| Symmetry groups | 230 space groups | **80 layer groups**, layer-group Wyckoff tables + site-symmetry marginals |
| CSPNet Fourier embedding | integer frequencies | **continuous N(0,1) frequencies on the aperiodic axis** + unit-variance rescaling |
| Aperiodic z | none | z-clamped Wyckoff projection |
| Decoder capacity | 1024 wide / 8 layers | **512 / 4** |
| LR schedule | `ReduceLROnPlateau` | warmup + restart-cosine |

The decoder is not an unmodified CSPNet: the continuous aperiodic Fourier
frequencies prevent the aliasing of z displacements that differ by a whole unit,
and are load-bearing.

## 6. Known quirk: leftover lattice-sampler code

`TelescopingDiscreteLatticeSampler` (the discretized lattice sampler) is not
part of this model's computation. It receives **no gradient** — `lattice_nll()`
and `sample_lattice()` are never called under `use_ks=True`. It is nonetheless
still instantiated and still gets its own optimizer param group, so its weights
stay at their random initialization in the checkpoint.

State-dict sizes of `checkpoints/sc2dscg_ep329` (entries, parameters and buffers;
counted by loading the checkpoint):

| Module | Entries | Learned? |
|---|---|---|
| decoder (CSPNet) | 9,448,547 | yes |
| layer-group conditioning MLP | 112,128 | yes |
| discrete-noise transition matrices | 245,553 | no — fixed |
| noise schedules (beta, sigma) | 6,006 | no — fixed |
| lattice sampler | 1,493,035 | no — never receives a gradient |
| **total** | **11,305,269** | |

Three consequences:

1. The model learns **~9.56M parameters** (decoder + conditioning MLP), not the
   ~11.3M stored. Quote the learned count when comparing model sizes.
2. **`lattice_lr` does nothing** under `use_ks`. That param group is inert; do
   not tune it.
3. It cannot simply be deleted — its weights are in the checkpoint, and
   `__init__` still reads `self.aperiodic` and the length/angle normalization
   constants from it. Removing it cleanly means relocating both and retraining
   (or editing the checkpoint), so it stays in place.

This is a known inefficiency, not a correctness bug: it has no effect on
training, generation or any reported number.
