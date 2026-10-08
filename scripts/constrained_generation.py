"""SCIGEN-style constrained (inpainting) generation for the 2D layer-group model.

Loads a trained layer-group checkpoint and
runs ``CSPDiffusion.sample_constrained`` with a structural-constraint motif from
``sc2dscg.common.lg_motif_constraints`` (the layer-group search over the motif
templates in ``motif_constraints.py``). For each requested motif it builds crystals
whose first ``num_known`` Wyckoff representatives are pinned to the motif (coords
+ species + site-symmetry) inside the motif's fixed lattice (a,b from the motif,
c = the model's global standardized constant), while the remaining representatives are
generated freely. Writes eval_gen_<motif>.pt (one per motif) in --out_dir, CIF
files, and prints validity.

Example:
  python scripts/constrained_generation.py \\
      --model_path checkpoints/sc2dscg_ep329 \\
      --motifs cuprate kagome --num_crystals 10 \\
      --lg_info_path training_data/alex_2d_all80/sg_info.pt
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, DataLoader

from pymatgen.core.periodic_table import Element
from pymatgen.io.cif import CifWriter, CifParser

sys.path.append('.')
from scripts.eval_utils import load_model, get_crystals_list
from scripts.compute_metrics import Crystal
from sc2dscg.common import lg_motif_constraints as mc
import bond_kde

warnings.filterwarnings('ignore')

MAX_ATOMIC_NUM = 94
SITE_SYMM_AXES = 17
SITE_SYMM_PGS = 13
SITE_SYMM_DIM = SITE_SYMM_AXES * SITE_SYMM_PGS


class ConstrainedSampleDataset(Dataset):
    """Builds constrained generation inputs for one motif (2D layer-group version).

    Each item picks a layer group compatible with the motif (weighted by the
    training layer-group frequency with --lg_weighting train, or round-robin
    with uniform; restricted to LGs that appear in the trained stats and admit
    a representative count > num_known), draws a total
    representative count from that LG's training distribution, and packs the
    motif's known reps into the first num_known node slots. At least one free
    (non-constrained) representative is always present (num_atom >= num_known + 1).
    """

    def __init__(self, motif, total_num, lg_num_atoms, lg_dist, lg_binary_mapper, d_nn=None,
                 bond_source='data', lg_weighting='train', per_lg=None):
        super().__init__()
        # per_lg means "N structures for EVERY compatible layer group". The usable
        # set is only known after the compatibility scan below, so total_num is
        # resolved there rather than here.
        if (total_num is None) == (per_lg is None):
            raise ValueError("pass exactly one of total_num / per_lg")
        self.per_lg = per_lg
        self.total_num = total_num
        self.bond_source = bond_source
        self.template = mc.get_template(motif)
        # reps/species/site_symm are geometry-only (d_nn-independent); lengths built
        # here are only used when bond_source == 'literature' (fixed, run-wide).
        self.constraints = {c['layergroup']: c for c in mc.build_constraint_list_2d(motif, d_nn=d_nn, verbose=False)}
        self.lg_num_atoms = lg_num_atoms
        self.lg_binary_mapper = lg_binary_mapper

        # Keep only compatible LGs that (a) have training stats + binary condition
        # and (b) admit at least one representative count > the motif's num_known
        # (i.e. room for at least one free atom beyond the constraint itself).
        valid = {}
        for lg, c in self.constraints.items():
            nk = len(c['reps'])
            if lg not in lg_binary_mapper or lg not in lg_num_atoms:
                continue
            if not any(int(n) >= nk + 1 for n in lg_num_atoms[lg]):
                continue
            valid[lg] = c
        if not valid:
            raise ValueError(f"No usable layer group for motif '{motif}' "
                             f"(compatible LGs: {sorted(self.constraints)}).")
        self.constraints = valid
        self.lgs = sorted(valid)
        if self.per_lg is not None:
            # Exactly per_lg per group, for every usable group, with no manual
            # layer-group list to get wrong (e.g. one taken from a post-filter
            # survivor set instead of the usable set).
            total_num = self.per_lg * len(self.lgs)
            self.total_num = total_num
        # LG allocation. 'train' (default) draws each crystal's layer group in
        # proportion to its frequency in the Alex2D training data -- but these
        # motifs' compatible groups are mostly rare, so that concentrates most
        # samples in a single LG and leaves some LGs with too few to interpret. 'uniform' instead allocates DETERMINISTICALLY round-robin
        # over the usable LGs (exact equal counts, no multinomial noise), giving
        # each LG the statistical power to be ranked on stability.
        self.lg_weighting = lg_weighting
        if self.per_lg is not None and lg_weighting != 'uniform':
            raise ValueError(
                "--per_lg requires --lg_weighting uniform: only the uniform path "
                "allocates deterministically round-robin (lgs[index % n]). The "
                "'train' path draws layer groups multinomially, so a per-group "
                "count cannot be guaranteed.")
        if lg_weighting == 'uniform':
            self.lg_probs = np.full(len(self.lgs), 1.0 / len(self.lgs))
        else:
            w = np.array([max(lg_dist[lg - 1], 1e-12) for lg in self.lgs])
            self.lg_probs = w / w.sum()
        nk_by_lg = {lg: len(valid[lg]['reps']) for lg in self.lgs}
        alloc = ({lg: total_num // len(self.lgs) + (1 if i < total_num % len(self.lgs) else 0)
                  for i, lg in enumerate(self.lgs)} if lg_weighting == 'uniform'
                 else {lg: int(round(p * total_num)) for lg, p in zip(self.lgs, self.lg_probs)})
        print(f"[{motif}] usable LGs: {self.lgs}  num_known per LG: {nk_by_lg}")
        print(f"[{motif}] lg_weighting={lg_weighting}  allocation of {total_num}: {alloc}")
        if self.per_lg is not None:
            per = sorted(set(alloc.values()))
            print(f"[{motif}] per_lg={self.per_lg} x {len(self.lgs)} usable LGs "
                  f"= {total_num} crystals; per-group counts {per} "
                  f"({'EXACT' if per == [self.per_lg] else 'NOT EXACT -- BUG'})")

    def __len__(self):
        return self.total_num

    def __getitem__(self, index):
        if self.lg_weighting == 'uniform':
            lg = int(self.lgs[index % len(self.lgs)])   # exact equal counts
        else:
            lg = int(np.random.choice(self.lgs, p=self.lg_probs))
        c = self.constraints[lg]
        reps = c['reps']
        num_known = len(reps)

        # Draw total representative count (> num_known, i.e. >= num_known + 1 so
        # at least one free atom beyond the constraint is always generated) from
        # the LG's training distribution.
        opts = {int(n): p for n, p in self.lg_num_atoms[lg].items() if int(n) >= num_known + 1}
        if opts:
            counts = np.array(list(opts.keys()))
            probs = np.array(list(opts.values())); probs = probs / probs.sum()
            num_atom = int(np.random.choice(counts, p=probs))
        else:
            # Unreachable given the __init__ pre-filter (which only keeps LGs
            # with >= 1 option satisfying n >= num_known + 1); kept as a
            # defensive fallback that still respects the n+1 minimum.
            num_atom = num_known + 1

        frac_known = torch.zeros(num_atom, 3)
        types_known = torch.zeros(num_atom, MAX_ATOMIC_NUM)
        symm_known = torch.zeros(num_atom, SITE_SYMM_DIM)
        cmask = torch.zeros(num_atom, 1)
        for i, r in enumerate(reps):
            frac_known[i] = torch.tensor(np.asarray(r['x'], dtype=float), dtype=torch.float)
            z = Element(r['species']).Z
            types_known[i, z - 1] = 1.0
            symm_known[i] = torch.tensor(np.asarray(r['site_symm'], dtype=float).reshape(-1), dtype=torch.float)
            cmask[i, 0] = 1.0

        if self.bond_source == 'data':
            # Fresh per-crystal draw from the Alex2D-trained bond-length KDE for
            # this motif's auto-detected NN species pair (falls back to the
            # template's literature d_nn/dnn_std if that pair is data-sparse).
            d_nn = bond_kde.sample_d_nn(self.template)
            lc = self.template['lattice_constraint']
            lengths = torch.tensor(
                [lc['a_scale'] * d_nn, lc.get('b_scale', lc['a_scale']) * d_nn, mc.C_FIXED],
                dtype=torch.float)
            angles = torch.tensor(
                [lc.get('alpha_deg', 90.0), lc.get('beta_deg', 90.0), lc['gamma_deg']],
                dtype=torch.float)
        else:
            lengths = torch.tensor(c['lengths'], dtype=torch.float)
            angles = torch.tensor(c['angles'], dtype=torch.float)

        return Data(
            num_atoms=torch.LongTensor([num_atom]),
            num_nodes=num_atom,
            spacegroup=lg,  # field name kept for parity with the rest of the code (holds an LG number)
            sg_condition=torch.as_tensor(self.lg_binary_mapper[lg]).float(),
            lengths_known=lengths,   # (3,) = (a,b,c)
            angles_known=angles,    # (3,) = (alpha,beta,gamma)
            frac_coords_known=frac_known,
            atom_types_known=types_known,
            site_symm_known=symm_known,
            cmask=cmask,
        )


def run(loader, model, step_lr, clamp_lattice=False):
    frac_coords, num_atoms, atom_types, lattices, spacegroups, site_symms = [], [], [], [], [], []
    lengths_known, angles_known = [], []
    for batch in loader:
        if torch.cuda.is_available():
            batch.cuda()
        outputs, traj = model.sample_constrained(batch, step_lr=step_lr,
                                                 clamp_lattice=clamp_lattice)
        del traj
        frac_coords.append(outputs['frac_coords'].detach().cpu())
        num_atoms.append(outputs['num_atoms'].detach().cpu())
        atom_types.append(outputs['atom_types'].detach().cpu())
        lattices.append(outputs['lattices'].detach().cpu())
        spacegroups.append(outputs['spacegroup'].detach().cpu())
        site_symms.append(outputs['site_symm'].detach().cpu())
        # Read back the ACTUAL per-crystal constraint lengths/angles fed into the
        # model (varies per item when bond_source == 'data') rather than
        # re-deriving them from a single per-layer-group value after the fact.
        lengths_known.append(batch.lengths_known.detach().cpu().reshape(-1, 3))
        angles_known.append(batch.angles_known.detach().cpu().reshape(-1, 3))
    frac_coords = torch.cat(frac_coords, 0)
    num_atoms = torch.cat(num_atoms, 0)
    atom_types = torch.cat(atom_types, 0)
    lattices = torch.cat(lattices, 0)
    lengths_known = torch.cat(lengths_known, 0)
    angles_known = torch.cat(angles_known, 0)
    spacegroups = torch.cat(spacegroups, 0)
    site_symms = torch.cat(site_symms, 0)
    # a,b,c,alpha,beta,gamma are FIXED per crystal (the constraint's own values);
    # recover them directly from the batch rather than lattices_to_params_shape
    # (which assumes the periodic-only 3D convention).
    return dict(frac_coords=frac_coords, atom_types=atom_types, lattices=lattices,
                num_atoms=num_atoms, spacegroups=spacegroups, site_symmetries=site_symms,
                lengths_known=lengths_known, angles_known=angles_known)


# SINGLE VALIDITY DEFINITION: use SLayerGen's, the
# same function every reported metric uses (tier1_5_metrics.py, sun_metrics.py,
# export_valid_structures.py all call C.validity), not the CDVAE-inherited
# `Crystal.valid`, which lacks SLayerGen's 7.5A upper bound on nearest-neighbour
# distance and additionally rejects CrystalNN fingerprint failures.
# Importing rather than reimplementing, so the two cannot drift.
# NOTE: imported LAZILY inside _eval_validity(), never at module scope --
# eval/common.py inserts paths into sys.path at import time, which could shadow
# the `sc2dscg` package imported here. Deferring the import until after
# sc2dscg is already in sys.modules avoids that, and sys.path is restored
# afterwards so nothing leaks.
_EVALC = None


def _eval_validity(structure, atom_types):
    """SLayerGen validity from eval/common.py -- the single
    definition every reported metric uses. Imported on first call (see the note
    above) with sys.path snapshotted and restored."""
    global _EVALC
    if _EVALC is None:
        saved = list(sys.path)
        try:
            here = Path(__file__).resolve()
            # This repo's own eval suite only (<repo>/eval/common.py); never
            # search above the repository root.
            for cand in (here.parents[1] / 'eval',):
                if (cand / 'common.py').exists():
                    sys.path.insert(0, str(cand))
                    break
            else:
                raise ImportError("could not locate the eval suite's common.py "
                                  "(SLayerGen validity) from " + str(here))
            import common as _c
            _EVALC = _c
        finally:
            sys.path[:] = saved
    return _EVALC.validity(structure, atom_types)


def evaluate_and_save(out, lengths, angles, out_dir, motif, cif_dir):
    out = dict(out, lengths=lengths, angles=angles)
    torch.save(out, out_dir / f'eval_gen_{motif}.pt')
    crys_arrays = get_crystal_arrays(out)
    crystals, ok, valid_struct, valid_comp, valid = [], 0, 0, 0, 0
    os.makedirs(cif_dir, exist_ok=True)
    for i, ca in enumerate(crys_arrays):
        try:
            c = Crystal(ca, fingerprints=False)   # unused here; 95% of Crystal()
        except Exception as e:
            print(f"  crystal {i}: build failed ({type(e).__name__})")
            continue
        crystals.append(c)
        # SLayerGen validity (see the import note near the top), not Crystal.*_valid.
        try:
            cv, sv, v = _eval_validity(c.structure, np.asarray(c.atom_types))
        except Exception:
            cv = sv = v = False
        valid_struct += int(sv); valid_comp += int(cv); valid += int(v)
        try:
            CifWriter(c.structure).write_file(f'{cif_dir}/{motif}_{i:02d}.cif')
            CifParser(f'{cif_dir}/{motif}_{i:02d}.cif').get_structures()
            ok += 1
        except Exception as e:
            print(f"  crystal {i}: CIF/reparse failed ({type(e).__name__})")
    n = len(crystals)
    print(f"\n[{motif}] generated={n}  struct_valid={valid_struct}/{n}  "
          f"comp_valid={valid_comp}/{n}  overall_valid={valid}/{n}  CIFs_ok={ok}/{n}"
          f"   [validity: SLayerGen / eval/common.validity]")
    return dict(motif=motif, n=n, struct_valid=valid_struct, comp_valid=valid_comp,
                overall_valid=valid, cifs_ok=ok, validity_definition='slayergen')


def get_crystal_arrays(out):
    frac_coords = out['frac_coords'].clone()
    frac_coords[:, 2] = frac_coords[:, 2] % 1.0  # aperiodic z is unwrapped by design;
    # Crystal (3D-oriented) rejects any frac_coord outside [0,1) -- this plain
    # wrap serves only the end-of-run validity printout (_eval_validity). The
    # saved .pt keeps z unwrapped; screening canonicalizes it with
    # canonicalize_aperiodic_z (eval/common.py).
    return get_crystals_list(frac_coords, out['atom_types'], out['lengths'], out['angles'],
                             out['num_atoms'], spacegroups=out['spacegroups'],
                             site_symmetries=out['site_symmetries'])


def main(args):
    model_path = Path(args.model_path)
    model, _, cfg = load_model(model_path, load_data=False, ckpt_path=args.ckpt_path)
    if torch.cuda.is_available():
        model.to('cuda')
    model.eval()
    if args.timesteps is not None:
        # Smoke-test override: shorten the reverse loop (NOT a trained regime).
        model.beta_scheduler.timesteps = args.timesteps
        print(f"[smoke] beta_scheduler.timesteps overridden to {args.timesteps}")

    lg_num_atoms, lg_dist, lg_binary_mapper = torch.load(args.lg_info_path)

    out_dir = Path(args.out_dir) if args.out_dir else Path(os.environ["PROJECT_ROOT"]) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cif_dir = out_dir / f'cifs_{args.label}'
    summaries = []
    for motif in args.motifs:
        print(f"\n===== motif: {motif} =====")
        ds = ConstrainedSampleDataset(motif, args.num_crystals, lg_num_atoms, lg_dist, lg_binary_mapper,
                                       bond_source=args.bond_source, lg_weighting=args.lg_weighting,
                                       per_lg=args.per_lg)
        loader = DataLoader(ds, batch_size=args.batch_size)
        out = run(loader, model, args.step_lr, clamp_lattice=args.clamp_lattice)
        # Lengths/angles are fixed per crystal by the constraint, but with
        # bond_source='data' they vary PER CRYSTAL (each item's own KDE
        # draw) -- read them back from what was actually fed to the model
        # (batch.lengths_known/angles_known, collected in run()), not from a
        # single per-layer-group value.
        summaries.append(evaluate_and_save(out, out['lengths_known'], out['angles_known'],
                                            out_dir, motif, str(cif_dir)))

    print("\n===== SUMMARY =====")
    for s in summaries:
        print(s)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--ckpt_path', default=None,
                   help='explicit .ckpt to load instead of the run-dir default; needed to '
                        'target a specific periodic checkpoint, e.g. '
                        'periodic-epoch=329-step=38940.ckpt')
    p.add_argument('--clamp_lattice', action='store_true',
                   help='ABLATION: substitute the clean target lattice at every reverse step '
                        'instead of RePaint-renoising it. Off-distribution under use_ks (see '
                        'scripts/README.md); default is renoise.')
    p.add_argument('--motifs', nargs='+', default=['cuprate', 'kagome'])
    p.add_argument('--num_crystals', type=int, default=None,
                   help='total crystals across all compatible layer groups. '
                        'Mutually exclusive with --per_lg.')
    p.add_argument('--per_lg', type=int, default=None,
                   help='crystals PER COMPATIBLE LAYER GROUP, for every usable '
                        'group. The usable set is discovered automatically, so no '
                        'layer-group list has to be written out by hand. Requires '
                        '--lg_weighting uniform. Total becomes per_lg x n_usable.')
    p.add_argument('--batch_size', type=int, default=10)
    p.add_argument('--step_lr', type=float, default=1e-5)
    p.add_argument('--lg_info_path', default=str(Path(__file__).resolve().parents[1] / 'training_data/alex_2d_all80/sg_info.pt'))
    p.add_argument('--lg_weighting', choices=['train', 'uniform'], default='train',
                   help="'train' = layer group drawn in proportion to Alex2D training frequency "
                        "(concentrates most samples in one LG for the rare motif groups); "
                        "'uniform' = exact equal counts per usable LG")
    p.add_argument('--bond_source', choices=['data', 'literature'], default='data',
                   help="'data' (default): per-crystal NN distance drawn from a KDE fit to "
                        "Alex2D's own bond-length distribution for the motif's species pair "
                        "(bond_kde.py). 'literature': the motif template's fixed hardcoded "
                        "d_nn/dnn_std, same for every crystal.")
    p.add_argument('--out_dir', default=None,
                   help='Where to write eval_gen_*.pt and CIFs (default: $PROJECT_ROOT/runs, '
                        'which is gitignored; never the checkpoint directory).')
    p.add_argument('--label', default='constrained')
    p.add_argument('--timesteps', type=int, default=None,
                   help='Override reverse-loop length for a smoke test (default: model schedule).')
    args = p.parse_args()
    if (args.num_crystals is None) == (args.per_lg is None):
        p.error("pass exactly one of --num_crystals or --per_lg")
    main(args)
