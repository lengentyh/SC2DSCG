import math, copy
import json
import os
import numpy as np
from p_tqdm import p_map, t_map
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import DataLoader


from collections import defaultdict
from typing import Any, Dict, List
import hydra
import omegaconf
import pytorch_lightning as pl
from torch_scatter import scatter
from torch_scatter.composite import scatter_softmax
from torch_geometric.utils import to_dense_adj, dense_to_sparse, to_dense_batch
from tqdm import tqdm

from sc2dscg.common.utils import PROJECT_ROOT
from sc2dscg.common.data_utils import (
    EPSILON, cart_to_frac_coords, mard, lengths_angles_to_volume, lattice_params_to_matrix_torch,
    frac_to_cart_coords, min_distance_sqr_pbc, lattice_ks_to_matrix_torch,
    sg_to_ks_mask, mask_ks, N_SPACEGROUPS, lattice_params_to_ks_torch,
    sg_to_ks_mask_2d, mask_ks_aperiodic)

from sc2dscg.pl_modules.lattice_sampler import (
    TelescopingDiscreteLatticeSampler, LatticeSamplerConfig)
from sc2dscg.pl_modules.diff_utils import d_log_p_wrapped_normal
from sc2dscg.pl_modules.model import build_mlp
from scripts.generation import SampleDataset
from scripts.compute_metrics import Crystal, GenEval, get_gt_crys_ori
from scripts.eval_utils import lattices_to_params_shape,  get_crystals_list


MAX_ATOMIC_NUM=94
NUM_WYCKOFF = 186
# Layer groups: 80 groups (+1 for 0-index) ; site symmetry 17 axes x 13 classes ;
# conditioning = 5 crystal-systems + 17*13 point-group fingerprint = 226
# (see sc2dscg/common/layer_symmetry.py).
NUM_SPACEGROUPS = 81
SITE_SYMM_AXES = 17
SITE_SYMM_PGS = 13
SITE_SYMM_DIM = SITE_SYMM_AXES * SITE_SYMM_PGS
SG_CONDITION_DIM = 226
# Sampling uses LAYER-group Wyckoff data (numbers 1..80), sourced from
# International Tables for Crystallography Volume E (see
# sc2dscg/common/lg_wyckoff.py) -- NOT pyxtal's 3D Group(spacegroup), whose
# numbering (1..230) overlaps layer-group numbers and would silently apply the
# wrong (3D) Wyckoff/orbit data if reused here.
from sc2dscg.common.lg_wyckoff import lg_search_closest_wp

class DiscreteNoise(nn.Module):
    def __init__(self, atom_type_prior, site_symm_prior_per_sg, beta_scheduler, P_ss, P_a):
        super().__init__()
        self.beta_scheduler = beta_scheduler
        self.site_symm_prior_per_sg = site_symm_prior_per_sg
        self.atom_type_prior = atom_type_prior
        self.P_ss = P_ss 
        self.P_a = P_a 
        self.site_symm_pgs = SITE_SYMM_PGS
        self.site_symm_axes = SITE_SYMM_AXES
        self.max_atomic_num = MAX_ATOMIC_NUM

    def ss_to_sections(self, ss):
        return [ss[..., i*self.site_symm_pgs:(i+1)*self.site_symm_pgs] for i in range(self.site_symm_axes)]

    def reshape_ss(self, ss):
        return ss.reshape(-1, SITE_SYMM_AXES, self.site_symm_pgs) 

    def multiply_block_diagonal(self, Qs, d):
        '''
        Multiply each matrix Qi in Qs with the corresponding block of d
        Qs: list of D matrices Qi, each Qi is of shape (ni, ni)
        d:  vector of length sum(ni)
        returns: vector of length sum(ni)
        '''
        outs = [] 
        idx = 0
        for Qi in Qs:
            ni = Qi.shape[-1]
            outs.append(d[..., idx:idx+ni] @ Qi)
            idx += ni
        return torch.cat(outs, -1)

    def q_t(self, P, t):
        alpha = self.beta_scheduler.alphas[t]
        num_classes = P.shape[-1]
        return alpha.view(-1,1,1)*torch.eye(num_classes, device=P.device)+(1-alpha.view(-1,1,1))*P
    
    def q_t_atom(self, t):
        return self.q_t(self.P_a, t)

    def q_t_ss(self, t, sgs):
        return [self.q_t(self.P_ss[i][sgs], t) for i in range(len(self.P_ss))]

    def q_t_bar(self, P, t):
        alpha_bar = self.beta_scheduler.alphas_cumprod[t]
        num_classes = P.shape[-1]
        return alpha_bar.view(-1,1,1)*torch.eye(num_classes, device=P.device)+ (1 - alpha_bar.view(-1,1,1))*P
    
    def q_t_bar_atom(self, t):
        return self.q_t_bar(self.P_a, t)

    def q_t_bar_ss(self, t, sgs):
        return [self.q_t_bar(self.P_ss[i][sgs], t) for i in range(len(self.P_ss))]

    def sigma_sqr_ratio(self, s_int, t_int):
        return self.beta_scheduler.alphas_cumprod[t_int] / self.beta_scheduler.alphas_cumprod[s_int]
    
    def apply_atom_noise(self, atom_type, t):
        Q_t_bar = self.q_t_bar_atom(t)
        prob_atom_types = atom_type @  Q_t_bar
        return prob_atom_types
    
    def apply_site_symm_noise(self, site_symm, t, sgs):
        Q_t_bars = self.q_t_bar_ss(t, sgs)
        prob_site_symms = self.multiply_block_diagonal(Q_t_bars, site_symm)
        return prob_site_symms

    def sample_atom_types(self, atom_probs):
        return F.one_hot(torch.multinomial(atom_probs, 1).reshape(-1), self.max_atomic_num).float()

    def sample_site_symms(self, site_symms):
        outs = []
        idx = 0
        for ni in self.ss_lengths:
            outs.append(F.one_hot(torch.multinomial(site_symms[..., idx:idx+ni], 1).reshape(-1), ni).float())
            idx += ni
        return torch.cat(outs, 1)
    
    def sample_limit_dist(self, node_mask, sgs):
        """ Sample from the limit distribution of the diffusion process"""
        bs, n_max = node_mask.shape
        a_limit = self.atom_type_prior.expand(bs, n_max, -1)
        U_a = a_limit.flatten(end_dim=-2).multinomial(1).reshape(bs, n_max).to(node_mask.device)
        U_a = F.one_hot(U_a, num_classes=a_limit.shape[-1]).float()
        U_a = U_a * node_mask.unsqueeze(-1)

        U_ss_list = []
        for ss_priors_i_per_sg in self.site_symm_prior_per_sg:
            ss_priors_i_per_sg = ss_priors_i_per_sg.to(node_mask.device)
            ss_priors_i = ss_priors_i_per_sg[sgs]
            ss_limit_i = ss_priors_i.unsqueeze(-2).expand(bs, n_max, -1)
            U_ss_i = ss_limit_i.flatten(end_dim=-2).multinomial(1).reshape(bs, n_max).to(node_mask.device)
            U_ss_i = F.one_hot(U_ss_i, num_classes=ss_limit_i.shape[-1]).float()
            U_ss_list.append(U_ss_i)
        U_ss = torch.cat(U_ss_list, dim=-1)

        return U_a, U_ss

    def sample_discrete_features(self, prob_a, prob_ss, node_mask):
        ''' Sample features from multinomial distribution with given probabilities (probX, probE, proby)
            :param prob_a: bs, n, dx_out        node features
            :param prob_ss: bs, n, dx_out        node features
        '''
        bs, n = node_mask.shape
        # The masked rows should define probability distributions as well
        prob_a[~node_mask] = 1 / prob_a.shape[-1]
        prob_ss_list = self.ss_to_sections(prob_ss)
        #prob_ss_norm_list = []
        for i in range(SITE_SYMM_AXES):
            prob_ss_list[i][~node_mask] = 1 / prob_ss_list[i].shape[-1]
        # Flatten the probability tensor to sample with multinomial
        prob_a = prob_a.reshape(bs * n, -1)       # (bs * n, dx_out)
        # Sample a
        atom_t = prob_a.multinomial(1)                                  # (bs * n, 1)
        atom_t = atom_t.reshape(bs, n)     # (bs, n)
        atom_t = F.one_hot(atom_t, num_classes=prob_a.shape[-1]).float()
        # Sample ss
        site_symm_t_list = []
        for i in range(SITE_SYMM_AXES):
            prob_ss_i = prob_ss_list[i].reshape(bs * n, -1)       # (bs * n, dx_out)
            site_symm_t_i_cat = prob_ss_i.multinomial(1).reshape(bs, n)
            site_symm_t_i =  F.one_hot(site_symm_t_i_cat, num_classes=self.site_symm_pgs).float()
            site_symm_t_list.append(site_symm_t_i)
        site_symm_t = torch.cat(site_symm_t_list, -1)

        return atom_t, site_symm_t


    def p_s_and_t_given_0(self, z_t, Qt, Qsb, Qtb):
        """ M: X, E or charges
            Compute xt @ Qt.T * x0 @ Qsb / x0 @ Qtb @ xt.T for each possible value of x0
            X_t: bs, n, dt
            Qt: bs, d_t-1, dt
            Qsb: bs, d0, d_t-1
            Qtb: bs, d0, dt.
        """
        Qt_T = Qt.transpose(-1, -2)                 # bs, dt, d_t-1
        left_term = z_t @ Qt_T                      # bs, N, d_t-1
        left_term = left_term.unsqueeze(dim=2)      # bs, N, 1, d_t-1

        right_term = Qsb.unsqueeze(1)               # bs, 1, d0, d_t-1
        numerator = left_term * right_term          # bs, N, d0, d_t-1

        X_t_transposed = z_t.transpose(-1, -2)      # bs, dt, N

        prod = Qtb @ X_t_transposed                 # bs, d0, N
        prod = prod.transpose(-1, -2)               # bs, N, d0
        denominator = prod.unsqueeze(-1)            # bs, N, d0, 
        denominator[denominator == 0] = 1e-6

        out = numerator / denominator
        return out

    def p_s_and_t_given_0_a(self, z_t_a, t, s):
        Qtb_a = self.q_t_bar_atom(t)
        Qsb_a = self.q_t_bar_atom(s)
        Qt_a = self.q_t_atom(t)
        return self.p_s_and_t_given_0(z_t_a,Qt_a, Qsb_a, Qtb_a)

    def p_s_and_t_given_0_ss(self, z_t_ss, t, s, sgs):
        Qtb_ss = self.q_t_bar_ss(t, sgs)
        Qsb_ss = self.q_t_bar_ss(s, sgs)
        Qt_ss = self.q_t_ss(t, sgs)
        p_s_and_t_given_0_site_symms = []#torch.zeros((list(z_t_ss.shape[:-1]) +  [27, 0]), device=z_t_ss.device)
        for i in range(len(self.P_ss)):
            p_s_and_t_given_0_site_symms.append(self.p_s_and_t_given_0(z_t_ss[i], Qt_ss[i], Qsb_ss[i], Qtb_ss[i]))
        return p_s_and_t_given_0_site_symms

    def sample_zs_from_zt_and_pred(self, z_t_a, z_t_ss, pred_a, pred_ss, t, s, node_mask, sgs):
        """Samples from zs ~ p(zs | zt). Only used during sampling. """

        # Retrieve transitions matrix
        #Qtb_a = self.q_t_bar_atom(t)
        #Qtb_ss = self.q_t_bar_ss(t)
        #Qsb_a = self.q_t_bar_atom(s)
        #Qsb_ss = self.q_t_bar_ss(s)
        #Qt_a = self.q_t_atom(t)
        #Qt_ss = self.q_t_ss(t)

        # Normalize predictions for the categorical features
        z_t_ss_split = self.ss_to_sections(z_t_ss)
        p_s_and_t_given_0_atom_types = self.p_s_and_t_given_0_a(z_t_a, t, s)
        p_s_and_t_given_0_site_symms = self.p_s_and_t_given_0_ss(z_t_ss_split, t, s, sgs)


        # Dim of these two tensors: bs, N, d0, d_t-1
        #pred_a = F.softmax(pred_a, dim=-1)               # bs, n, d0
        weighted_a = pred_a.unsqueeze(-1) * p_s_and_t_given_0_atom_types         # bs, n, d0, d_t-1
        unnormalized_prob_a = weighted_a.sum(dim=2)                     # bs, n, d_t-1
        unnormalized_prob_a[torch.sum(unnormalized_prob_a, dim=-1) == 0] = 1e-5
        prob_a = unnormalized_prob_a / torch.sum(unnormalized_prob_a, dim=-1, keepdim=True)  # bs, n, d_t-1

        pred_ss_split = self.ss_to_sections(pred_ss)
        prob_ss_list = []
        for pred_ss_i, p_s_and_t_given_0_site_symms_i in zip(pred_ss_split, p_s_and_t_given_0_site_symms):
            #pred_ss_i = F.softmax(pred_ss_i, dim=-1)              # bs, n, d0
            weighted_ss = pred_ss_i.unsqueeze(-1) * p_s_and_t_given_0_site_symms_i         # bs, n, d0, d_t-1
            unnormalized_prob_ss = weighted_ss.sum(dim=2)                     # bs, n, d_t-1
            unnormalized_prob_ss[torch.sum(unnormalized_prob_ss, dim=-1) == 0] = 1e-5
            prob_ss = unnormalized_prob_ss / torch.sum(unnormalized_prob_ss, dim=-1, keepdim=True)  # bs, n, d_t-1
            prob_ss_list.append(prob_ss)
        prob_ss = torch.cat(prob_ss_list, -1)

        assert ((prob_a.sum(dim=-1) - 1).abs() < 1e-4).all()
        assert ((prob_ss.sum(dim=-1) - len(prob_ss_list)).abs() < 1e-4).all()

        sampled_a_s, sampled_ss_s = self.sample_discrete_features(prob_a, prob_ss, node_mask)
        return sampled_a_s, sampled_ss_s

    def discrete_loss(self, sample_a, sample_ss, pred_a, pred_ss):
        '''
        Cross entropy loss for atom_types as well as each site_symm component
        '''
        loss_a = F.nll_loss(torch.log(pred_a + 1e-20), sample_a)
        pred_ss_split = self.ss_to_sections(pred_ss)
        losses = []
        for i, pred_ss_i in enumerate(pred_ss_split):
            loss_ss_i = F.nll_loss(torch.log(pred_ss_i +  1e-20), sample_ss[..., i])
            losses.append(loss_ss_i)
        loss_ss = torch.stack(losses).mean()
        return loss_a, loss_ss

class DiscreteNoiseMarginal(DiscreteNoise):
    def __init__(self, atom_marginals_path, ss_marginals_path, beta_scheduler):
        atom_type_prior = torch.load(atom_marginals_path)
        site_symm_prior_per_sg = torch.load(ss_marginals_path)
        P_ss = nn.ParameterList([nn.Parameter(site_symm_prior_per_sg[i].unsqueeze(-2).expand(NUM_SPACEGROUPS, SITE_SYMM_PGS, SITE_SYMM_PGS).clone(), requires_grad=False) for i in range(SITE_SYMM_AXES)])
        P_a = nn.Parameter(atom_type_prior.unsqueeze(0).expand(MAX_ATOMIC_NUM, -1).clone(), requires_grad=False)
        super().__init__(atom_type_prior, site_symm_prior_per_sg, beta_scheduler, P_ss, P_a)


class DiscreteNoiseMasked(DiscreteNoise):
    def __init__(self, beta_scheduler):
        atom_type_prior = torch.zeros(MAX_ATOMIC_NUM + 1)
        atom_type_prior[-1] = 1
        site_symm_prior = [torch.zeros(SITE_SYMM_PGS + 1) for i in range(SITE_SYMM_AXES)]
        for i in range(SITE_SYMM_AXES):
            site_symm_prior[i][-1] = 1
        site_symm_prior_per_sg = [site_symm_prior_i.expand(NUM_SPACEGROUPS, -1) for site_symm_prior_i in site_symm_prior]
        P_ss = nn.ParameterList([nn.Parameter(site_symm_prior[i].unsqueeze(-2).expand(NUM_SPACEGROUPS, SITE_SYMM_PGS+1, SITE_SYMM_PGS+1).clone(), requires_grad=False) for i in range(SITE_SYMM_AXES)])
        P_a = nn.Parameter(atom_type_prior.unsqueeze(0).expand(MAX_ATOMIC_NUM+1, -1).clone(), requires_grad=False)
        super().__init__(atom_type_prior, site_symm_prior_per_sg, beta_scheduler, P_ss, P_a)
        self.max_atomic_num = MAX_ATOMIC_NUM + 1
        self.site_symm_pgs = SITE_SYMM_PGS + 1

    def sub_predictions(self, pred_a, pred_ss, atom_types, site_symms):
        # Modify atom and site symmetry predictions to account for masked tokens

        # Never predict masked tokens – zero them out
        mask_mask_atom = torch.zeros_like(pred_a) + 1
        mask_mask_atom[:, -1] = 0
        pred_a = pred_a * mask_mask_atom
        mask_mask_symm = torch.zeros_like(pred_ss) + 1
        self.reshape_ss(mask_mask_symm)[:,:,-1] = 0
        pred_ss = pred_ss * mask_mask_symm

        # If something is unmasked, keep it unmasked instead of predicting
        unmasked_atom = (atom_types[..., -1] == 0)[:,None].expand(-1, self.max_atomic_num)
        pred_a = torch.where(unmasked_atom, atom_types, pred_a)
        unmasked_symm = ((self.reshape_ss(site_symms)[:, :, -1] == 0)[:,:,None].expand(-1, -1, self.site_symm_pgs)).flatten(-2, -1)
        pred_ss = torch.where(unmasked_symm, site_symms, pred_ss)

        return pred_a, pred_ss

def find_num_atoms(dummy_ind, total_num_atoms):
    # num_atoms states how many atoms are there in each crystal (num_repr + dummy origin)
    actual_num_atoms = []
    atoms = 0
    for num in total_num_atoms:
        # find number of 0 in dummy_ind from atoms to atoms+num
        actual_num_atoms.append(torch.sum(dummy_ind[atoms:atoms+num] == 0).item())
        atoms += num
        
    return torch.tensor(actual_num_atoms)

def split_argmax_sitesymm(site_symm:torch.Tensor) -> np.ndarray:
    # site_symm : num_repr x 66
    return np.array(np.abs(1 - site_symm.cpu().detach().numpy()) < 0.1, dtype=float)


def modify_frac_coords_one(frac_coords, site_symm, atom_types, spacegroup):
    """`spacegroup` here is actually the LAYER-group number (1..80) -- see
    lg_search_closest_wp / sc2dscg/common/lg_wyckoff.py."""
    layergroup = spacegroup.item()
    site_symm_axis = site_symm.reshape(-1, SITE_SYMM_AXES, SITE_SYMM_PGS).detach().cpu()

    # iterate over frac coords and corresponding site-symm
    new_frac_coords, new_atom_types, new_site_symm = [], [], []
    min_ss_dists = []
    wp_projection_dists = []
    for (sym, frac_coord, atm_type) in zip(site_symm_axis, frac_coords, atom_types):
        frac_coord = frac_coord.cpu().detach().numpy()
        try:
            new_points, wp, repr_index, min_ss_dist, proj_dist = lg_search_closest_wp(
                layergroup, frac_coord, sym.numpy())
            min_ss_dists.append(min_ss_dist)
            wp_projection_dists.append(proj_dist)
            for p in new_points:
                new_frac_coords.append(p)
                new_atom_types.append(atm_type.cpu().detach().numpy())
                new_site_symm.append(sym)
        except:
            # print('Weird things happen, and I did not predict correctly')
            new_frac_coords.append(frac_coord)
            new_atom_types.append(atm_type.cpu().detach().numpy())
            new_site_symm.append(sym.cpu().detach().numpy())

    new_frac_coords = np.stack(new_frac_coords)
    new_atom_types = np.stack(new_atom_types)
    new_site_symm = np.stack(new_site_symm)
    return new_frac_coords, len(new_frac_coords), new_atom_types, new_site_symm, min_ss_dists, wp_projection_dists


def modify_frac_coords(traj:Dict, spacegroups:List[int], num_repr:List[int]) -> Dict:
    device = traj['frac_coords'].device
    total_atoms = 0
    updated_frac_coords = []
    updated_num_atoms = []
    updated_atom_types = []
    updated_site_symm = []
    min_ss_dists, wp_projection_dists = [], []
    
    for index in range(len(num_repr)):
        if num_repr[index] > 0:
            new_frac_coords, new_num_atoms, new_atom_types, new_site_sym,  min_ss_dist, wp_projection_dist = modify_frac_coords_one(
                    traj['frac_coords'][total_atoms:total_atoms+num_repr[index]],
                    traj['site_symm'][total_atoms:total_atoms+num_repr[index]],
                    traj['atom_types'][total_atoms:total_atoms+num_repr[index]],
                    spacegroups[index], 
                )

            if new_num_atoms:
                updated_frac_coords.append(new_frac_coords)
                updated_num_atoms.append(new_num_atoms)
                updated_atom_types.append(new_atom_types)
                updated_site_symm.append(new_site_sym)
                min_ss_dists.append(min_ss_dist)
                wp_projection_dists.append(wp_projection_dist)
        
        total_atoms += num_repr[index]
    
    traj['frac_coords'] = torch.cat([torch.from_numpy(x) for x in updated_frac_coords]).to(device)
    traj['atom_types'] = torch.cat([torch.from_numpy(x) for x in updated_atom_types]).to(device)
    traj['num_atoms'] = torch.tensor(updated_num_atoms).to(device)
    traj['site_symm'] = torch.cat([torch.from_numpy(x) for x in updated_site_symm]).to(device)
    traj['min_ss_dists'] = min_ss_dists
    traj['wp_projection_dists'] = wp_projection_dists

    
    return traj

class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        # populate self.hparams with args and kwargs automagically!
        self.save_hyperparameters()

    def configure_optimizers(self):
        # Give the ported SGEquiDiff lattice sampler its own learning rate
        # (SGEquiDiff uses lattice_lr=1e-4); everything else keeps SymmCD's lr.
        lattice_lr = getattr(self.hparams, 'lattice_lr', 1e-4)
        lattice_params = list(self.lattice_sampler.parameters())
        lattice_ids = {id(p) for p in lattice_params}
        other_params = [p for p in self.parameters() if id(p) not in lattice_ids]
        param_groups = [
            {"params": other_params},
            {"params": lattice_params, "lr": lattice_lr},
        ]
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=param_groups, _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
            "monitor": "val_loss",
            "strict": True,
            "name": None,
        }
        return {"optimizer": opt, "lr_scheduler": lr_scheduler_config}

    def lr_scheduler_step(self, scheduler, metric):
        # Identical to Lightning's own default (metric is always None here --
        # WarmupRestartCosineScheduler is not a ReduceLROnPlateau) -- overridden
        # only because Lightning's `_validate_scheduler_api` requires this hook
        # to be overridden for any custom scheduler that isn't a
        # `torch.optim.lr_scheduler._LRScheduler`/`ReduceLROnPlateau` instance
        # (sc2dscg/common/warmup_cosine.py::WarmupRestartCosineScheduler exposes
        # a plain no-arg `step()` instead).
        if metric is None:
            scheduler.step()
        else:
            scheduler.step(metric)


### Model definition

class SinusoidalTimeEmbeddings(nn.Module):
    """ Attention is all you need. """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class CSPDiffusion(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        
        mask_token = 1 if self.hparams.prior == 'masked' else 0 
        self.decoder = hydra.utils.instantiate(self.hparams.decoder, time_dim=self.hparams.time_dim + self.hparams.latent_dim, latent_dim = self.hparams.latent_dim, pred_type = True, pred_site_symm_type = True, smooth = True, max_atoms=MAX_ATOMIC_NUM+mask_token, mask_token=mask_token)
        self.beta_scheduler = hydra.utils.instantiate(self.hparams.beta_scheduler).to(self.device)
        self.sigma_scheduler = hydra.utils.instantiate(self.hparams.sigma_scheduler).to(self.device)
        self.time_dim = self.hparams.time_dim
        self.latent_dim = self.hparams.latent_dim
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.spacegroup_embedding = build_mlp(in_dim=SG_CONDITION_DIM, hidden_dim=128, fc_num_layers=2, out_dim=self.latent_dim)
        self.keep_lattice = self.hparams.cost_lattice < 1e-5
        self.keep_coords = self.hparams.cost_coord < 1e-5
        self.use_ks = self.hparams.use_ks
        self.use_lattice_params = getattr(self.hparams, 'use_lattice_params', False)
        self.discrete_noise = self.init_discrete_noise(self.hparams.prior)

        # SGEquiDiff lattice sampler: never called under use_ks, but still built --
        # its weights are part of the checkpoint state dict; self.aperiodic reads it.
        raw_ls_cfg = getattr(self.hparams, 'lattice_sampler', None)
        if raw_ls_cfg is None:
            ls_kwargs = {}
        elif isinstance(raw_ls_cfg, dict):
            ls_kwargs = dict(raw_ls_cfg)
        else:
            ls_kwargs = omegaconf.OmegaConf.to_container(raw_ls_cfg, resolve=True)
        self.lattice_sampler = TelescopingDiscreteLatticeSampler(
            LatticeSamplerConfig(**ls_kwargs))

        # Layer groups: aperiodic z-axis coordinate diffusion (SLayerGen Sec 7.5).
        # xy stay periodic (wrapped normal); z is aperiodic (non-wrapped Gaussian, CoM-free,
        # anisotropic noise reaching sigma_T,z Angstrom). Off for the space-group path.
        self.aperiodic = bool(getattr(self.lattice_sampler, 'use_layer_group', False))
        self.aperiodic_sigma_end = float(getattr(self.hparams, 'aperiodic_sigma_end', 45.0))
        # SLayerGen Sec 7.5 score-matching loss weights (periodic vs. aperiodic terms).
        self.w_periodic = float(getattr(self.hparams, 'w_periodic', 2.0))
        self.w_aperiodic = float(getattr(self.hparams, 'w_aperiodic', 1.0))
        # SLayerGen Sec 4.2/page 6: c is masked out of generation entirely and instead
        # fixed to 25A + max empirical layer thickness (same constant for every crystal).
        self.c_fixed = float(getattr(self.hparams, 'c_fixed', 0.0)) or None
        # k-representation + joint diffusion (use_ks=True):
        # log(c_fixed) for the aperiodic k4/k5 linear constraint (see
        # mask_ks_aperiodic / K_REPRESENTATION_JOINT_DIFFUSION.md sec 4).
        self.log_c_fixed = math.log(self.c_fixed) if self.c_fixed else None

        # SGEquiDiff normalization for feeding conventional lattice params to the
        # decoder: divide lengths/angles by their (max-min) range (constants.py in
        # SGEquiDiff). No k-vector conversion.
        self.lattice_length_range = float(
            self.lattice_sampler.MAX_LATTICE_LENGTH - self.lattice_sampler.MIN_LATTICE_LENGTH)
        self.lattice_angle_range = float(
            self.lattice_sampler.MAX_LATTICE_ANGLE - self.lattice_sampler.MIN_LATTICE_ANGLE)

    def lattice_feats_from_params(self, lengths, angles):
        """SGEquiDiff lattice feature: normalized conventional params (B, 6)."""
        return torch.cat([lengths / self.lattice_length_range,
                          angles / self.lattice_angle_range], dim=-1)

    def on_train_start(self):
        log_dict = {
            'comp_valid': 0,
            'struct_valid': 0,
            'valid': 0
        }
        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

    def init_discrete_noise(self, prior='marginal'):
        if prior == 'marginal':
            return DiscreteNoiseMarginal(self.hparams.data.datamodule.atom_marginals_path,
                                         self.hparams.data.datamodule.ss_marginals_path, self.beta_scheduler)
        elif prior == 'masked':
            return DiscreteNoiseMasked(self.beta_scheduler)

    def get_noisy_lattice(self, batch):
        """SGEquiDiff training-time lattice-noise augmentation. Returns the clean
        (lengths, angles) unless training with nonzero noise, in which case the
        rejection-sampled noisy params are returned (no grad)."""
        ls = self.lattice_sampler
        if self.training and (ls.config.lattice_length_noise > 0 or ls.config.lattice_angle_noise > 0):
            sg_idx = (batch.spacegroup - 1).long()
            with torch.no_grad():
                return ls.get_noisy_lattice_lengths_and_angles(
                    batch.lengths.clone(), batch.angles.clone(), sg_idx)
        return batch.lengths, batch.angles

    def lattice_nll(self, batch, noisy_lengths=None, noisy_angles=None):
        """NLL of the GT (clean) conventional lattice under the sampler, conditioned
        on the noisy lattice during training (SGEquiDiff scheme) AND on the atom
        count M -- P(L|M,G)."""
        ls = self.lattice_sampler
        sg_idx = (batch.spacegroup - 1).long()
        # Clamp to the sampler's normalization bounds (guards rare out-of-range crystals).
        lengths = batch.lengths.clamp(min=ls.MIN_LATTICE_LENGTH, max=ls.MAX_LATTICE_LENGTH)
        angles = batch.angles.clamp(min=ls.MIN_LATTICE_ANGLE, max=ls.MAX_LATTICE_ANGLE)
        log_pfs, _ = ls.log_prob(lengths, angles, sg_idx, batch.num_atoms,
                                 noisy_lattice_lengths=noisy_lengths,
                                 noisy_lattice_angles=noisy_angles)  # (B, 6), masked to free params
        free = log_pfs[log_pfs != 0.0]
        if free.numel() == 0:
            return (log_pfs.sum() * 0.0)
        return -free.mean()

    @torch.no_grad()
    def sample_lattice(self, batch):
        """Draw one fixed lattice per crystal from the discretized sampler, conditioned
        on (G, M) -- P(L|M,G). M (batch.num_atoms) is already fixed/known at this point
        (drawn from P(M|G) upstream, before the batch/graph is built).

        Returns ks (B, 6), L (B, 3, 3), and the conventional params lengths (B, 3)
        and angles (B, 3). ks is kept only for internal bookkeeping; the decoder is
        fed the conventional params directly when use_lattice_params is set.
        """
        sg_idx = (batch.spacegroup - 1).long()
        lengths, angles, _, _ = self.lattice_sampler(sg_idx, batch.num_atoms)
        if self.aperiodic and self.c_fixed is not None:
            # SLayerGen Sec 4.2/page 6: c is masked out of generation entirely --
            # the sampler's raw c output is never supervised (its log-prob is
            # masked: lattice_sampler.lattice_transform_and_log_prob_mask_2d), so overriding it with the fixed dataset constant
            # (rather than trusting an uncalibrated sample) is the faithful
            # analog of "generation of c is masked".
            lengths = torch.cat([lengths[:, :2], torch.full_like(lengths[:, 2:3], self.c_fixed)], dim=1)
        ks = lattice_params_to_ks_torch(lengths, angles)
        L = lattice_ks_to_matrix_torch(ks)
        return ks, L, lengths, angles

    def ks_constraint(self, spacegroup):
        """Per-crystal-system + aperiodic-c_fixed k mask, for use_ks (joint
        diffusion). ks_mask/ks_add follow mask_ks's elementwise mask+add
        convention; index 5 is additionally zeroed here when aperiodic (its
        value is instead set deterministically by project_ks/mask_ks_aperiodic,
        a linear function of k4, not an independent masked constant)."""
        ks_mask, ks_add = (sg_to_ks_mask_2d(spacegroup) if self.aperiodic
                            else sg_to_ks_mask(spacegroup))
        if self.aperiodic and self.log_c_fixed is not None:
            ks_mask = ks_mask.clone()
            ks_mask[:, 5] = 0
        return ks_mask, ks_add

    def project_ks(self, ks, ks_mask, ks_add):
        """Apply the per-crystal-system mask, then (if aperiodic) the
        c_fixed constraint. Used identically at training-time forward-noising
        and at every reverse-diffusion step (sample())."""
        ks = mask_ks(ks, ks_mask, ks_add)
        if self.aperiodic and self.log_c_fixed is not None:
            ks = mask_ks_aperiodic(ks, self.log_c_fixed)
        return ks

    def snr_step_size(self, score, noise, snr):
        """Signal-to-noise-ratio-adaptive Langevin corrector step size (Song et al.,
        'Score-Based Generative Modeling through SDEs'; SLayerGen Sec 7.5 uses
        snr=0.4). Self-normalizing -- scales with the ACTUAL observed score/noise
        magnitudes at this step, so it needs no hand-tuned reference scale (a fixed
        step_lr*(sigma/sigma_begin)^2 heuristic assumes periodic-xy's O(1)
        fractional dynamic range and does not transfer to aperiodic z's very
        different Angstrom-derived scale)."""
        score_norm = score.detach().norm()
        noise_norm = noise.norm()
        return 2.0 * (snr * noise_norm / (score_norm + 1e-12)) ** 2

    def sig_z_ang_at(self, sigma_x):
        """z's own (Angstrom) noise scale at the point in the schedule where the
        periodic xy noise scale is `sigma_x` -- same log-remap used in forward()
        (sigma_x=sigma_begin -> sig_z_ang=sigma_begin; sigma_x=sigma_end ->
        sig_z_ang=aperiodic_sigma_end), so sample() can mirror the aperiodic-z
        training target at every reverse-diffusion step."""
        sb, se = self.sigma_scheduler.sigma_begin, self.sigma_scheduler.sigma_end
        u = (torch.log(sigma_x) - math.log(sb)) / (math.log(se) - math.log(sb))
        return torch.exp(math.log(sb) + u * (math.log(self.aperiodic_sigma_end) - math.log(sb)))

    def forward(self, batch):

        batch_size = batch.num_graphs
        atom_types, node_mask = to_dense_batch(batch.atom_types - 1, batch.batch, fill_value=0)
        if self.hparams.prior == 'masked':
            site_symm = torch.cat([batch.site_symm, torch.zeros_like(batch.site_symm)[..., :1]], dim=-1)
        else:
            site_symm = batch.site_symm
        site_symms, node_mask = to_dense_batch(site_symm.flatten(-2, -1), batch.batch, fill_value=0)
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        spacegroup_emb = self.spacegroup_embedding(batch.sg_condition.reshape(-1, SG_CONDITION_DIM))
        time_emb = torch.cat([self.time_embedding(times), spacegroup_emb], dim=-1)
        alphas_cumprod = self.beta_scheduler.alphas_cumprod[times]

        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1. - alphas_cumprod)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]
        
        ks = batch.ks
        if self.use_ks:
            lattices = lattice_ks_to_matrix_torch(batch.ks)
            ks_mask, ks_add = self.ks_constraint(batch.spacegroup)
        else:
            # Geometry uses the CLEAN lattice matrix (SGEquiDiff coord path).
            lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        # SGEquiDiff lattice-noise augmentation: the network is conditioned on the
        # NOISY lattice params during training; the lattice NLL scores the CLEAN
        # lattice conditioned on the noisy one. Not used when use_ks (lattice has
        # its own DDPM noise below, sharing the coordinate/type/site-symm timestep).
        noisy_lengths, noisy_angles = self.get_noisy_lattice(batch)

        frac_coords = batch.frac_coords

        rand_x = torch.randn_like(frac_coords)

        if self.use_ks:
            # k-representation + joint diffusion (see
            # K_REPRESENTATION_JOINT_DIFFUSION.md): lattice k is noised under
            # the SAME shared timestep (c0, c1) as coordinates/types/
            # site-symmetry, then re-projected onto the layer-group +
            # aperiodic-c_fixed constraint, mirroring the original upstream
            # SymmCD's discrete_diffusion_w_site_symm.py.
            rand_ks = torch.randn_like(ks)
            input_ks = self.project_ks(c0[:, None] * ks + c1[:, None] * rand_ks, ks_mask, ks_add)
            input_lattice = lattice_ks_to_matrix_torch(input_ks)
        else:
            # Lattice is produced by the discretized sampler (see lattice_nll), NOT
            # diffused. Feed the ground-truth (clean) lattice to the decoder as fixed
            # conditioning for the coord/type/site-symm diffusion.
            input_ks = ks
            input_lattice = lattices


        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        if self.aperiodic:
            # xy: periodic wrapped-normal (unchanged scale); z: aperiodic Gaussian in
            # Angstroms (sigma_z via log-remap of the schedule to sigma_T,z), CoM-free.
            sb, se = self.sigma_scheduler.sigma_begin, self.sigma_scheduler.sigma_end
            u = (torch.log(sigmas_per_atom) - math.log(sb)) / (math.log(se) - math.log(sb))
            sig_z_ang = torch.exp(math.log(sb) + u * (math.log(self.aperiodic_sigma_end) - math.log(sb)))
            c_per_atom = batch.lengths[:, 2].repeat_interleave(batch.num_atoms)[:, None]
            sig_z_frac = sig_z_ang / c_per_atom
            noise_z = sig_z_frac * rand_x[:, 2:3]
            noise_z = noise_z - scatter(noise_z, batch.batch, dim=0, reduce='mean')[batch.batch]  # CoM-free z
            input_xy = (frac_coords[:, :2] + sigmas_per_atom * rand_x[:, :2]) % 1.
            input_z = frac_coords[:, 2:3] + noise_z                                # no wrap
            input_frac_coords = torch.cat([input_xy, input_z], dim=1)
            self._aniso = (sig_z_frac, noise_z)  # stashed for the target below
        else:
            input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        gt_atom_types_onehot = F.one_hot(atom_types, num_classes=self.discrete_noise.max_atomic_num).float()
        gt_site_symm_binary = site_symms

        atom_type_noised_probs = self.discrete_noise.apply_atom_noise(gt_atom_types_onehot, times)
        site_symm_noised_probs = self.discrete_noise.apply_site_symm_noise(gt_site_symm_binary, times, batch.spacegroup)
        atom_types_noised, site_symms_noised = self.discrete_noise.sample_discrete_features(atom_type_noised_probs, site_symm_noised_probs, node_mask)

        if self.keep_coords:
            input_frac_coords = frac_coords

        if self.keep_lattice:
            input_lattice = lattices
            input_ks = ks

        # pass noised site symmetries and behave similar to atom type probs
        if self.use_lattice_params:
            # SGEquiDiff: feed normalized conventional params (a,b,c,alpha,beta,gamma).
            lattice_feats = self.lattice_feats_from_params(noisy_lengths, noisy_angles)
        else:
            lattice_feats = input_ks if self.use_ks else input_lattice
        symm_t = site_symms_noised[node_mask]
        atom_types_t = atom_types_noised[node_mask]
        pred_lattice, pred_x, pred_t_logit, pred_symm_logit = self.decoder(time_emb, atom_types_t, input_frac_coords, 
                                                    lattice_feats, input_lattice, batch.num_atoms, 
                                                    batch.batch, site_symm_probs=symm_t)
        
        pred_t = F.softmax(pred_t_logit, -1)
        pred_symm = F.softmax(self.discrete_noise.reshape_ss(pred_symm_logit), -1).flatten(-2, -1)
        if self.hparams.prior == 'masked':
            pred_t, pred_symm = self.discrete_noise.sub_predictions(pred_t, pred_symm, atom_types_t, symm_t)

        if self.aperiodic:
            sig_z_frac, noise_z = self._aniso
            tar_xy = (d_log_p_wrapped_normal(sigmas_per_atom * rand_x[:, :2], sigmas_per_atom)
                      / torch.sqrt(sigmas_norm_per_atom))
            # aperiodic z target = sigma_z * grad log p_gaussian(z) = -(noise_z)/sig_z_frac
            tar_z = -noise_z / sig_z_frac
            tar_x = torch.cat([tar_xy, tar_z], dim=1)
        else:
            tar_x = d_log_p_wrapped_normal(sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        
        if self.use_ks:
            # Joint k-diffusion: ordinary epsilon-matching MSE against the
            # masked noise target -- masked/constrained components carry a
            # zero target (they are deterministic given the crystal system/
            # c_fixed, not an independently-noised random variable), matching
            # original SymmCD.
            loss_lattice = F.mse_loss(pred_lattice, ks_mask * rand_ks)
        else:
            # Lattice loss is the discretized-sampler NLL (pred_lattice is unused here).
            loss_lattice = self.lattice_nll(batch, noisy_lengths, noisy_angles)

        diag = {}
        if self.aperiodic:
            # SLayerGen Sec 7.5: separate periodic/aperiodic score-matching terms with
            # w_periodic=2, w_aperiodic=1 (NOT a single flat MSE over all 3 coords) --
            # otherwise the aperiodic-z score is under-supervised relative to xy.
            pred_z, tar_z_ = pred_x[:, 2:3], tar_x[:, 2:3]
            loss_coord_xy = F.mse_loss(pred_x[:, :2], tar_x[:, :2])
            loss_coord_z = F.mse_loss(pred_z, tar_z_)
            loss_coord = self.w_periodic * loss_coord_xy + self.w_aperiodic * loss_coord_z

            # Logged diagnostic: RMS of the predicted vs. target z-score, split
            # by noise level (t above/below the schedule midpoint). tar_z is a
            # CoM-subtracted unit-variance residual (RMS ~= 1) at every t -- unlike
            # periodic xy, whose wrapped-normal score vanishes as t->T -- so a
            # pred_z_rms_hi well below ~1 means the high-noise z target is not learnt.
            t_per_atom = times.repeat_interleave(batch.num_atoms)
            hi_mask = t_per_atom > (self.beta_scheduler.timesteps // 2)
            lo_mask = ~hi_mask
            def _rms(t):
                return t.pow(2).mean().sqrt() if t.numel() > 0 else torch.zeros((), device=pred_z.device)
            diag = {
                'z_pred_rms': _rms(pred_z),
                'z_tar_rms': _rms(tar_z_),
                'z_pred_rms_hi_noise': _rms(pred_z[hi_mask]),
                'z_tar_rms_hi_noise': _rms(tar_z_[hi_mask]),
                'z_pred_rms_lo_noise': _rms(pred_z[lo_mask]),
                'z_tar_rms_lo_noise': _rms(tar_z_[lo_mask]),
            }
            if os.environ.get("DIAGNOSE_Z_DECILE"):
                # Optional (env DIAGNOSE_Z_DECILE): the same RMS bucketed by each
                # crystal's own random t, in bins of 100 steps.
                edges = list(range(0, self.beta_scheduler.timesteps + 100, 100))
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (t_per_atom > lo) & (t_per_atom <= hi)
                    if m.any():
                        print(f"[decile] t in ({lo},{hi}]  n={int(m.sum())}  "
                              f"z_pred_rms={_rms(pred_z[m]).item():.4f}  "
                              f"z_tar_rms={_rms(tar_z_[m]).item():.4f}", flush=True)
        else:
            loss_coord = F.mse_loss(pred_x, tar_x)
            loss_coord_xy = loss_coord_z = None

        loss_type, loss_symm = self.discrete_noise.discrete_loss(batch.atom_types - 1, batch.site_symm.argmax(-1), pred_t, pred_symm)

        loss = (
            self.hparams.cost_lattice * loss_lattice +
            self.hparams.cost_coord * loss_coord +
            self.hparams.cost_type * loss_type +
            self.hparams.cost_symm * loss_symm
        )

        out = {
            'loss' : loss,
            'loss_lattice' : loss_lattice,
            'loss_coord' : loss_coord,
            'loss_type' : loss_type,
            'loss_symm' : loss_symm,
        }
        if self.aperiodic:
            out['loss_coord_xy'] = loss_coord_xy
            out['loss_coord_z'] = loss_coord_z
            out.update(diag)
        return out

    @torch.no_grad()
    def sample(self, batch, diff_ratio = 1.0, step_lr = 1e-5, snr = 0.4, z_freeze_above_t = None):
        # step_lr is accepted for API compatibility but unused: the corrector's
        # step size is SNR-adaptive (see snr_step_size).
        #
        # z_freeze_above_t (mitigates the aperiodic-z divergence):
        # the z-channel's predicted score can be near-zero in the top part of the
        # schedule (measure it with training_data_prep/diagnose_z_score_vs_t.py) --
        # a training limitation in that regime, not a scheduling artifact (the
        # sigma/beta/time-embedding schedules that feed it are smooth there). Setting z_freeze_above_t=T_c
        # truncates the z REVERSE TRAJECTORY to start at t=T_c instead of t=T: the
        # z prior is drawn from the schedule's own N(0.5, sig_z_frac(T_c)^2) (the
        # same kind of analytic-marginal substitution every diffusion sampler
        # already relies on at t=T, just evaluated at a smaller/well-behaved sigma
        # since the real clean-layer spread ~0.04 is negligible next to it), and z
        # is held FROZEN (no corrector/predictor update at all) for t in
        # (T_c, T] where the score is unreliable. xy/atom-types/site-symm/lattice
        # are completely unaffected -- only z's own reverse trajectory is
        # shortened. None (default) runs the full, untruncated trajectory.


        batch_size = batch.num_graphs

        if self.use_ks:
            # k-representation + joint diffusion: k starts at the DDPM prior
            # N(0,1), projected onto the layer-group + c_fixed constraint, and
            # is reverse-diffused jointly with coordinates below (see the
            # predictor step) instead of being drawn once from a separate
            # discretized sampler and held fixed.
            ks_mask, ks_add = self.ks_constraint(batch.spacegroup)
            k_T = self.project_ks(torch.randn([batch_size, 6], device=self.device), ks_mask, ks_add)
            l_T = lattice_ks_to_matrix_torch(k_T)
            # c is fixed/masked (not sampled) either way; a placeholder lengths_T
            # with the correct c in column 2 is enough to reuse the aperiodic-z
            # noise-scale code below unchanged (a, b are never read from it here).
            lengths_T = torch.full((batch_size, 3), float(self.c_fixed or 0.0), device=self.device)
            angles_T = None
            lattice_feats_fixed = None
        else:
            ks_mask, ks_add = sg_to_ks_mask(batch.spacegroup)
            # Draw the (fixed) lattice once from the discretized sampler; held constant
            # across the whole reverse diffusion (SGEquiDiff-style factorization).
            k_T, l_T, lengths_T, angles_T = self.sample_lattice(batch)
            # SGEquiDiff lattice feature (fixed): normalized conventional params.
            lattice_feats_fixed = self.lattice_feats_from_params(lengths_T, angles_T) if self.use_lattice_params else None
        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)

        if self.aperiodic:
            # z limit distribution: layer-centered (Sec 7.8.1 preprocessing puts
            # the GT mean at 0.5) Gaussian at the schedule's largest noise scale,
            # CoM-free per crystal, UNWRAPPED (mirrors forward()'s aperiodic-z
            # training target instead of xy's periodic wrapped-normal).
            c_per_atom_T = lengths_T[:, 2].repeat_interleave(batch.num_atoms)[:, None]
            z_init_t = z_freeze_above_t if z_freeze_above_t is not None else self.beta_scheduler.timesteps
            sig_z_frac_T = self.sig_z_ang_at(self.sigma_scheduler.sigmas[z_init_t]) / c_per_atom_T
            noise_z_T = sig_z_frac_T * torch.randn(batch.num_nodes, 1, device=self.device)
            noise_z_T = noise_z_T - scatter(noise_z_T, batch.batch, dim=0, reduce='mean')[batch.batch]
            x_T = torch.cat([x_T[:, :2], 0.5 + noise_z_T], dim=1)

        _, node_mask = to_dense_batch(batch.batch, batch.batch, fill_value=0)
        t_T, symm_T = self.discrete_noise.sample_limit_dist(node_mask, batch.spacegroup)
        t_T = t_T[node_mask]
        symm_T = symm_T[node_mask]

        if self.keep_coords:
            x_T = batch.frac_coords

        if self.keep_lattice:
            k_T = batch.ks
            l_T = lattice_ks_to_matrix_torch(k_T) if self.use_ks else lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        def wrap_xy(x):
            if not self.aperiodic:
                return x % 1.
            return torch.cat([x[:, :2] % 1., x[:, 2:3]], dim=1)

        if self.aperiodic:
            c_per_atom = lengths_T[:, 2].repeat_interleave(batch.num_atoms)[:, None]
            sig_z_frac_begin = self.sigma_scheduler.sigma_begin / c_per_atom  # sig_z_ang_at(sigma_begin) == sigma_begin

        traj = {self.beta_scheduler.timesteps : {
            'num_atoms' : batch.num_atoms,
            'atom_types' : t_T,
            'site_symm' : symm_T,
            'frac_coords' : wrap_xy(x_T),
            'lattices' : l_T,
            'ks' : k_T,
            'spacegroup': batch.spacegroup,
        }}

        for t in tqdm(range(self.beta_scheduler.timesteps, 0, -1)):

            times = torch.full((batch_size, ), t, device = self.device)

            # get diffusion timestep embeddings, concatenated with spacegroup condition    
            spacegroup_emb = self.spacegroup_embedding(batch.sg_condition.reshape(-1, SG_CONDITION_DIM))
            time_emb = torch.cat([self.time_embedding(times), spacegroup_emb], dim=-1)

            alphas = self.beta_scheduler.alphas[t]
            alphas_cumprod = self.beta_scheduler.alphas_cumprod[t]

            sigmas = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]

            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']
            t_t = traj[t]['atom_types']
            symm_t = traj[t]['site_symm']
            k_t = traj[t]['ks']


            if self.keep_coords:
                x_t = x_T

            if self.keep_lattice:
                l_t = l_T
                k_t = k_T

            # Corrector: SNR-adaptive Langevin step (SLayerGen Sec 7.5, snr=0.4),
            # NOT the fixed step_lr*(sigma/sigma_begin)^2 heuristic -- that formula
            # assumes a periodic-xy-like O(1) dynamic range; for aperiodic z (whose
            # noise scale is Angstrom-derived and spans a much larger range) it
            # injects more noise than the score can correct, so z's spread grows
            # instead of shrinking across the reverse trajectory.
            rand_k = torch.randn_like(k_T) if t > 1 else torch.zeros_like(k_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            lattice_feats_t = lattice_feats_fixed if self.use_lattice_params else (k_t if self.use_ks else l_t)
            _, pred_x, _, _ = self.decoder(time_emb, t_t, x_t,
                                                  lattice_feats_t, l_t, batch.num_atoms,
                                                  batch.batch, site_symm_probs=symm_t)

            if self.aperiodic:
                sig_z_frac_t = self.sig_z_ang_at(sigma_x) / c_per_atom
                score_xy = pred_x[:, :2] * torch.sqrt(sigma_norm)
                # NOTE (sign): unlike d_log_p_wrapped_normal (whose xy target is
                # trained as -true_score, matching the "x - step*score" formula
                # below), tar_z = -noise_z/sig_z_frac = +true_score_z*sig_z_frac
                # (no extra negation) -- so the recovered score must be negated
                # here to match the same "x - step*score" update convention.
                score_z = -pred_x[:, 2:3] / sig_z_frac_t
                step_size_xy = self.snr_step_size(score_xy, rand_x[:, :2], snr)
                step_size_z = self.snr_step_size(score_z, rand_x[:, 2:3], snr)
                if os.environ.get("DIAGNOSE_Z_CORRECTOR") and t == self.beta_scheduler.timesteps:
                    print(f"[corrector t={t}] score_z norm={score_z.norm().item():.6g} "
                          f"noise_z norm={rand_x[:, 2:3].norm().item():.6g} "
                          f"sig_z_frac_t={sig_z_frac_t.mean().item():.6g} "
                          f"step_size_z(pre-clamp)={step_size_z.item():.6g} "
                          f"std_z(pre-clamp)={torch.sqrt(2 * step_size_z).item():.6g}", flush=True)
                # Clamp: snr_step_size divides by ||score||^2 with no floor, so a
                # near-zero z-score makes step_size_z explode far above
                # sig_z_frac_t^2, injecting noise many times the schedule's own
                # noise scale in a single step. A well-calibrated
                # score gives step_size ~= 2*snr^2*sigma^2 (0.32*sigma^2 for
                # snr=0.4), so capping at sigma^2 only clips the pathological case.
                step_size_z = torch.clamp(step_size_z, max=sig_z_frac_t.pow(2).mean())
                if os.environ.get("DIAGNOSE_Z_CORRECTOR") and t == self.beta_scheduler.timesteps:
                    print(f"[corrector t={t}] step_size_z(post-clamp)={step_size_z.item():.6g} "
                          f"std_z(post-clamp)={torch.sqrt(2 * step_size_z).item():.6g}", flush=True)
                std_xy = torch.sqrt(2 * step_size_xy)
                std_z = torch.sqrt(2 * step_size_z)
                x_t_minus_05_xy = x_t[:, :2] - step_size_xy * score_xy + std_xy * rand_x[:, :2]
                if z_freeze_above_t is not None and t > z_freeze_above_t:
                    # Above the truncation point the score is unreliable (see
                    # z_freeze_above_t docstring) -- hold z at its prior value.
                    x_t_minus_05_z = x_t[:, 2:3]
                else:
                    # CoM-free injected noise: forward()'s training
                    # target is built from noise_z that is EXPLICITLY debiased to
                    # zero mean per crystal (`noise_z - scatter(..., 'mean')`), so
                    # the network only ever learns to correct each crystal's
                    # RELATIVE atom-to-atom z spread, never its absolute centroid
                    # (that signal was engineered out of every training example).
                    # Without the same debiasing here, this per-atom iid Gaussian
                    # kick has a nonzero realized per-crystal mean (small crystals
                    # especially), and since nothing in the reverse process is
                    # trained to correct it, it accumulates into an uncorrected
                    # random walk of each crystal's z-centroid across all ~1000
                    # steps: intra-crystal spread converges while the
                    # inter-crystal centroid spread keeps growing and dominates
                    # the combined z_std metric.
                    noise_z_corr = std_z * rand_x[:, 2:3]
                    noise_z_corr = noise_z_corr - scatter(noise_z_corr, batch.batch, dim=0, reduce='mean')[batch.batch]
                    x_t_minus_05_z = x_t[:, 2:3] - step_size_z * score_z + noise_z_corr
                x_t_minus_05 = torch.cat([x_t_minus_05_xy, x_t_minus_05_z], dim=1) if not self.keep_coords else x_t
            else:
                pred_x = pred_x * torch.sqrt(sigma_norm)
                step_size = self.snr_step_size(pred_x, rand_x, snr)
                std_x = torch.sqrt(2 * step_size)
                x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            l_t_minus_05 = l_t
            k_t_minus_05 = k_t

            t_t_minus_05 = t_t

            symm_t_minus_05 = symm_t


            # Predictor
            if self.use_ks:
                rand_k = torch.randn_like(k_T) if t > 1 else torch.zeros_like(k_T)
            else:
                rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)

            #rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            #rand_symm = torch.randn_like(symm_T) if t > 1 else torch.zeros_like(symm_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)

            adjacent_sigma_x = self.sigma_scheduler.sigmas[t-1] 
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))   
            lattice_feats_t_minus_05 = lattice_feats_fixed if self.use_lattice_params else (k_t_minus_05 if self.use_ks else l_t_minus_05)

            pred_l, pred_x, pred_t_logit, pred_symm_logit = self.decoder(time_emb, t_t_minus_05, x_t_minus_05, 
                                                        lattice_feats_t_minus_05, l_t_minus_05, batch.num_atoms, 
                                                        batch.batch, site_symm_probs=symm_t_minus_05)

            # Convert logits to probabilities
            pred_t = F.softmax(pred_t_logit, -1)
            pred_symm = F.softmax(self.discrete_noise.reshape_ss(pred_symm_logit), -1).flatten(-2, -1)
            if self.hparams.prior == 'masked':
                pred_t, pred_symm = self.discrete_noise.sub_predictions(pred_t, pred_symm, t_t_minus_05, symm_t_minus_05)

            pred_t, _ = to_dense_batch(pred_t, batch.batch, fill_value=0)
            pred_symm, _ = to_dense_batch(pred_symm, batch.batch, fill_value=0)

            if self.aperiodic:
                adjacent_sig_z_frac = self.sig_z_ang_at(adjacent_sigma_x) / c_per_atom
                step_size_z = (sig_z_frac_t ** 2 - adjacent_sig_z_frac ** 2)
                std_z = torch.sqrt((adjacent_sig_z_frac ** 2 * step_size_z) / (sig_z_frac_t ** 2))
                score_xy = pred_x[:, :2] * torch.sqrt(sigma_norm)
                score_z = -pred_x[:, 2:3] / sig_z_frac_t  # see sign note in the corrector step above
                x_t_minus_1_xy = x_t_minus_05[:, :2] - step_size * score_xy + std_x * rand_x[:, :2]
                if z_freeze_above_t is not None and t > z_freeze_above_t:
                    x_t_minus_1_z = x_t_minus_05[:, 2:3]
                else:
                    # CoM-free injected noise -- see corrector-step note above.
                    noise_z_pred = std_z * rand_x[:, 2:3]
                    noise_z_pred = noise_z_pred - scatter(noise_z_pred, batch.batch, dim=0, reduce='mean')[batch.batch]
                    x_t_minus_1_z = x_t_minus_05[:, 2:3] - step_size_z * score_z + noise_z_pred
                x_t_minus_1 = torch.cat([x_t_minus_1_xy, x_t_minus_1_z], dim=1) if not self.keep_coords else x_t
            else:
                pred_x = pred_x * torch.sqrt(sigma_norm)
                x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x if not self.keep_coords else x_t

            if self.use_ks:
                # Joint k-diffusion reverse step (same DDPM posterior-mean form
                # as original SymmCD), re-projected onto the constraint after
                # every step.
                k_t_minus_1 = c0 * (k_t_minus_05 - c1 * pred_l) + sigmas * rand_k if not self.keep_lattice else k_t
                k_t_minus_1 = self.project_ks(k_t_minus_1, ks_mask, ks_add)
                l_t_minus_1 = lattice_ks_to_matrix_torch(k_t_minus_1) if not self.keep_lattice else l_t
            else:
                # Lattice is fixed (produced once by the discretized sampler): no reverse update.
                k_t_minus_1 = k_t
                l_t_minus_1 = l_t
            t_t_minus_05, _ = to_dense_batch(t_t_minus_05, batch.batch, fill_value=0)
            symm_t_minus_05, _ = to_dense_batch(symm_t_minus_05, batch.batch, fill_value=0)
            t_t_minus_1, symm_t_minus_1 = self.discrete_noise.sample_zs_from_zt_and_pred(t_t_minus_05, symm_t_minus_05, pred_t, pred_symm, times, times-1, node_mask, batch.spacegroup)
            #t_t_minus_1 = c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t
            #symm_t_minus_1 = c0 * (symm_t_minus_05 - c1 * pred_symm) + sigmas * rand_symm
            t_t_minus_1 = t_t_minus_1[node_mask]
            symm_t_minus_1 = symm_t_minus_1[node_mask]

            traj[t - 1] = {
                'num_atoms' : batch.num_atoms,
                'atom_types' : t_t_minus_1,
                'site_symm' : symm_t_minus_1,
                'frac_coords' : wrap_xy(x_t_minus_1),
                'lattices' : l_t_minus_1,
                'ks' : k_t_minus_1,
                'spacegroup' : batch.spacegroup,
            }
        traj_stack = {
            'num_atoms' : batch.num_atoms,
            'atom_types' : torch.stack([traj[i]['atom_types'] for i in range(self.beta_scheduler.timesteps, -1, -1)]).argmax(dim=-1) + 1,
            'site_symm' : torch.stack([traj[i]['site_symm'] for i in range(self.beta_scheduler.timesteps, -1, -1)]),
            'all_frac_coords' : torch.stack([traj[i]['frac_coords'] for i in range(self.beta_scheduler.timesteps, -1, -1)]),
            'all_lattices' : torch.stack([traj[i]['lattices'] for i in range(self.beta_scheduler.timesteps, -1, -1)]),
            'all_ks': torch.stack([traj[i]['ks'] for i in range(self.beta_scheduler.timesteps, -1, -1)]),
            'all_spacegroup': torch.stack([traj[i]['spacegroup'] for i in range(self.beta_scheduler.timesteps, -1, -1)]),
        }


        # drop all dummy elements (atom types = MAX_ATOMIC_NUM)
        dummy_ind = (traj[0]['atom_types'].argmax(dim=-1) == self.discrete_noise.max_atomic_num).long()
        traj[0]['frac_coords'] = traj[0]['frac_coords'][(1 - dummy_ind).bool()]
        traj[0]['atom_types'] = traj[0]['atom_types'][(1 - dummy_ind).bool()]
        traj[0]['site_symm'] = traj[0]['site_symm'][(1 - dummy_ind).bool()]
        if self.hparams.prior == 'masked':
            # Get rid of masking dimension
            traj[0]['site_symm'] = traj[0]['site_symm'].reshape(-1, SITE_SYMM_AXES, self.discrete_noise.site_symm_pgs)[..., :SITE_SYMM_PGS].flatten(-2, -1)
        # find for each crystal how many non-dummy atoms are there
        traj[0]['num_atoms'] = find_num_atoms(dummy_ind, batch.num_atoms).to(self.device)
        # remove lattices and ks for empty crystals corresponding to num_atoms = 0
        empty_crystals = (traj[0]['num_atoms'] == 0).long()
        traj[0]['ks'] = traj[0]['ks'][(1 - empty_crystals).bool()]
        traj[0]['lattices'] = traj[0]['lattices'][(1 - empty_crystals).bool()]
        print(f"Number of empty crystals generated: {empty_crystals.sum().item()}/{batch_size}")
        
        # use predicted site symmetry to create copies of atoms
        # frac coords, atom types and num atoms removed for empty crystals in modify_frac_coords()
        traj[0] = modify_frac_coords(traj[0], batch.spacegroup, traj[0]['num_atoms'])
        
        # sanity checks for size of tensors
        #assert traj[0]['frac_coords'].size(0) == traj[0]['atom_types'].size(0) == traj[0]['num_atoms'].sum()
        #assert traj[0]['ks'].size(0) == traj[0]['lattices'].size(0) == traj[0]['num_atoms'].size(0)

        return traj[0], traj_stack


    def _renoise_known_discrete(self, t0_dense, symm0_dense, node_mask, lgs, tau):
        """Forward-diffuse the (clean) known atom-type / site-symm one-hots to
        noise level ``tau`` and return flat one-hot samples (RePaint step).
        At tau=0 the clean values are returned exactly; ``self.discrete_noise``
        supplies the forward process over the one-hot dimensions used here
        (SITE_SYMM_AXES=17)."""
        if tau <= 0:
            return t0_dense[node_mask], symm0_dense[node_mask]
        times = torch.full((t0_dense.shape[0],), tau, device=t0_dense.device)
        probs_a = self.discrete_noise.apply_atom_noise(t0_dense, times)
        probs_ss = self.discrete_noise.apply_site_symm_noise(symm0_dense, times, lgs)
        a, ss = self.discrete_noise.sample_discrete_features(probs_a, probs_ss, node_mask)
        return a[node_mask], ss[node_mask]

    @torch.no_grad()
    def sample_constrained(self, batch, diff_ratio=1.0, step_lr=1e-5, snr=0.4,
                           z_freeze_above_t=None, clamp_lattice=False):
        """Constrained (inpainting) reverse diffusion for the 2D layer-group model,
        analogous to SCIGEN. The
        batch must carry, in addition to the usual generation fields (num_atoms,
        spacegroup [here: layer-group number], sg_condition): the constraint's
        fixed conventional lattice parameters ``lengths_known`` (3,) = (a,b,c) and
        ``angles_known`` (3,) = (alpha,beta,gamma) -- c is expected to already be
        the global standardized constant (``lg_motif_constraints.C_FIXED``), and
        alpha=beta=90 (the 2D lattice constraint) -- plus per-node constraint
        targets ``frac_coords_known`` (N,3), ``atom_types_known`` (N,MAX_ATOMIC_NUM
        one-hot), ``site_symm_known`` (N, SITE_SYMM_AXES*SITE_SYMM_PGS one-hot) and
        a per-node binary ``cmask`` (N,1) that is 1 on the constrained (known)
        representative atoms and 0 on the free atoms.

        Each reverse step keeps sample()'s own update (SNR-adaptive corrector,
        CoM-debiased aperiodic-z noise, the jointly diffused k lattice under use_ks) on
        the free atoms (the t=T aperiodic-z prior of the free atoms is drawn
        without that CoM debiasing, unlike sample()'s), and overwrites the known
        atoms with a freshly re-noised copy of the constraint (RePaint). z is inpainted with the SAME aperiodic
        (fraction-of-c, unwrapped) noise convention sample() uses for the free
        atoms -- not the periodic wrapped-normal used for x,y -- since a known
        z=0.5 target is only meaningful under the aperiodic-z schedule.
        """
        batch_size = batch.num_graphs
        device = self.device

        # Constraint's own conventional lattice params.
        lengths = batch.lengths_known.reshape(batch_size, 3).to(device)
        angles = batch.angles_known.reshape(batch_size, 3).to(device)

        # --- lattice target, and how it is injected ---------------------------
        # use_lattice_params: the lattice is NOT diffused (drawn once by the discretized
        # sampler), so the constraint is simply substituted once and held fixed.
        # use_ks (this model): k IS jointly diffused under the shared
        # timestep, so the constraint is injected RePaint-style -- forward-noised
        # to the current level each step -- exactly as the coordinates and the
        # discrete channels already are. Clamping the clean target in instead
        # would feed the decoder a zero-noise lattice beside noisy coordinates,
        # a (k, x, t) combination never seen in training. Set
        # `clamp_lattice=True` for that behaviour as an ablation.
        k_target = lattice_params_to_ks_torch(lengths, angles)
        if self.use_ks:
            ks_mask, ks_add = self.ks_constraint(batch.spacegroup)
            # Project the target onto the layer-group + aperiodic-c_fixed
            # constraint FIRST, so the motif's cell and mask_ks_aperiodic's
            # pinned k5 cannot disagree: the projection reconciles the motif's c
            # (C_FIXED, training_data/c_fixed.json) with the model's c_fixed.
            k_target = self.project_ks(k_target, ks_mask, ks_add)

        def renoise_known_k(tau):
            """Forward-diffuse the clean target k to noise level ``tau`` (the same
            c0/c1 = sqrt(alphas_cumprod), sqrt(1-alphas_cumprod) convention
            forward() uses), then re-project onto the constraint. tau <= 0
            returns the exact target -- so the final reverse step lands on the
            motif's lattice exactly, with no residual noise."""
            if tau <= 0:
                return k_target
            ac = self.beta_scheduler.alphas_cumprod[tau]
            kk = torch.sqrt(ac) * k_target + torch.sqrt(1. - ac) * torch.randn_like(k_target)
            return self.project_ks(kk, ks_mask, ks_add)

        if self.use_ks and not clamp_lattice:
            k_T = renoise_known_k(self.beta_scheduler.timesteps)
        else:
            k_T = k_target
        l_T = lattice_ks_to_matrix_torch(k_T) if self.use_ks else lattice_params_to_matrix_torch(lengths, angles)
        lattice_feats_fixed = self.lattice_feats_from_params(lengths, angles) if self.use_lattice_params else None

        # Known targets (flat, node-indexed) and the per-node mask.
        cmask = batch.cmask.reshape(-1, 1).float().to(device)                # (N,1)
        x0_known = batch.frac_coords_known.to(device)
        x0_known = torch.cat([x0_known[:, :2] % 1., x0_known[:, 2:3]], dim=1) if self.aperiodic else x0_known % 1.
        t0_known = batch.atom_types_known.float().to(device)                 # (N,C)
        symm0_known = batch.site_symm_known.float().to(device)               # (N, SITE_SYMM_AXES*SITE_SYMM_PGS)

        _, node_mask = to_dense_batch(batch.batch, batch.batch, fill_value=0)

        # Dense known one-hots for the discrete forward re-noise. Fill invalid
        # (all-zero) rows with a canonical one-hot so the block-wise multinomial in
        # sample_discrete_features never sees a zero distribution; these rows are on
        # free atoms and are masked out of the blend, so their value is irrelevant.
        t0_dense, _ = to_dense_batch(t0_known, batch.batch, fill_value=0)     # (bs,n,C)
        ss_dense, _ = to_dense_batch(symm0_known, batch.batch, fill_value=0)
        bad_a = (t0_dense.sum(-1, keepdim=True) == 0)
        canon_a = torch.zeros_like(t0_dense); canon_a[..., 0] = 1.
        t0_dense = torch.where(bad_a, canon_a, t0_dense)
        ss_blocks = ss_dense.reshape(*ss_dense.shape[:-1], SITE_SYMM_AXES, self.discrete_noise.site_symm_pgs)
        bad_ss = (ss_blocks.sum(-1, keepdim=True) == 0)
        canon_ss = torch.zeros_like(ss_blocks); canon_ss[..., 0] = 1.
        ss_dense = torch.where(bad_ss, canon_ss, ss_blocks).flatten(-2, -1)

        if self.aperiodic:
            c_per_atom = lengths[:, 2].repeat_interleave(batch.num_atoms)[:, None]

        def renoise_known_xyz(sigma_x, sig_z_frac):
            noise = torch.randn_like(x0_known)
            if self.aperiodic:
                kxy = (x0_known[:, :2] + sigma_x * noise[:, :2]) % 1.
                kz = x0_known[:, 2:3] + sig_z_frac * noise[:, 2:3]  # aperiodic: no wrap
                return torch.cat([kxy, kz], dim=1)
            return (x0_known + sigma_x * noise) % 1.

        # Initial (t=T) state: model limit prior on free atoms, re-noised constraint
        # on known atoms.
        x_T = torch.rand([batch.num_nodes, 3]).to(device)
        t_T, symm_T = self.discrete_noise.sample_limit_dist(node_mask, batch.spacegroup)
        t_T = t_T[node_mask]; symm_T = symm_T[node_mask]
        T = self.beta_scheduler.timesteps
        z_init_t = z_freeze_above_t if z_freeze_above_t is not None else T
        if self.aperiodic:
            sig_z_frac_T = self.sig_z_ang_at(self.sigma_scheduler.sigmas[z_init_t]) / c_per_atom
            kx = renoise_known_xyz(self.sigma_scheduler.sigmas[T], sig_z_frac_T)
            x_T = torch.cat([x_T[:, :2], 0.5 + sig_z_frac_T * torch.randn(batch.num_nodes, 1, device=device)], dim=1)
        else:
            kx = renoise_known_xyz(self.sigma_scheduler.sigmas[T], None)
        ka, kss = self._renoise_known_discrete(t0_dense, ss_dense, node_mask, batch.spacegroup, T)
        x_T = cmask * kx + (1 - cmask) * (x_T[:, :2] % 1. if not self.aperiodic else torch.cat([x_T[:, :2] % 1., x_T[:, 2:3]], dim=1))
        t_T = cmask * ka + (1 - cmask) * t_T
        symm_T = cmask * kss + (1 - cmask) * symm_T

        traj = {T: {
            'num_atoms': batch.num_atoms,
            'atom_types': t_T,
            'site_symm': symm_T,
            'frac_coords': x_T,
            'lattices': l_T,
            'ks': k_T,
            'spacegroup': batch.spacegroup,
        }}

        for t in tqdm(range(T, 0, -1)):
            times = torch.full((batch_size,), t, device=device)
            spacegroup_emb = self.spacegroup_embedding(batch.sg_condition.reshape(-1, SG_CONDITION_DIM))
            time_emb = torch.cat([self.time_embedding(times), spacegroup_emb], dim=-1)

            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']
            t_t = traj[t]['atom_types']
            symm_t = traj[t]['site_symm']
            k_t = traj[t]['ks']

            # Corrector.
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            lattice_feats_t = lattice_feats_fixed if self.use_lattice_params else (k_t if self.use_ks else l_t)
            _, pred_x, _, _ = self.decoder(time_emb, t_t, x_t,
                                           lattice_feats_t, l_t, batch.num_atoms,
                                           batch.batch, site_symm_probs=symm_t)

            if self.aperiodic:
                sig_z_frac_t = self.sig_z_ang_at(sigma_x) / c_per_atom
                score_xy = pred_x[:, :2] * torch.sqrt(sigma_norm)
                score_z = -pred_x[:, 2:3] / sig_z_frac_t
                step_size_xy = self.snr_step_size(score_xy, rand_x[:, :2], snr)
                step_size_z = self.snr_step_size(score_z, rand_x[:, 2:3], snr)
                step_size_z = torch.clamp(step_size_z, max=sig_z_frac_t.pow(2).mean())
                std_xy = torch.sqrt(2 * step_size_xy)
                std_z = torch.sqrt(2 * step_size_z)
                x_t_minus_05_xy = x_t[:, :2] - step_size_xy * score_xy + std_xy * rand_x[:, :2]
                if z_freeze_above_t is not None and t > z_freeze_above_t:
                    x_t_minus_05_z = x_t[:, 2:3]
                else:
                    noise_z_corr = std_z * rand_x[:, 2:3]
                    noise_z_corr = noise_z_corr - scatter(noise_z_corr, batch.batch, dim=0, reduce='mean')[batch.batch]
                    x_t_minus_05_z = x_t[:, 2:3] - step_size_z * score_z + noise_z_corr
                x_t_minus_05 = torch.cat([x_t_minus_05_xy, x_t_minus_05_z], dim=1)
            else:
                pred_x = pred_x * torch.sqrt(sigma_norm)
                step_size = self.snr_step_size(pred_x, rand_x, snr)
                std_x = torch.sqrt(2 * step_size)
                x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x

            # Inpaint known coords at level t (keep decoder-input consistent).
            kx = renoise_known_xyz(sigma_x, sig_z_frac_t if self.aperiodic else None)
            x_t_minus_05 = cmask * kx + (1 - cmask) * x_t_minus_05
            l_t_minus_05 = l_t
            k_t_minus_05 = k_t
            t_t_minus_05 = t_t
            symm_t_minus_05 = symm_t

            # Predictor.
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            adjacent_sigma_x = self.sigma_scheduler.sigmas[t - 1]
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))
            lattice_feats_t_minus_05 = lattice_feats_fixed if self.use_lattice_params else (k_t_minus_05 if self.use_ks else l_t_minus_05)
            pred_l, pred_x, pred_t_logit, pred_symm_logit = self.decoder(
                time_emb, t_t_minus_05, x_t_minus_05,
                lattice_feats_t_minus_05, l_t_minus_05, batch.num_atoms,
                batch.batch, site_symm_probs=symm_t_minus_05)
            pred_t = F.softmax(pred_t_logit, -1)
            pred_symm = F.softmax(self.discrete_noise.reshape_ss(pred_symm_logit), -1).flatten(-2, -1)
            if self.hparams.prior == 'masked':
                pred_t, pred_symm = self.discrete_noise.sub_predictions(pred_t, pred_symm, t_t_minus_05, symm_t_minus_05)
            pred_t, _ = to_dense_batch(pred_t, batch.batch, fill_value=0)
            pred_symm, _ = to_dense_batch(pred_symm, batch.batch, fill_value=0)

            if self.aperiodic:
                adjacent_sig_z_frac = self.sig_z_ang_at(adjacent_sigma_x) / c_per_atom
                step_size_z = (sig_z_frac_t ** 2 - adjacent_sig_z_frac ** 2)
                std_z = torch.sqrt((adjacent_sig_z_frac ** 2 * step_size_z) / (sig_z_frac_t ** 2))
                score_xy = pred_x[:, :2] * torch.sqrt(sigma_norm)
                score_z = -pred_x[:, 2:3] / sig_z_frac_t
                x_t_minus_1_xy = x_t_minus_05[:, :2] - step_size * score_xy + std_x * rand_x[:, :2]
                if z_freeze_above_t is not None and t > z_freeze_above_t:
                    x_t_minus_1_z = x_t_minus_05[:, 2:3]
                else:
                    noise_z_pred = std_z * rand_x[:, 2:3]
                    noise_z_pred = noise_z_pred - scatter(noise_z_pred, batch.batch, dim=0, reduce='mean')[batch.batch]
                    x_t_minus_1_z = x_t_minus_05[:, 2:3] - step_size_z * score_z + noise_z_pred
                x_t_minus_1 = torch.cat([x_t_minus_1_xy, x_t_minus_1_z], dim=1)
            else:
                pred_x = pred_x * torch.sqrt(sigma_norm)
                x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x

            if self.use_ks and not clamp_lattice:
                # RePaint the lattice: the model's own k reverse-update is
                # discarded (the whole cell is constrained), replaced by the
                # target re-noised to level t-1. At t=1 -> tau=0 -> exact target.
                k_t_minus_1 = renoise_known_k(t - 1)
                l_t_minus_1 = lattice_ks_to_matrix_torch(k_t_minus_1)
            else:
                # Lattice fixed to the constraint: no reverse update.
                k_t_minus_1 = k_t
                l_t_minus_1 = l_t
            t_dense, _ = to_dense_batch(t_t_minus_05, batch.batch, fill_value=0)
            symm_dense, _ = to_dense_batch(symm_t_minus_05, batch.batch, fill_value=0)
            t_t_minus_1, symm_t_minus_1 = self.discrete_noise.sample_zs_from_zt_and_pred(
                t_dense, symm_dense, pred_t, pred_symm, times, times - 1, node_mask, batch.spacegroup)
            t_t_minus_1 = t_t_minus_1[node_mask]
            symm_t_minus_1 = symm_t_minus_1[node_mask]

            # Inpaint known coords / types / site-symm at level t-1 (RePaint).
            kx = renoise_known_xyz(adjacent_sigma_x, adjacent_sig_z_frac if self.aperiodic else None) if t > 1 else x0_known
            ka, kss = self._renoise_known_discrete(t0_dense, ss_dense, node_mask, batch.spacegroup, t - 1)
            x_t_minus_1 = cmask * kx + (1 - cmask) * x_t_minus_1
            t_t_minus_1 = cmask * ka + (1 - cmask) * t_t_minus_1
            symm_t_minus_1 = cmask * kss + (1 - cmask) * symm_t_minus_1

            wrapped = torch.cat([x_t_minus_1[:, :2] % 1., x_t_minus_1[:, 2:3]], dim=1) if self.aperiodic else x_t_minus_1 % 1.
            traj[t - 1] = {
                'num_atoms': batch.num_atoms,
                'atom_types': t_t_minus_1,
                'site_symm': symm_t_minus_1,
                'frac_coords': wrapped,
                'lattices': l_t_minus_1,
                'ks': k_t_minus_1,
                'spacegroup': batch.spacegroup,
            }

        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': torch.stack([traj[i]['atom_types'] for i in range(T, -1, -1)]).argmax(dim=-1) + 1,
            'site_symm': torch.stack([traj[i]['site_symm'] for i in range(T, -1, -1)]),
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in range(T, -1, -1)]),
            'all_lattices': torch.stack([traj[i]['lattices'] for i in range(T, -1, -1)]),
            'all_ks': torch.stack([traj[i]['ks'] for i in range(T, -1, -1)]),
            'all_spacegroup': torch.stack([traj[i]['spacegroup'] for i in range(T, -1, -1)]),
        }

        # Drop dummy atoms (none under the marginal prior) and expand Wyckoff orbits.
        dummy_ind = (traj[0]['atom_types'].argmax(dim=-1) == self.discrete_noise.max_atomic_num).long()
        traj[0]['frac_coords'] = traj[0]['frac_coords'][(1 - dummy_ind).bool()]
        traj[0]['atom_types'] = traj[0]['atom_types'][(1 - dummy_ind).bool()]
        traj[0]['site_symm'] = traj[0]['site_symm'][(1 - dummy_ind).bool()]
        if self.hparams.prior == 'masked':
            traj[0]['site_symm'] = traj[0]['site_symm'].reshape(-1, SITE_SYMM_AXES, self.discrete_noise.site_symm_pgs)[..., :SITE_SYMM_PGS].flatten(-2, -1)
        traj[0]['num_atoms'] = find_num_atoms(dummy_ind, batch.num_atoms).to(device)
        empty_crystals = (traj[0]['num_atoms'] == 0).long()
        traj[0]['ks'] = traj[0]['ks'][(1 - empty_crystals).bool()]
        traj[0]['lattices'] = traj[0]['lattices'][(1 - empty_crystals).bool()]
        print(f"Number of empty crystals generated: {empty_crystals.sum().item()}/{batch_size}")

        # Use predicted site symmetry to create copies of atoms (layer-group-aware,
        # same post-processing as unconstrained sample()).
        traj[0] = modify_frac_coords(traj[0], batch.spacegroup, traj[0]['num_atoms'])

        return traj[0], traj_stack


    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        loss_lattice = output_dict['loss_lattice']
        loss_coord = output_dict['loss_coord']
        loss_type = output_dict['loss_type']
        loss_symm = output_dict['loss_symm']
        loss = output_dict['loss']

        self.log_dict(
            {'train_loss': loss,
            'lattice_loss': loss_lattice,
            'coord_loss': loss_coord,
            'type_loss': loss_type,
            'symm_loss': loss_symm,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )

        if self.aperiodic:
            # z-score training diagnostic (see forward()) -- kept off the prog_bar
            # to avoid clutter, but logged to wandb every step/epoch.
            self.log_dict(
                {k: output_dict[k] for k in (
                    'loss_coord_xy', 'loss_coord_z', 'z_pred_rms', 'z_tar_rms',
                    'z_pred_rms_hi_noise', 'z_tar_rms_hi_noise',
                    'z_pred_rms_lo_noise', 'z_tar_rms_lo_noise')},
                on_step=True,
                on_epoch=True,
                prog_bar=False,
            )

        if loss.isnan():
            return None

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='val')

        self.log_dict(
            log_dict,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )

        if (self.current_epoch + 1) % self.hparams.data.eval_every_epoch == 0 and batch_idx == 0:
            # run a simpler evaluation
            self.simple_gen_evaluation()

        return loss

    def simple_gen_evaluation(self):
        
        eval_model_name_dataset = {
            "mp20": "mp", # encompasses mp20, mpsa52
            "perovskite": "perov",
            "carbon": "carbon",
        }
        if self.hparams.data.eval_model_name not in eval_model_name_dataset:
            print(f"simple_gen_evaluation: no in-training sample evaluation for "
                  f"eval_model_name={self.hparams.data.eval_model_name!r}; skipped.")
            return
        test_set = SampleDataset(
                            eval_model_name_dataset[self.hparams.data.eval_model_name], 
                            self.hparams.data.eval_generate_samples, 
                            self.hparams.data.datamodule.datasets.train.save_path,
                            self.hparams.data.datamodule.datasets.train.sg_info_path,)
        
        test_loader = DataLoader(test_set, batch_size = 50)
        frac_coords = []
        num_atoms = []
        atom_types = []
        lattices = []
        spacegroups = []
        site_symmetries = []
        for idx, batch in enumerate(test_loader):

            if torch.cuda.is_available():
                batch.cuda()
            outputs, traj = self.sample(batch, step_lr = 1e-5)
            del traj
            frac_coords.append(outputs['frac_coords'].detach().cpu())
            num_atoms.append(outputs['num_atoms'].detach().cpu())
            atom_types.append(outputs['atom_types'].detach().cpu())
            lattices.append(outputs['lattices'].detach().cpu())
            spacegroups.append(outputs['spacegroup'].detach().cpu())
            site_symmetries.append(outputs['site_symm'].detach().cpu())
            del outputs

        frac_coords = torch.cat(frac_coords, dim=0)
        num_atoms = torch.cat(num_atoms, dim=0)
        atom_types = torch.cat(atom_types, dim=0)
        lattices = torch.cat(lattices, dim=0)
        spacegroups = torch.cat(spacegroups, dim=0)
        site_symmetries = torch.cat(site_symmetries, dim=0)
        lengths, angles = lattices_to_params_shape(lattices)
        
        # generated crystals
        kwargs = {"spacegroups": spacegroups, "site_symmetries": site_symmetries}
        pred_crys_array_list = get_crystals_list(frac_coords, atom_types, lengths, angles, num_atoms, **kwargs)
        gen_crys = p_map(lambda x: Crystal(x), pred_crys_array_list)
        print(f"INFO: Done generating {self.hparams.data.eval_generate_samples} crystals (Epoch: {self.current_epoch + 1})")
        
        # ground truth crystals
        if os.path.exists(self.hparams.data.datamodule.datasets.val[0].gt_crys_path):
            gt_crys = torch.load(self.hparams.data.datamodule.datasets.val[0].gt_crys_path)
        else:
            csv = pd.read_csv(self.hparams.data.datamodule.datasets.val[0].path)
            gt_crys = t_map(get_gt_crys_ori, csv['cif'])
            torch.save(gt_crys, self.hparams.data.datamodule.datasets.val[0].gt_crys_path)
            
        print(f"INFO: Done reading ground truth crystals (Epoch: {self.current_epoch + 1})")
        
        gen_evaluator = GenEval(gen_crys, gt_crys, n_samples=0, eval_model_name=self.hparams.data.eval_model_name,
                                gt_prop_eval_path=self.hparams.data.datamodule.datasets.val[0].gt_prop_eval_path)
        gen_metrics = gen_evaluator.get_metrics()
        print(gen_metrics)
        
        self.log_dict(gen_metrics)

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='test')

        self.log_dict(
            log_dict,
        )
        return loss

    def compute_stats(self, output_dict, prefix):

        loss_lattice = output_dict['loss_lattice']
        loss_coord = output_dict['loss_coord']
        loss_type = output_dict['loss_type']
        loss_symm = output_dict['loss_symm']
        loss = output_dict['loss']

        log_dict = {
            f'{prefix}_loss': loss,
            f'{prefix}_lattice_loss': loss_lattice,
            f'{prefix}_coord_loss': loss_coord,
            f'{prefix}_type_loss': loss_type,
            f'{prefix}_symm_loss': loss_symm,
        }
        if self.aperiodic:
            for k in ('loss_coord_xy', 'loss_coord_z', 'z_pred_rms', 'z_tar_rms',
                      'z_pred_rms_hi_noise', 'z_tar_rms_hi_noise',
                      'z_pred_rms_lo_noise', 'z_tar_rms_lo_noise'):
                log_dict[f'{prefix}_{k}'] = output_dict[k]

        return log_dict, loss

    