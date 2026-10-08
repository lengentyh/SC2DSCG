"""Diagnostic: for a trained checkpoint, sweep the training-time forward()
computation over FIXED (not randomly sampled) timesteps t, using a real validation
batch, to see exactly where the z-channel's predicted score magnitude (z_pred_rms)
collapses relative to its target (z_tar_rms, which is a CoM-subtracted unit-variance
residual and so should be ~1.0 at EVERY t by construction -- unlike periodic xy, whose
wrapped-normal target correctly vanishes as t->T).

Reuses forward()'s own z_pred_rms/z_tar_rms diagnostic
by monkeypatching beta_scheduler.uniform_sample_t to return a
constant t instead of a random one, for one forward pass per swept t value.
"""
import os
# Repo-relative (training_data_prep/ sits one level below the repo root, like scripts/).
# Binding to the repo root keeps this script using THIS repo's sc2dscg/ and
# runs/, wherever the repo is cloned.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("PROJECT_ROOT", REPO_ROOT)
os.environ.setdefault("WANDB_DIR", os.path.join(REPO_ROOT, "runs", "wandb"))
os.environ.setdefault("WANDB_MODE", "offline")
import sys
sys.path.insert(0, REPO_ROOT)

import torch
from pathlib import Path
from scripts.eval_utils import load_model

model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    os.path.join(REPO_ROOT, "checkpoints", "sc2dscg_ep329"))
model, (train_loader, val_loader), cfg = load_model(model_path, load_data=True, testing=False)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

batch = next(iter(val_loader)).to(device)
print("batch num_graphs", batch.num_graphs, "num_nodes", batch.num_nodes)

t_values = [1, 5, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950, 990, 999, 1000]
print(f"{'t':>5}  {'z_pred_rms':>10}  {'z_tar_rms':>10}  {'ratio':>8}  {'loss_z':>8}  {'loss_xy':>8}")
for t in t_values:
    def fixed_t(batch_size, device, _t=t):
        return torch.full((batch_size,), _t, dtype=torch.long, device=device)
    model.beta_scheduler.uniform_sample_t = fixed_t
    with torch.no_grad():
        out = model(batch)
    pr, tr = out['z_pred_rms'].item(), out['z_tar_rms'].item()
    print(f"{t:5d}  {pr:10.4f}  {tr:10.4f}  {pr/tr:8.4f}  {out['loss_coord_z'].item():8.4f}  {out['loss_coord_xy'].item():8.4f}")
