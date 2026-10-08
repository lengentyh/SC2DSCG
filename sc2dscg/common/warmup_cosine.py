"""Learning-rate schedule: linear warmup, then cosine annealing with warm
restarts and a per-restart decay of the peak LR (SGDR).

Licence: this file is derived from timm's `timm/scheduler/cosine_lr.py`
(Copyright 2019 Ross Wightman) and is licensed under the Apache License 2.0,
not the MIT licence of the rest of the repository; see THIRD_PARTY_NOTICES.md.
Modified from the original: reduced to one code path, argument-free `step()`,
and an optional `param_group_indices` (see the class docstring).

Wired in through `conf/optim/default.yaml` and
`BaseModule.configure_optimizers`. The schedule is purely step-based (no
monitored metric), so it cannot be driven to its floor early by a noisy
validation loss. With use_ks=True the lattice is a decoder output head and
shares the decoder's optimizer group, so one schedule covers the whole model.
"""
import math



class WarmupRestartCosineScheduler:
    """SGDR-style cosine annealing with warm restarts and a per-restart peak-LR
    decay, ported from `timm.scheduler.cosine_lr.CosineLRScheduler` (Ross
    Wightman, Apache-2.0) -- only the `cycle_mul=1`/`k_decay=1`/no-noise code
    path is reproduced here (the only path this project uses), to avoid adding
    all of `timm` as a dependency for one scheduler class. Constructor
    arguments are named identically to timm's so the two are drop-in
    equivalent for every parameter actually used here.

    Exposes a no-arg `step()` (self-tracks its own epoch count) rather than
    timm's own `step(epoch)`, to match pytorch-lightning's automatic-
    optimization calling convention for `interval: "epoch"` schedulers: the
    default `LightningModule.lr_scheduler_step` just calls `scheduler.step()`
    with no arguments (`pytorch_lightning/core/module.py`), which would raise
    `TypeError` against timm's own scheduler directly.
    """

    def __init__(self, optimizer, t_initial, warmup_t=0, warmup_lr_init=0.0,
                 warmup_prefix=False, lr_min=0.0, cycle_decay=1.0, cycle_limit=1,
                 param_group_indices=None):
        # `self.optimizer` is the real optimizer (pytorch_lightning checks its
        # identity); `param_group_indices` selects the param groups this
        # instance drives (default: all).
        self.optimizer = optimizer
        self._indices = list(range(len(optimizer.param_groups))) if param_group_indices is None else list(param_group_indices)
        self.t_initial = t_initial
        self.warmup_t = warmup_t
        self.warmup_lr_init = warmup_lr_init
        self.warmup_prefix = warmup_prefix
        self.lr_min = lr_min
        self.cycle_decay = cycle_decay
        self.cycle_limit = cycle_limit
        self.base_lrs = [optimizer.param_groups[i]["lr"] for i in self._indices]
        self.warmup_steps = (
            [(b - warmup_lr_init) / warmup_t for b in self.base_lrs] if warmup_t
            else [1.0 for _ in self.base_lrs]
        )
        self._epoch = -1
        self.step()  # apply the t=0 LR immediately, matching torch _LRScheduler's own convention

    def _get_lr(self, t):
        if t < self.warmup_t:
            return [self.warmup_lr_init + t * s for s in self.warmup_steps]
        tt = t - self.warmup_t if self.warmup_prefix else t
        i = tt // self.t_initial
        t_curr = tt - self.t_initial * i
        gamma = self.cycle_decay ** i
        lr_max = [b * gamma for b in self.base_lrs]
        if i < self.cycle_limit:
            return [
                self.lr_min + 0.5 * (lm - self.lr_min) * (1 + math.cos(math.pi * t_curr / self.t_initial))
                for lm in lr_max
            ]
        return [self.lr_min for _ in self.base_lrs]

    def step(self):
        self._epoch += 1
        for idx, lr in zip(self._indices, self._get_lr(self._epoch)):
            self.optimizer.param_groups[idx]["lr"] = lr

    def get_last_lr(self):
        return [self.optimizer.param_groups[i]["lr"] for i in self._indices]

    def state_dict(self):
        return {"_epoch": self._epoch}

    def load_state_dict(self, state_dict):
        self._epoch = state_dict["_epoch"]


def build_warmup_restart_cosine_scheduler(optimizer, t_initial, warmup_t=100,
                                           warmup_prefix=True, lr_min=1e-5,
                                           cycle_decay=0.8, cycle_limit=10,
                                           warmup_lr_init=0.0, param_group_indices=None):
    """Hydra-instantiable factory. Choose warmup_t + t_initial * cycle_limit
    equal to the training budget so the last restart cycle ends exactly at the
    final epoch (conf/optim/default.yaml: 100 + 475 * 4 = 2000).

    `param_group_indices`: the `optimizer.param_groups` indices this instance
    drives (default: all of them).
    """
    return WarmupRestartCosineScheduler(
        optimizer, t_initial=t_initial, warmup_t=warmup_t, warmup_lr_init=warmup_lr_init,
        warmup_prefix=warmup_prefix, lr_min=lr_min, cycle_decay=cycle_decay,
        cycle_limit=cycle_limit, param_group_indices=param_group_indices,
    )
