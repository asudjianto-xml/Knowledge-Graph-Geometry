"""Reproducibility helpers.

Benchmark-faithful evaluation means we must report mean and spread over several
seeds, so seeding is a first-class concern rather than an afterthought.
"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch (CPU + CUDA).

    Set ``deterministic=True`` to also force deterministic cuDNN kernels. That
    trades some throughput for bit-reproducibility; we leave it off by default
    and instead report variation across seeds, as the re-evaluation literature
    recommends.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
