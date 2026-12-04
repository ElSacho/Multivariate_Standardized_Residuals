"""Common interface of the methods and Monte Carlo volumes."""

import math
import random
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from mvsr import Gaussian, conformal_quantile  # noqa: F401  (re-exported for the methods)


def seed_all(seed: int):
    """Seed the global random generators (used by third-party code that does not take a generator)."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def as_tensor(a, dtype=torch.float32) -> Tensor:
    return a.to(dtype) if isinstance(a, Tensor) else torch.as_tensor(np.asarray(a), dtype=dtype)


class Method:
    """A conformal method for full outputs, and the section of its sets at revealed outputs.

    ``fit`` trains what the method needs, ``calibrate`` computes the conformal threshold, then
    ``contains``, ``volume`` (volume ** (1/k) of each set) and ``section_volume`` (volume ** (1/h)
    of the section of each set at the revealed outputs, h hidden outputs) evaluate the sets.
    """

    name = "method"

    def fit(self, data, seed: int):
        return self

    def calibrate(self, X, Y, alpha: float):
        raise NotImplementedError

    def contains(self, X, Y) -> np.ndarray:
        raise NotImplementedError

    def volume(self, X) -> np.ndarray:
        raise NotImplementedError

    def section_volume(self, X, Y, revealed: Sequence[int]) -> np.ndarray:
        raise NotImplementedError


def sample_gaussian(mean: Tensor, cov: Tensor, n: int, generator: Optional[torch.Generator] = None):
    """n samples of N(mean[i], cov[i]) for each i, shape (n, b, k), and their log densities (n, b)."""
    b, k = mean.shape
    chol = torch.linalg.cholesky(cov)
    eps = torch.randn((n, b, k), generator=generator, dtype=mean.dtype)
    z = mean + torch.einsum("bij,nbj->nbi", chol, eps)
    log_q = (-0.5 * (eps**2).sum(-1) - torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
             - 0.5 * k * math.log(2 * math.pi))
    return z, log_q


def importance_log_volume(inside: Callable[[Tensor], Tensor], mean: Tensor, cov: Tensor, n: int,
                          generator: Optional[torch.Generator] = None, batch_size: int = 256) -> Tensor:
    """Log volume of a batch of sets by importance sampling with Gaussian proposals.

    ``inside(z, sl)`` maps points z of shape (n, b, k), drawn for the test points ``sl`` (a slice
    of length b), to a boolean tensor (n, b): whether z[:, i] is in the set of test point i. The estimate is unbiased whatever the proposal
    N(mean[i], cov[i]); the proposal only changes its variance. Returns -inf for a set that no
    sample hits.
    """
    out = []
    for start in range(0, len(mean), batch_size):
        sl = slice(start, start + batch_size)
        z, log_q = sample_gaussian(mean[sl], cov[sl], n, generator)
        hit = inside(z, sl)
        log_w = torch.where(hit, -log_q, torch.full_like(log_q, -math.inf))
        out.append(torch.logsumexp(log_w, dim=0) - math.log(n))
    return torch.cat(out)


def scaled(log_volume: Tensor, dim: int) -> np.ndarray:
    return torch.exp(log_volume.double() / dim).numpy()


def section_proposal(mean: Tensor, cov: Tensor, revealed: Sequence[int], values: Tensor, inflation: float = 2.0):
    """Proposal for the hidden outputs: the Gaussian N(mean, cov) conditioned on the revealed
    outputs, with its standard deviations multiplied by ``inflation``."""
    g = Gaussian.from_covariance(mean.double(), cov.double()).condition(list(revealed), values.double())
    return g.mean, g.covariance() * inflation**2
