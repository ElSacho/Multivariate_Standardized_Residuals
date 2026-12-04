"""Conformal quantile and ellipsoidal prediction regions."""

from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence, Union

import torch
from torch import Tensor

from .gaussian import Gaussian, _as_index, log_unit_ball_volume, safe_cholesky


def conformal_quantile(scores, alpha: float) -> float:
    """Split-conformal threshold: the ``ceil((1 - alpha)(n + 1))``-th smallest of the ``n`` scores.

    With exchangeable data, a new score is below this threshold with probability at least
    ``1 - alpha`` (and less than ``1 - alpha + 1/(n + 1)`` if the scores have no ties).
    Returns ``inf`` (with a warning) when ``n`` is too small for the requested level.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = torch.as_tensor(scores).reshape(-1)
    if torch.isnan(scores).any():
        raise ValueError("some calibration scores are NaN")
    n = scores.numel()
    # The small tolerance avoids rounding up exact integers, e.g. (99 + 1) * 0.9 = 90.00000000000001.
    rank = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    if rank > n:
        warnings.warn(
            f"{n} calibration points are not enough for alpha={alpha}: the conformal set is the whole "
            f"space (at least {math.ceil(1 / alpha) - 1} points are needed)",
            stacklevel=2,
        )
        return math.inf
    return torch.sort(scores).values[rank - 1].item()


class Ellipsoids:
    """A batch of ``n`` ellipsoids ``{y : (y - c_i)^T Sigma_i^-1 (y - c_i) <= radius_i^2}`` in ``R^d``.

    Attributes
    ----------
    center : Tensor (n, d)
    covariance : Tensor (n, d, d), the shape matrices Sigma_i
    radius : Tensor (n,), the Mahalanobis radius (``inf`` for the whole space)
    """

    def __init__(self, shape: Gaussian, radius: Union[float, Tensor]):
        self.shape = shape
        radius = torch.as_tensor(radius, dtype=shape.mean.dtype, device=shape.mean.device)
        self.radius = radius.expand(len(shape)).clone() if radius.ndim == 0 else radius

    def __len__(self) -> int:
        return len(self.shape)

    def __getitem__(self, item) -> "Ellipsoids":
        return Ellipsoids(self.shape[item], self.radius[item])

    def __repr__(self) -> str:
        return f"Ellipsoids(n={len(self)}, dim={self.dim})"

    @property
    def dim(self) -> int:
        return self.shape.dim

    @property
    def center(self) -> Tensor:
        return self.shape.mean

    @property
    def covariance(self) -> Tensor:
        return self.shape.covariance()

    def contains(self, y) -> Tensor:
        """Boolean tensor (n,): whether ``y[i]`` (shape (n, d)) is in the i-th ellipsoid."""
        y = torch.as_tensor(y, dtype=self.center.dtype, device=self.center.device)
        if torch.isnan(y).any():
            raise ValueError("y contains NaNs; use the calibration's contains() for missing outputs")
        return self.shape.mahalanobis_sq(y) <= self.radius**2

    def log_volume(self) -> Tensor:
        d = self.dim
        log_r = torch.log(self.radius)  # -inf for radius 0, inf for radius inf
        return 0.5 * self.shape.log_det() + log_unit_ball_volume(d) + d * log_r

    def volume(self) -> Tensor:
        return torch.exp(self.log_volume())

    def scaled_volume(self) -> Tensor:
        """``volume ** (1 / d)``, the volume normalization used in the paper's tables."""
        return torch.exp(self.log_volume() / self.dim)

    def section(self, fixed: Union[Sequence[int], Tensor], values) -> "Ellipsoids":
        """Intersection with the affine subspaces ``{y : y[fixed] = values[i]}``, as ellipsoids
        on the other coordinates (in increasing order). Empty sections get radius 0.

        This is the naive way to use revealed outputs (Section 4 of the paper)."""
        values = torch.as_tensor(values, dtype=self.center.dtype, device=self.center.device)
        fixed = _as_index(fixed, self.dim, self.center.device)
        d2 = self.shape.marginal(fixed).mahalanobis_sq(values)
        radius = (self.radius**2 - d2).clamp_min(0).sqrt()
        return Ellipsoids(self.shape.condition(fixed, values), radius)

    def project(self, matrix) -> "Ellipsoids":
        """Image of the ellipsoids by ``y -> matrix @ y`` (matrix of shape (p, d), full row rank)."""
        matrix = torch.as_tensor(matrix, dtype=self.center.dtype, device=self.center.device)
        return Ellipsoids(self.shape.project(matrix), self.radius)

    def sample(self, m: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """``m`` points drawn uniformly in each ellipsoid, shape (n, m, d)."""
        if torch.isinf(self.radius).any():
            raise ValueError("cannot sample from an unbounded region")
        n, d = len(self), self.dim
        dtype, device = self.center.dtype, self.center.device
        g = torch.randn(n, m, d, generator=generator, dtype=dtype).to(device)
        u = torch.rand(n, m, 1, generator=generator, dtype=dtype).to(device)
        ball = g / g.norm(dim=-1, keepdim=True) * u ** (1 / d)
        L = self.shape.chol if not self.shape.low_rank else safe_cholesky(self.covariance)
        return self.center[:, None, :] + self.radius[:, None, None] * ball @ L.transpose(-1, -2)

    def to(self, *args, **kwargs) -> "Ellipsoids":
        return Ellipsoids(self.shape.to(*args, **kwargs), self.radius.to(*args, **kwargs))
