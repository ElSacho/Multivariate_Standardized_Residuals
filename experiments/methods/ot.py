"""Optimal-transport conformal sets (Thurin et al., 2025) on the residuals of our point predictor.

The calibration residuals are split in two halves. The first half defines the empirical
distribution transported onto a reference distribution (a radial grid in the unit ball); the
score of a residual is the norm of its Monge-Kantorovich rank. With fewer than
``config.OT_KNN_BELOW`` calibration points, the transport is computed for each input on the
residuals of its k nearest neighbors (10% of the first half), as in the adaptive version of
Thurin et al. Adapted from the authors' code; the conformal quantile is the common one.
"""

import math

import numpy as np
import ot
import torch
from scipy.stats import norm, qmc
from sklearn.neighbors import NearestNeighbors

from ..config import OT_KNN_BELOW, VOLUME_SAMPLES
from ..data import child_seed
from .base import Method, as_tensor, conformal_quantile, importance_log_volume, scaled, section_proposal


def reference_grid(n: int, k: int, seed: int) -> np.ndarray:
    """n points of the unit ball: Halton directions with radii evenly spaced in [0, 1]."""
    u = qmc.Halton(d=k, seed=seed).random(n + 1)[1:]
    z = norm.ppf(u)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.linspace(0, 1, n)[:, None] * z


def potential(mu: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Dual potential psi of the optimal transport between ``data`` and the grid ``mu``, such
    that the rank of r is mu[argmax_j <mu_j, r> - psi_j]."""
    res = ot.solve(ot.dist(data, mu) / 2)
    _, f = res.potentials
    return 0.5 * np.linalg.norm(mu, axis=1) ** 2 - f


class OT(Method):
    name = "ot"

    def __init__(self, ours, matrix=None):
        self.ours = ours
        self.M = None if matrix is None else as_tensor(matrix)

    def fit(self, data, seed):
        self.seed = child_seed(seed, "ot")
        return self

    def residuals(self, X, Y) -> torch.Tensor:
        R = as_tensor(Y) - self.ours.predict(X)
        return R if self.M is None else R @ self.M.T

    def _potentials(self, X) -> torch.Tensor:
        """psi_x for each input, shape (n, n_ref)."""
        if self.knn is None:
            return self.psi.expand(len(X), -1)
        idx = self.knn.kneighbors(np.asarray(X, dtype=np.float64), return_distance=False)
        return torch.from_numpy(np.stack([potential(self.mu_np, self.R1[i]) for i in idx])).float()

    def _rank_norm(self, R: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        """Norm of the ranks of residuals R (..., b, k) given potentials psi (b, n_ref)."""
        j = torch.argmax(R @ self.mu.T - psi, dim=-1)
        return self.mu_norm[j]

    def calibrate(self, X, Y, alpha):
        R = self.residuals(X, Y).double().numpy()
        X = np.asarray(X, dtype=np.float64)
        n, k = R.shape
        perm = np.random.default_rng(self.seed).permutation(n)
        first, second = perm[: n // 2], perm[n // 2:]
        self.R1 = R[first]
        if n < OT_KNN_BELOW:
            n_ref = max(int(0.1 * n), 2)
            self.knn = NearestNeighbors(n_neighbors=n_ref).fit(X[first])
        else:
            n_ref = len(first)
            self.knn = None
        self.mu_np = reference_grid(n_ref, k, self.seed % 2**31)
        self.mu = torch.from_numpy(self.mu_np).float()
        self.mu_norm = self.mu.norm(dim=1)
        if self.knn is None:
            self.psi = torch.from_numpy(potential(self.mu_np, self.R1)).float()[None]
        scores = self._rank_norm(torch.from_numpy(R[second]).float(), self._potentials(X[second]))
        self.q = conformal_quantile(scores, alpha)
        # Every rank has a norm of at most max(mu_norm): with this threshold, the set is R^k.
        self.unbounded = self.q >= self.mu_norm.max().item()
        return self

    def contains(self, X, Y):
        R = self.residuals(X, Y)
        return (self._rank_norm(R, self._potentials(X)) <= self.q).numpy()

    def _proposal(self, X):
        """Gaussian proposal for the residuals: the covariance of our model, inflated."""
        g = self.ours.distribution(X)
        if self.M is not None:
            g = g.project(self.M)
        return torch.zeros_like(g.mean), g.covariance()

    def volume(self, X, n_samples=VOLUME_SAMPLES["other"]):
        if self.unbounded:
            return np.full(len(X), np.inf)
        psi = self._potentials(X)
        mean, cov = self._proposal(X)
        k = mean.shape[1]
        gen = torch.Generator().manual_seed(self.seed)
        inside = lambda z, sl: self._rank_norm(z.float(), psi[sl]) <= self.q
        log_vol = importance_log_volume(inside, mean.double(), cov.double() * 4, n_samples, gen,
                                        batch_size=self._batch(n_samples))
        return scaled(log_vol, k)

    def section_volume(self, X, Y, revealed, n_samples=VOLUME_SAMPLES["other"]):
        if self.unbounded:
            return np.full(len(X), np.inf)
        psi = self._potentials(X)
        R = self.residuals(X, Y)
        k = R.shape[1]
        hidden = [j for j in range(k) if j not in revealed]
        mean, cov = self._proposal(X)
        mean_h, cov_h = section_proposal(mean, cov, revealed, R[:, revealed])
        gen = torch.Generator().manual_seed(self.seed)

        def inside(z, sl):
            full = torch.empty(z.shape[:-1] + (k,))
            full[..., revealed] = R[sl][:, revealed].expand(z.shape[0], -1, -1)
            full[..., hidden] = z.float()
            return self._rank_norm(full, psi[sl]) <= self.q

        log_vol = importance_log_volume(inside, mean_h, cov_h, n_samples, gen, batch_size=self._batch(n_samples))
        return scaled(log_vol, len(hidden))

    def _batch(self, n_samples):
        # keeps the (n_samples, batch, n_ref) score matrix around 20 million entries
        return max(1, int(2e7 // (n_samples * len(self.mu))))
