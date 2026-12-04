"""Synthetic heteroskedastic data of Appendix C.1: Y = f(X) + T(X) B (Braun et al., 2025).

* X ~ N(0, I_d).
* f(x) = 2 (sin(x^T beta) + tanh((x * x)^T beta) / 2 + x^T J), with J the d x k matrix whose
  only nonzero entries are J[0, 0] = J[1, 1] = 1.
* T(x) = r(x) exp(sum_i w_i(x) log R_i), with R_i random rotations attached to K anchor points
  a_i, weights w_i(x) proportional to ||x - a_i||^-4, and r(x) = ||x|| / 2 + (x^T v)^2 / 10 + 0.15.
* B has independent N(0, 1) ("gaussian") or Exp(1) ("exponential") entries. With
  ``noise_correlation`` (illustrations of Figures 2 and 3), the Gaussian entries are correlated.

All the parameters (beta, v, the anchors and the rotations) are drawn from ``seed``.
"""

import numpy as np
from scipy.linalg import expm, logm
from scipy.stats import special_ortho_group
from sklearn.cluster import KMeans


class SyntheticModel:
    def __init__(self, noise: str, seed: int, input_dim: int = 4, output_dim: int = 4, n_anchors: int = 10,
                 noise_correlation: float = 0.0):
        if noise not in ("gaussian", "exponential"):
            raise ValueError(f"unknown noise {noise!r}")
        rng = np.random.default_rng(seed)
        d, k = input_dim, output_dim
        self.noise, self.d, self.k = noise, d, k
        C = np.full((k, k), noise_correlation) + (1 - noise_correlation) * np.eye(k)
        self.noise_chol = np.linalg.cholesky(C)
        self.beta = rng.standard_normal((d, k))
        self.v = rng.standard_normal(d)
        self.J = np.zeros((d, k))
        self.J[0, 0] = self.J[1, 1] = 1.0
        kmeans = KMeans(n_clusters=n_anchors, n_init=10, random_state=int(rng.integers(2**31)))
        self.anchors = kmeans.fit(rng.standard_normal((1000, d))).cluster_centers_
        rotations = special_ortho_group.rvs(dim=k, size=n_anchors, random_state=rng)
        self.log_rotations = np.stack([np.real(logm(R)) for R in rotations])  # (K, k, k)

    def mean(self, x):
        return 2 * (np.sin(x @ self.beta) + 0.5 * np.tanh((x**2) @ self.beta) + x @ self.J)

    def radius(self, x):
        return np.linalg.norm(x, axis=1) / 2 + (x @ self.v) ** 2 / 10 + 0.15

    def transformation(self, x):
        """T(x), of shape (n, k, k)."""
        dist = np.linalg.norm(x[:, None, :] - self.anchors[None], axis=-1)  # (n, K)
        w = (dist + 1e-6) ** -4.0
        w /= w.sum(axis=1, keepdims=True)
        log_T = np.einsum("nK,Kij->nij", w, self.log_rotations)
        return self.radius(x)[:, None, None] * expm(log_T)

    def sample_x(self, n, rng):
        return rng.standard_normal((n, self.d))

    def sample_y(self, x, rng):
        n = len(x)
        if self.noise == "gaussian":
            B = rng.standard_normal((n, self.k)) @ self.noise_chol.T
        else:
            B = rng.exponential(1.0, size=(n, self.k))
        return self.mean(x) + np.einsum("nij,nj->ni", self.transformation(x), B)

    def sample(self, n, rng):
        x = self.sample_x(n, rng)
        return x, self.sample_y(x, rng)

    def sample_given_x(self, x0, m, rng):
        """m samples of Y given X = x0."""
        x = np.repeat(np.asarray(x0)[None, :], m, axis=0)
        return x, self.sample_y(x, rng)
