"""Batches of multivariate Gaussian distributions with a structured covariance.

A :class:`Gaussian` holds ``n`` distributions on ``R^k`` (one per input point), with covariance
given either by a lower-triangular Cholesky factor ``L`` (``Sigma = L L^T``) or by a
diagonal-plus-low-rank decomposition (``Sigma = diag(d^2) + V V^T``). Every operation below
avoids forming or inverting the dense ``k x k`` matrix in the low-rank case when possible.

Missing values: methods taking ``y`` accept NaNs, which mark unobserved outputs. The
Mahalanobis distance and the negative log-likelihood are then those of the marginal
distribution of the observed outputs, computed for the whole batch at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from torch import Tensor

Indices = Union[Sequence[int], Tensor]

_LOG_2PI = math.log(2 * math.pi)


def _as_index(idx: Indices, k: int, device) -> Tensor:
    idx = torch.as_tensor(idx, dtype=torch.long, device=device).reshape(-1)
    if idx.numel() and (idx.min() < 0 or idx.max() >= k):
        raise IndexError(f"output indices must be in [0, {k - 1}], got {idx.tolist()}")
    if idx.unique().numel() != idx.numel():
        raise ValueError(f"output indices must be distinct, got {idx.tolist()}")
    return idx


def safe_cholesky(cov: Tensor, max_tries: int = 6) -> Tensor:
    """Cholesky factor of a batch of symmetric positive (semi-)definite matrices.

    If the factorization fails (numerically singular matrix), a jitter proportional to the
    average diagonal is added, starting at 1e-7 and multiplied by 10 at each try.
    """
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    L, info = torch.linalg.cholesky_ex(cov)
    if not bool((info > 0).any()):
        return L
    k = cov.shape[-1]
    eye = torch.eye(k, dtype=cov.dtype, device=cov.device)
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(torch.finfo(cov.dtype).tiny)
    jitter = 1e-7
    for _ in range(max_tries):
        L, info = torch.linalg.cholesky_ex(cov + (jitter * scale)[..., None, None] * eye)
        if not bool((info > 0).any()):
            return L
        jitter *= 10
    raise torch.linalg.LinAlgError("covariance matrix is not positive definite")


def log_unit_ball_volume(d: int) -> float:
    """Logarithm of the volume of the unit Euclidean ball of R^d."""
    return 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1)


@dataclass
class Gaussian:
    """A batch of ``n`` Gaussian distributions on ``R^k``.

    Exactly one of the two parameterizations is set:

    * ``chol`` (n, k, k): lower-triangular factor with positive diagonal, ``Sigma = L L^T``;
    * ``diag`` (n, k) and ``factor`` (n, k, r): ``Sigma = diag(diag**2) + factor @ factor^T``.
    """

    mean: Tensor
    chol: Optional[Tensor] = None
    diag: Optional[Tensor] = None
    factor: Optional[Tensor] = None

    def __post_init__(self):
        if (self.chol is None) == (self.diag is None):
            raise ValueError("give either chol, or diag and factor")
        if self.diag is not None and self.factor is None:
            self.factor = self.diag.new_zeros(*self.diag.shape, 0)

    # ------------------------------------------------------------------ basic properties
    @classmethod
    def from_covariance(cls, mean: Tensor, cov: Tensor) -> "Gaussian":
        return cls(mean=mean, chol=safe_cholesky(cov))

    @property
    def low_rank(self) -> bool:
        return self.chol is None

    @property
    def dim(self) -> int:
        return self.mean.shape[-1]

    def __len__(self) -> int:
        return self.mean.shape[0]

    def covariance(self) -> Tensor:
        """Dense covariance matrices, shape (n, k, k)."""
        if not self.low_rank:
            return self.chol @ self.chol.transpose(-1, -2)
        cov = self.factor @ self.factor.transpose(-1, -2)
        return cov + torch.diag_embed(self.diag**2)

    def to(self, *args, **kwargs) -> "Gaussian":
        f = lambda t: None if t is None else t.to(*args, **kwargs)  # noqa: E731
        return Gaussian(f(self.mean), f(self.chol), f(self.diag), f(self.factor))

    def detach(self) -> "Gaussian":
        f = lambda t: None if t is None else t.detach()  # noqa: E731
        return Gaussian(f(self.mean), f(self.chol), f(self.diag), f(self.factor))

    def __getitem__(self, item) -> "Gaussian":
        f = lambda t: None if t is None else t[item]  # noqa: E731
        return Gaussian(f(self.mean), f(self.chol), f(self.diag), f(self.factor))

    @staticmethod
    def cat(parts: Sequence["Gaussian"]) -> "Gaussian":
        def f(name):
            values = [getattr(p, name) for p in parts]
            return None if values[0] is None else torch.cat(values)

        return Gaussian(f("mean"), f("chol"), f("diag"), f("factor"))

    def affine(self, shift: Tensor, scale: Tensor) -> "Gaussian":
        """Distribution of ``scale * Y + shift`` (elementwise ``scale`` > 0, shape (k,))."""
        mean = self.mean * scale + shift
        if not self.low_rank:
            return Gaussian(mean, chol=self.chol * scale[:, None])
        return Gaussian(mean, diag=self.diag * scale, factor=self.factor * scale[:, None])

    # ------------------------------------------------------------------ core computations
    def _masked(self, mask: Tensor) -> "Gaussian":
        """Gaussian whose covariance is block-diagonal: the observed block of Sigma, and the
        identity on the missing outputs. Its Mahalanobis distance and determinant on
        residuals set to 0 at missing outputs are those of the observed marginal."""
        m = mask.to(self.mean.dtype)
        if self.low_rank:
            return Gaussian(self.mean, diag=self.diag * m + (1 - m), factor=self.factor * m[..., None])
        cov = self.covariance() * (m[:, :, None] * m[:, None, :])
        cov = cov + torch.diag_embed(1 - m)
        return Gaussian(self.mean, chol=safe_cholesky(cov))

    def _solve_quad_logdet(self, resid: Tensor):
        """Squared Mahalanobis norm of ``resid`` and log-determinant of Sigma."""
        if not self.low_rank:
            z = torch.linalg.solve_triangular(self.chol, resid.unsqueeze(-1), upper=False)
            quad = z.squeeze(-1).pow(2).sum(-1)
            logdet = 2 * torch.log(torch.diagonal(self.chol, dim1=-2, dim2=-1)).sum(-1)
            return quad, logdet
        # Woodbury identity and matrix determinant lemma, with W = D^-1 V and C = I + W^T W:
        # r^T Sigma^-1 r = |D^-1 r|^2 - p^T C^-1 p (p = W^T D^-1 r), log|Sigma| = 2 sum log d + log|C|
        z = resid / self.diag
        W = self.factor / self.diag[..., None]
        r = W.shape[-1]
        C = torch.eye(r, dtype=W.dtype, device=W.device) + W.transpose(-1, -2) @ W
        LC = safe_cholesky(C) if r else C
        p = W.transpose(-1, -2) @ z.unsqueeze(-1)
        corr = torch.cholesky_solve(p, LC) if r else p
        quad = z.pow(2).sum(-1) - (p * corr).sum((-1, -2))
        logdet = 2 * torch.log(self.diag).sum(-1)
        if r:
            logdet = logdet + 2 * torch.log(torch.diagonal(LC, dim1=-2, dim2=-1)).sum(-1)
        return quad.clamp_min(0), logdet

    def _prepare(self, y: Tensor):
        mask = ~torch.isnan(y)
        complete = bool(mask.all())
        resid = torch.where(mask, y - self.mean, torch.zeros_like(y))
        dist = self if complete else self._masked(mask)
        return dist, resid, mask

    def mahalanobis_sq(self, y: Tensor) -> Tensor:
        """Squared Mahalanobis distance ``(y - mean)^T Sigma^-1 (y - mean)``, shape (n,).

        NaNs in ``y`` mark unobserved outputs: the distance is then computed with the
        marginal distribution of the observed outputs (0 if nothing is observed)."""
        dist, resid, _ = self._prepare(y)
        return dist._solve_quad_logdet(resid)[0]

    def mahalanobis(self, y: Tensor) -> Tensor:
        return self.mahalanobis_sq(y).sqrt()

    def log_det(self) -> Tensor:
        """Log-determinant of the covariance matrices, shape (n,)."""
        return self._solve_quad_logdet(torch.zeros_like(self.mean))[1]

    def nll(self, y: Tensor) -> Tensor:
        """Negative log-likelihood of ``y``, shape (n,), marginalizing NaN outputs."""
        dist, resid, mask = self._prepare(y)
        quad, logdet = dist._solve_quad_logdet(resid)
        return 0.5 * (quad + logdet + mask.sum(-1) * _LOG_2PI)

    def chi2_score(self, y: Tensor) -> Tensor:
        """CDF of the chi-squared distribution with ``|O|`` degrees of freedom evaluated at the
        squared Mahalanobis distance on the observed outputs ``O`` (score of Section 3 of the
        paper). Rows without any observed output get the score 0."""
        d2 = self.mahalanobis_sq(y).double()
        df = (~torch.isnan(y)).sum(-1).double()
        score = torch.special.gammainc(df.clamp_min(1) / 2, d2 / 2)
        return torch.where(df > 0, score, torch.zeros_like(score))  # float64: values close to 1

    # ------------------------------------------------------------------ derived distributions
    def marginal(self, idx: Indices) -> "Gaussian":
        """Distribution of the outputs ``idx``."""
        idx = _as_index(idx, self.dim, self.mean.device)
        mean = self.mean[:, idx]
        if self.low_rank:
            return Gaussian(mean, diag=self.diag[:, idx], factor=self.factor[:, idx])
        cov = self.covariance()[:, idx][:, :, idx]
        return Gaussian.from_covariance(mean, cov)

    def project(self, matrix: Tensor) -> "Gaussian":
        """Distribution of ``matrix @ Y`` for a matrix of shape (p, k) with full row rank."""
        M = matrix.to(self.mean)
        if M.ndim != 2 or M.shape[1] != self.dim:
            raise ValueError(f"projection matrix must have shape (p, {self.dim}), got {tuple(M.shape)}")
        if torch.linalg.matrix_rank(M) < M.shape[0]:
            raise ValueError(
                "the projection matrix must have full row rank (otherwise the projected "
                "distribution is degenerate); remove the redundant rows"
            )
        mean = self.mean @ M.T
        if self.low_rank:
            Md = M * self.diag[:, None, :]  # (n, p, k): M diag(d)
            MV = M @ self.factor  # (n, p, r)
            cov = Md @ Md.transpose(-1, -2) + MV @ MV.transpose(-1, -2)
        else:
            ML = M @ self.chol
            cov = ML @ ML.transpose(-1, -2)
        return Gaussian.from_covariance(mean, cov)

    def condition(self, revealed: Indices, values: Tensor) -> "Gaussian":
        """Distribution of the other outputs given ``Y[revealed] = values`` (shape (n, len(revealed))).

        The outputs of the result are the hidden outputs in increasing order."""
        r = _as_index(revealed, self.dim, self.mean.device)
        keep = torch.ones(self.dim, dtype=torch.bool, device=self.mean.device)
        keep[r] = False
        h = torch.nonzero(keep).squeeze(-1)
        if h.numel() == 0:
            raise ValueError("all outputs are revealed")
        if r.numel() == 0:
            return self.marginal(h)
        cov = self.covariance()
        S_rr = cov[:, r][:, :, r]
        S_rh = cov[:, r][:, :, h]
        S_hh = cov[:, h][:, :, h]
        L_rr = safe_cholesky(S_rr)
        gain = torch.cholesky_solve(S_rh, L_rr)  # S_rr^-1 S_rh, shape (n, |r|, |h|)
        diff = (values.to(self.mean) - self.mean[:, r]).unsqueeze(-1)
        mean = self.mean[:, h] + (gain.transpose(-1, -2) @ diff).squeeze(-1)
        cov_cond = S_hh - S_rh.transpose(-1, -2) @ gain
        return Gaussian.from_covariance(mean, cov_cond)
