"""Gaussian computations compared with dense reference computations (float64)."""

import math

import numpy as np
import pytest
import torch
from scipy.stats import chi2, multivariate_normal

from mvsr import Gaussian

N, K, R = 7, 5, 2


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def random_gaussians(low_rank: bool, seed: int = 0) -> Gaussian:
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(N, K, generator=g)
    if low_rank:
        diag = 0.5 + torch.rand(N, K, generator=g)
        factor = torch.randn(N, K, R, generator=g)
        return Gaussian(mean, diag=diag, factor=factor)
    A = torch.randn(N, K, K, generator=g)
    return Gaussian.from_covariance(mean, A @ A.transpose(-1, -2) + 0.5 * torch.eye(K))


def dense_quad(mean, cov, y):
    r = (y - mean).unsqueeze(-1)
    return (r.transpose(-1, -2) @ torch.linalg.solve(cov, r)).reshape(-1)


@pytest.fixture(params=[False, True], ids=["cholesky", "low_rank"])
def gauss(request):
    return random_gaussians(request.param)


def test_low_rank_covariance_is_diag_squared_plus_factor():
    d = random_gaussians(low_rank=True)
    expected = torch.diag_embed(d.diag**2) + d.factor @ d.factor.transpose(-1, -2)
    torch.testing.assert_close(d.covariance(), expected)


def test_mahalanobis_logdet_nll(gauss):
    y = torch.randn(N, K)
    cov = gauss.covariance()
    torch.testing.assert_close(gauss.mahalanobis_sq(y), dense_quad(gauss.mean, cov, y))
    torch.testing.assert_close(gauss.log_det(), torch.logdet(cov))
    ref = [-multivariate_normal(gauss.mean[i].numpy(), cov[i].numpy()).logpdf(y[i].numpy()) for i in range(N)]
    torch.testing.assert_close(gauss.nll(y), torch.tensor(ref))


def test_missing_outputs_use_the_observed_marginal(gauss):
    g = torch.Generator().manual_seed(1)
    y = torch.randn(N, K, generator=g)
    mask = torch.rand(N, K, generator=g) < 0.4
    mask[0] = False  # nothing missing
    mask[1] = True  # everything missing
    mask[2, :-1] = True  # one observed output
    y[mask] = float("nan")
    cov = gauss.covariance()
    d2, nll, score = gauss.mahalanobis_sq(y), gauss.nll(y), gauss.chi2_score(y)
    for i in range(N):
        o = torch.nonzero(~mask[i]).squeeze(-1)
        if o.numel() == 0:
            assert d2[i] == 0 and nll[i] == 0 and score[i] == 0
            continue
        mu, S = gauss.mean[i, o], cov[i][o][:, o]
        q = dense_quad(mu[None], S[None], y[i, o][None])[0]
        torch.testing.assert_close(d2[i], q)
        ref = -multivariate_normal(mu.numpy(), S.numpy()).logpdf(y[i, o].numpy())
        torch.testing.assert_close(nll[i], torch.tensor(ref))
        torch.testing.assert_close(score[i], torch.tensor(chi2.cdf(q.item(), df=o.numel())))


def test_chi2_score_without_missing_values_uses_squared_distance(gauss):
    # Regression test: the old library passed the distance (not its square) to the chi2 CDF.
    y = torch.randn(N, K)
    expected = chi2.cdf(gauss.mahalanobis_sq(y).numpy(), df=K)
    torch.testing.assert_close(gauss.chi2_score(y), torch.tensor(expected))


def test_nll_gradients_with_missing_values_are_finite(gauss):
    mean = gauss.mean.clone().requires_grad_()
    d = Gaussian(mean, gauss.chol, gauss.diag, gauss.factor)
    y = torch.randn(N, K)
    y[::2, 0] = float("nan")
    d.nll(y).sum().backward()
    assert torch.isfinite(mean.grad).all()
    assert (mean.grad[::2, 0] == 0).all()


def test_marginal(gauss):
    idx = [3, 1]
    m = gauss.marginal(idx)
    torch.testing.assert_close(m.mean, gauss.mean[:, idx])
    torch.testing.assert_close(m.covariance(), gauss.covariance()[:, idx][:, :, idx])
    assert m.low_rank == gauss.low_rank


def test_condition_chain_rule(gauss):
    """d^2(y) = d^2(y_r) + d^2(y_h | y_r) and the conditional moments are the textbook ones."""
    y = torch.randn(N, K)
    r, h = [0, 3], [1, 2, 4]
    cond = gauss.condition(r, y[:, r])
    total = gauss.mahalanobis_sq(y)
    torch.testing.assert_close(total, gauss.marginal(r).mahalanobis_sq(y[:, r]) + cond.mahalanobis_sq(y[:, h]))
    S = gauss.covariance()
    S_rr, S_rh, S_hh = S[:, r][:, :, r], S[:, r][:, :, h], S[:, h][:, :, h]
    gain = torch.linalg.solve(S_rr, S_rh)
    torch.testing.assert_close(cond.covariance(), S_hh - S_rh.transpose(-1, -2) @ gain)
    mean = gauss.mean[:, h] + (gain.transpose(-1, -2) @ (y[:, r] - gauss.mean[:, r]).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(cond.mean, mean)


def test_condition_accepts_lists_arrays_and_tensors(gauss):
    y = torch.randn(N, K)
    a = gauss.condition([0], y[:, [0]]).mean
    torch.testing.assert_close(gauss.condition(np.array([0]), y[:, [0]]).mean, a)
    torch.testing.assert_close(gauss.condition(torch.tensor([0]), y[:, [0]]).mean, a)


def test_project(gauss):
    M = torch.randn(3, K)
    p = gauss.project(M)
    torch.testing.assert_close(p.mean, gauss.mean @ M.T)
    torch.testing.assert_close(p.covariance(), M @ gauss.covariance() @ M.T)
    y = torch.randn(N, K)
    torch.testing.assert_close(gauss.project(torch.eye(K)).mahalanobis_sq(y), gauss.mahalanobis_sq(y))


def test_project_rejects_rank_deficient_matrix(gauss):
    M = torch.randn(2, K)
    with pytest.raises(ValueError, match="full row rank"):
        gauss.project(torch.cat([M, M]))


def test_affine(gauss):
    shift, scale = torch.randn(K), 0.5 + torch.rand(K)
    a = gauss.affine(shift, scale)
    torch.testing.assert_close(a.mean, gauss.mean * scale + shift)
    torch.testing.assert_close(a.covariance(), gauss.covariance() * scale[:, None] * scale[None, :])
    y = torch.randn(N, K)
    torch.testing.assert_close(a.mahalanobis_sq(y * scale + shift), gauss.mahalanobis_sq(y))


def test_float32_matches_float64(gauss):
    y = torch.randn(N, K)
    torch.testing.assert_close(gauss.to(torch.float32).mahalanobis_sq(y.float()),
                               gauss.mahalanobis_sq(y).float(), rtol=1e-4, atol=1e-4)
