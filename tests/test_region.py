"""Conformal quantile and ellipsoidal regions."""

import math

import numpy as np
import pytest
import torch

from mvsr import Ellipsoids, Gaussian, conformal_quantile


def test_quantile_is_the_standard_order_statistic():
    scores = torch.arange(1.0, 100.0)  # 99 scores 1, ..., 99
    # ceil(0.9 * 100) = 90 exactly: no floating-point rounding up to 91
    assert conformal_quantile(scores, 0.1) == 90.0
    assert conformal_quantile(scores.flip(0), 0.1) == 90.0
    assert conformal_quantile(torch.arange(1.0, 11.0), 0.2) == 9.0  # ceil(0.8 * 11) = 9


def test_quantile_is_infinite_with_too_few_points():
    with pytest.warns(UserWarning, match="not enough"):
        assert conformal_quantile(torch.arange(5.0), 0.1) == math.inf


def test_quantile_rejects_bad_inputs():
    with pytest.raises(ValueError):
        conformal_quantile(torch.ones(10), 0.0)
    with pytest.raises(ValueError):
        conformal_quantile(torch.tensor([1.0, float("nan")]), 0.1)


def test_split_conformal_coverage_bounds():
    """With exchangeable continuous scores, P(new score <= q) is in [1-a, 1-a+1/(n+1))."""
    rng = np.random.default_rng(0)
    n, alpha, reps = 19, 0.1, 20000
    s = rng.random((reps, n + 1))
    q = np.array([conformal_quantile(torch.from_numpy(row[:n]), alpha) for row in s])
    cover = (s[:, n] <= q).mean()
    se = math.sqrt(0.9 * 0.1 / reps)
    assert 1 - alpha - 4 * se <= cover < 1 - alpha + 1 / (n + 1) + 4 * se
    assert abs(cover - 18 / 20) < 4 * se  # exactly ceil(0.9 * 20) / 20


def ellipses():
    # Two ellipses in R^2 with semi-axes radius * (2, 0.5) and radius * (1, 1).
    mean = torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float64)
    cov = torch.tensor([[[4.0, 0.0], [0.0, 0.25]], [[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
    return Ellipsoids(Gaussian.from_covariance(mean, cov), torch.tensor([1.5, 2.0], dtype=torch.float64))


def test_volume():
    E = ellipses()
    expected = torch.tensor([math.pi * 3.0 * 0.75, math.pi * 4.0], dtype=torch.float64)
    torch.testing.assert_close(E.volume(), expected)
    torch.testing.assert_close(E.scaled_volume(), expected.sqrt())


def test_volume_is_finite_in_high_dimension():
    k = 400
    shape = Gaussian(torch.zeros(1, k), diag=torch.full((1, k), 50.0), factor=torch.zeros(1, k, 0))
    E = Ellipsoids(shape, 30.0)
    assert torch.isfinite(E.log_volume()).all()
    assert torch.isfinite(E.scaled_volume()).all()


def test_contains_and_sample():
    E = ellipses()
    pts = E.sample(500, generator=torch.Generator().manual_seed(0))
    for j in range(500):
        assert E.contains(pts[:, j]).all()
    outside = E.center + torch.tensor([[3.1, 0.0], [0.0, 2.1]], dtype=torch.float64)
    assert not E.contains(outside).any()


def test_infinite_radius():
    E = Ellipsoids(ellipses().shape, math.inf)
    assert E.contains(torch.full((2, 2), 1e6, dtype=torch.float64)).all()
    assert torch.isinf(E.volume()).all()


def test_section_matches_membership_of_the_full_ellipsoid():
    E = ellipses()
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        y = E.center + 3 * torch.randn(2, 2, generator=g, dtype=torch.float64)
        S = E.section([0], y[:, [0]])
        assert torch.equal(S.contains(y[:, [1]]), E.contains(y))


def test_empty_section_has_zero_volume():
    E = ellipses()
    S = E.section([0], torch.tensor([[100.0], [100.0]], dtype=torch.float64))
    assert (S.radius == 0).all() and (S.volume() == 0).all()


def test_projection_contains_projected_points():
    E = ellipses()
    pts = E.sample(200, generator=torch.Generator().manual_seed(1))
    M = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    P = E.project(M)
    for j in range(200):
        assert P.contains(pts[:, j] @ M.T).all()
