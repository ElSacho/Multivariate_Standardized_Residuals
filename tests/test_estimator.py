"""End-to-end tests of StandardizedResiduals on small synthetic problems (CPU, a few seconds each)."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from mvsr import StandardizedResiduals

N_TRAIN, N_CAL, N_TEST = 3000, 1000, 2000
FAST = dict(hidden_dim=32, n_blocks=1, max_epochs=25, batch_size=256, seed=0)


def make_data(k=2, n=N_TRAIN + N_CAL + N_TEST, seed=0):
    """Heteroskedastic correlated Gaussian noise: Y = f(X) + s(X) A eps."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    A = np.tril(rng.normal(size=(k, k))) + 2 * np.eye(k)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    s = 0.2 + np.abs(X[:, :1])
    Y = np.sin(X @ rng.normal(size=(3, k))) + s * rng.normal(size=(n, k)) @ A.T
    return X, Y


def split(X, Y):
    a, b = N_TRAIN, N_TRAIN + N_CAL
    return (X[:a], Y[:a]), (X[a:b], Y[a:b]), (X[b:], Y[b:])


def coverage_tolerance(n=N_TEST, alpha=0.1):
    # 3 standard deviations of the test coverage, plus 3 of the coverage given the calibration set
    sd = math.sqrt(alpha * (1 - alpha))
    return 3 * sd * (1 / math.sqrt(n) + 1 / math.sqrt(N_CAL))


@pytest.fixture(scope="module")
def data():
    return split(*make_data())


@pytest.fixture(scope="module")
def fitted(data):
    (Xtr, Ytr), _, _ = data
    return StandardizedResiduals(**FAST).fit(Xtr, Ytr)


@pytest.mark.parametrize("alpha", [0.1, 0.05])
def test_full_output_coverage(fitted, data, alpha):
    _, (Xc, Yc), (Xt, Yt) = data
    cal = fitted.calibrate(Xc, Yc, alpha=alpha)
    assert abs(cal.coverage(Xt, Yt) - (1 - alpha)) < coverage_tolerance(alpha=alpha)
    region = cal.predict_region(Xt)
    assert torch.equal(region.contains(Yt), cal.contains(Xt, Yt))
    assert torch.isfinite(region.scaled_volume()).all()


def test_calibration_threshold_is_the_order_statistic(fitted, data):
    _, (Xc, Yc), _ = data
    cal = fitted.calibrate(Xc, Yc, alpha=0.1)
    scores = torch.sort(fitted.score(Xc, Yc)).values
    assert cal.quantile == scores[math.ceil(0.9 * (N_CAL + 1)) - 1].item()


def test_model_learns_the_heteroskedasticity(fitted, data):
    _, _, (Xt, _) = data
    cov = fitted.predict_distribution(Xt).covariance()
    s = 0.2 + np.abs(Xt[:, 0])
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1).numpy()
    assert np.corrcoef(trace, s**2)[0, 1] > 0.8


def test_conditional_coverage_and_smaller_sets(fitted, data):
    _, (Xc, Yc), (Xt, Yt) = data
    cal = fitted.calibrate_conditional(Xc, Yc, revealed=[0], alpha=0.1)
    assert abs(cal.coverage(Xt, Yt) - 0.9) < coverage_tolerance()
    region = cal.predict_region(Xt, Yt)  # full Y: only the revealed column is used
    assert region.dim == 1
    assert torch.equal(region.contains(Yt[:, [1]]), cal.contains(Xt, Yt))
    naive = fitted.calibrate(Xc, Yc, alpha=0.1).predict_region(Xt).section([0], Yt[:, [0]])
    assert region.volume().mean() < naive.volume().mean()


def test_projection_coverage(fitted, data):
    _, (Xc, Yc), (Xt, Yt) = data
    M = np.array([[1.0, -1.0]])
    cal = fitted.calibrate_projection(Xc, Yc, M, alpha=0.1)
    assert abs(cal.coverage(Xt, Yt) - 0.9) < coverage_tolerance()
    # Conformalizing M y directly gives smaller sets than projecting the full-output sets.
    projected = fitted.calibrate(Xc, Yc, alpha=0.1).predict_region(Xt).project(M)
    assert cal.predict_region(Xt).volume().mean() < projected.volume().mean()


def test_missing_outputs_coverage(fitted, data):
    _, (Xc, Yc), (Xt, Yt) = data
    rng = np.random.default_rng(1)
    Yc_nan, Yt_nan = Yc.copy(), Yt.copy()
    Yc_nan[rng.random(Yc.shape) < 0.3] = np.nan
    Yt_nan[rng.random(Yt.shape) < 0.3] = np.nan
    cal = fitted.calibrate_missing(Xc, Yc_nan, alpha=0.1)
    assert 0 < cal.quantile < 1
    assert abs(cal.coverage(Xt, Yt_nan) - 0.9) < coverage_tolerance()
    full = cal.predict_region(Xt)
    assert abs(full.contains(Yt).double().mean().item() - 0.9) < 0.05
    one = cal.predict_region(Xt, observed=[1])
    assert one.dim == 1


def test_missing_calibration_without_missing_values_matches_full_calibration(fitted, data):
    """With complete data, the chi2 score is an increasing function of the Mahalanobis score."""
    _, (Xc, Yc), (Xt, Yt) = data
    full = fitted.calibrate(Xc, Yc, alpha=0.1)
    miss = fitted.calibrate_missing(Xc, Yc, alpha=0.1)
    assert torch.equal(full.contains(Xt, Yt), miss.contains(Xt, Yt))
    torch.testing.assert_close(miss.predict_region(Xt).radius,
                               torch.full((N_TEST,), full.quantile), rtol=1e-5, atol=1e-5)


@pytest.mark.filterwarnings("ignore:.*without any observed output")
def test_training_with_missing_outputs(data):
    (Xtr, Ytr), (Xc, Yc), (Xt, Yt) = data
    Y_nan = Ytr.copy()
    Y_nan[np.random.default_rng(2).random(Ytr.shape) < 0.3] = np.nan
    model = StandardizedResiduals(**FAST).fit(Xtr, Y_nan)
    assert abs(model.calibrate(Xc, Yc).coverage(Xt, Yt) - 0.9) < coverage_tolerance()


def test_low_rank():
    X, Y = make_data(k=12)
    (Xtr, Ytr), (Xc, Yc), (Xt, Yt) = split(X, Y)
    model = StandardizedResiduals(**FAST).fit(Xtr, Ytr)
    assert model.covariance_ == "low_rank" and model.network_.head.rank == 4
    cal = model.calibrate(Xc, Yc, alpha=0.1)
    assert abs(cal.coverage(Xt, Yt) - 0.9) < coverage_tolerance()
    assert torch.isfinite(cal.predict_region(Xt).scaled_volume()).all()
    cond = model.calibrate_conditional(Xc, Yc, revealed=list(range(5)), alpha=0.1)
    assert abs(cond.coverage(Xt, Yt) - 0.9) < coverage_tolerance()


class LinearCenter(nn.Module):
    def __init__(self, coef):
        super().__init__()
        self.lin = nn.Linear(coef.shape[0], coef.shape[1])
        with torch.no_grad():
            self.lin.weight.copy_(torch.as_tensor(coef.T))
            self.lin.bias.zero_()

    def forward(self, x):
        return self.lin(x)


class SklearnLike:
    def __init__(self, coef):
        self.coef = coef

    def predict(self, X):
        return X @ self.coef


def test_center_model_is_kept_fixed(data):
    (Xtr, Ytr), (Xc, Yc), (Xt, Yt) = data
    coef = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]
    for center in (LinearCenter(coef), SklearnLike(coef), lambda x: x @ torch.as_tensor(coef, dtype=x.dtype)):
        model = StandardizedResiduals(center_model=center, **FAST).fit(Xtr, Ytr)
        torch.testing.assert_close(model.predict(Xt), torch.as_tensor(Xt @ coef, dtype=torch.float32),
                                   rtol=1e-4, atol=1e-4)
        assert abs(model.calibrate(Xc, Yc).coverage(Xt, Yt) - 0.9) < coverage_tolerance()


def test_same_seed_same_model(data):
    (Xtr, Ytr), _, (Xt, _) = data
    small = dict(FAST, max_epochs=3)
    a = StandardizedResiduals(**small).fit(Xtr, Ytr).predict_distribution(Xt)
    state = torch.random.get_rng_state()
    b = StandardizedResiduals(**small).fit(Xtr, Ytr).predict_distribution(Xt)
    assert torch.equal(state, torch.random.get_rng_state())  # global RNG untouched
    assert torch.equal(a.mean, b.mean) and torch.equal(a.chol, b.chol)
    c = StandardizedResiduals(**dict(small, seed=1)).fit(Xtr, Ytr).predict_distribution(Xt)
    assert not torch.equal(a.mean, c.mean)


def test_inputs_numpy_torch_float64_and_1d(data):
    (Xtr, Ytr), (Xc, Yc), (Xt, Yt) = data
    small = dict(FAST, max_epochs=2)
    a = StandardizedResiduals(**small).fit(Xtr, Ytr).predict(Xt)
    b = StandardizedResiduals(**small).fit(torch.from_numpy(Xtr), torch.from_numpy(Ytr)).predict(torch.from_numpy(Xt))
    torch.testing.assert_close(a, b)
    m64 = StandardizedResiduals(dtype=torch.float64, **small).fit(Xtr, Ytr)
    assert m64.predict(Xt).dtype == torch.float64
    uni = StandardizedResiduals(**small).fit(Xtr, Ytr[:, 0])  # one output: standardized residuals
    assert uni.calibrate(Xc, Yc[:, 0]).predict_region(Xt).dim == 1


def test_validation_and_early_stopping(data):
    (Xtr, Ytr), (Xc, Yc), _ = data
    model = StandardizedResiduals(**dict(FAST, max_epochs=200, patience=3)).fit(Xtr, Ytr, Xc, Yc)
    n_epochs = len(model.history_["train_loss"])
    assert n_epochs < 200 and model.best_epoch_ == n_epochs - 3
    assert min(model.history_["val_loss"]) == model.history_["val_loss"][model.best_epoch_ - 1]
    no_val = StandardizedResiduals(**dict(FAST, max_epochs=4, val_fraction=0)).fit(Xtr, Ytr)
    assert no_val.best_epoch_ == 4 and no_val.history_["val_loss"] == []


def test_errors(fitted, data):
    _, (Xc, Yc), (Xt, _) = data
    with pytest.raises(RuntimeError, match="fit"):
        StandardizedResiduals().predict(Xt)
    with pytest.raises(ValueError, match="calibrate_missing"):
        Y = Yc.copy()
        Y[0, 0] = np.nan
        fitted.calibrate(Xc, Y)
    with pytest.raises(ValueError, match="features"):
        fitted.predict(Xt[:, :2])
    with pytest.raises(ValueError, match="reveal"):
        fitted.calibrate_conditional(Xc, Yc, revealed=[0, 1])
