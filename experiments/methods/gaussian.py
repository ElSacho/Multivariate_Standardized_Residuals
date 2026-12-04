"""Our method (mvsr) and the empirical covariance baseline (ECM, Johnstone and Cox, 2021)."""

import numpy as np
import torch

from mvsr import Ellipsoids, Gaussian, StandardizedResiduals, conformal_quantile

from .. import config
from ..data import child_seed
from .base import Method, as_tensor


class Ours(Method):
    """Multivariate standardized residuals, with the default settings of the package."""

    name = "ours"

    def fit(self, data, seed):
        smoke = {"max_epochs": config.TRAINING["max_epochs"]} if config.SMOKE else {}
        self.model = StandardizedResiduals(seed=child_seed(seed, "ours"), **smoke)
        self.model.fit(data.X_train, data.Y_train, data.X_val, data.Y_val)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def distribution(self, X) -> Gaussian:
        return self.model.predict_distribution(X)

    def calibrate(self, X, Y, alpha):
        self.cal = self.model.calibrate(X, Y, alpha)
        return self

    def contains(self, X, Y):
        return self.cal.contains(X, Y).numpy()

    def regions(self, X) -> Ellipsoids:
        return self.cal.predict_region(X)

    def volume(self, X):
        return self.regions(X).scaled_volume().numpy()

    def section_volume(self, X, Y, revealed):
        """The naive use of revealed outputs: section of the full-output ellipsoid."""
        Y = as_tensor(Y)
        return self.regions(X).section(revealed, Y[:, revealed]).scaled_volume().numpy()


class ECM(Method):
    """Ellipsoids with a constant shape, the empirical covariance of the training residuals of
    the point predictor of our method."""

    name = "ecm"

    def __init__(self, ours: Ours):
        self.ours = ours

    def fit(self, data, seed):
        R = as_tensor(data.Y_train) - self.ours.predict(data.X_train)
        self.cov = torch.atleast_2d(torch.cov(R.T.double())).float()
        return self

    def distribution(self, X) -> Gaussian:
        mean = self.ours.predict(X)
        return Gaussian.from_covariance(mean, self.cov.expand(len(mean), -1, -1))

    def calibrate(self, X, Y, alpha):
        self.q = conformal_quantile(self.distribution(X).mahalanobis(as_tensor(Y)), alpha)
        return self

    def regions(self, X) -> Ellipsoids:
        return Ellipsoids(self.distribution(X), self.q)

    def contains(self, X, Y):
        return self.regions(X).contains(as_tensor(Y)).numpy()

    def volume(self, X):
        return self.regions(X).scaled_volume().numpy()

    def section_volume(self, X, Y, revealed):
        Y = as_tensor(Y)
        return self.regions(X).section(revealed, Y[:, revealed]).scaled_volume().numpy()

    # Projection of the outputs (Appendix B.5): conformalize M y with the shape M Sigma M^T.
    def calibrate_projection(self, X, Y, M, alpha):
        self.M = as_tensor(M)
        scores = self.distribution(X).project(self.M).mahalanobis(as_tensor(Y) @ self.M.T)
        self.q_proj = conformal_quantile(scores, alpha)
        return self

    def projection_regions(self, X) -> Ellipsoids:
        return Ellipsoids(self.distribution(X).project(self.M), self.q_proj)
