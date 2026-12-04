"""Conformal calibration of a fitted model for the settings of the paper.

Each ``calibrate_*`` method of :class:`~mvsr.StandardizedResiduals` returns one of these
objects. They are independent of each other, so several can be used at the same time.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from scipy.stats import chi2
from torch import Tensor

from .gaussian import _as_index
from .region import Ellipsoids, conformal_quantile


class Calibration:
    """Base class. Attributes: ``alpha``, ``quantile`` (the conformal threshold on the score),
    ``n_calibration`` and ``calibration_scores``."""

    def __init__(self, model, X, Y, alpha: float):
        self.model = model
        self.alpha = alpha
        self.calibration_scores = self.scores(X, Y)
        self.n_calibration = self.calibration_scores.numel()
        self.quantile = conformal_quantile(self.calibration_scores, alpha)

    def scores(self, X, Y) -> Tensor:
        """Non-conformity scores of the pairs (X, Y), shape (n,)."""
        raise NotImplementedError

    def contains(self, X, Y) -> Tensor:
        """Boolean tensor (n,): whether ``Y[i]`` is in the conformal set of ``X[i]``."""
        return self.scores(X, Y) <= self.quantile

    def coverage(self, X, Y) -> float:
        """Fraction of the pairs (X, Y) for which Y is in the conformal set."""
        return self.contains(X, Y).double().mean().item()

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(alpha={self.alpha}, quantile={self.quantile:.4g}, "
                f"n_calibration={self.n_calibration})")


class FullOutputCalibration(Calibration):
    """Mahalanobis score ``||Sigma(x)^-1/2 (y - f(x))||`` on the full output (Section 2)."""

    def scores(self, X, Y) -> Tensor:
        Y = self.model._check_Y(Y, allow_nan=False)
        return self.model.predict_distribution(X).mahalanobis(Y)

    def predict_region(self, X) -> Ellipsoids:
        """Conformal sets for the inputs X: ellipsoids centered at f(x) with shape Sigma(x)."""
        return Ellipsoids(self.model.predict_distribution(X), self.quantile)


class ConditionalCalibration(Calibration):
    """Partially revealed outputs (Section 4): score of the hidden outputs under the
    Gaussian distribution of Y[hidden] given X and Y[revealed].

    Attributes ``revealed`` and ``hidden`` are the output indices (in increasing order)."""

    def __init__(self, model, X, Y, revealed: Sequence[int], alpha: float):
        k = model.output_dim_
        self.revealed = _as_index(revealed, k, "cpu")
        if self.revealed.numel() in (0, k):
            raise ValueError("reveal at least one output and hide at least one output")
        keep = torch.ones(k, dtype=torch.bool)
        keep[self.revealed] = False
        self.hidden = torch.nonzero(keep).squeeze(-1)
        super().__init__(model, X, Y, alpha)

    def _revealed_values(self, Y_revealed) -> Tensor:
        Y_revealed = self.model._check_Y(Y_revealed, allow_nan=False, check_dim=False)
        if Y_revealed.shape[1] == self.model.output_dim_:
            return Y_revealed[:, self.revealed]
        if Y_revealed.shape[1] != self.revealed.numel():
            raise ValueError(f"expected {self.revealed.numel()} revealed values per row, got {Y_revealed.shape[1]}")
        return Y_revealed

    def scores(self, X, Y) -> Tensor:
        Y = self.model._check_Y(Y, allow_nan=False)
        dist = self.model.predict_distribution(X).condition(self.revealed, Y[:, self.revealed])
        return dist.mahalanobis(Y[:, self.hidden])

    def predict_region(self, X, Y_revealed) -> Ellipsoids:
        """Conformal sets for the hidden outputs, given the inputs X and the revealed values.

        ``Y_revealed`` is either the full output array (only its revealed columns are used)
        or an array with one column per revealed output."""
        values = self._revealed_values(Y_revealed)
        dist = self.model.predict_distribution(X).condition(self.revealed, values)
        return Ellipsoids(dist, self.quantile)


class ProjectionCalibration(Calibration):
    """Linear transformation of the outputs (Section 5): Mahalanobis score of ``M y`` under
    the Gaussian distribution with mean ``M f(x)`` and covariance ``M Sigma(x) M^T``."""

    def __init__(self, model, X, Y, matrix, alpha: float):
        self.matrix = torch.as_tensor(matrix, dtype=model.dtype).reshape(-1, model.output_dim_)
        super().__init__(model, X, Y, alpha)

    def scores(self, X, Y) -> Tensor:
        Y = self.model._check_Y(Y, allow_nan=False)
        dist = self.model.predict_distribution(X).project(self.matrix)
        return dist.mahalanobis(Y @ self.matrix.T)

    def predict_region(self, X) -> Ellipsoids:
        """Conformal sets for ``M y``: ellipsoids in R^p."""
        return Ellipsoids(self.model.predict_distribution(X).project(self.matrix), self.quantile)


class MissingOutputCalibration(Calibration):
    """Missing outputs (Section 3): the score is the chi-squared CDF, with as many degrees of
    freedom as observed outputs, of the squared Mahalanobis distance on the observed outputs.
    NaNs in Y mark missing outputs, in the calibration data and in ``scores``/``contains``.

    The threshold ``quantile`` is a probability in [0, 1]."""

    def scores(self, X, Y) -> Tensor:
        Y = self.model._check_Y(Y, allow_nan=True)
        return self.model.predict_distribution(X).chi2_score(Y)

    def radius(self, n_outputs: int) -> float:
        """Mahalanobis radius of the conformal set on ``n_outputs`` observed outputs."""
        if self.quantile >= 1:
            return math.inf
        return math.sqrt(chi2.ppf(self.quantile, df=n_outputs))

    def predict_region(self, X, observed: Optional[Sequence[int]] = None) -> Ellipsoids:
        """Conformal sets for the outputs ``observed`` (default: all outputs, i.e. the set
        ``C_full`` of the paper, whose coverage is not guaranteed)."""
        dist = self.model.predict_distribution(X)
        if observed is not None:
            dist = dist.marginal(observed)
        return Ellipsoids(dist, self.radius(dist.dim))
