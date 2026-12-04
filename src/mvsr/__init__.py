"""Multivariate standardized residuals for conformal prediction.

Quick start::

    from mvsr import StandardizedResiduals

    model = StandardizedResiduals().fit(X_train, Y_train)
    cal = model.calibrate(X_cal, Y_cal, alpha=0.1)
    regions = cal.predict_region(X_test)          # ellipsoids
    regions.contains(Y_test).float().mean()       # coverage
    regions.scaled_volume().mean()                # volume ** (1/k)
"""

from .calibration import (
    Calibration,
    ConditionalCalibration,
    FullOutputCalibration,
    MissingOutputCalibration,
    ProjectionCalibration,
)
from .estimator import StandardizedResiduals
from .gaussian import Gaussian
from .region import Ellipsoids, conformal_quantile

__version__ = "0.9.0"

__all__ = [
    "StandardizedResiduals",
    "Ellipsoids",
    "Gaussian",
    "conformal_quantile",
    "Calibration",
    "FullOutputCalibration",
    "ConditionalCalibration",
    "ProjectionCalibration",
    "MissingOutputCalibration",
]
