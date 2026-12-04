"""Metrics of a conformal method on a test set."""

import warnings

import numpy as np

from .config import WSC_DELTA


def ert(features, cover, alpha) -> float:
    """L1-ERT (Braun et al., 2025): estimated E|P(Y in C(X) | X) - (1 - alpha)|."""
    from covmetrics import ERT

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ERT().evaluate(np.asarray(features, dtype=np.float64), np.asarray(cover, dtype=np.float64), alpha)


def wsc(features, cover) -> float:
    """Worst-slab coverage (Cauchois et al., 2021), slabs of mass at least WSC_DELTA."""
    from covmetrics import WSC

    return WSC().evaluate(np.asarray(features, dtype=np.float64), np.asarray(cover, dtype=np.float64),
                          delta=WSC_DELTA)


def summary(cover, volume, features, alpha, time_per_1000=None, conditional_metrics=True) -> dict:
    cover = np.asarray(cover, dtype=bool)
    volume = np.asarray(volume, dtype=np.float64)
    out = {
        "coverage": float(cover.mean()),
        "volume": float(volume.mean()),
        "volume_median": float(np.median(volume)),
        "time_per_1000": time_per_1000,
    }
    if conditional_metrics:
        out["ert"] = ert(features, cover, alpha)
        out["wsc"] = wsc(features, cover)
    return out
