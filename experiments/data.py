"""Loading, splitting and preprocessing of the real datasets."""

from dataclasses import dataclass

import numpy as np
import zlib
from sklearn.preprocessing import QuantileTransformer

from . import config
from .config import DATA_DIR, DATASETS, SPLITS


def child_seed(seed: int, name: str) -> int:
    """A seed for one random step of a run, independent of the order of the steps."""
    return int(np.random.SeedSequence([seed, zlib.crc32(name.encode())]).generate_state(1)[0])


@dataclass
class Split:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_cal: np.ndarray
    Y_cal: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray

    @property
    def input_dim(self):
        return self.X_train.shape[1]

    @property
    def output_dim(self):
        return self.Y_train.shape[1]

    def map(self, fn):
        return Split(*(fn(a) for a in self.__dict__.values()))


def load(dataset: str, three_outputs: bool = False):
    """X, Y of a real dataset, as written by prepare_data.py. X may contain NaNs (Bias)."""
    folder = "processed_data_3Dmin" if three_outputs else "processed_data"
    path = DATA_DIR / folder / f"{DATASETS[dataset]['file']}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python prepare_data.py` first.")
    data = np.load(path)
    X, Y = data["X"].astype(np.float64), data["Y"].astype(np.float64)
    if config.SMOKE and len(X) > config.SMOKE["max_samples"]:
        keep = np.random.default_rng(0).choice(len(X), config.SMOKE["max_samples"], replace=False)
        X, Y = X[keep], Y[keep]
    return X, Y


def split(X, Y, seed: int, splits=SPLITS, transform: bool = True) -> Split:
    """Random (train, validation, calibration, test) split.

    Missing features are imputed with their mean on the training set. With ``transform``,
    features and outputs are mapped to a normal distribution by a quantile transformation
    fitted on the training set only. The returned arrays are float32.
    """
    n = len(X)
    sizes = [int(n * p) for p in splits[:-1]]
    bounds = np.cumsum([0] + sizes + [n - sum(sizes)])
    perm = np.random.default_rng(child_seed(seed, "split")).permutation(n)
    parts = [perm[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    Xs = [X[p].copy() for p in parts]
    Ys = [Y[p].copy() for p in parts]

    means = np.nanmean(Xs[0], axis=0)
    for x in Xs:
        rows, cols = np.nonzero(np.isnan(x))
        x[rows, cols] = means[cols]

    if transform:
        for arrays, name in ((Xs, "x"), (Ys, "y")):
            qt = QuantileTransformer(output_distribution="normal",
                                     random_state=child_seed(seed, f"quantile_{name}"))
            arrays[0] = qt.fit_transform(arrays[0])
            for i in range(1, len(arrays)):
                arrays[i] = qt.transform(arrays[i])

    out = []
    for x, y in zip(Xs, Ys):
        out += [x.astype(np.float32), y.astype(np.float32)]
    return Split(*out)


def add_missing_at_random(Y, rng):
    """Each row gets between 1 and k - 1 missing outputs, chosen uniformly at random."""
    Y = Y.copy()
    n, k = Y.shape
    n_missing = rng.integers(1, k, size=n)  # in {1, ..., k - 1}
    rank = np.argsort(np.argsort(rng.random((n, k)), axis=1), axis=1)  # random order of the outputs
    Y[rank < n_missing[:, None]] = np.nan
    return Y


def add_missing_extreme(Y, threshold):
    """Outputs whose absolute value is larger than ``threshold`` are missing."""
    Y = Y.copy()
    Y[np.abs(Y) > threshold] = np.nan
    return Y
