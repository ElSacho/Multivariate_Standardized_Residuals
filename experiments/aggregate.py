"""Reading the per-run result files and averaging over seeds."""

import json
import math
import warnings
from pathlib import Path

import numpy as np

from . import config


def load_runs(experiment, results_dir=None):
    """{dataset: {seed: result dict}} for one experiment."""
    root = Path(results_dir or config.RESULTS_DIR) / experiment
    runs = {}
    for path in sorted(root.glob("*/seed_*.json")):
        run = json.loads(path.read_text())
        runs.setdefault(run["dataset"], {})[run["seed"]] = run
    return runs


def get(d, *keys):
    for key in keys:
        if not isinstance(d, dict) or str(key) not in d:
            return None
        d = d[str(key)]
    return d


class Stat:
    """Mean and standard error over seeds of one quantity (None if no seed has it)."""

    def __init__(self, values, n_expected):
        values = [v for v in values if v is not None]
        self.n, self.n_expected = len(values), n_expected
        self.values = np.asarray(values, dtype=np.float64)

    @property
    def missing(self):
        return self.n == 0

    @property
    def partial(self):
        return 0 < self.n < self.n_expected

    @property
    def mean(self):
        return float(self.values.mean()) if self.n else math.nan

    @property
    def se(self):
        if self.n < 2 or not np.isfinite(self.values).all():
            return math.nan if self.n < 2 else math.inf
        return float(self.values.std(ddof=1) / math.sqrt(self.n))


def stat(runs, *keys):
    """Stat of runs[seed]['results'][keys...] over the seeds of a dataset."""
    values = [get(run["results"], *keys) for run in runs.values()]
    s = Stat(values, len(runs))
    if s.partial:
        warnings.warn(f"{keys}: only {s.n} of {s.n_expected} runs have a value")
    return s
