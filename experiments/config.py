"""Settings of the experiments of the paper.

Every method uses the same settings on every dataset: no hyperparameter is tuned on the data.
The settings of our method are the defaults of :class:`mvsr.StandardizedResiduals`.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "experiments" / "results"
OUTPUT_DIR = ROOT / "experiments" / "output"  # figures/ and tables/ of the paper

SEEDS = list(range(10))
ALPHAS = [0.1, 0.05]
SPLITS = (0.7, 0.1, 0.1, 0.1)  # train, validation, calibration, test

# name in the paper, file in data/processed_data*, revealed outputs (Section 4)
DATASETS = {
    "bias": dict(label="Bias", file="biais", revealed=[0]),
    "casp": dict(label="CASP", file="CASP", revealed=[0]),
    "house": dict(label="House", file="house", revealed=[0]),
    "rf1": dict(label="rf1", file="rf1", revealed=[0, 1, 2, 3, 4]),
    "rf2": dict(label="rf2", file="rf2", revealed=[0, 1, 2, 3, 4]),
    "scm1d": dict(label="scm1d", file="scm1d", revealed=[0, 1, 2, 3, 4]),
    "scm20d": dict(label="scm20d", file="scm20d", revealed=[0, 1, 2, 3, 4]),
    "taxi": dict(label="Taxi", file="taxi", revealed=[0]),
}

# Smoke test (python reproduce.py smoke): tiny data and training, to check the pipeline end to
# end in a few minutes. None for the experiments of the paper.
SMOKE = None


# Methods, in the order of the columns of the tables.
METHODS = ["ours", "hpd", "ecm", "ot", "mvcs", "pcp", "lcp", "cpcp"]
LABELS = {
    "ours": "Mahalanobis", "hpd": "HPD", "ecm": "ECM", "ot": "OT", "mvcs": "MVCS",
    "pcp": "PCP", "lcp": "L-CP", "cpcp": "C-PCP", "ours_section": "Mahalanobis (section)",
}
DENSITY_METHODS = ["hpd", "pcp", "lcp", "cpcp"]

# Shared training protocol of every trained model (ours, MVCS, MQF2): the parameters with the
# best validation loss are kept, with early stopping.
TRAINING = dict(batch_size=256, max_epochs=1000, patience=30)

# Baselines (settings of their implementations; identical for all datasets).
MVCS = dict(hidden_dim=256, n_hidden_layers=3, lr=1e-3, lr_q=1e-3, q_init=2.0)
MQF2 = dict(icnn_hidden_size=40, icnn_num_layers=2, lr=1e-3)  # defaults of Dheur et al.
DENSITY_SAMPLES = 100  # Monte Carlo samples of the scores of HPD, PCP and C-PCP (Dheur et al.)
OT_KNN_BELOW = 1000  # OT uses k-nearest neighbors (10% of the points) below this calibration size

# Monte Carlo volumes (sets without a closed-form volume), per test point.
VOLUME_SAMPLES = dict(density=100, other=1000)

# Metrics
WSC_DELTA = 0.1  # minimal mass of the slabs (Romano et al., 2020)

# Missing outputs (Section 3 and Table 3)
MISSING_EXTREME_FRACTION = 0.1

# Synthetic study (Figure 4 and Appendix C.1)
SYNTHETIC = dict(n=30_000, input_dim=4, output_dim=4, n_anchors=10, n_test_points=100,
                 n_conditional_samples=1000, noises=["gaussian", "exponential"])


def enable_smoke():
    global SMOKE
    SMOKE = dict(max_samples=2000)
    TRAINING["max_epochs"] = 3
    SYNTHETIC.update(n_test_points=5, n_conditional_samples=200)
