"""Figures of the paper, written to experiments/output/figures/. Run: python reproduce.py figures

* conditional_coverage_{gaussian,exponential}.pdf  Figure 4 (synthetic experiment)
* volume_vs_ert_{full,revealed}.pdf               Figure 5 (real datasets, alpha = 0.1)
* Figures 1-3 (illustrations): experiments/illustrations.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .aggregate import get, load_runs, stat  # noqa: E402

COLORS = dict(zip(config.METHODS, plt.get_cmap("tab10").colors))
plt.rcParams.update({"font.size": 14, "pdf.fonttype": 42})


def conditional_coverage(runs, noise, alpha, path):
    """Histogram of P(Y in C(X) | X) over the test points of all the seeds (Figure 4)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.linspace(0, 1, 101)
    for method in config.METHODS:
        values = [c for run in runs[noise].values() for c in (get(run["results"], alpha, method, "conditional_coverage") or [])]
        if values:
            ax.hist(values, bins=bins, histtype="step", density=True, lw=2, color=COLORS[method],
                    label=config.LABELS[method])
    ax.axvline(1 - alpha, color="red", ls="--", label="Desired coverage")
    ax.set_xlabel(r"$\mathbb{P}(Y \in C(X) \mid X)$")
    ax.legend(ncol=2, loc="upper left")
    save(fig, path)


def volume_vs_ert(runs, setting, alpha, path):
    """Average volume against average ERT over the datasets where every method has results (Figure 5)."""
    datasets = [d for d in config.DATASETS if d in runs and all(
        not stat(runs[d], alpha, setting, m, "ert").missing
        and math.isfinite(stat(runs[d], alpha, setting, m, "volume").mean) for m in config.METHODS)]
    fig, ax = plt.subplots(figsize=(10, 5))
    for method in config.METHODS:
        ert = np.mean([stat(runs[d], alpha, setting, method, "ert").mean for d in datasets])
        vol = np.mean([stat(runs[d], alpha, setting, method, "volume").mean for d in datasets])
        t = np.mean([stat(runs[d], alpha, setting, method, "time_per_1000").mean for d in datasets])
        ax.scatter(ert, vol, s=250, color=COLORS[method], edgecolor="black", lw=1.5, zorder=3,
                   label=f"{config.LABELS[method]}{' (ours)' if method == 'ours' else ''} - {t:.2f}")
    ax.set_xlabel(r"$\hat{E}[|P(Y \in C(X) \mid X) - (1 - \alpha)|]$")
    ax.set_ylabel("Volume")
    ax.set_xlim(left=0)
    ax.grid(ls="--", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    print(f"{path.name}: averages over {', '.join(config.DATASETS[d]['label'] for d in datasets)}")
    save(fig, path)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main(results_dir=None, output_dir=None):
    out = Path(output_dir or config.OUTPUT_DIR) / "figures"
    synthetic = load_runs("synthetic", results_dir)
    for noise in synthetic:
        conditional_coverage(synthetic, noise, 0.1, out / f"conditional_coverage_{noise}.pdf")
    full = load_runs("full_revealed", results_dir)
    if full:
        for setting in ("full", "revealed"):
            volume_vs_ert(full, setting, 0.1, out / f"volume_vs_ert_{setting}.pdf")


if __name__ == "__main__":
    main()
