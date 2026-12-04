"""Illustrations of the paper (Figures 1-3), written to experiments/output/figures/.

* sets_3d_{gaussian,exponential}.pdf       Figure 1: conformal sets for a 1-d feature and 2 outputs
* revealed_{gaussian,exponential}_{1,2}.pdf  Figure 2: sets for partially revealed outputs
* projection_{gaussian,exponential}_{1,2}.pdf  Figure 3: sets for a projection of the outputs

Every model is our method with the default settings of the package, at coverage 1 - alpha = 0.9.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from mvsr import StandardizedResiduals  # noqa: E402

from . import config  # noqa: E402
from .synthetic import SyntheticModel  # noqa: E402

ALPHA = 0.1
SEED = 0
N_TRAIN, N_VAL, N_CAL = 20_000, 1_000, 1_000
COLORS = plt.get_cmap("viridis", 5)


def fit(sample, seed=SEED):
    """Our model trained on N_TRAIN + N_VAL samples, and the calibration samples."""
    rng = np.random.default_rng(seed)
    X, Y = sample(N_TRAIN + N_VAL + N_CAL, rng)
    model = StandardizedResiduals(seed=seed, max_epochs=config.TRAINING["max_epochs"] if config.SMOKE else 1000)
    model.fit(X[:N_TRAIN], Y[:N_TRAIN], X[N_TRAIN:N_TRAIN + N_VAL], Y[N_TRAIN:N_TRAIN + N_VAL])
    return model, X[-N_CAL:], Y[-N_CAL:]


def ellipse(region, n=400):
    """Boundary of a 2-d ellipse (first element of an Ellipsoids batch)."""
    theta = np.linspace(0, 2 * np.pi, n)
    L = np.linalg.cholesky(region.covariance[0].double().numpy())
    circle = np.stack([np.cos(theta), np.sin(theta)])
    return region.center[0].double().numpy()[:, None] + region.radius[0].item() * L @ circle


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# ------------------------------------------------------------------------------------------------
# Figure 1
# ------------------------------------------------------------------------------------------------
class OneFeatureModel:
    """X ~ U[-1, 1], Y = (sin 3X, cos 3X) + A(X) B, A(x) = [[x^2 + 0.5, sin 2x], [0, |x| + 0.2]]."""

    def __init__(self, noise):
        self.noise = noise

    def sample_y(self, x, rng):
        x = x[:, 0]
        A = np.zeros((len(x), 2, 2))
        A[:, 0, 0], A[:, 0, 1], A[:, 1, 1] = x**2 + 0.5, np.sin(2 * x), np.abs(x) + 0.2
        B = rng.standard_normal((len(x), 2)) if self.noise == "gaussian" else rng.exponential(1.0, (len(x), 2))
        return np.stack([np.sin(3 * x), np.cos(3 * x)], 1) + np.einsum("nij,nj->ni", A, B)

    def sample(self, n, rng):
        x = rng.uniform(-1, 1, (n, 1))
        return x, self.sample_y(x, rng)


def figure_3d(noise, path):
    gen = OneFeatureModel(noise)
    model, Xc, Yc = fit(gen.sample)
    cal = model.calibrate(Xc, Yc, alpha=ALPHA)
    rng = np.random.default_rng(1)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    for x in np.linspace(-0.6, 1, 10):
        region = cal.predict_region(np.array([[x]]))
        e = ellipse(region)
        ax.plot(np.full(e.shape[1], x), e[0], e[1], color="black", lw=2, alpha=0.8, zorder=2)
        y = gen.sample_y(np.full((100, 1), x), rng)
        ax.scatter(np.full(100, x), y[:, 0], y[:, 1], c="grey", s=5, alpha=0.3, zorder=1)
    ax.set_xlabel(r"$X$", fontsize=18, labelpad=15)
    ax.set_ylabel(r"$Y_1$", fontsize=18, labelpad=15)
    ax.set_zlabel(r"$Y_2$", fontsize=18, labelpad=10)
    ax.set_xlim(-0.6, 1)
    ax.set_zlim(-7, 7)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
    ax.tick_params(labelsize=14)
    ax.legend(handles=[Line2D([0], [0], color="black", lw=2, label=r"$C_\alpha(X)$"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor="grey", markersize=8, alpha=0.5,
                              label=r"Samples from $\mathbb{P}_{Y|X}$")], fontsize=16, loc="upper left")
    ax.view_init(elev=20, azim=-60)
    save(fig, path)


# ------------------------------------------------------------------------------------------------
# Figures 2 and 3
# ------------------------------------------------------------------------------------------------
def figure_revealed(noise, paths):
    gen = SyntheticModel(noise, seed=SEED, input_dim=2, output_dim=2, noise_correlation=0.5)
    model, Xc, Yc = fit(gen.sample)
    full = model.calibrate(Xc, Yc, alpha=ALPHA)
    cond = model.calibrate_conditional(Xc, Yc, revealed=[0], alpha=ALPHA)
    rng = np.random.default_rng(1)
    for i, path in enumerate(paths):
        x0 = gen.sample_x(1, rng)
        _, y = gen.sample_given_x(x0[0], 100, rng)
        color = COLORS(i)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y[:, 0], y[:, 1], color=color, alpha=0.2)
        ax.scatter(y[0, 0], y[0, 1], color=color, edgecolors="black", zorder=10)
        e = ellipse(full.predict_region(x0))
        ax.plot(e[0], e[1], color=color, ls="--")
        interval = cond.predict_region(x0, y[:1, [0]])
        c, r = interval.center[0, 0].item(), interval.radius[0].item() * interval.covariance[0, 0, 0].sqrt().item()
        ax.plot([y[0, 0]] * 2, [c - r, c + r], color=color, lw=2)
        ax.set_xlabel(r"$Y^1$", fontsize=24)
        ax.set_ylabel(r"$Y^2$", fontsize=24)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(handles=[Line2D([0], [0], color="black", ls="--", label=r"$C_\alpha(X_i)$"),
                           Line2D([0], [0], color="black", label=r"$C_\alpha(X_i, Y_i^R)$")], fontsize=22, loc="lower left")
        save(fig, path)


def figure_projection(noise, paths):
    gen = SyntheticModel(noise, seed=SEED, input_dim=2, output_dim=3, noise_correlation=0.5)
    model, Xc, Yc = fit(gen.sample)
    M = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    full = model.calibrate(Xc, Yc, alpha=ALPHA)
    proj = model.calibrate_projection(Xc, Yc, M, alpha=ALPHA)
    rng = np.random.default_rng(1)
    for i, path in enumerate(paths):
        x0 = gen.sample_x(1, rng)
        _, y = gen.sample_given_x(x0[0], 100, rng)
        my = y @ M.T
        color = COLORS(i)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(my[:, 0], my[:, 1], color=color, alpha=0.3)
        ax.scatter(my[0, 0], my[0, 1], color=color, edgecolors="black", zorder=10)
        e = ellipse(proj.predict_region(x0))
        ax.plot(e[0], e[1], color=color)
        e = ellipse(full.predict_region(x0).project(M))
        ax.plot(e[0], e[1], color=color, ls="--")
        ax.set_xlabel(r"$(MY)^1$", fontsize=24)
        ax.set_ylabel(r"$(MY)^2$", fontsize=24)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(handles=[Line2D([0], [0], color="black", ls="--", label=r"$\varphi(\tilde{C}_\alpha(X_i))$"),
                           Line2D([0], [0], color="black", label=r"$C_\alpha(X_i)$")], fontsize=22, loc="lower left")
        save(fig, path)


def main(output_dir=None):
    out = Path(output_dir or config.OUTPUT_DIR) / "figures"
    torch.manual_seed(SEED)
    for noise in ("gaussian", "exponential"):
        figure_3d(noise, out / f"sets_3d_{noise}.pdf")
        figure_revealed(noise, [out / f"revealed_{noise}_{i}.pdf" for i in (1, 2)])
        figure_projection(noise, [out / f"projection_{noise}_{i}.pdf" for i in (1, 2)])


if __name__ == "__main__":
    main()
