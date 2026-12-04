"""Minimum-volume conformal sets (MVCS, Braun et al., 2025) around our point predictor.

The sets are {y : ||Lambda(x) (y - f(x))||_q <= t}, with Lambda(x) a positive definite matrix
predicted by a network and q learned, trained to minimize the volume of the sets at level
1 - alpha. The center f is the fixed point predictor of our method. Adapted from the authors'
code (network, loss, cosine learning-rate schedule); the training keeps the parameters with the
best validation loss, with the early stopping shared by all trained models.
"""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..config import MVCS, TRAINING, VOLUME_SAMPLES
from ..data import child_seed
from .base import Method, as_tensor, conformal_quantile, importance_log_volume, scaled, section_proposal


class PSDMatrixPredictor(nn.Module):
    """Lambda(x) = D(x) R(x) D(x): positive scales D and a correlation matrix R = L L^T, where L
    is lower triangular with unit diagonal and tanh entries."""

    def __init__(self, input_dim, output_dim, hidden_dim=256, n_hidden_layers=3):
        super().__init__()
        self.k = output_dim
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.hidden = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(n_hidden_layers))
        self.fc_out = nn.Linear(hidden_dim, output_dim + output_dim * (output_dim - 1) // 2)
        self.register_buffer("tril", torch.tril_indices(output_dim, output_dim, offset=-1), persistent=False)

    def forward(self, x):
        h = F.relu(self.fc(x))
        for layer in self.hidden:
            h = F.relu(layer(h))
        params = self.fc_out(h)
        k = self.k
        scales = torch.exp(params[:, :k])
        L = torch.eye(k, dtype=x.dtype).repeat(len(x), 1, 1)
        L[:, self.tril[0], self.tril[1]] = torch.tanh(params[:, k:])
        return scales[:, :, None] * (L @ L.transpose(-1, -2)) * scales[:, None, :]


def q_norm(z, q):
    return (z.abs() ** q).sum(-1) ** (1 / q)


def log_unit_q_ball_volume(q, k):
    """Log volume of the unit ball of the q-norm in R^k."""
    return k * torch.special.gammaln(1 + 1 / q) - torch.special.gammaln(1 + k / q) + k * math.log(2.0)


def mvcs_loss(Lambda, R, q, alpha):
    """Log of the average volume of the sets at level 1 - alpha on a batch (Braun et al., 2025)."""
    k = R.shape[1]
    norms = q_norm(torch.einsum("nij,nj->ni", Lambda, R), q)
    with torch.no_grad():
        p = torch.argsort(norms, descending=True)[int(alpha * len(norms))]
    log_det = torch.linalg.slogdet(Lambda)[1]
    return torch.log(torch.exp(-log_det).mean()) + k * torch.log(norms[p]) + log_unit_q_ball_volume(q, k)


class MVCSMethod(Method):
    name = "mvcs"

    def __init__(self, ours):
        self.ours = ours

    def fit(self, data, seed, alpha):
        """Trained for one level alpha (the loss depends on it)."""
        self.seed = child_seed(seed, f"mvcs_{alpha}")
        gen = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)  # initialization of the network
        X, Xv = as_tensor(data.X_train), as_tensor(data.X_val)
        R = as_tensor(data.Y_train) - self.ours.predict(X)
        Rv = as_tensor(data.Y_val) - self.ours.predict(Xv)
        net = PSDMatrixPredictor(X.shape[1], R.shape[1], MVCS["hidden_dim"], MVCS["n_hidden_layers"])
        q = torch.tensor(MVCS["q_init"], requires_grad=True)
        opt = torch.optim.Adam([{"params": net.parameters(), "lr": MVCS["lr"]}, {"params": [q], "lr": MVCS["lr_q"]}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAINING["max_epochs"])
        best, best_loss, wait = None, math.inf, 0
        self.history = []
        for epoch in range(TRAINING["max_epochs"]):
            net.train()
            for idx in torch.randperm(len(X), generator=gen).split(TRAINING["batch_size"]):
                opt.zero_grad()
                loss = mvcs_loss(net(X[idx]), R[idx], q, alpha)
                if not torch.isfinite(loss):
                    break
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                val = mvcs_loss(net(Xv), Rv, q, alpha).item()
            self.history.append(val)
            if val < best_loss:
                best, best_loss, wait = (copy.deepcopy(net.state_dict()), q.item()), val, 0
            else:
                wait += 1
                if wait >= TRAINING["patience"] or not math.isfinite(val):
                    break
        net.load_state_dict(best[0])
        self.net, self.q_norm = net.eval(), torch.tensor(best[1])
        self.best_epoch = len(self.history) - wait
        return self

    def _lambda(self, X):
        with torch.no_grad():
            return self.net(as_tensor(X))

    def scores(self, X, Y):
        R = as_tensor(Y) - self.ours.predict(X)
        return q_norm(torch.einsum("nij,nj->ni", self._lambda(X), R), self.q_norm)

    def calibrate(self, X, Y, alpha):
        self.t = conformal_quantile(self.scores(X, Y), alpha)
        return self

    def contains(self, X, Y):
        return (self.scores(X, Y) <= self.t).numpy()

    def volume(self, X):
        Lambda = self._lambda(X).double()
        k = Lambda.shape[1]
        log_vol = -torch.linalg.slogdet(Lambda)[1] + k * math.log(self.t) + log_unit_q_ball_volume(self.q_norm.double(), k)
        return scaled(log_vol, k)

    def section_volume(self, X, Y, revealed, n_samples=VOLUME_SAMPLES["other"]):
        Lambda = self._lambda(X).double()
        R = (as_tensor(Y) - self.ours.predict(X)).double()
        k = R.shape[1]
        hidden = [j for j in range(k) if j not in revealed]
        # Proposal: the Gaussian whose covariance has the shape of the set, t^2 Lambda^-2 / k.
        cov = self.t**2 * torch.linalg.inv(Lambda @ Lambda) / k
        mean_h, cov_h = section_proposal(torch.zeros_like(R), cov, revealed, R[:, revealed])
        gen = torch.Generator().manual_seed(self.seed)

        def inside(z, sl):
            full = torch.empty(z.shape[:-1] + (k,), dtype=torch.float64)
            full[..., revealed] = R[sl][:, revealed].expand(z.shape[0], -1, -1)
            full[..., hidden] = z
            return q_norm(torch.einsum("bij,nbj->nbi", Lambda[sl], full), self.q_norm) <= self.t

        return scaled(importance_log_volume(inside, mean_h, cov_h, n_samples, gen), len(hidden))
