"""Neural network predicting a Gaussian distribution of Y given X."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .gaussian import Gaussian

_MIN_STD = 1e-6


class ResidualMLP(nn.Module):
    """Residual multilayer perceptron for tabular inputs.

    A linear layer of width ``hidden_dim``, ``n_blocks`` residual blocks
    (Linear - ReLU - Dropout - Linear - Dropout, with a skip connection), then LayerNorm.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, n_blocks: int = 3, dropout: float = 0.0):
        super().__init__()
        self.first_layer = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(n_blocks)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.first_layer(x)
        for block in self.blocks:
            h = h + block(h)
        return self.norm(h)


class GaussianHead(nn.Module):
    """Linear heads mapping features to the mean and covariance of a Gaussian.

    ``covariance="cholesky"``: Sigma = L L^T, with a softplus on the diagonal of L.
    ``covariance="low_rank"``: Sigma = diag(d^2) + V V^T with d = exp(.) and V of rank ``rank``.

    At initialization, the covariance is close to ``diag(init_std^2)`` whatever the input
    (zero weights for the Cholesky factor and the diagonal, small random weights for V),
    so that training starts from an independent Gaussian with the marginal scales of the data.
    """

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        covariance: str = "cholesky",
        rank: Optional[int] = None,
        init_std: Optional[Tensor] = None,
        learn_mean: bool = True,
    ):
        super().__init__()
        k = output_dim
        self.output_dim = k
        self.covariance = covariance
        init_std = torch.ones(k) if init_std is None else torch.as_tensor(init_std, dtype=torch.float32)
        init_std = init_std.clamp_min(1e-3)
        self.fc_mean = nn.Linear(hidden_dim, k) if learn_mean else None
        if self.fc_mean is not None:
            nn.init.zeros_(self.fc_mean.bias)

        if covariance == "cholesky":
            self.register_buffer("tril", torch.tril_indices(k, k), persistent=False)
            self.fc_chol = nn.Linear(hidden_dim, k * (k + 1) // 2)
            with torch.no_grad():
                nn.init.zeros_(self.fc_chol.weight)
                bias = torch.zeros(k * (k + 1) // 2)
                on_diag = self.tril[0] == self.tril[1]
                bias[on_diag] = init_std + torch.log(-torch.expm1(-init_std))  # softplus^-1
                self.fc_chol.bias.copy_(bias)
        elif covariance == "low_rank":
            self.rank = int(rank if rank is not None else math.ceil(math.sqrt(k)))
            self.fc_log_diag = nn.Linear(hidden_dim, k)
            self.fc_factor = nn.Linear(hidden_dim, k * self.rank)
            with torch.no_grad():
                nn.init.zeros_(self.fc_log_diag.weight)
                self.fc_log_diag.bias.copy_(torch.log(init_std))
                self.fc_factor.weight.mul_(0.1)
                nn.init.zeros_(self.fc_factor.bias)
        else:
            raise ValueError(f"covariance must be 'cholesky' or 'low_rank', got {covariance!r}")

    def forward(self, h: Tensor, mean: Optional[Tensor] = None) -> Gaussian:
        if mean is None:
            if self.fc_mean is None:
                raise ValueError("this head does not learn the mean: give the mean")
            mean = self.fc_mean(h)
        k = self.output_dim
        if self.covariance == "cholesky":
            flat = self.fc_chol(h)
            on_diag = self.tril[0] == self.tril[1]
            flat = torch.where(on_diag, F.softplus(flat) + _MIN_STD, flat)
            L = h.new_zeros(h.shape[0], k, k)
            L[:, self.tril[0], self.tril[1]] = flat
            return Gaussian(mean, chol=L)
        diag = torch.exp(self.fc_log_diag(h)) + _MIN_STD
        factor = self.fc_factor(h).view(h.shape[0], k, self.rank)
        return Gaussian(mean, diag=diag, factor=factor)


class GaussianNetwork(nn.Module):
    """Backbone + head. If ``learn_mean`` is False, the mean is given to ``forward``."""

    def __init__(self, input_dim, output_dim, hidden_dim=256, n_blocks=3, dropout=0.0,
                 covariance="cholesky", rank=None, init_std=None, learn_mean=True):
        super().__init__()
        self.backbone = ResidualMLP(input_dim, hidden_dim, n_blocks, dropout)
        self.head = GaussianHead(hidden_dim, output_dim, covariance, rank, init_std, learn_mean)

    def forward(self, x: Tensor, mean: Optional[Tensor] = None) -> Gaussian:
        return self.head(self.backbone(x), mean)
