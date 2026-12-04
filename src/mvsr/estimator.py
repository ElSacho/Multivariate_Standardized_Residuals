"""The :class:`StandardizedResiduals` estimator."""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn

from .calibration import (
    ConditionalCalibration,
    FullOutputCalibration,
    MissingOutputCalibration,
    ProjectionCalibration,
)
from .gaussian import Gaussian
from .network import GaussianNetwork

ArrayLike = Union[np.ndarray, Tensor, Sequence]


def _nanstd(a: Tensor, mean: Tensor) -> Tensor:
    return torch.sqrt(torch.nanmean((a - mean) ** 2, dim=0))


class StandardizedResiduals:
    """Conformal prediction with multivariate standardized residuals.

    A neural network learns a Gaussian model ``N(f(x), Sigma(x))`` of Y given X by maximum
    likelihood. The conformal score is the Mahalanobis distance
    ``||Sigma(x)^-1/2 (y - f(x))||``, and the conformal sets are ellipsoids.

    Parameters
    ----------
    hidden_dim, n_blocks, dropout
        Width, number of residual blocks and dropout rate of the network
        (see :class:`mvsr.network.ResidualMLP`). Dropout is off by default: the noise it adds
        to the predictions during training would be absorbed into the learned covariance,
        which would then be too large when dropout is turned off at prediction time.
    covariance : {"auto", "cholesky", "low_rank"}
        Parameterization of Sigma(x). "auto" uses "cholesky" for at most 10 outputs and
        "low_rank" (diagonal + rank ``rank``) otherwise.
    rank : int, optional
        Rank of the low-rank part, default ``ceil(sqrt(k))`` for k outputs.
    center_model : optional
        A fitted point predictor f(x). If given, only Sigma(x) is learned and f is kept fixed.
        It can be a ``torch.nn.Module`` (called on a float tensor), an object with a
        ``predict`` method taking a numpy array (e.g. a scikit-learn regressor), or any
        function of a torch tensor. It is called on X in the original scale.
    standardize : bool
        Standardize X and Y with the mean and standard deviation of the training data
        before training. Results are always returned in the original scale.
    lr, weight_decay, batch_size, max_epochs
        AdamW optimization settings.
    patience : int, optional
        Stop when the validation loss has not improved for this many epochs (None: always
        train for ``max_epochs``). The parameters with the best validation loss are kept in
        any case. The defaults (at most 1000 epochs, patience 30) let early stopping choose
        the number of epochs, so they suit datasets of very different sizes.
    val_fraction : float
        Fraction of the training data held out for validation if ``X_val`` is not given to
        :meth:`fit`. Use 0 to train for ``max_epochs`` without validation.
    device : str
        "auto" (CUDA if available, else CPU), or any torch device such as "cpu", "cuda", "mps".
    dtype : torch.dtype
        Floating-point type of the network and of the outputs.
    seed : int, optional
        Seed for the initialization, the validation split, the batches and dropout.
        The global random state of torch is left unchanged.
    verbose : bool
        Print the training and validation losses.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.0,
        covariance: str = "auto",
        rank: Optional[int] = None,
        center_model: Optional[Callable] = None,
        standardize: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 1000,
        patience: Optional[int] = 30,
        val_fraction: float = 0.1,
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        verbose: bool = False,
    ):
        if covariance not in ("auto", "cholesky", "low_rank"):
            raise ValueError(f"covariance must be 'auto', 'cholesky' or 'low_rank', got {covariance!r}")
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.covariance = covariance
        self.rank = rank
        self.center_model = center_model
        self.standardize = standardize
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.dtype = dtype
        self.seed = seed
        self.verbose = verbose
        self.network_ = None

    def __repr__(self) -> str:
        state = "fitted" if self.network_ is not None else "not fitted"
        return f"StandardizedResiduals(covariance={self.covariance!r}, hidden_dim={self.hidden_dim}, " \
               f"n_blocks={self.n_blocks}, {state})"

    # ------------------------------------------------------------------ input checks
    def _tensor(self, a: ArrayLike, name: str, allow_nan: bool) -> Tensor:
        if isinstance(a, Tensor):
            t = a.detach().to("cpu", self.dtype)
        else:
            t = torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=self.dtype)
        if t.ndim == 1:
            t = t[:, None]
        if t.ndim != 2:
            raise ValueError(f"{name} must be a 2D array, got shape {tuple(t.shape)}")
        if torch.isinf(t).any():
            raise ValueError(f"{name} contains infinite values")
        if not allow_nan and torch.isnan(t).any():
            raise ValueError(f"{name} contains NaNs" + ("" if name.startswith("X") else
                             "; use calibrate_missing for missing outputs"))
        return t

    def _check_fitted(self):
        if self.network_ is None:
            raise RuntimeError("call fit() first")

    def _check_X(self, X) -> Tensor:
        X = self._tensor(X, "X", allow_nan=False)
        if self.network_ is not None and X.shape[1] != self.input_dim_:
            raise ValueError(f"X has {X.shape[1]} features, the model was fitted with {self.input_dim_}")
        return X

    def _check_Y(self, Y, allow_nan: bool = True, check_dim: bool = True) -> Tensor:
        Y = self._tensor(Y, "Y", allow_nan=allow_nan)
        if check_dim and self.network_ is not None and Y.shape[1] != self.output_dim_:
            raise ValueError(f"Y has {Y.shape[1]} outputs, the model was fitted with {self.output_dim_}")
        return Y

    def _device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    # ------------------------------------------------------------------ center model
    def _center(self, X: Tensor) -> Tensor:
        """Predictions of the center model on X (original scale), as a CPU tensor."""
        model = self.center_model
        with torch.no_grad():
            if isinstance(model, nn.Module):
                model.eval()
                param = next(model.parameters(), None)
                x = X if param is None else X.to(param.device, param.dtype)
                out = model(x)
            elif hasattr(model, "predict"):
                out = model.predict(X.numpy())
            else:
                out = model(X)
        out = out.detach().to("cpu", self.dtype) if isinstance(out, Tensor) else \
            torch.as_tensor(np.asarray(out, dtype=np.float64), dtype=self.dtype)
        out = out.reshape(X.shape[0], -1)
        return out

    def _center_batched(self, X: Tensor, batch_size: int = 8192) -> Tensor:
        return torch.cat([self._center(x) for x in X.split(batch_size)])

    # ------------------------------------------------------------------ training
    def fit(self, X, Y, X_val=None, Y_val=None) -> "StandardizedResiduals":
        """Learn f(x) (unless ``center_model`` is given) and Sigma(x) by maximum likelihood.

        Y may contain NaNs (missing outputs): the likelihood of each sample is then that of
        its observed outputs. The parameters with the lowest validation loss are kept.
        """
        X = self._tensor(X, "X", allow_nan=False)
        Y = self._tensor(Y, "Y", allow_nan=True)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"X and Y have different numbers of rows ({X.shape[0]} and {Y.shape[0]})")
        self.input_dim_, self.output_dim_ = X.shape[1], Y.shape[1]
        has_val = X_val is not None
        if has_val:
            if Y_val is None:
                raise ValueError("give both X_val and Y_val")
            X_val = self._tensor(X_val, "X_val", allow_nan=False)
            Y_val = self._tensor(Y_val, "Y_val", allow_nan=True)

        device = self._device()
        fork_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            if self.seed is not None:
                torch.manual_seed(self.seed)
            if not has_val and self.val_fraction > 0:
                perm = torch.randperm(X.shape[0])
                n_val = max(1, int(round(self.val_fraction * X.shape[0])))
                X_val, Y_val = X[perm[:n_val]], Y[perm[:n_val]]
                X, Y = X[perm[n_val:]], Y[perm[n_val:]]
                has_val = True
            X, Y = self._drop_unobserved(X, Y, "training")
            if has_val:
                X_val, Y_val = self._drop_unobserved(X_val, Y_val, "validation")
            self._fit(X, Y, X_val if has_val else None, Y_val if has_val else None, device)
        return self

    @staticmethod
    def _drop_unobserved(X, Y, name):
        keep = ~torch.isnan(Y).all(dim=1)
        if not keep.all():
            warnings.warn(f"{int((~keep).sum())} {name} rows without any observed output are ignored")
        return X[keep], Y[keep]

    def _prepare(self, X: Tensor, Y: Tensor):
        """Standardized inputs, outputs and (if any) center predictions."""
        Xs = (X - self.x_mean_) / self.x_scale_
        Ys = (Y - self.y_mean_) / self.y_scale_
        C = None
        if self.center_model is not None:
            C = (self._center_batched(X) - self.y_mean_) / self.y_scale_
        return Xs, Ys, C

    def _fit(self, X, Y, X_val, Y_val, device):
        k = self.output_dim_
        if self.standardize:
            self.x_mean_, self.y_mean_ = X.mean(0), torch.nanmean(Y, dim=0)
            self.x_scale_, self.y_scale_ = X.std(0), _nanstd(Y, self.y_mean_)
            self.x_scale_ = torch.where(self.x_scale_ > 0, self.x_scale_, torch.ones_like(self.x_scale_))
            self.y_scale_ = torch.where(self.y_scale_ > 0, self.y_scale_, torch.ones_like(self.y_scale_))
        else:
            self.x_mean_, self.y_mean_ = torch.zeros(X.shape[1], dtype=self.dtype), torch.zeros(k, dtype=self.dtype)
            self.x_scale_, self.y_scale_ = torch.ones(X.shape[1], dtype=self.dtype), torch.ones(k, dtype=self.dtype)

        Xs, Ys, C = self._prepare(X, Y)
        resid = Ys if C is None else Ys - C
        init_std = _nanstd(resid, torch.nanmean(resid, dim=0) if C is None else torch.zeros(k, dtype=self.dtype))
        self.covariance_ = self.covariance if self.covariance != "auto" else ("cholesky" if k <= 10 else "low_rank")

        net = GaussianNetwork(
            self.input_dim_, k, self.hidden_dim, self.n_blocks, self.dropout,
            self.covariance_, self.rank, init_std.nan_to_num(1.0), learn_mean=C is None,
        )
        if C is None:
            with torch.no_grad():
                net.head.fc_mean.bias.copy_(torch.nanmean(Ys, dim=0))
        net = net.to(device=device, dtype=self.dtype)
        self.network_ = net

        Xs, Ys = Xs.to(device), Ys.to(device)
        C = None if C is None else C.to(device)
        val = None
        if X_val is not None:
            Xv, Yv, Cv = self._prepare(X_val, Y_val)
            val = (Xv.to(device), Yv.to(device), None if Cv is None else Cv.to(device))

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n = Xs.shape[0]
        self.history_ = {"train_loss": [], "val_loss": []}
        best_loss, best_state, self.best_epoch_ = math.inf, None, None
        print_every = max(1, self.max_epochs // 20)

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            total = torch.zeros((), dtype=self.dtype, device=device)
            for idx in torch.randperm(n).to(device).split(self.batch_size):
                nll = net(Xs[idx], None if C is None else C[idx]).nll(Ys[idx])
                loss = nll.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += nll.detach().sum()
            train_loss = (total / n).item()
            if not math.isfinite(train_loss):
                raise FloatingPointError(
                    f"the training loss is not finite at epoch {epoch}; try a smaller learning rate"
                    + ("" if self.standardize else " or standardize=True")
                )
            self.history_["train_loss"].append(train_loss)

            if val is not None:
                val_loss = self._mean_nll(*val)
                if not math.isfinite(val_loss):
                    raise FloatingPointError(f"the validation loss is not finite at epoch {epoch}")
                self.history_["val_loss"].append(val_loss)
                if val_loss < best_loss:
                    best_loss, self.best_epoch_ = val_loss, epoch
                    best_state = {name: t.detach().clone() for name, t in net.state_dict().items()}
                elif self.patience is not None and epoch - self.best_epoch_ >= self.patience:
                    if self.verbose:
                        print(f"early stopping at epoch {epoch}")
                    break
            if self.verbose and (epoch % print_every == 0 or epoch == 1):
                msg = f"epoch {epoch:4d}  train NLL {train_loss:.4f}"
                if val is not None:
                    msg += f"  val NLL {val_loss:.4f}  (best {best_loss:.4f} at epoch {self.best_epoch_})"
                print(msg)

        if best_state is not None:
            net.load_state_dict(best_state)
        else:
            self.best_epoch_ = len(self.history_["train_loss"])
        net.eval()
        return self

    def _mean_nll(self, X, Y, C, batch_size: int = 8192) -> float:
        net = self.network_
        net.eval()
        total = 0.0
        with torch.inference_mode():
            for i in range(0, X.shape[0], batch_size):
                sl = slice(i, i + batch_size)
                total += net(X[sl], None if C is None else C[sl]).nll(Y[sl]).sum().item()
        return total / X.shape[0]

    # ------------------------------------------------------------------ prediction
    def predict_distribution(self, X, batch_size: int = 8192) -> Gaussian:
        """Gaussian model of Y given X: mean f(x) and covariance Sigma(x), on the CPU."""
        self._check_fitted()
        X = self._check_X(X)
        net = self.network_
        net.eval()
        device = next(net.parameters()).device
        parts = []
        with torch.inference_mode():
            for x in X.split(batch_size):
                c = None
                if self.center_model is not None:
                    c = ((self._center(x) - self.y_mean_) / self.y_scale_).to(device)
                xs = ((x - self.x_mean_) / self.x_scale_).to(device)
                parts.append(net(xs, c).to("cpu"))
        dist = Gaussian.cat(parts)
        dist = Gaussian(*(None if t is None else t.clone() for t in (dist.mean, dist.chol, dist.diag, dist.factor)))
        return dist.affine(self.y_mean_, self.y_scale_)

    def predict(self, X) -> Tensor:
        """Point predictions f(x), shape (n, k)."""
        return self.predict_distribution(X).mean

    def score(self, X, Y) -> Tensor:
        """Mahalanobis distances ``||Sigma(x)^-1/2 (y - f(x))||``, shape (n,).
        For rows of Y with NaNs, the distance is computed on the observed outputs."""
        return self.predict_distribution(X).mahalanobis(self._check_Y(Y))

    # ------------------------------------------------------------------ calibration
    def calibrate(self, X, Y, alpha: float = 0.1) -> FullOutputCalibration:
        """Conformal sets for the full output vector (ellipsoids)."""
        self._check_fitted()
        return FullOutputCalibration(self, X, Y, alpha)

    def calibrate_conditional(self, X, Y, revealed: Sequence[int], alpha: float = 0.1) -> ConditionalCalibration:
        """Conformal sets for the outputs not in ``revealed``, given the revealed outputs."""
        self._check_fitted()
        return ConditionalCalibration(self, X, Y, revealed, alpha)

    def calibrate_projection(self, X, Y, matrix, alpha: float = 0.1) -> ProjectionCalibration:
        """Conformal sets for ``matrix @ y`` (matrix of shape (p, k), full row rank)."""
        self._check_fitted()
        return ProjectionCalibration(self, X, Y, matrix, alpha)

    def calibrate_missing(self, X, Y, alpha: float = 0.1) -> MissingOutputCalibration:
        """Conformal sets from calibration outputs with missing values (NaNs in Y)."""
        self._check_fitted()
        return MissingOutputCalibration(self, X, Y, alpha)
