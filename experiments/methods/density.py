"""Density-based baselines HPD, PCP, L-CP and C-PCP, with the MQF2 conditional density model and
the conformity scores of Dheur et al. (2025) (``experiments/third_party/moc``).

All four use the same trained model. The model is trained with the protocol shared by all
trained models (best validation epoch, early stopping); the threshold is the common conformal
quantile of the calibration scores. The volume of a full-output set is estimated by importance
sampling with the model as proposal, as in Dheur et al.; the volume of its section at revealed
outputs, by importance sampling with a Gaussian proposal fitted to samples of the model.
"""

import copy
import math
import sys
import time
from pathlib import Path

import torch

from ..config import DENSITY_SAMPLES, MQF2, TRAINING, VOLUME_SAMPLES
from ..data import child_seed
from .base import Method, as_tensor, conformal_quantile, importance_log_volume, scaled, section_proposal, seed_all

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))

from moc.conformal.conformalizers import C_HDR, C_PCP, L_CP, PCP  # noqa: E402
from moc.models.mqf2.lightning_module import MQF2LightningModule  # noqa: E402

BATCH = 128  # test points per batch when scoring (memory of the Monte Carlo samples)
SCORES = {"hpd": C_HDR, "pcp": PCP, "lcp": L_CP, "cpcp": C_PCP}


class DensityModel:
    """MQF2 model of Dheur et al. (default settings), shared by the four density baselines."""

    def fit(self, data, seed):
        seed_all(child_seed(seed, "mqf2"))
        gen = torch.Generator().manual_seed(child_seed(seed, "mqf2_batches"))
        X, Y = as_tensor(data.X_train), as_tensor(data.Y_train)
        Xv, Yv = as_tensor(data.X_val), as_tensor(data.Y_val)
        model = MQF2LightningModule(X.shape[1], Y.shape[1], **MQF2)
        opt = model.configure_optimizers()
        best, best_loss, wait = None, math.inf, 0
        self.history = []
        for epoch in range(TRAINING["max_epochs"]):
            model.train()
            for idx in torch.randperm(len(X), generator=gen).split(TRAINING["batch_size"]):
                opt.zero_grad()
                loss = model.step((X[idx], Y[idx]))
                loss.backward()
                opt.step()
            model.eval()
            val = self.nll(model, Xv, Yv)
            self.history.append(val)
            if val < best_loss:
                best, best_loss, wait = copy.deepcopy(model.state_dict()), val, 0
            else:
                wait += 1
                if wait >= TRAINING["patience"] or not math.isfinite(val):
                    break
        model.load_state_dict(best)
        model.eval()
        self.model = model
        self.best_epoch = len(self.history) - wait
        return self

    @staticmethod
    def nll(model, X, Y, batch_size=1024):
        total = 0.0
        for i in range(0, len(X), batch_size):
            total += -model.predict(X[i:i + batch_size]).log_prob(Y[i:i + batch_size]).detach().sum().item()
        return total / len(X)

    def sample(self, X, n):
        dist = self.model.predict(X)
        samples = dist.sample((n,))
        return samples, dist.log_prob(samples).detach()

    def cache(self, X):
        """Model samples used by the scores of the test points X (fixed, so that the membership
        of the test outputs and of the Monte Carlo points refer to the same sets)."""
        s1, l1 = self.sample(X, DENSITY_SAMPLES)
        s2, l2 = self.sample(X, DENSITY_SAMPLES)
        return {"samples": s1, "log_probs": l1, "samples2": s2, "log_probs2": l2}


class DensityMethod(Method):
    def __init__(self, name, density: DensityModel, seed: int):
        self.name = name
        self.density = density
        self.seed = child_seed(seed, name)

    def calibrate(self, X, Y, alpha):
        seed_all(self.seed)
        X, Y = as_tensor(X), as_tensor(Y)
        batches = list(zip(X.split(BATCH), Y.split(BATCH)))  # what moc expects of a DataLoader
        self.conformalizer = SCORES[self.name](batches, self.density.model)
        scores = self.conformalizer.calib_scores.detach()
        self.q = conformal_quantile(scores, alpha)
        return self

    def _batches(self, X):
        """Test inputs by batch, with their caches (drawn once per batch and seed)."""
        X = as_tensor(X)
        seed_all(self.seed + 1)
        for start in range(0, len(X), BATCH):
            x = X[start:start + BATCH]
            t = time.perf_counter()
            cache = self.density.cache(x)
            self.test_time += time.perf_counter() - t
            yield slice(start, start + len(x)), x, cache

    def _score(self, x, y, cache):
        return self.conformalizer.get_score(x, y, cache).detach()

    def evaluate(self, X, Y, revealed=None, volume_samples=VOLUME_SAMPLES["density"]):
        """Membership of Y, volume of the full-output sets and, if ``revealed`` is given, of
        their sections at Y[:, revealed]. Returns (contains, volume, section_volume).

        ``test_time`` is set to the time spent scoring the test points (sampling included)."""
        Y = as_tensor(Y)
        self.test_time = 0.0
        k = Y.shape[1]
        contains, log_vol, log_sec = [], [], []
        gen = torch.Generator().manual_seed(self.seed)
        for sl, x, cache in self._batches(X):
            y = Y[sl]
            t = time.perf_counter()
            contains.append(self._score(x, y, cache) <= self.q)
            self.test_time += time.perf_counter() - t
            # Full output: importance sampling with the model as proposal (Dheur et al.).
            z, log_p = self.density.sample(x, volume_samples)
            hit = self._score(x, z, cache) <= self.q
            log_w = torch.where(hit, -log_p, torch.full_like(log_p, -math.inf))
            log_vol.append(torch.logsumexp(log_w, dim=0) - math.log(volume_samples))
            if revealed is not None:
                log_sec.append(self._section_log_volume(x, y, cache, revealed, volume_samples, gen))
        contains = torch.cat(contains).numpy()
        volume = scaled(torch.cat(log_vol), k)
        section = scaled(torch.cat(log_sec), k - len(revealed)) if revealed is not None else None
        return contains, volume, section

    def _section_log_volume(self, x, y, cache, revealed, n, gen):
        k = y.shape[1]
        hidden = [j for j in range(k) if j not in revealed]
        s = cache["samples"].double()  # (m, b, k)
        mean = s.mean(0)
        centered = s - mean
        cov = torch.einsum("mbi,mbj->bij", centered, centered) / (len(s) - 1)
        cov = cov + 1e-6 * cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(k)
        mean_h, cov_h = section_proposal(mean, cov, revealed, y[:, revealed].double())

        def inside(z, sl):
            full = torch.empty(z.shape[:-1] + (k,))
            full[..., revealed] = y[:, revealed].expand(z.shape[0], -1, -1)
            full[..., hidden] = z.float()
            return self._score(x, full, cache) <= self.q

        return importance_log_volume(inside, mean_h, cov_h, n, gen, batch_size=len(x))
