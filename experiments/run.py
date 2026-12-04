"""One run of an experiment: python -m experiments.run EXPERIMENT DATASET SEED.

Experiments (results in experiments/results/EXPERIMENT/DATASET/seed_SEED.json):

* full_revealed  Tables 5-8 and Figure 5: all methods, full outputs and revealed outputs.
* missing        Tables 3-4: missing outputs in the calibration and test data.
* projection     Tables 9-10: a random projection M y of the outputs.
* synthetic      Figure 4: conditional coverage on synthetic data (DATASET = gaussian or exponential).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager

import numpy as np
import torch

from . import config
from .data import add_missing_at_random, add_missing_extreme, child_seed, load, split
from .methods.base import as_tensor, seed_all
from .methods.density import DensityMethod, DensityModel
from .methods.gaussian import ECM, Ours
from .methods.mvcs import MVCSMethod
from .methods.ot import OT
from .metrics import summary


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
class Timer:
    def __init__(self):
        self.seconds = 0.0

    @contextmanager
    def __call__(self):
        t = time.perf_counter()
        yield
        self.seconds += time.perf_counter() - t


def per_1000(seconds, n):
    return 1000 * seconds / n


def environment():
    root = config.ROOT
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "experiments"],
                                             cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    import mvsr
    import scipy
    import sklearn

    return {
        "git_commit": commit, "git_dirty": dirty, "python": platform.python_version(),
        "platform": platform.platform(), "processor": platform.processor(),
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "mvsr": mvsr.__version__, "threads": torch.get_num_threads(),
    }


class Recorder:
    """Results of a run, with the errors of the methods that fail (reported as N/A)."""

    def __init__(self):
        self.results, self.errors, self.training = {}, {}, {}

    def put(self, keys, value):
        d = self.results
        for key in keys[:-1]:
            d = d.setdefault(str(key), {})
        d[str(keys[-1])] = value

    @contextmanager
    def attempt(self, name):
        try:
            yield
        except Exception as e:  # noqa: BLE001  a failing baseline must not stop the run
            self.errors[name] = f"{type(e).__name__}: {e}"
            print(f"[{name}] failed:\n{traceback.format_exc()}", file=sys.stderr)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# Training of the models shared by the methods
# ------------------------------------------------------------------------------------------------
def train_ours(data, seed, rec):
    t = time.perf_counter()
    ours = Ours().fit(data, seed)
    rec.training["ours"] = {"seconds": time.perf_counter() - t, "best_epoch": ours.model.best_epoch_,
                            "epochs": len(ours.model.history_["train_loss"]), "covariance": ours.model.covariance_}
    log(f"ours trained: {rec.training['ours']}")
    return ours


def train_density(data, seed, rec):
    density = None
    with rec.attempt("mqf2"):
        t = time.perf_counter()
        density = DensityModel().fit(data, seed)
        rec.training["mqf2"] = {"seconds": time.perf_counter() - t, "best_epoch": density.best_epoch,
                                "epochs": len(density.history)}
        log(f"MQF2 trained: {rec.training['mqf2']}")
    return density


def train_mvcs(ours, data, seed, alpha, rec):
    with rec.attempt(f"mvcs_train_{alpha}"):
        t = time.perf_counter()
        mvcs = MVCSMethod(ours).fit(data, seed, alpha)
        rec.training[f"mvcs_{alpha}"] = {"seconds": time.perf_counter() - t, "best_epoch": mvcs.best_epoch,
                                         "epochs": len(mvcs.history), "q": float(mvcs.q_norm)}
        log(f"MVCS trained for alpha={alpha}: {rec.training[f'mvcs_{alpha}']}")
        return mvcs
    return None


# ------------------------------------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------------------------------------
def run_full_revealed(dataset, seed, rec):
    data = split(*load(dataset), seed)
    revealed = config.DATASETS[dataset]["revealed"]
    k = data.output_dim
    hidden = [j for j in range(k) if j not in revealed]
    Xc, Yc, Xt, Yt = data.X_cal, data.Y_cal, data.X_test, data.Y_test
    n_eval = len(Xc) + len(Xt)
    features_revealed = np.hstack([Xt, Yt[:, revealed]])
    meta = {"n": {"train": len(data.X_train), "val": len(data.X_val), "cal": len(Xc), "test": len(Xt)},
            "input_dim": data.input_dim, "output_dim": k, "revealed": revealed}

    ours = train_ours(data, seed, rec)
    ecm = ECM(ours).fit(data, seed)
    ot_method = OT(ours).fit(data, seed)
    density = train_density(data, seed, rec)

    for alpha in config.ALPHAS:
        log(f"alpha = {alpha}")
        # Our method: full outputs, and the conditional calibration for revealed outputs.
        t_cal, t_test = Timer(), Timer()
        with t_cal():
            ours.calibrate(Xc, Yc, alpha)
        with t_test():
            cover = ours.contains(Xt, Yt)
        rec.put([alpha, "full", "ours"], summary(cover, ours.volume(Xt), Xt, alpha,
                                                 per_1000(t_cal.seconds + t_test.seconds, n_eval)))
        rec.put([alpha, "revealed", "ours_section"],
                summary(cover, ours.section_volume(Xt, Yt, revealed), features_revealed, alpha,
                        per_1000(t_cal.seconds + t_test.seconds, n_eval)))
        t_cal, t_test = Timer(), Timer()
        with t_cal():
            cond = ours.model.calibrate_conditional(Xc, Yc, revealed=revealed, alpha=alpha)
        with t_test():
            cover_c = cond.contains(Xt, Yt).numpy()
        vol_c = cond.predict_region(Xt, Yt).scaled_volume().numpy()
        rec.put([alpha, "revealed", "ours"], summary(cover_c, vol_c, features_revealed, alpha,
                                                     per_1000(t_cal.seconds + t_test.seconds, n_eval)))
        log(f"ours: {rec.results[str(alpha)]['full']['ours']}")

        baselines = [ecm, ot_method]
        mvcs = train_mvcs(ours, data, seed, alpha, rec)
        if mvcs is not None:
            baselines.append(mvcs)
        for method in baselines:
            with rec.attempt(f"{method.name}_{alpha}"):
                seed_all(child_seed(seed, f"{method.name}_{alpha}"))
                t_cal, t_test = Timer(), Timer()
                with t_cal():
                    method.calibrate(Xc, Yc, alpha)
                with t_test():
                    cover = method.contains(Xt, Yt)
                tpk = per_1000(t_cal.seconds + t_test.seconds, n_eval)
                rec.put([alpha, "full", method.name], summary(cover, method.volume(Xt), Xt, alpha, tpk))
                rec.put([alpha, "revealed", method.name],
                        summary(cover, method.section_volume(Xt, Yt, revealed), features_revealed, alpha, tpk))
                log(f"{method.name}: {rec.results[str(alpha)]['full'][method.name]}")

        if density is None:
            continue
        for name in config.DENSITY_METHODS:
            with rec.attempt(f"{name}_{alpha}"):
                method = DensityMethod(name, density, seed)
                t_cal = Timer()
                with t_cal():
                    method.calibrate(Xc, Yc, alpha)
                cover, vol, sec = method.evaluate(Xt, Yt, revealed=revealed)
                tpk = per_1000(t_cal.seconds + method.test_time, n_eval)
                rec.put([alpha, "full", name], summary(cover, vol, Xt, alpha, tpk))
                rec.put([alpha, "revealed", name], summary(cover, sec, features_revealed, alpha, tpk))
                log(f"{name}: {rec.results[str(alpha)]['full'][name]}")
    return meta


def run_missing(dataset, seed, rec):
    data = split(*load(dataset, three_outputs=True), seed)
    k = data.output_dim
    rng = np.random.default_rng(child_seed(seed, "missing"))
    threshold = float(np.quantile(np.abs(data.Y_train), 1 - config.MISSING_EXTREME_FRACTION))
    mechanisms = {
        "random": (add_missing_at_random(data.Y_cal, rng), add_missing_at_random(data.Y_test, rng)),
        "extreme": (add_missing_extreme(data.Y_cal, threshold), add_missing_extreme(data.Y_test, threshold)),
    }
    ours = train_ours(data, seed, rec)  # trained on complete outputs
    for alpha in config.ALPHAS:
        for mechanism, (Yc_nan, Yt_nan) in mechanisms.items():
            cal = ours.model.calibrate_missing(data.X_cal, Yc_nan, alpha=alpha)
            full = cal.predict_region(data.X_test)
            rec.put([alpha, mechanism], {
                "coverage_missing": cal.coverage(data.X_test, Yt_nan),
                "coverage_full": full.contains(data.Y_test).double().mean().item(),
                "volume_full": full.scaled_volume().mean().item(),
                "fraction_missing_cal": float(np.isnan(Yc_nan).mean()),
                "fraction_missing_test": float(np.isnan(Yt_nan).mean()),
                "quantile": cal.quantile,
            })
            log(f"{mechanism}, alpha={alpha}: {rec.results[str(alpha)][mechanism]}")
    return {"n": {"cal": len(data.X_cal), "test": len(data.X_test)}, "output_dim": k,
            "extreme_threshold": threshold}


def run_projection(dataset, seed, rec):
    data = split(*load(dataset, three_outputs=True), seed)
    k = data.output_dim
    M = np.random.default_rng(child_seed(seed, "projection")).standard_normal((2, k)).astype(np.float32)
    Xc, Yc, Xt, Yt = data.X_cal, data.Y_cal, data.X_test, data.Y_test
    MYt = Yt @ M.T
    n_eval = len(Xc) + len(Xt)
    ours = train_ours(data, seed, rec)
    ecm = ECM(ours).fit(data, seed)
    ot_method = OT(ours, matrix=M).fit(data, seed)
    for alpha in config.ALPHAS:
        t = Timer()
        with t():
            cal = ours.model.calibrate_projection(Xc, Yc, M, alpha=alpha)
            cover = cal.contains(Xt, Yt).numpy()
        rec.put([alpha, "ours"], summary(cover, cal.predict_region(Xt).scaled_volume().numpy(), Xt, alpha,
                                         per_1000(t.seconds, n_eval)))
        # Projection of the full-output set (the naive alternative, Figure 3).
        t = Timer()
        with t():
            ours.calibrate(Xc, Yc, alpha)
            proj = ours.regions(Xt).project(M)
            cover = proj.contains(MYt).numpy()
        rec.put([alpha, "ours_projected"], summary(cover, proj.scaled_volume().numpy(), Xt, alpha,
                                                   per_1000(t.seconds, n_eval)))
        t = Timer()
        with t():
            ecm.calibrate_projection(Xc, Yc, M, alpha)
            reg = ecm.projection_regions(Xt)
            cover = reg.contains(MYt).numpy()
        rec.put([alpha, "ecm"], summary(cover, reg.scaled_volume().numpy(), Xt, alpha, per_1000(t.seconds, n_eval)))
        with rec.attempt(f"ot_{alpha}"):
            t = Timer()
            with t():
                ot_method.calibrate(Xc, Yc, alpha)
                cover = ot_method.contains(Xt, Yt)
            rec.put([alpha, "ot"], summary(cover, ot_method.volume(Xt), Xt, alpha, per_1000(t.seconds, n_eval)))
        log(f"alpha={alpha}: " + ", ".join(f"{m}: {v['coverage']:.3f}/{v['volume']:.3f}"
                                           for m, v in rec.results[str(alpha)].items()))
    return {"n": {"cal": len(Xc), "test": len(Xt)}, "output_dim": k, "matrix": M.tolist()}


def run_synthetic(noise, seed, rec):
    from .synthetic import SyntheticModel

    s = config.SYNTHETIC
    model = SyntheticModel(noise, child_seed(seed, "synthetic_model"), s["input_dim"], s["output_dim"], s["n_anchors"])
    rng = np.random.default_rng(child_seed(seed, "synthetic_data"))
    n = config.SMOKE["max_samples"] if config.SMOKE else s["n"]
    X, Y = model.sample(n, rng)
    data = split(X, Y, seed, transform=False)
    X0 = model.sample_x(s["n_test_points"], rng).astype(np.float32)
    Y0 = [model.sample_given_x(x0, s["n_conditional_samples"], rng)[1].astype(np.float32) for x0 in X0]

    ours = train_ours(data, seed, rec)
    ecm = ECM(ours).fit(data, seed)
    ot_method = OT(ours).fit(data, seed)
    density = train_density(data, seed, rec)
    for alpha in config.ALPHAS:
        methods = [ours, ecm, ot_method]
        mvcs = train_mvcs(ours, data, seed, alpha, rec)
        if mvcs is not None:
            methods.append(mvcs)
        if density is not None:
            methods += [DensityMethod(name, density, seed) for name in config.DENSITY_METHODS]
        for method in methods:
            with rec.attempt(f"{method.name}_{alpha}"):
                method.calibrate(data.X_cal, data.Y_cal, alpha)
                if isinstance(method, DensityMethod):
                    cover, vol, _ = method.evaluate(data.X_test, data.Y_test)
                    conditional = [_density_conditional(method, x0, y0) for x0, y0 in zip(X0, Y0)]
                else:
                    cover, vol = method.contains(data.X_test, data.Y_test), method.volume(data.X_test)
                    conditional = [method.contains(np.repeat(x0[None], len(y0), 0), y0).mean()
                                   for x0, y0 in zip(X0, Y0)]
                out = summary(cover, vol, data.X_test, alpha, conditional_metrics=False)
                out["conditional_coverage"] = [float(c) for c in conditional]
                rec.put([alpha, method.name], out)
                log(f"{method.name}, alpha={alpha}: coverage {out['coverage']:.3f}, conditional coverage "
                    f"in [{min(conditional):.2f}, {max(conditional):.2f}]")
    return {"n": n, "noise": noise, "test_points": X0.tolist()}


def _density_conditional(method, x0, y0):
    """Conditional coverage of the set of a density method at x0: one set (one draw of the
    model samples) for all the outputs y0."""
    x = as_tensor(x0[None])
    seed_all(method.seed + 2)
    cache = method.density.cache(x)
    return (method._score(x, as_tensor(y0)[:, None, :], cache) <= method.q).float().mean().item()


EXPERIMENTS = {
    "full_revealed": run_full_revealed,
    "missing": run_missing,
    "projection": run_projection,
    "synthetic": run_synthetic,
}


def result_path(experiment, dataset, seed):
    return config.RESULTS_DIR / experiment / dataset / f"seed_{seed}.json"


def run(experiment, dataset, seed, force=False, out=None):
    path = out or result_path(experiment, dataset, seed)
    if config.SMOKE and out is None:
        path = config.ROOT / "experiments" / "smoke" / experiment / dataset / f"seed_{seed}.json"
    if path.exists() and not force:
        log(f"{path} exists, skipping (use --force to run again)")
        return path
    if experiment == "synthetic":
        if dataset not in config.SYNTHETIC["noises"]:
            raise ValueError(f"synthetic datasets: {config.SYNTHETIC['noises']}")
    elif dataset not in config.DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {list(config.DATASETS)}")
    log(f"{experiment} / {dataset} / seed {seed}")
    rec = Recorder()
    start = time.perf_counter()
    meta = EXPERIMENTS[experiment](dataset, seed, rec)
    output = {"experiment": experiment, "dataset": dataset, "seed": seed, "smoke": bool(config.SMOKE), **meta,
              "training": rec.training, "results": rec.results, "errors": rec.errors,
              "seconds": time.perf_counter() - start, "environment": environment()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(output, indent=1, default=float))
    os.replace(tmp, path)
    log(f"wrote {path} ({output['seconds']:.0f} s, {len(rec.errors)} errors)")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    parser.add_argument("--force", action="store_true", help="run again if the result file exists")
    parser.add_argument("--threads", type=int, default=None, help="number of CPU threads of torch")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    run(args.experiment, args.dataset, args.seed, force=args.force)


if __name__ == "__main__":
    main()
