"""
bias_variance.py - degrees of freedom, squared bias and variance of each method.

Used by Experiment 2 (run_randomizations.py).

The training inputs and the test inputs are FIXED; only the noise is redrawn, R times.
Since the true function f is known, for each method we can compute at the test inputs x:

    squared bias  = (average prediction over the R fits - f(x))^2
    variance      = variance of the prediction over the R fits
    test error    = sigma^2 + squared bias + variance        (expected error on a new response)

each averaged over the test inputs, and the degrees of freedom at the training inputs,

    df = (1 / sigma^2) * sum_i Cov(yhat_i, y_i).

Because sigma^2 is the same for every method, the reduction in test error relative to
bagging splits EXACTLY into a part due to the squared bias and a part due to the variance.
"""
import time

import numpy as np
from joblib import Parallel, delayed

from forest import fit_forest
from settings import N_TREES, fixed_inputs, noise_sd


def _one_repetition(r, snr_index, sigma, X, fX, X_test, methods):
    """Draw new training noise and fit every method; return predictions at train and test inputs."""
    rng = np.random.default_rng(1_000_003 * (snr_index + 1) + r)
    eps = rng.normal(0, sigma, len(X))
    y = fX + eps
    X_all = np.vstack([X, X_test])
    out = {"eps": eps}
    for k, method in enumerate(methods.values()):
        seed = 9_000_000 + 10_000 * snr_index + 100 * r + k
        out[k] = fit_forest(X, y, X_all, method, N_TREES, seed)
    return out


def run(f, p, n, R, snrs, methods, n_test=1000):
    """Run the experiment for every SNR and method; return a list of result rows and meta data."""
    X, X_test, var_f = fixed_inputs(f, p, n, n_test)
    fX, f_test = f(X), f(X_test)

    rows, t0 = [], time.time()
    for snr_index, snr in enumerate(snrs):
        sigma = noise_sd(var_f, snr)
        reps = Parallel(n_jobs=-1)(delayed(_one_repetition)(r, snr_index, sigma, X, fX, X_test, methods)
                                   for r in range(R))
        eps = np.stack([rep["eps"] for rep in reps])                           # R x n
        pred_bag_test = np.stack([rep[0] for rep in reps])[:, n:]              # bagging is method 0
        for k, name in enumerate(methods):
            pred = np.stack([rep[k] for rep in reps])                          # R x (n + n_test)
            pred_train, pred_test = pred[:, :n], pred[:, n:]

            # degrees of freedom (Monte Carlo, at the training inputs)
            df_per_rep = ((pred_train - pred_train.mean(0)) * eps).sum(1) / sigma**2

            # variance and squared bias at the test inputs
            var = np.mean(pred_test.var(0, ddof=1))
            # the mean of R predictions has variance var / R, which inflates (mean - f)^2;
            # subtracting it makes the squared-bias estimate unbiased
            bias2 = np.mean((pred_test.mean(0) - f_test) ** 2) - var / R

            # standard error of the difference with bagging (paired over repetitions)
            mse_m = ((pred_test - f_test) ** 2).mean(1)
            mse_bag = ((pred_bag_test - f_test) ** 2).mean(1)
            diff_se = (mse_bag - mse_m).std(ddof=1) / np.sqrt(R)

            rows.append(dict(snr=float(snr), method=name,
                             df=float(df_per_rep.mean()), df_se=float(df_per_rep.std(ddof=1) / np.sqrt(R)),
                             bias2=float(bias2), var=float(var), sigma2=float(sigma**2),
                             err=float(sigma**2 + bias2 + var), diff_se=float(diff_se)))
        print(f"SNR {snr:7.2f} done ({time.time() - t0:5.0f}s)", flush=True)

    meta = dict(n_train=n, n_test=n_test, p=p, R=R, n_trees=N_TREES, var_f=var_f, snrs=list(snrs),
                methods=list(methods))
    return rows, meta


def gain_split(rows, method, snr):
    """Reduction in test error relative to bagging, in % of bagging's error, and its split:
    total = bias part + variance part (positive = better than bagging)."""
    def get(m):
        return next(r for r in rows if r["method"] == m and abs(r["snr"] - snr) < 1e-9)
    bag, r = get("Bagging"), get(method)
    total = 100 * (bag["err"] - r["err"]) / bag["err"]
    bias = 100 * (bag["bias2"] - r["bias2"]) / bag["err"]
    var = 100 * (bag["var"] - r["var"]) / bag["err"]
    se = 100 * r["diff_se"] / bag["err"]
    return total, bias, var, se
