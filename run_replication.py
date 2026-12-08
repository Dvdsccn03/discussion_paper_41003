"""
Experiment 1 - replication of Mentch and Zhou (2020), Figure 4 (MARS function, n = 200).

As in their paper (Sec. 4.1), every repetition draws a NEW training set (inputs and noise)
and a new independent test set of 1000 points, R = 500 times per SNR. Bagging and random
forests with mtry = 0.2, 0.4, 0.6, 0.8 are compared on the same data.

Output: results/replication.json   (Figure 1 of the paper)
Usage:  python run_replication.py [R]      e.g.  python run_replication.py 5  for a quick test
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from forest import fit_forest
from settings import N_TREES, SNR_GRID, fixed_inputs, mars, methods_mars, noise_sd

N, N_TEST, P = 200, 1000, 5
RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ["Bagging", "Random features 0.2", "Random features 0.4", "Random features 0.6", "Random features 0.8"]


def one_repetition(r, snr_index, sigma, methods):
    rng = np.random.default_rng(55_000_000 + 100_000 * snr_index + r)
    X, X_test = rng.uniform(size=(N, P)), rng.uniform(size=(N_TEST, P))
    y = mars(X) + rng.normal(0, sigma, N)
    y_test = mars(X_test) + rng.normal(0, sigma, N_TEST)
    out = {}
    for k, (name, method) in enumerate(methods.items()):
        pred = fit_forest(X, y, X_test, method, N_TREES, 3_000_000 + 1000 * (100 * snr_index + r) + k)
        out[name] = float(np.mean((y_test - pred) ** 2))
    return out


def main(R=500):
    methods = {m: methods_mars()[m] for m in METHODS}
    var_f = fixed_inputs(mars, P, N, N_TEST)[2]          # Var(f(X)) on one million points
    rows, t0 = [], time.time()
    for snr_index, snr in enumerate(SNR_GRID):
        sigma = noise_sd(var_f, snr)
        reps = Parallel(n_jobs=-1)(delayed(one_repetition)(r, snr_index, sigma, methods) for r in range(R))
        err = {m: np.array([rep[m] for rep in reps]) for m in methods}
        for m in methods:
            diff = err["Bagging"] - err[m]
            gain = 100 * diff / err["Bagging"]
            rows.append(dict(snr=float(snr), method=m, test_error=float(err[m].mean()),
                             diff_vs_bagging=float(diff.mean()), diff_se=float(diff.std(ddof=1) / np.sqrt(R)),
                             gain_vs_bagging=float(gain.mean()), gain_se=float(gain.std(ddof=1) / np.sqrt(R))))
        print(f"SNR {snr:7.2f} done ({time.time() - t0:5.0f}s)", flush=True)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "replication.json"
    meta = dict(n_train=N, n_test=N_TEST, p=P, R=R, n_trees=N_TREES, var_f=var_f, snrs=SNR_GRID, methods=METHODS)
    path.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print("saved", path)


if __name__ == "__main__":
    main(*[int(a) for a in sys.argv[1:]])
