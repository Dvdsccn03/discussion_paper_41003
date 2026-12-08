"""
settings.py - everything the two experiments share: the test function, the list of methods,
the SNR grid, and how a dataset is generated.

Data model:  Y = f(X) + noise,  X ~ Uniform(0, 1)^p,  noise ~ N(0, sigma^2),
with sigma chosen so that the signal-to-noise ratio  SNR = Var(f(X)) / sigma^2  takes a
given value.
"""
import numpy as np

from forest import Randomization

N_TREES = 300          # trees per ensemble
DATA_SEED = 2026       # seed for the (fixed) training and test inputs


# ---------------------------------------------------------------- test function
def mars(X):
    """MARS function of Friedman (1991), used by Mentch and Zhou (2020, Sec. 4.1); p = 5."""
    return (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.05) ** 2
            + 10 * X[:, 3] + 5 * X[:, 4])


# ---------------------------------------------------------------- SNR grid
# Ten values equally spaced on the log scale between 0.05 and 6 (as in Mentch and Zhou),
# plus two very high values.
SNR_GRID = list(np.exp(np.linspace(np.log(0.05), np.log(6.0), 10))) + [20.0, 100.0]


# ---------------------------------------------------------------- methods
def methods_mars():
    """The ten methods of the paper for the MARS function (p = 5).

    mtry is written in the paper as a PROPORTION of the p = 5 features:
    n_eligible = 1, 2, 3, 4  <->  mtry = 0.2, 0.4, 0.6, 0.8.
    mtry = 0.2 is R's default for p = 5 (floor(5 / 3) = 1 feature).
    The order of this dictionary matters: it enters the random seeds.
    """
    return {
        "Bagging":                 Randomization(n_eligible=5),
        "Random features 0.2":     Randomization(n_eligible=1),   # default random forest
        "Random features 0.4":     Randomization(n_eligible=2),
        "Random features 0.6":     Randomization(n_eligible=3),
        "Random features 0.8":     Randomization(n_eligible=4),
        "Random split (20 best)":  Randomization(k_best=20),
        "Randomized outputs":      Randomization(output_noise=0.5),
        "Random weights":          Randomization(bootstrap=False, random_weights=True),
        "Random subspace":         Randomization(subspace=3),     # 3 of 5 features per tree
        "Linear combinations":     Randomization(n_combinations=25),
    }


# ---------------------------------------------------------------- data
def fixed_inputs(f, p, n_train, n_test):
    """Draw the training and test inputs once (they stay FIXED across replications), and
    compute Var(f(X)) on one million random points, needed to set the noise level."""
    rng = np.random.default_rng(DATA_SEED)
    var_f = float(np.var(f(rng.uniform(size=(1_000_000, p)))))
    X_train = rng.uniform(size=(n_train, p))
    X_test = rng.uniform(size=(n_test, p))
    return X_train, X_test, var_f


def noise_sd(var_f, snr):
    """Noise standard deviation that gives the requested SNR = Var(f) / sigma^2."""
    return np.sqrt(var_f / snr)
