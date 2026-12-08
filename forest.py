"""
forest.py - one tree-ensemble builder that covers all the randomizations we compare.

Every method in the paper (bagging, random forests with any mtry, and the other
randomizations listed by Breiman, 2001) is built by the SAME code: the same split
criterion, the same stopping rule, the same prediction rule. The methods differ ONLY in
the source of randomness, which is what the experiments need.

How a tree is grown
-------------------
* Split criterion (CART): at each node, choose the split that most reduces the squared
  error of the node.
* Stopping rule (as in R's randomForest for regression): a node is split only if it
  contains more than NODESIZE = 5 in-bag observations (bootstrap duplicates count).
  There is no maximum depth and no pruning, so trees are grown deep.
* Prediction: the (weighted) mean response of the leaf.

To fit "random linear combinations" in the same code, every split is written as
        z = a1 * X[:, j1] + a2 * X[:, j2] <= threshold.
An ordinary (axis-aligned) split on feature j is the special case j1 = j2 = j, a1 = 1, a2 = 0.

The heavy lifting is compiled with numba. Use `fit_forest(...)` from Python.
"""
from typing import NamedTuple

import numpy as np
from numba import njit

NODESIZE = 5  # split a node only if it holds more than this many in-bag observations


class Randomization(NamedTuple):
    """Which kinds of randomness a forest uses (all from Breiman's 2001 list). Bagging = bootstrap only, all features eligible.

    bootstrap       grow each tree on a bootstrap sample (draw n observations with replacement)
    random_weights  instead of the bootstrap, give every observation a random Exp(1) weight
    n_eligible      number of features eligible at each split (mtry as a COUNT; p = all)
    k_best          if > 1, pick the split at random among the k_best best splits
    n_combinations  if > 0, split on the best of this many random linear combinations of
                    two features (Breiman's Forest-RC)
    subspace        if > 0, each tree may only use this many randomly chosen features
    output_noise    if > 0, add N(0, (output_noise * sd(y))^2) noise to the responses of each tree
    """
    bootstrap: bool = True
    random_weights: bool = False
    n_eligible: int = 10**9          # "all features"; capped at p inside the tree code
    k_best: int = 1
    n_combinations: int = 0
    subspace: int = 0
    output_noise: float = 0.0


def fit_forest(X, y, X_pred, method: Randomization, n_trees: int, seed: int):
    """Fit an ensemble of `n_trees` randomized trees on (X, y) and return predictions at X_pred.

    `seed` makes the result exactly reproducible.
    """
    return _fit_ensemble(np.ascontiguousarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64),
                         np.ascontiguousarray(X_pred, dtype=np.float64), n_trees, seed,
                         method.bootstrap, method.random_weights, method.n_eligible, method.k_best,
                         method.n_combinations, method.subspace, method.output_noise)


# --------------------------------------------------------------------------------------
# Compiled core. NOTE: the order of the random-number calls below determines the exact
# results; it is kept fixed so that the numbers in the paper are reproduced exactly.
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _fit_ensemble(X, y, X_pred, n_trees, seed, bootstrap, random_weights, n_eligible, k_best,
                  n_combinations, subspace, output_noise):
    """Average of `n_trees` randomized trees."""
    np.random.seed(seed)
    n, p = X.shape
    total = np.zeros(X_pred.shape[0])
    sd_y = np.std(y)
    for _ in range(n_trees):
        # 1. Which observations the tree sees, and with what weight.
        weight = np.zeros(n)   # weight of each observation in the split criterion and leaf means
        count = np.zeros(n)    # how many in-bag copies (used by the stopping rule)
        if bootstrap:
            for _k in range(n):
                i = np.random.randint(0, n)
                weight[i] += 1.0
                count[i] += 1.0
        elif random_weights:
            for i in range(n):
                weight[i] = np.random.exponential(1.0)
                count[i] = 1.0
        else:
            for i in range(n):
                weight[i] = 1.0
                count[i] = 1.0
        in_bag = np.where(weight > 0)[0]

        # 2. Which features the tree may use (random subspace: a fixed subset per tree).
        allowed = np.ones(p, np.bool_)
        if subspace > 0:
            allowed[:] = False
            allowed[np.random.permutation(p)[:subspace]] = True

        # 3. Which responses the tree sees (randomized outputs: extra noise per tree).
        if output_noise > 0:
            y_tree = y + np.random.normal(0.0, output_noise * sd_y, n)
        else:
            y_tree = y

        total += _grow_tree_and_predict(X, y_tree, weight, count, in_bag, allowed, n_eligible,
                                        k_best, n_combinations, X_pred)
    return total / n_trees


@njit(cache=True)
def _grow_tree_and_predict(X, y, weight, count, in_bag, allowed, n_eligible, k_best,
                           n_combinations, X_pred):
    """Grow one tree on the in-bag observations and return its predictions at X_pred."""
    p = X.shape[1]
    m = in_bag.shape[0]
    max_nodes = 2 * m + 1

    # The tree is stored in flat arrays; node 0 is the root.
    feat1 = np.zeros(max_nodes, np.int64); feat2 = np.zeros(max_nodes, np.int64)
    coef1 = np.zeros(max_nodes); coef2 = np.zeros(max_nodes); cut = np.zeros(max_nodes)
    left = -np.ones(max_nodes, np.int64); right = -np.ones(max_nodes, np.int64)
    value = np.zeros(max_nodes)          # mean response of the node (= prediction if it is a leaf)

    # Observations of a node occupy a contiguous block idx[start:end]; nodes still to be
    # processed are kept on a stack.
    idx = in_bag.copy()
    stack_node = np.zeros(max_nodes, np.int64)
    stack_start = np.zeros(max_nodes, np.int64)
    stack_end = np.zeros(max_nodes, np.int64)
    top = 0
    stack_node[0] = 0; stack_start[0] = 0; stack_end[0] = m
    n_nodes = 1

    allowed_idx = np.where(allowed)[0]
    n_allowed = allowed_idx.shape[0]
    max_cand = max(n_combinations, p)
    cand_f1 = np.zeros(max_cand, np.int64); cand_f2 = np.zeros(max_cand, np.int64)
    cand_a1 = np.zeros(max_cand); cand_a2 = np.zeros(max_cand)
    # used only by the "random split among the k best" method
    store_gain = np.zeros(max_cand * m); store_cand = np.zeros(max_cand * m, np.int64)
    store_cut = np.zeros(max_cand * m)

    while top >= 0:
        node = stack_node[top]; start = stack_start[top]; end = stack_end[top]
        top -= 1

        # Node mean, and stopping rule.
        sum_w = 0.0; sum_wy = 0.0; n_in = 0.0
        for k in range(start, end):
            i = idx[k]
            sum_w += weight[i]; sum_wy += weight[i] * y[i]; n_in += count[i]
        value[node] = sum_wy / sum_w
        if n_in <= NODESIZE:
            continue

        # ---- 1. Candidate split directions -------------------------------------------
        if n_combinations > 0:
            # Forest-RC: random linear combinations of two distinct allowed features
            n_cand = n_combinations
            for c in range(n_cand):
                pair = np.random.choice(allowed_idx, 2, replace=False)
                cand_f1[c] = pair[0]; cand_f2[c] = pair[1]
                cand_a1[c] = np.random.uniform(-1.0, 1.0); cand_a2[c] = np.random.uniform(-1.0, 1.0)
        else:
            # Axis-aligned splits on a random subset of n_eligible features
            # (all allowed features when n_eligible >= p: bagging).
            n_cand = min(n_eligible, n_allowed)
            chosen = np.random.permutation(allowed_idx)[:n_cand]
            for c in range(n_cand):
                cand_f1[c] = chosen[c]; cand_f2[c] = chosen[c]; cand_a1[c] = 1.0; cand_a2[c] = 0.0

        # ---- 2. Best split among the candidates --------------------------------------
        # Reduction in squared error of splitting into L and R is
        #     S_L^2 / W_L + S_R^2 / W_R - S^2 / W   (S = weighted sum of y, W = sum of weights),
        # so maximizing `gain` below is the CART criterion.
        baseline = sum_wy * sum_wy / sum_w
        n_store = 0
        best_gain = 1e-12; best_cand = -1; best_cut = 0.0
        for c in range(n_cand):
            size = end - start
            z = np.empty(size); obs = np.empty(size, np.int64)
            for k in range(size):
                i = idx[start + k]; obs[k] = i
                z[k] = cand_a1[c] * X[i, cand_f1[c]] + cand_a2[c] * X[i, cand_f2[c]]

            # Exhaustive search over cut-points (midpoints between consecutive values).
            order = np.argsort(z)
            w_left = 0.0; s_left = 0.0
            for k in range(size - 1):
                i = obs[order[k]]
                w_left += weight[i]; s_left += weight[i] * y[i]
                if z[order[k]] == z[order[k + 1]]:
                    continue
                w_right = sum_w - w_left; s_right = sum_wy - s_left
                gain = s_left * s_left / w_left + s_right * s_right / w_right - baseline
                t = 0.5 * (z[order[k]] + z[order[k + 1]])
                if k_best > 1:
                    if gain > 1e-12:          # remember every useful split
                        store_gain[n_store] = gain; store_cand[n_store] = c
                        store_cut[n_store] = t; n_store += 1
                elif gain > best_gain:
                    best_gain = gain; best_cand = c; best_cut = t

        if k_best > 1 and n_store > 0:
            # Random split among the k_best best ones.
            ranked = np.argsort(-store_gain[:n_store])
            pick = ranked[np.random.randint(0, min(k_best, n_store))]
            best_cand = store_cand[pick]; best_cut = store_cut[pick]
        if best_cand < 0:
            continue   # no useful split: the node stays a leaf

        # ---- 3. Partition the node's observations in place ---------------------------
        lo_k = start; hi_k = end - 1
        while lo_k <= hi_k:
            i = idx[lo_k]
            zz = cand_a1[best_cand] * X[i, cand_f1[best_cand]] + cand_a2[best_cand] * X[i, cand_f2[best_cand]]
            if zz <= best_cut:
                lo_k += 1
            else:
                idx[lo_k] = idx[hi_k]; idx[hi_k] = i; hi_k -= 1
        if lo_k == start or lo_k == end:
            continue

        feat1[node] = cand_f1[best_cand]; feat2[node] = cand_f2[best_cand]
        coef1[node] = cand_a1[best_cand]; coef2[node] = cand_a2[best_cand]; cut[node] = best_cut
        left[node] = n_nodes; right[node] = n_nodes + 1
        top += 1; stack_node[top] = n_nodes; stack_start[top] = start; stack_end[top] = lo_k
        top += 1; stack_node[top] = n_nodes + 1; stack_start[top] = lo_k; stack_end[top] = end
        n_nodes += 2

    # ---- Predict: send each point down the tree --------------------------------------
    out = np.empty(X_pred.shape[0])
    for r in range(X_pred.shape[0]):
        node = 0
        while left[node] >= 0:
            zz = coef1[node] * X_pred[r, feat1[node]] + coef2[node] * X_pred[r, feat2[node]]
            node = left[node] if zz <= cut[node] else right[node]
        out[r] = value[node]
    return out
