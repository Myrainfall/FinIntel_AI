"""Exercise RE-03 (docs/learning/re/03_trees_random_forest.md). Implement each TODO, then run:
    python exercises/check.py 03
Use numpy only - do not import sklearn here. The point is to write the split search yourself.
"""
import numpy as np


def best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """Best single split of a regression stump by exhaustive search. Return (feature, threshold, sse).

    For every feature j and every threshold t lying strictly between two consecutive DISTINCT sorted values of
    X[:, j], send rows with X[:, j] <= t left and the rest right; each side predicts its own mean.
    Choose the (j, t) that minimises SSE = sum_left (y - mean_left)^2 + sum_right (y - mean_right)^2
    and return that minimum SSE. Use the midpoint between the two values as t (any t in the gap is accepted).
    Hint: after sorting by X[:, j], prefix sums of y and y^2 give every candidate SSE in O(n):
          SSE_side = sum(y^2) - (sum(y))^2 / n_side.
    Must agree with sklearn DecisionTreeRegressor(max_depth=1).
    """
    raise NotImplementedError("TODO")


def bootstrap_sample(n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one bootstrap sample: n integer draws WITH replacement from 0..n-1, using rng.

    Rows never drawn are the out-of-bag (OOB) rows for that tree; their expected share is (1 - 1/n)^n -> e^-1.
    """
    raise NotImplementedError("TODO")
