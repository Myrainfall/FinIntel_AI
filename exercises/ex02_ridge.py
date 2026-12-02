"""Exercise RE-02 (docs/learning/re/02_linear_regression_ridge.md). Implement each TODO, then run:
    python exercises/check.py 02
Use numpy only - do not import sklearn here. The point is to write the normal equations yourself.
"""
import numpy as np


def ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge coefficients WITHOUT an intercept: w = (X'X + alpha I)^-1 X'y.

    X has shape (n, p), y shape (n,), alpha > 0. Return w with shape (p,).
    Solve the linear system (np.linalg.solve); do not form the inverse explicitly.
    Must match sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=False).coef_.
    """
    raise NotImplementedError("TODO")


def ridge_with_intercept(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Ridge WITH an unpenalised intercept, by centring: return (intercept, w).

    Centre X and y on their column means, call ridge_closed_form on the centred data,
    then recover the intercept as  b = mean(y) - mean(X) @ w.
    Must match sklearn.linear_model.Ridge(alpha=alpha).intercept_ and .coef_.
    """
    raise NotImplementedError("TODO")


def rmse_log_price(actual_price: np.ndarray, predicted_price: np.ndarray) -> float:
    """RMSE of log price: sqrt(mean((log(predicted) - log(actual))^2)). Inputs are prices in dollars (> 0)."""
    raise NotImplementedError("TODO")
