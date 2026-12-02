"""Exercise RE-04 (docs/learning/re/04_gradient_boosting.md). Implement each TODO, then run:
    python exercises/check.py 04
Do not import finintel.re.boosting here - the point is to write the algorithm yourself.
You may (and for part b must) use sklearn.tree.DecisionTreeRegressor as the weak learner.
"""
import numpy as np


# (a) ------------------------------------------------------------------------------------------------ pseudo-residuals
def negative_gradient(loss: str, y: np.ndarray, f: np.ndarray, delta: float) -> np.ndarray:
    """Negative gradient -dL(y, F)/dF evaluated at F = f, element-wise (the pseudo-residuals of section 2.3).

    loss = "squared"  L = (y - F)^2 / 2
           "absolute" L = |y - F|                        (use sign(0) = 0)
           "huber"    L = (y - F)^2 / 2 if |y - F| <= delta, else delta * (|y - F| - delta / 2)
    Any other value of loss: raise ValueError.
    """
    raise NotImplementedError("TODO")


# (b) ------------------------------------------------------------------------------- gradient boosting, squared loss
class MiniGBM:
    """Least-squares gradient boosting with DecisionTreeRegressor weak learners.

    Must reproduce sklearn GradientBoostingRegressor(n_estimators, learning_rate, max_depth, random_state=0) with its
    default squared-error loss to < 1e-8 on continuous data, on the training rows AND on new rows. Hints: start from
    the constant that minimises squared loss; fit each tree to the current residuals with criterion="squared_error";
    the leaf mean of the residuals is already the optimal leaf value for squared loss; shrink every tree by
    learning_rate. Matching on NEW rows needs one more detail - read section 4.2 of the module (tie-breaking).
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MiniGBM":
        raise NotImplementedError("TODO")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO")


# (c) --------------------------------------------------------------------------------------- XGBoost's closed forms
def xgb_leaf_weight(g: np.ndarray, h: np.ndarray, lam: float) -> float:
    """Optimal leaf weight w* for the rows in one leaf, given their per-row gradients g and hessians h and the
    L2 penalty lambda (section 2.8)."""
    raise NotImplementedError("TODO")


def xgb_split_gain(GL: float, HL: float, GR: float, HR: float, lam: float, gamma: float) -> float:
    """Reduction in the regularised objective from splitting a node into left (GL, HL) and right (GR, HR) children,
    net of the complexity cost gamma (section 2.8). G = sum of gradients, H = sum of hessians in each child."""
    raise NotImplementedError("TODO")
