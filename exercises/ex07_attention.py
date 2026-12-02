"""Exercise RE-07 (docs/learning/re/07_transformer.md). Implement each TODO, then run:
    python exercises/check.py 07
Use numpy only. Do not import torch or finintel.re.forecast here - the point is to write the formulas yourself.
"""
import numpy as np


# (a) ------------------------------------------------------------------------------- scaled dot-product attention
def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """softmax(Q K^T / sqrt(d_k)) V, no mask, no dropout (section 2.2).

    Shapes: Q (..., n_q, d_k), K (..., n_k, d_k), V (..., n_k, d_v); the leading dimensions "..." (for example
    batch and heads) are the same for all three and must be handled by broadcasting (use np.matmul / @ and
    np.swapaxes, not .T, which reverses ALL axes).
    Return (output, weights): output (..., n_q, d_v); weights (..., n_q, n_k), each row a probability vector.
    The softmax must be numerically stable: some test cases have scores in the thousands.
    """
    raise NotImplementedError("TODO")


# (b) ------------------------------------------------------------------------------- sinusoidal positional encoding
def positional_encoding(max_len: int, d_model: int) -> np.ndarray:
    """The (max_len, d_model) sinusoidal table of section 2.5 (d_model is even):
        PE[p, 2i]     = sin(p / 10000^(2i / d_model))
        PE[p, 2i + 1] = cos(p / 10000^(2i / d_model))      for p = 0..max_len-1, i = 0..d_model/2-1
    """
    raise NotImplementedError("TODO")
