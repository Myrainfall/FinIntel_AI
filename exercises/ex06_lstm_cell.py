"""Exercise RE-06 (docs/learning/re/06_lstm.md). Implement the TODO, then run:
    python exercises/check.py 06
Use numpy only. Do not import torch here - the point is to write the cell equations yourself (section 2.6).
"""
import numpy as np


def lstm_cell(x: np.ndarray, h: np.ndarray, c: np.ndarray, W_ih: np.ndarray, W_hh: np.ndarray,
              b_ih: np.ndarray, b_hh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One step of an LSTM cell, exactly as torch.nn.LSTMCell computes it.

    Shapes (B = batch, n_in = input features, H = hidden size):
        x    (B, n_in)    input at time t
        h    (B, H)       hidden state h_{t-1}
        c    (B, H)       cell state c_{t-1}
        W_ih (4H, n_in)   input-to-hidden weights, the four gate blocks stacked in PyTorch's order (i, f, g, o)
        W_hh (4H, H)      hidden-to-hidden weights, same order
        b_ih (4H,)        input bias, b_hh (4H,) hidden bias (PyTorch keeps two bias vectors; both are added)

    Gate order: rows [0:H] input gate i, [H:2H] forget gate f, [2H:3H] candidate g (tanh), [3H:4H] output gate o.
    Return (h_new, c_new), each of shape (B, H):
        c_new = f * c + i * g
        h_new = o * tanh(c_new)
    Write a numerically stable sigmoid (no overflow warning for large negative pre-activations).
    """
    raise NotImplementedError("TODO")
