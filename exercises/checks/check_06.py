"""Checker for exercise 06 (LSTM cell): compares lstm_cell with torch.nn.LSTMCell on 50 random cases."""
import importlib

import numpy as np


def _hint(ex, x, h, c, W_ih, W_hh, b_ih, b_hh, ref_h, ref_c):
    """If the answer is wrong, test common mistakes so the message says what to look at."""
    H = h.shape[1]

    def reorder(a, order):
        blocks = {k: a[j * H:(j + 1) * H] for j, k in enumerate("ifgo")}
        return np.concatenate([blocks[k] for k in order], axis=0)

    for order, name in (("ifog", "order (i, f, o, g): g and o swapped"), ("figo", "order (f, i, g, o): i and f swapped"),
                        ("igfo", "order (i, g, f, o): f and g swapped, as in TensorFlow v1 (i, j, f, o)"),
                        ("iofg", "ONNX order (i, o, f, c)")):
        try:
            # Feed the weights in a different block order: if the learner's code now matches, it reads that order.
            hh, cc = ex.lstm_cell(x, h, c, reorder(W_ih, order), reorder(W_hh, order), reorder(b_ih, order), reorder(b_hh, order))
            if np.allclose(hh, ref_h, atol=1e-5) and np.allclose(cc, ref_c, atol=1e-5):
                return f"your code reads the gate blocks in {name}; PyTorch uses (i, f, g, o)"
        except Exception:
            pass
    return "check the cell equations in section 2.6 (both biases added? tanh on g and on c_new?)"


def check():
    import torch

    ex = importlib.import_module("ex06_lstm_cell")
    rng = np.random.default_rng(6)
    n, ok_h, ok_c, worst, hint = 50, 0, 0, 0.0, None
    for k in range(n):
        B, n_in, H = int(rng.integers(1, 17)), int(rng.integers(1, 9)), int(rng.integers(1, 33))
        scale = 3.0 if k % 10 == 9 else 0.5          # every tenth case has large pre-activations (saturated gates)
        cell = torch.nn.LSTMCell(n_in, H).double()
        W_ih, W_hh = rng.normal(0, scale, (4 * H, n_in)), rng.normal(0, scale, (4 * H, H))
        b_ih, b_hh = rng.normal(0, scale, 4 * H), rng.normal(0, scale, 4 * H)
        with torch.no_grad():                          # copy the same weights into the reference cell
            cell.weight_ih.copy_(torch.from_numpy(W_ih))
            cell.weight_hh.copy_(torch.from_numpy(W_hh))
            cell.bias_ih.copy_(torch.from_numpy(b_ih))
            cell.bias_hh.copy_(torch.from_numpy(b_hh))
        x, h, c = rng.normal(0, 1, (B, n_in)), rng.normal(0, 1, (B, H)), rng.normal(0, 1, (B, H))
        with torch.no_grad():
            ref_h, ref_c = (t.numpy() for t in cell(torch.from_numpy(x), (torch.from_numpy(h), torch.from_numpy(c))))
        got_h, got_c = ex.lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh)
        got_h, got_c = np.asarray(got_h, float), np.asarray(got_c, float)
        if got_h.shape != (B, H) or got_c.shape != (B, H):
            print(f"case {k}: wrong output shape {got_h.shape}, {got_c.shape}; expected {(B, H)}")
            continue
        worst = max(worst, float(np.abs(got_h - ref_h).max()), float(np.abs(got_c - ref_c).max()))
        good_h, good_c = np.allclose(got_h, ref_h, rtol=0, atol=1e-5), np.allclose(got_c, ref_c, rtol=0, atol=1e-5)
        ok_h += good_h
        ok_c += good_c
        if not (good_h and good_c) and hint is None:
            hint = _hint(ex, x, h, c, W_ih, W_hh, b_ih, b_hh, ref_h, ref_c)
    print(f"{'c_new vs torch.nn.LSTMCell':30s} {ok_c}/{n} {'PASS' if ok_c == n else 'FAIL'}")
    print(f"{'h_new vs torch.nn.LSTMCell':30s} {ok_h}/{n} {'PASS' if ok_h == n else 'FAIL'}"
          f"  (max abs difference {worst:.2e}, tolerance 1e-5)")
    if hint:
        print("Hint:", hint)
    return ok_h == n and ok_c == n
