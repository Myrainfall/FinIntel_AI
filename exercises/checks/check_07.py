"""Checker for exercise 07 (attention and positional encoding).

(a) scaled_dot_product_attention vs torch.nn.functional.scaled_dot_product_attention (float64), and the attention
    weights: rows sum to 1 and equal softmax(Q K^T / sqrt(d_k)).
(b) positional_encoding vs the buffer of the PositionalEncoding class used by finintel.re.forecast.TSTransformer.
"""
import importlib
import math

import numpy as np


def check():
    import torch
    import torch.nn.functional as F

    from finintel.re import forecast as fc
    ex = importlib.import_module("ex07_attention")
    rng = np.random.default_rng(7)
    ok, n = {}, {}

    # (a) attention, 50 random cases with 0-2 leading dimensions; every fifth case has very large scores
    for key in ("attention_output", "attention_weights_sum_to_1", "attention_weights_vs_softmax"):
        ok[key], n[key] = 0, 50
    worst, unstable_reported = 0.0, False
    for k in range(50):
        lead = tuple(int(v) for v in rng.integers(1, 5, size=k % 3))       # (), (batch,), (batch, heads)
        n_q, n_k, d_k, d_v = (int(v) for v in rng.integers(1, 25, size=4))
        scale = 30.0 if k % 5 == 4 else 1.0
        Q, K = rng.normal(0, scale, lead + (n_q, d_k)), rng.normal(0, scale, lead + (n_k, d_k))
        V = rng.normal(0, 1, lead + (n_k, d_v))
        tQ, tK, tV = (torch.from_numpy(a) for a in (Q, K, V))
        ref = F.scaled_dot_product_attention(tQ, tK, tV).numpy()
        ref_w = torch.softmax(tQ @ tK.transpose(-2, -1) / math.sqrt(d_k), dim=-1).numpy()
        try:
            with np.errstate(over="raise", invalid="raise"):
                out, w = ex.scaled_dot_product_attention(Q, K, V)
        except FloatingPointError as err:
            if not unstable_reported:
                print(f"case {k} (scores of order {scale ** 2:.0f}): {err} - subtract the row maximum before exp")
                unstable_reported = True
            continue
        out, w = np.asarray(out, float), np.asarray(w, float)
        if out.shape != ref.shape or w.shape != ref_w.shape:
            print(f"case {k}: shapes {out.shape}, {w.shape}; expected {ref.shape}, {ref_w.shape}")
            continue
        worst = max(worst, float(np.abs(out - ref).max()))
        ok["attention_output"] += np.allclose(out, ref, rtol=0, atol=1e-5)
        ok["attention_weights_sum_to_1"] += np.allclose(w.sum(-1), 1.0, rtol=0, atol=1e-5) and bool((w >= 0).all())
        ok["attention_weights_vs_softmax"] += np.allclose(w, ref_w, rtol=0, atol=1e-5)

    # (b) positional encoding vs the project's PositionalEncoding buffer (float32). max_len is kept <= 128: the
    # buffer is computed in float32, whose rounding of the angle p * 10000^(-2i/d) grows with p (module RE-07, section 8.5).
    torch_mods = fc._torch_models()
    pe_class = type(torch_mods[3](5, 32, 4, 1, 64, 0.0, 2).pos)            # the PositionalEncoding class itself
    key = "positional_encoding"
    ok[key], n[key] = 0, 30
    worst_pe = 0.0
    for _ in range(30):
        d_model, max_len = 2 * int(rng.integers(1, 33)), int(rng.integers(1, 129))
        ref = pe_class(d_model, max_len=max_len).pe.numpy()
        got = np.asarray(ex.positional_encoding(max_len, d_model), float)
        if got.shape != ref.shape:
            print(f"positional_encoding({max_len}, {d_model}): shape {got.shape}, expected {ref.shape}")
            continue
        worst_pe = max(worst_pe, float(np.abs(got - ref).max()))
        ok[key] += np.allclose(got, ref, rtol=0, atol=1e-5)

    for k, v in ok.items():
        extra = {"attention_output": f"  (max abs difference {worst:.2e}, tolerance 1e-5)",
                 "positional_encoding": f"  (max abs difference {worst_pe:.2e}, tolerance 1e-5)"}.get(k, "")
        print(f"{k:30s} {int(v)}/{n[k]} {'PASS' if v == n[k] else 'FAIL'}{extra}")
    return all(v == n[k] for k, v in ok.items())
