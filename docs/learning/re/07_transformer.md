# Learning module RE-07: Attention and the Transformer encoder, from first principles to a house-price forecaster

Code: `finintel/re/forecast.py` (`PositionalEncoding`, `TSTransformer` in `_torch_models()`, `fit_predict_nn()`)
· Tests: `tests/test_re_forecast.py` · Run: `python -m finintel.re.forecast` (about 33 minutes on CPU; not needed for this module)
· Results: `artifacts/re/forecast_results.json` · Validation: `docs/models/VR_RE-FC-001.md`
· Exercise: `exercises/ex07_attention.py` (check with `python exercises/check.py 07`)
· Prerequisite: module RE-06 (affine layers, backpropagation, Adam, the training loop, the data pipeline).

This is a personal portfolio project, not production work. The data are **REAL** public data: the S&P CoreLogic
Case-Shiller 20-city seasonally adjusted home price indices, the US 10-year Treasury yield and US CPI-U. Every result
number below is quoted from `artifacts/re/forecast_results.json` or `docs/models/VR_RE-FC-001.md`, or read from the
code. Numbers I computed myself (parameter counts, shapes, wavelengths) are marked **(my arithmetic)** or **(my count)**.

## 1. The business problem
Same task as module RE-06: from the last 24 months of a metro's house-price returns and the macro environment,
forecast the change in the log Case-Shiller index over the next 1 and 12 months, for 20 US metros, out of sample,
every month from 2008 to 2025. The Transformer is the second deep-learning challenger.

Why would an asset manager try it? Transformers dominate language modelling and are increasingly used for time
series. Their selling point is that every month in the window can look **directly** at every other month (for
example, the same month a year earlier, or the month a rate cycle turned), instead of passing information step by step
through a recurrent state that may forget it. A data scientist should know precisely what that buys and what it
costs: attention has very weak built-in assumptions about time, so it must learn from data what an AR(2) assumes.
With 20 metros and roughly 30 years of monthly data, there is not much data to learn it from. In this project the
Transformer was the **best model of all in the 2020-2022 pandemic boom and the worst after the 2022 rate shock** at the
12-month horizon (section 7): a textbook case of regime instability that the validation report flags as a High finding.

**Credit-risk vocabulary map.** Attention weights are like a data-driven, observation-specific weighting scheme:
think of a kernel-weighted average of past cases (a nearest-neighbour or Nadaraya-Watson estimator) where the
similarity function is learned. Regime instability is the familiar problem of a PD model calibrated on a benign
cycle and applied through a downturn.

## 2. The mathematical theory

### 2.1 Attention as a soft dictionary lookup
A Python dictionary maps a query to the value whose key matches exactly. **Attention** makes the match soft. Given a
query vector `q`, keys `k_1..k_n` and values `v_1..v_n`:

```
score_j = s(q, k_j)                    similarity of the query with each key
alpha_j = exp(score_j) / sum_l exp(score_l)      softmax: weights >= 0 that sum to 1
output  = sum_j alpha_j v_j            weighted average of the values
```

With a very peaked softmax this is a hard lookup (one `alpha_j` near 1); with flat scores it is a plain average. It is
exactly the form of a Nadaraya-Watson kernel regression, `sum_j K(x, x_j) y_j / sum_l K(x, x_l)`, with
`K = exp(score)`. What is new in a Transformer is that `q`, `k`, `v` are *learned* linear projections of the data, so the
network learns which similarity matters.

### 2.2 Scaled dot-product attention and why `sqrt(d_k)`
Stack n_q queries as rows of Q (n_q x d_k), n_k keys as rows of K (n_k x d_k), values as rows of V (n_k x d_v):

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V          softmax applied to each row
```

`Q K^T` is the n_q x n_k matrix of dot products `q_i . k_j`. Each row of the softmax is a probability vector
(the attention weights of query i); the output row i is the corresponding weighted average of value rows.

**Derivation of the scaling.** Suppose, as at initialisation with standardised inputs, that the components of `q`
and `k` are independent with mean 0 and variance 1. Then

```
q . k = sum_{m=1..d_k} q_m k_m,     E[q_m k_m] = E[q_m] E[k_m] = 0,     Var(q_m k_m) = E[q_m^2] E[k_m^2] - 0 = 1
=> E[q . k] = 0,    Var(q . k) = d_k  (sum of d_k independent terms),    sd(q . k) = sqrt(d_k)
```

So the raw scores grow in spread like `sqrt(d_k)`. Dividing by `sqrt(d_k)` restores unit variance whatever the head
size. Why it matters: the softmax Jacobian is `d alpha / d score = diag(alpha) - alpha alpha^T`. If the scores have a
large spread, the softmax is nearly one-hot (`alpha` close to a unit vector), and then every entry of
`diag(alpha) - alpha alpha^T` is close to 0: gradients through the attention weights **vanish**, and learning which
months to attend to stalls. The scaling keeps the softmax in its responsive range. In this model d_k = 8, so the scores
are divided by sqrt(8) = 2.83 (my arithmetic).

**Numerical stability.** `softmax(s) = softmax(s - max(s))` (the constant cancels), so implementations subtract the
row maximum before `exp`, which avoids overflow when scores are large (exercise part a tests this).

### 2.3 Self-attention and the Q, K, V projections
In **self-attention** the queries, keys and values all come from the same sequence. Let X (T x d_model) hold one
window: row t is the d_model-dimensional representation of month t. With learned matrices
`W_Q, W_K, W_V` (each d_model x d_model here) and biases:

```
Q = X W_Q + b_Q,    K = X W_K + b_K,    V = X W_V + b_V          each T x d_model
```

Month t's query asks "what am I looking for?", each month's key says "what do I contain?", and its value is "what I
pass on if selected". The output for month t is a mixture of all 24 months' values, weighted by how well their keys
match t's query. Every month can attend to every month in the window, including later months of the window: there is
**no causal mask** in this model, which is correct here because the whole window is in the past relative to the
forecast origin.

In PyTorch's `nn.MultiheadAttention` the three matrices are stored stacked as `in_proj_weight` of shape
(3 x 32, 32) = (96, 32) plus `in_proj_bias` (96,), applied as `x @ in_proj_weight.T + in_proj_bias` and split into
Q, K and V; so `W_Q` above is the transpose of the first 32 rows of `in_proj_weight`.

### 2.4 Multi-head attention
One attention pattern per layer is restrictive: a month may need to look at the previous month for momentum and at
the same month last year for a level comparison. **Multi-head attention** splits d_model into h heads of size
`d_k = d_model / h`, runs attention independently in each, concatenates and mixes:

```
head_j = Attention(Q[:, cols_j], K[:, cols_j], V[:, cols_j])         cols_j = the j-th block of d_k columns
MultiHead(X) = Concat(head_1, ..., head_h) W_O + b_O                   W_O: d_model x d_model
```

**In this model:** d_model = 32 and 4 heads, so d_k = d_v = 32 / 4 = 8 (my arithmetic). Per window: Q, K, V are
(24, 32), reshaped to (4 heads, 24, 8); each head's score matrix is (24, 24); each head outputs (24, 8); the
concatenation is (24, 32); `out_proj` (32 x 32 plus bias) mixes the heads. The cost of the score matrices is
quadratic in the window length T (24 x 24 per head), which is trivial here and the main constraint for long sequences.

### 2.5 Positional encoding: attention does not know the order
**Self-attention is permutation-equivariant.** Let P be a T x T permutation matrix and replace X by P X. Then
`Q' = P Q`, `K' = P K`, `V' = P V`, the score matrix becomes `P (Q K^T) P^T`, the row-wise softmax commutes with
permuting rows and columns, so the weights become `P A P^T`, and the output is `P A P^T P V = P (A V)`. Permuting the
input months just permutes the outputs. The feed-forward blocks and layer norms act on each position separately, so
the whole encoder stack is equivariant. Consequence for this model, which reads the last position: if the other 23
months are shuffled, the representation of the last month is **unchanged**. Without positional information the model
sees the history as an unordered set and cannot tell a rising from a falling price path. The LSTM gets order for free
from its recursion; a Transformer needs it added.

**Sinusoidal encoding, as implemented in `PositionalEncoding`.** For position p = 0..max_len-1 and pair index
i = 0..d_model/2-1:

```
div_i      = exp(2i x (-ln 10000 / d_model)) = 10000^(-2i / d_model)
PE[p, 2i]     = sin(p x div_i)
PE[p, 2i + 1] = cos(p x div_i)
```

and the encoding is **added** to the input embedding: `x + PE[:T]`. Each pair of dimensions is a sinusoid of
angular frequency `div_i`, i.e. wavelength `2 pi 10000^(2i/d_model)`, from `2 pi` up to `2 pi 10000^((d-2)/d)`.

**For d_model = 32 (my arithmetic):** the 16 wavelengths are 6.3, 11.2, 19.9, 35.3, 62.8, 111.7, ... up to about
35,333 positions. Only the first three pairs complete a full cycle within the 24-month window; the others vary slowly
and smoothly across it and act as a graded "how long ago" signal. Two useful properties: values lie in [-1, 1], the
same order of magnitude as the standardised, projected inputs; and for each frequency
`[sin(w(p+k)), cos(w(p+k))]` is a rotation of `[sin(wp), cos(wp)]` by angle `wk`, a linear map that does not depend on
p, so relative offsets are easy for linear projections to read. (The original Transformer paper also multiplied the
embeddings by `sqrt(d_model)` before adding PE; this code does not.)

### 2.6 The encoder layer: pre-norm, residual connections, layer norm, feed-forward
**Layer normalisation** normalises each position's vector over its d_model features:
`LN(z) = gamma * (z - mean(z)) / sqrt(var(z) + eps) + beta` (eps = 1e-5, learned gamma and beta of size 32). Unlike
batch normalisation it does not depend on other samples in the batch.

**Residual connections** add a block's input to its output, `z + F(z)`, so each block learns a correction and the
gradient has an identity path through the stack (the same idea as the LSTM's additive cell state, module RE-06 2.7).

**Position-wise feed-forward network:** `FF(z) = W_2 ReLU(W_1 z + b_1) + b_2` with W_1: 32 -> 64 and W_2: 64 -> 32
(`ff` = 64), applied to every month separately.

With `norm_first=True` (**pre-norm**) PyTorch computes, for each layer:

```
z = x + Dropout(MultiHead(LN_1(x)))
y = z + Dropout(FF(LN_2(z)))            FF has its own dropout after the ReLU; attention weights also get dropout
```

The original Transformer was post-norm (`LN(x + F(x))`). Pre-norm keeps an un-normalised identity path from input to
output, which makes training more stable and less dependent on learning-rate warm-up (Xiong et al. 2020); this code
uses no warm-up. One consequence: the output of a pre-norm stack is not normalised at the end. `nn.TransformerEncoder`
is created without its optional final `norm`, so the head reads the raw residual stream.

### 2.7 Using the last position for forecasting
After two encoder layers every month's vector has mixed in information from all 24 months. The head reads only the
**last** position (the origin month), `z[:, -1]`, a 32-dimensional summary analogous to the LSTM's final hidden state,
and maps it linearly to the two forecasts (h = 1 and h = 12). Other choices exist (mean pooling over positions, a
learned summary token); the last position is the natural "as of the origin" summary.

### 2.8 Parameter count of this model (my arithmetic, verified with `sum(p.numel() for p in net.parameters())`)
Configuration from `NN_CFG["transformer"]`: d_model = 32, heads = 4, layers = 2, ff = 64; 5 input features; 2 outputs.

| Component | Computation | Parameters |
|---|---|---|
| Input projection `inp` (5 -> 32) | 5 x 32 + 32 | 192 |
| Attention Q, K, V (`in_proj`) per layer | 3 x (32 x 32 + 32) | 3,168 |
| Attention output (`out_proj`) per layer | 32 x 32 + 32 | 1,056 |
| Feed-forward `linear1` (32 -> 64) per layer | 32 x 64 + 64 | 2,112 |
| Feed-forward `linear2` (64 -> 32) per layer | 64 x 32 + 32 | 2,080 |
| Two layer norms per layer | 2 x (32 + 32) | 128 |
| **One encoder layer** | 3,168 + 1,056 + 2,112 + 2,080 + 128 | **8,544** |
| Two encoder layers | 2 x 8,544 | 17,088 |
| Head (32 -> 2) | 32 x 2 + 2 | 66 |
| **Total trainable** | 192 + 17,088 + 66 | **17,346** |

The number of heads does not change the count (the heads split the same 32 x 32 matrices). The positional encoding is
a buffer of 512 x 32 = 16,384 fixed numbers, not trained. For comparison, the LSTM of module RE-06 has 5,058 parameters
and AR(2) has 3 per metro.

### 2.9 Why Transformers need more data than this problem provides
* **Weak inductive bias.** An AR(2) assumes the next return is a linear function of the last two; an LSTM assumes
  information flows forward in time through a state. Attention assumes almost nothing: order enters only through the
  added sinusoids, and any month may interact with any other. Flexibility must be paid for with data.
* **The data are small.** 20 metros x about 30 years: 8,655 metro-months of returns in total (my count). The training
  sets hold 3,269 (2008 refit) to 7,349 (2025 refit) windows (my count), against 17,346 parameters.
* **Effective sample size is smaller still.** Consecutive windows share 23 of 24 months; 12-month targets overlap;
  the 20 metros move together (the market factor `mkt_lag0` is in the inputs for that reason); and the macro inputs
  are one US history. The validation report says the effective sample size is "far below the 4,259 forecast count"
  (FC-F5). In regime terms the training data contain only a few housing cycles.
* **What attention is good at is not needed here.** Its advantages show on long sequences with long-range, content-
  dependent dependencies. A 24-month window of a smooth, strongly autocorrelated series is short and mostly
  local. Published evidence points the same way: Zeng et al. (2023, "Are Transformers Effective for Time Series
  Forecasting?") found that simple linear models beat several Transformer forecasters on standard benchmarks.

## 3. The algorithm step by step
Steps 1-6 and 9-11 are those of module RE-06 section 3 (panel, `valid_seq`, annual expanding-window refits, training
rows with targets realised before the refit, scaling on training data, seed ensemble, identical evaluation set).
The Transformer-specific forward pass for one window:
1. Project each month's 5 standardised features to 32 dimensions with one shared affine map.
2. Add the positional encoding `PE[0:24]`.
3. Encoder layer 1: layer norm, 4-head self-attention over the 24 months, dropout, add residual; layer norm,
   feed-forward 32 -> 64 -> 32 with ReLU, dropout, add residual.
4. Encoder layer 2: the same with its own weights.
5. Take the vector at the last position (the origin month) and map it linearly to the two scaled forecasts.

Training: AdamW (lr 2e-3, weight decay 1e-4), cosine schedule over 40 epochs, batch 256, MSE on standardised targets,
gradient norm clipped at 1.0, seeds 0, 1, 2 averaged.

## 4. The Python code, line by line (key parts)

### 4.1 Configuration
```python
NN_CFG = {..., "transformer": {"d_model": 32, "heads": 4, "layers": 2, "ff": 64, "epochs": 40, "lr": 2e-3, "dropout": 0.1}}
```
A deliberately small Transformer, fixed before seeing test results. The learning rate is lower than the LSTM's 3e-3.

### 4.2 `PositionalEncoding`
```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]
```
* `pos`: column vector (512, 1) of positions 0..511 (integers).
* `div`: the 16 frequencies `10000^(-2i/32)` for i = 0..15, computed as `exp` of a log for accuracy; shape (16,).
* `pos * div` broadcasts to (512, 16): angle for every position and frequency, in float32.
* `pe[:, 0::2]` (even columns) get the sines, `pe[:, 1::2]` (odd columns) the cosines: shape (512, 32). This only works
  for even d_model (for odd d_model the slices have different widths and the assignment fails).
* `register_buffer`: `pe` belongs to the module's state (saved with it, moved with `.to(device)`) but is not a
  parameter, so the optimiser never changes it.
* `forward`: `x` is (batch, time, d_model); `self.pe[:24]` is (24, 32) and broadcasts over the batch.

### 4.3 `TSTransformer`
```python
class TSTransformer(nn.Module):
    def __init__(self, n_in, d_model, heads, layers, ff, dropout, n_out):
        super().__init__()
        self.inp = nn.Linear(n_in, d_model)
        self.pos = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, n_out)
```
* `self.inp`: the input "embedding". For language it is a lookup table; for real-valued features it is an affine map
  applied to every month: (batch, 24, 5) -> (batch, 24, 32).
* `nn.TransformerEncoderLayer(32, 4, 64, 0.1, batch_first=True, norm_first=True)`: positional arguments are d_model,
  nhead, dim_feedforward and dropout. The default activation is ReLU. `batch_first=True` matches the (batch, time,
  feature) layout; `norm_first=True` selects pre-norm (section 2.6). The dropout of 0.1 is applied to the attention
  weights, after the ReLU in the feed-forward block, and on both residual branches.
* `nn.TransformerEncoder(enc, 2)` makes 2 independent deep copies of the layer (separate weights) and stacks them.
  No final `norm` is passed. PyTorch may print a warning that the nested-tensor fast path is disabled because
  `norm_first=True`; it is harmless.
* `self.head`: 32 -> 2, one output per horizon.

```python
    def forward(self, x):
        z = self.enc(self.pos(self.inp(x)))  # self-attention over the 24-month window
        return self.head(z[:, -1])            # representation of the most recent month -> forecasts
```
Read inside out: project, add positions, encode, take the last month, map to forecasts. No `mask` and no
`src_key_padding_mask` are passed: every month may attend to every month, and all windows are complete (padding is
never needed because incomplete windows were removed by `valid_seq`).

### 4.4 Training: `fit_predict_nn("transformer", ...)`
The loop is the one explained line by line in module RE-06 section 4.3; only the network differs:
```python
    else:
        net = TSTransformer(Xtr.shape[-1], cfg["d_model"], cfg["heads"], cfg["layers"], cfg["ff"], cfg["dropout"], Ytr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
```
Points that matter more for a Transformer: input and target standardisation on the training window only (the
projected inputs and the [-1, 1] positional encoding then live on comparable scales); `net.train()` / `net.eval()`
switch the three dropout sites on and off; `clip_grad_norm_(..., 1.0)` limits the update size, which partly replaces the
learning-rate warm-up that Transformers usually get. The cosine schedule takes the rate from 2e-3 to about 3.1e-6
in the last epoch (my arithmetic).

## 5. Input data and expected output

**Data:** as module RE-06 section 5 (20 metros, monthly 1990-2026, five sequence features, real public data).

**Tensor shapes through the network (my reading of the code; B = batch, at most 256 in training):**

| Step | Shape | Notes |
|---|---|---|
| input window `x` | (B, 24, 5) | standardised `r_lag0, mkt_lag0, ust10y, dust12, cpi_yoy` |
| `self.inp(x)` | (B, 24, 32) | shared affine map per month |
| `+ self.pe[:24]` | (B, 24, 32) | buffer (512, 32) sliced to (24, 32) |
| Q, K, V in a layer | (B, 24, 32) each, viewed as (B, 4, 24, 8) | 4 heads, d_k = 8 |
| scores and attention weights | (B, 4, 24, 24) | each row sums to 1 |
| per-head output, concatenated | (B, 4, 24, 8) -> (B, 24, 32) | then `out_proj` |
| feed-forward hidden | (B, 24, 64) | ReLU |
| encoder output `z` | (B, 24, 32) | after 2 layers |
| `z[:, -1]` | (B, 32) | the origin month |
| output | (B, 2) | scaled forecasts for h = 1, 12 |

Training sets: (3,269, 24, 5) at the 2008 refit to (7,349, 24, 5) at the 2025 refit; test sets (240, 24, 5) per
year, 200 in 2025 (my counts; see module RE-06 section 5).

**Expected output** (`artifacts/re/forecast_results.json`):

| Model | 1m RMSE % | 1m skill vs RW | 1m direction | 12m RMSE % | 12m skill vs RW | 12m DM p vs RW |
|---|---|---|---|---|---|---|
| Random walk | 1.016 | 0.000 | - | 9.331 | 0.000 | - |
| AR(2) | 0.517 | 0.491 | 0.856 | 7.327 | 0.215 | 0.026 |
| Damped-trend ETS | 0.520 | 0.489 | 0.854 | 7.409 | 0.206 | 0.069 |
| LightGBM | 0.518 | 0.491 | 0.865 | 8.552 | 0.084 | 0.421 |
| LSTM | 0.641 | 0.369 | 0.851 | 8.926 | 0.043 | 0.700 |
| **Transformer** | **0.540** | **0.468** | **0.862** | **8.945** | **0.041** | **0.852** |

n = 4,280 (1 month) and 4,259 (12 months).

## 6. How to train
* Fixed configuration (section 4.1), no tuning on the test period, three seeds averaged, annual expanding-window refits.
  The full experiment, all models, took 1,991.7 seconds (`runtime_seconds`).
* Scale inputs and targets on the training window only (module RE-06 section 4.3).
* No warm-up is used; pre-norm, gradient clipping, a moderate learning rate and AdamW make that workable. If you
  enlarge the model, add a linear warm-up over the first few hundred steps and watch the gradient norm.
* No early stopping: the cosine schedule ends near zero. With so few independent observations, a validation year
  would be a noisy selection criterion.
* Keep the model small relative to the data (section 2.8-2.9): 17,346 parameters is already large for this problem.
* To inspect what the model attends to, call a layer's `self_attn(xn, xn, xn, need_weights=True, average_attn_weights=False)`
  on layer-normalised inputs and plot the (4, 24, 24) weights for a few windows.

## 7. How to evaluate
Same metrics as module RE-06 section 7: RMSE, MAE, skill versus the random walk, direction accuracy, Diebold-Mariano
tests on cross-sectional average errors per date with Newey-West variance, RMSE by regime.

**Overall (from `forecast_results.json`):**
* **1 month:** RMSE 0.540% (skill 0.468, DM statistic -9.19, p reported as 0.0), direction accuracy 0.862, second only
  to LightGBM's 0.865. Clearly better than the LSTM (0.641%) but not better than AR(2) (0.517%), LightGBM (0.518%) or
  ETS (0.520%).
* **12 months: no significant skill.** RMSE 8.945% versus 9.331% for the random walk (skill 0.041), DM statistic
  -0.186, p = 0.85, the weakest evidence of any model; it beats the random walk in 65% of metros (VR table) versus
  95% for AR(2).

**Regime instability (12-month RMSE %, `by_period`):**

| Period | n | Random walk | AR(2) | ETS | LightGBM | LSTM | Transformer | Transformer rank (of 7) |
|---|---|---|---|---|---|---|---|---|
| 2008-2011 crash | 960 | 10.68 | 10.75 | 10.14 | 13.79 | 14.05 | 11.81 | 4 |
| 2012-2019 recovery | 1920 | 7.62 | 4.15 | 4.66 | 5.60 | 6.51 | 6.28 | 5 |
| 2020-2022 pandemic boom | 600 | 15.06 | 10.77 | 11.14 | 7.97 | 8.20 | **5.91** | **1 (best)** |
| 2022-2025 rate shock | 779 | 4.18 | 4.38 | 4.94 | 6.26 | 6.00 | **11.89** | **7 (worst)** |

(Drift, not shown: 12.90, 5.74, 13.26, 6.01. Ranks are my reading of the table.) In the boom the Transformer's error
is 39% of the random walk's; after the rate shock it is 2.8 times the random walk's (my arithmetic: 5.91 / 15.06 and
11.89 / 4.18). At one month the swing is much smaller: 0.467% in the boom (best of all models) and 0.415% in the rate
shock (worst of the five estimated models, but close to AR(2)'s 0.396%).

**Interpretation.** The validation report's reading (FC-F2): "it extrapolates momentum through turning points". The
average over 2008-2025 hides this: a model can look acceptable on average and be the best and the worst model in
adjacent regimes. Possible contributing causes (my hypotheses, not tested in the project):
* Because training targets must be realised before the refit, the refits that forecast 2022-2023 have their most
  recent training examples in the boom, where strong momentum continued.
* The sample has only one comparable 12-month rise in the 10-year yield before 2022: `dust12` peaks at 2.41 percentage
  points in October 1994 against 2.40 in October 2022 (my check of the data), and 1994 did not end a house-price boom.
  The data contain no example of a rate shock turning a boom, so no model can learn that response; a flexible model
  that learned "momentum persists" is hurt most.

## 8. How to debug

### 8.1 NaN losses and all-NaN predictions (a real bug in this project)
Exactly as in module RE-06 section 8.1: before the `valid_seq` mask, some training windows contained NaN (undefined
12-month yield changes at the start of the sample, late-starting metros), so the scaler means became NaN and/or a
NaN loss propagated through `backward()`, the clipping and AdamW into every weight, and **all** Transformer and LSTM
predictions came out NaN. Fix: the mask; guards: `np.isfinite` asserts before training and a finite-loss check in the
loop. Transformer-specific source of NaN: a row of attention scores that is entirely masked (all `-inf`) gives
`softmax = 0/0 = NaN`. This model uses no mask, but if you add a padding mask, never mask a whole row.

### 8.2 Exploding gradients and unstable training
Transformers are sensitive to the learning rate early in training. Symptoms: loss spikes, attention weights that
become one-hot within a few steps (entropy near 0), large gradient norms. Log the value returned by
`clip_grad_norm_`; lower the learning rate; add warm-up; keep pre-norm. Post-norm stacks without warm-up are the
classic way to get divergence.

### 8.3 Attention collapse or uniform attention
If every query puts almost all weight on one month (often the last), or the weights are uniform (1/24 each), the
attention is not discriminating. Check the score scale (forgotten `1/sqrt(d_k)` makes the softmax too peaked;
section 2.2), check that inputs are standardised, and check the positional encoding is actually added.

### 8.4 Forgetting to scale
As in module RE-06 8.4. Additionally: the positional encoding has fixed magnitude in [-1, 1]; if the projected inputs
are much larger (unscaled yields in percent), the position signal is drowned; if they are much smaller, the model
sees mostly position. Standardised inputs keep both visible.

### 8.5 Positional-encoding mistakes
* Swapped sine and cosine columns, or `10000^(i/d)` instead of `10000^(2i/d)`: the model still trains (the encoding
  is fixed and any distinct pattern carries order) but you will not reproduce published or project results; the
  exercise checker catches it.
* Odd `d_model` breaks the implementation (section 4.2).
* Precision: the buffer is float32 and the angle `p x div` loses absolute precision as p grows. Comparing the buffer
  with a float64 computation, the largest difference was 1.6e-5 at max_len 512, d_model 32, and at most 7.3e-6
  for max_len up to 128 and even d_model up to 64 (my measurement). This is why the exercise checker uses max_len <= 128 with tolerance 1e-5. It is
  irrelevant for training (only positions 0-23 are used) but a reminder that "equal" for floats needs a tolerance
  that reflects the precision.
* Forgetting the encoding altogether: the model becomes order-blind (section 2.5); training still runs and the
  loss still falls, which makes this bug easy to miss. A unit test: shuffle months 0-22 of a window; the output must
  change.

### 8.6 Leakage across the time split
Same controls as module RE-06 section 8.5 (target realised before the refit date, features dated at or before the
origin, scalers on training data, per-metro windows, no tuning on test). One Transformer-specific point: a causal mask
is not needed because the whole window is in the past; if you ever let the encoder see months *after* the origin
(for example by building windows centred on the origin), attention will use them, and the test error will be
spectacular and meaningless.

### 8.7 Seed variance
As in module RE-06 section 8.6: three seeds are averaged; per-seed results are not stored, so the seed spread is not
reported. Transformers on small data are typically more seed-sensitive than AR models; measure the spread for one
refit year before attaching any meaning to the Transformer-LSTM ranking.

## 9. How to validate
The independent review is `docs/models/VR_RE-FC-001.md` (validator independence is simulated, FC-F6). Its
recommendation: *"Approve AR(2) / damped ETS as the baseline forecast for scenario inputs with interval bands to be
added; LightGBM, LSTM and Transformer as challengers only (no use) until they beat AR(2) out of sample across regimes."*

Findings relevant to the Transformer:
* **FC-F1 (High): Deep learning adds no reliable 12-month skill.** DM p = 0.85 versus the random walk.
* **FC-F2 (High): Regime instability of the Transformer.** "12-month RMSE 5.9% in the pandemic boom (best of all
  models) but 11.9% in the rate-shock period (random walk 4.2%): it extrapolates momentum through turning points."
* **FC-F3 (Medium):** point forecasts only; no intervals.
* **FC-F4 (Medium):** the two-month publication lag is not simulated.
* **FC-F5 (Low):** small cross-section, overlapping targets, effective sample size far below the forecast count.

What a validator should take from this:
* *Average metrics are not enough.* A regime table is mandatory for any forecaster used in scenarios. The VR's
  monitoring rule triggers a review "if ... a challenger's regime error exceeds 1.5x the random walk"; the
  Transformer's rate-shock error is 2.8 times the random walk's (my arithmetic), so it would have triggered.
* *Benchmark against simple models on the identical evaluation set,* with dependence-robust tests.
* *Conceptual soundness:* the architecture's strengths (long-range, content-based dependence on long sequences) do not
  match the problem (short window, smooth autocorrelated series, few regimes).
* *Explainability:* attention weights show where the model looked, not why it predicted; they are not a substitute for
  sensitivity analysis (for example, shocking `ust10y` and `dust12` and checking the sign and size of the response).

## 10. Explaining it to a PhD-level colleague
"The Transformer encoder replaces recurrence with scaled dot-product self-attention, `softmax(Q K^T / sqrt(d_k)) V`, a
kernel smoother over the 24 months of the window with a learned bilinear similarity; the `sqrt(d_k)` keeps the score
variance at one under unit-variance, independent components, so the softmax Jacobian does not degenerate. Because
self-attention is permutation-equivariant, order enters only through additive sinusoidal encodings. Ours is a pre-norm,
two-layer, 4-head encoder with d_model 32 and a 64-unit ReLU feed-forward: 17,346 parameters, read out linearly from
the origin month's representation to direct one- and twelve-month forecasts, trained like the LSTM on a few thousand
heavily overlapping windows from 20 co-moving metros. Out of sample its one-month accuracy is respectable but below
AR(2), its twelve-month gain over the random walk is insignificant (DM p = 0.85), and its regime profile is
unstable: best of seven models in the 2020-2022 boom at 5.9% RMSE, worst after the 2022 rate shock at 11.9% against
4.2% for the random walk. With a weak inductive bias and effectively a handful of housing cycles to learn from, it
learns momentum and extrapolates it through the turning point. It remains a challenger only."

## 11. Hands-on exercise (do this yourself)
Open `exercises/ex07_attention.py` and implement, in numpy and **without looking at PyTorch's or the project's code**:
1. `scaled_dot_product_attention(Q, K, V)` returning `(output, weights)`. It must handle any leading batch/head
   dimensions (use `np.swapaxes(K, -1, -2)`, not `K.T`) and be numerically stable (subtract the row maximum).
2. `positional_encoding(max_len, d_model)` returning the (max_len, d_model) sinusoidal table of section 2.5.

Then run `python exercises/check.py 07`. It compares (1) with `torch.nn.functional.scaled_dot_product_attention` in
float64 on 50 random cases with 0-2 leading dimensions (every fifth case with scores in the hundreds, so a naive
softmax overflows), checks that the weights are non-negative, sum to 1 and equal the softmax of the scaled scores;
and compares (2) with the buffer of the project's `PositionalEncoding` class on 30 random (max_len <= 128,
even d_model <= 64) cases. Tolerance 1e-5 throughout.

Stretch:
* Add an optional boolean `mask` (True = may attend) and verify against `F.scaled_dot_product_attention(..., attn_mask=mask)`;
  then mask a whole row and explain the NaN (section 8.1).
* Write `multi_head_attention(X, in_proj_weight, in_proj_bias, out_proj_weight, out_proj_bias, heads)` and match
  `nn.MultiheadAttention(32, 4, batch_first=True)` in eval mode after copying its weights.
* Verify permutation equivariance numerically: with your attention function and random projections, check that
  permuting the rows of X permutes the output rows; then add `positional_encoding` and show that it no longer does.
* Empirically check the `sqrt(d_k)` argument: for d_k in (8, 64, 512) draw random unit-variance q, k and compare the
  standard deviation of `q . k` with `sqrt(d_k)` and the entropy of the softmax with and without scaling.
* Recompute the parameter count of section 2.8 for d_model 64, 8 heads, 3 layers, ff 128, then confirm with
  `sum(p.numel() for p in net.parameters())`.
