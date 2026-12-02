# Learning module RE-06: Neural networks, backpropagation and the LSTM, from first principles to a house-price forecaster

Code: `finintel/re/forecast.py` (`_torch_models()`, `fit_predict_nn()`, `sequences()`, `run()`) · Tests: `tests/test_re_forecast.py`
· Run: `python -m finintel.re.forecast` (about 33 minutes on CPU; do not run it just to read this module)
· Results: `artifacts/re/forecast_results.json` · Validation: `docs/models/VR_RE-FC-001.md`
· Exercise: `exercises/ex06_lstm_cell.py` (check with `python exercises/check.py 06`)

This is a personal portfolio project, not production work. The data are **REAL** public data: the S&P CoreLogic
Case-Shiller 20-city seasonally adjusted home price indices, the US 10-year Treasury yield and US CPI-U (mirrors of
FRED/H.15 and BLS; see `finintel/re/data.py`). Every result number below is quoted from
`artifacts/re/forecast_results.json` or `docs/models/VR_RE-FC-001.md`, or read from the code. Numbers I computed
myself (parameter counts, training-set sizes, worked examples) are marked **(my arithmetic)** or **(my count)**.
RMSE values are rounded to 3 decimals; the JSON holds full precision.

## 1. The business problem
An asset manager with residential exposure (single-family rental portfolios, residential mortgage credit, homebuilder
equity, housing-linked scenarios for a multi-asset book) needs a view on where house prices go next: next month for
marks and monitoring, next year for underwriting and scenario inputs. The project asks a narrow, testable question:

> Given the last 24 months of a metro's house-price returns and the macro environment, forecast the change in the
> log Case-Shiller index over the next 1 and 12 months, for 20 US metros, out of sample, every month from 2008 to 2025.

Target: `y_h(c, t) = log I(c, t+h) - log I(c, t)`, h in {1, 12}. A log change of 0.05 is about +5.1% in price.

Job descriptions in asset-management data science now name LSTM and Transformer models for real estate forecasting.
The honest version of that skill is not "I can fit an LSTM" but "I can fit one correctly, benchmark it against the
models it must beat, and say when it should not be used". In this project the answer was: the LSTM does **not**
earn its place (section 7). This module teaches the method so that you can defend that conclusion.

**Credit-risk vocabulary map.** An LSTM is a non-linear state-space model: the hidden state plays the role of a
latent factor that is filtered forward in time, like the state of a Kalman filter or of a behavioural score updated
monthly from transaction data. Training by gradient descent on MSE is non-linear least squares; the loss on a held-out
period plays the role of out-of-time validation; seeds are a source of model variance you would document like
sampling variance in a challenger model.

## 2. The mathematical theory

### 2.1 A neural network is a composition of affine maps and non-linearities
An **affine layer** maps a vector `x` in R^n to `z = W x + b`, with weight matrix `W` (m x n) and bias `b` (m).
Linear regression is one affine layer with m = 1. Logistic regression is one affine layer followed by the sigmoid
`sigma(z) = 1 / (1 + e^-z)`. A **multi-layer network** alternates affine maps and element-wise non-linear
**activations** `phi`:

```
a_0 = x,   z_l = W_l a_{l-1} + b_l,   a_l = phi(z_l)   (l = 1..L-1),   y_hat = W_L a_{L-1} + b_L
```

Without `phi` the whole network collapses to one affine map (a product of matrices is a matrix), so the activations
are what make it non-linear. The ones you need here:

| Activation | Formula | Range | Derivative | Used in this project |
|---|---|---|---|---|
| sigmoid | `1/(1+e^-z)` | (0, 1) | `sigma(z)(1 - sigma(z))`, at most 1/4 | LSTM gates |
| tanh | `(e^z - e^-z)/(e^z + e^-z)` | (-1, 1) | `1 - tanh(z)^2`, at most 1 | LSTM candidate and output |
| ReLU | `max(0, z)` | [0, inf) | 0 or 1 | Transformer feed-forward (module RE-07) |

Both bounded activations **saturate**: for large `abs(z)` the derivative is close to 0. Remember this; it is the root
of section 2.4.

**Loss.** For regression with outputs `y_hat_j` and targets `y_j`, the mean squared error is
`L = (1/N) sum_j (y_hat_j - y_j)^2` (`nn.MSELoss()` averages over every element, here over the batch and the two
horizons). Minimising MSE is maximum likelihood under Gaussian errors with constant variance, the same justification
as OLS. Unlike OLS there is no closed form: the loss is non-convex in the weights, so it is minimised iteratively.

### 2.2 Backpropagation = the chain rule applied in reverse order
Write the network as a **computational graph**: each node computes a simple function of its parents. The chain rule
says that the derivative of the loss with respect to any node is the sum, over the node's children, of
(derivative of the loss w.r.t. the child) x (local derivative of the child w.r.t. the node). Computing these
**adjoints** from the loss backwards visits every edge once, so the full gradient costs about the same as one or two
forward passes, whatever the number of parameters. That is backpropagation (reverse-mode automatic differentiation).

For the layered network above, with `delta_l = dL/dz_l`:

```
delta_L = dL/dy_hat
delta_l = (W_{l+1}^T delta_{l+1}) * phi'(z_l)        (* = element-wise)
dL/dW_l = delta_l a_{l-1}^T,    dL/db_l = delta_l
```

**Worked 2-layer example (my arithmetic, checked with `torch.autograd`).** One input x = 1, target y = 1,
`z1 = w1 x + b1`, `a = tanh(z1)`, `z2 = w2 a + b2`, `L = (z2 - y)^2`, with w1 = 0.5, b1 = 0, w2 = 2, b2 = 0.

Forward pass:

| Node | Value |
|---|---|
| z1 = 0.5 x 1 + 0 | 0.5 |
| a = tanh(0.5) | 0.462117 |
| z2 = 2 x 0.462117 + 0 | 0.924234 |
| L = (0.924234 - 1)^2 | 0.005740 |

Backward pass (each line = upstream adjoint x local derivative):

| Adjoint | Computation | Value |
|---|---|---|
| dL/dz2 | 2 (z2 - y) | -0.151531 |
| dL/dw2 | dL/dz2 x a | -0.070025 |
| dL/db2 | dL/dz2 x 1 | -0.151531 |
| dL/da | dL/dz2 x w2 | -0.303063 |
| dL/dz1 | dL/da x (1 - a^2) = -0.303063 x 0.786448 | -0.238343 |
| dL/dw1 | dL/dz1 x x | -0.238343 |
| dL/db1 | dL/dz1 x 1 | -0.238343 |

All gradients are negative, so gradient descent increases every weight, pushing z2 up towards the target. Note the
factor `1 - a^2 = 0.786` on the way through the tanh: every bounded activation multiplies the gradient by a number at
most 1. Stack many of them and the gradient shrinks.

### 2.3 Gradient descent, Adam and AdamW
Plain (stochastic) gradient descent updates `theta <- theta - eta g` with the gradient `g` estimated on a mini-batch
(here 256 windows). **Adam** keeps exponential moving averages of the gradient and of its square:

```
m_t = beta1 m_{t-1} + (1 - beta1) g_t            v_t = beta2 v_{t-1} + (1 - beta2) g_t^2
m_hat = m_t / (1 - beta1^t)                       v_hat = v_t / (1 - beta2^t)        (bias corrections)
theta_t = theta_{t-1} - eta m_hat / (sqrt(v_hat) + eps)
```

PyTorch defaults (used here): beta1 = 0.9, beta2 = 0.999, eps = 1e-8. The division by `sqrt(v_hat)` gives every
parameter its own step size of order `eta`, whatever the scale of its gradient: a diagonal, crude second-order
correction. **AdamW** adds *decoupled* weight decay, `theta <- theta - eta lambda theta`, applied directly to the weights
rather than through the gradient (with Adam the two are not equivalent, because the gradient is rescaled per
parameter). The code uses `weight_decay=1e-4`: a light ridge-style shrinkage.

**Cosine annealing** lowers the learning rate from `eta_0` to 0 over T epochs: `eta_t = eta_0 (1 + cos(pi t / T)) / 2`.
With T = 40 and `eta_0 = 3e-3` the rate is 3e-3 at epoch 0, 1.5e-3 at epoch 20 and 4.6e-6 in the last epoch
(my arithmetic). Large early steps explore; small late steps settle into a minimum, which is why the last epochs
change the fit very little.

### 2.4 Recurrent networks and backpropagation through time
A time series window `x_1, ..., x_T` (here T = 24 months, each `x_t` a vector of 5 features) needs a model that
reads in order and keeps a memory. A simple (Elman) **recurrent neural network** uses the same weights at every step:

```
h_t = tanh(W h_{t-1} + U x_t + b),   h_0 = 0,      y_hat = V h_T + c
```

Note the analogy: an AR model is `h_t = A h_{t-1} + B x_t` with a linear state; the RNN is a non-linear state-space
model whose transition is learned.

**Backpropagation through time (BPTT)** unrolls the recursion into a 24-layer graph with shared weights and applies
section 2.2. The gradient of the loss w.r.t. an early hidden state contains the product of step Jacobians

```
dh_T/dh_k = prod_{t=k+1..T} dh_t/dh_{t-1},      dh_t/dh_{t-1} = diag(1 - h_t^2) W
```

and the gradient w.r.t. the shared `W` is the sum over time of the contributions flowing back through these products.

**Vanishing and exploding gradients.** Take norms: `||dh_T/dh_k|| <= prod_t ||diag(1 - h_t^2)|| ||W|| <= (gamma ||W||)^(T-k)`,
with `gamma <= 1` the largest tanh derivative along the path. If `gamma ||W|| < 1` the product decays geometrically:
with a per-step factor of 0.8, the signal from month 1 of the window reaching month 24 is scaled by 0.8^23 = 0.0059
(my arithmetic). The network then cannot learn that something 2 years ago matters; it **forgets** because the gradient
that would teach it to remember is numerically zero. Saturation makes it worse: the harder the tanh units are driven,
the smaller `1 - h_t^2`. If instead the largest singular value of W is above 1 and the units are not saturated, the
product can **explode** and a single update can throw the weights far away.

**Gradient clipping** is the standard guard against explosion. `nn.utils.clip_grad_norm_(net.parameters(), 1.0)`
computes the global norm `||g||_2` over all parameters and, if it exceeds 1.0, rescales every gradient by
`1.0 / ||g||_2`. The direction is kept; only the step length is capped. Clipping does nothing for vanishing
gradients; that needs a different architecture.

### 2.5 The LSTM cell
The **Long Short-Term Memory** cell (Hochreiter and Schmidhuber 1997; forget gate added by Gers, Schmidhuber and
Cummins 2000) solves the vanishing-gradient problem by carrying a second state, the **cell state** `c_t`, along a path
that is updated *additively* and controlled by multiplicative gates.

### 2.6 The LSTM equations (PyTorch's form and gate order)
With input `x_t` (n_in), previous hidden state `h_{t-1}` (H) and cell state `c_{t-1}` (H):

```
i_t = sigma(W_ii x_t + b_ii + W_hi h_{t-1} + b_hi)      input gate        how much new information to write
f_t = sigma(W_if x_t + b_if + W_hf h_{t-1} + b_hf)      forget gate       how much of the old cell state to keep
g_t = tanh (W_ig x_t + b_ig + W_hg h_{t-1} + b_hg)      candidate cell    the new information itself, in (-1, 1)
o_t = sigma(W_io x_t + b_io + W_ho h_{t-1} + b_ho)      output gate       how much of the memory to expose
c_t = f_t * c_{t-1} + i_t * g_t                          cell state        (* = element-wise)
h_t = o_t * tanh(c_t)                                    hidden state
```

PyTorch stores the four input matrices stacked as one `weight_ih` of shape (4H, n_in) in the order **(i, f, g, o)**,
likewise `weight_hh` (4H, H), and keeps two bias vectors `bias_ih`, `bias_hh` (4H each) that are simply added
(mathematically one bias; the duplication is for compatibility with cuDNN). Keras uses the same order, written
(i, f, c, o) with c the candidate, but ONNX stores (i, o, f, c) and the older TensorFlow v1 cells (i, j, f, o) with j
the candidate: when you port weights between libraries, check the order.

**c_t versus h_t.** `c_t` is the internal memory: unbounded, updated additively, never passed through a weight matrix
on its way to `c_{t+1}`. `h_t` is the gated, squashed read-out of that memory: it is what the next step's gates see
and what the forecasting head reads. A useful mental model from credit: `c_t` is the running account balance, the
gates are rules for how much of last month's balance carries forward, how much of the new transaction is booked,
and how much of the balance is reported in the monthly statement `h_t`.

### 2.7 Why the additive cell-state path mitigates vanishing gradients
Differentiate the cell update along the direct path, holding the gates fixed:

```
dc_t/dc_{t-1} = diag(f_t)          so      dc_T/dc_k (direct path) = prod_{t=k+1..T} diag(f_t)
```

Compare with the RNN Jacobian `diag(1 - h_t^2) W`: there is **no weight matrix** and **no squashing derivative** on
this path, only the forget gates. When the network learns `f_t` close to 1 for a memory unit, the product stays close
to 1 for many steps and the gradient reaching month 1 of the window is not destroyed (the "constant error carousel").
The network can also learn `f_t` near 0 to deliberately reset a unit. The full Jacobian has extra terms through the
gates' dependence on `h_{t-1}`, so this is a mitigation, not a guarantee: products of forget gates below 1 still decay,
just at a rate the model controls. Practitioners therefore often initialise the forget-gate bias to 1 so that memory
is kept by default. **This project does not**: PyTorch initialises all LSTM weights and biases uniformly on
(-1/sqrt(H), 1/sqrt(H)) = (-0.177, 0.177) for H = 32 (my arithmetic), so each forget gate starts near sigma(0) = 0.5.
With a 24-month window that is a reasonable, untuned choice.

## 3. The algorithm step by step
1. Build the panel: seasonally adjusted log index per metro, monthly log returns, macro series (`panel()`).
2. Build one row per (metro, month) with features and future targets y1, y12 (`tabular()`).
3. Mark the rows whose whole 24-month window of the 5 sequence features is observed for the same metro (`valid_seq`).
4. Every January from 2008 to 2025 (18 refits): set `fit_end` = December of the previous year.
5. Training set: windows ending at origins t with t + 12 months <= `fit_end` (both targets fully observed before the
   refit), `valid_seq` true, y1 and y12 not missing. Test set: the 12 month-end origins of the year x 20 metros.
6. Standardise inputs per feature and targets per horizon using **training** means and standard deviations only.
7. Build `LSTMNet` (1 layer, 32 hidden units, two outputs); AdamW, lr 3e-3, weight decay 1e-4, cosine schedule.
8. 40 epochs; each epoch shuffles the windows, runs mini-batches of 256: forward, MSE, BPTT, clip the gradient norm at
   1.0, AdamW step. Learning rate stepped once per epoch.
9. Predict the test windows in eval mode (no dropout), undo the target scaling.
10. Repeat 6-9 for seeds 0, 1, 2 and average the three predictions.
11. After all years: evaluate every model on the identical set of (metro, origin) pairs: RMSE, MAE, skill versus the
    random walk, direction accuracy, Diebold-Mariano tests, RMSE by regime.

## 4. The Python code, line by line (key parts)

### 4.1 Building the sequences
```python
WINDOW = 24          # months of history the sequence models see
SEEDS = (0, 1, 2)    # neural nets are averaged over three seeds
NN_CFG = {"lstm": {"hidden": 32, "layers": 1, "epochs": 40, "lr": 3e-3, "dropout": 0.1}, ...}
SEQ_FEATS = ["r_lag0", "mkt_lag0", "ust10y", "dust12", "cpi_yoy"]
```
The five sequence features at each month: the metro's own monthly log return (`r_lag0`), the equal-weighted 20-metro
average return (`mkt_lag0`, a market factor), the 10-year Treasury yield in percent (`ust10y`), its 12-month change
(`dust12`), and year-on-year CPI inflation lagged one month for its release delay (`cpi_yoy`). The hyperparameters are
fixed in the file: no tuning on the test period.

```python
def sequences(d: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    v = d[SEQ_FEATS].to_numpy(np.float32)
    out = np.zeros((len(idx), WINDOW, len(SEQ_FEATS)), np.float32)
    for j, i in enumerate(idx):
        out[j] = v[i - WINDOW + 1: i + 1]
    return out
```
For row i (one metro at one origin month) the window is rows i-23 to i, i.e. the origin month and the 23 before it,
oldest first. This relies on the rows of each metro being contiguous and in date order in `d`, which `tabular()`
guarantees. `tests/test_re_forecast.py::test_sequences_window_is_the_last_24_months` checks that the last row of the
window is the origin month and the first is 23 months earlier. float32 is PyTorch's default precision.

```python
complete = d[SEQ_FEATS].notna().all(axis=1).astype(int)
valid_seq = complete.groupby(d.city_name).transform(lambda x: x.rolling(WINDOW).sum()) == WINDOW
```
`complete` is 1 when all 5 features are observed in that month. The rolling sum over 24 months **within each metro**
equals 24 only if the whole window is complete. Two jobs at once: no window contains a NaN (section 8.1), and the
first 23 rows of a metro (rolling sum undefined) are excluded, so a window can never spill into the previous metro's
rows in the stacked frame.

### 4.2 The model
```python
class LSTMNet(nn.Module):
    def __init__(self, n_in, hidden, layers, dropout, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))
```
* `nn.LSTM(5, 32, num_layers=1, batch_first=True)`: the cell of section 2.6 unrolled over the window. `batch_first=True`
  means input shape (batch, time, features); the PyTorch default is (time, batch, features).
* `dropout=... if layers > 1 else 0.0`: PyTorch's LSTM dropout acts *between* stacked layers only, so with one layer it
  would do nothing (and PyTorch warns); the code sets it to 0 explicitly.
* `self.head`: dropout with p = 0.1 on the final hidden state, then an affine map 32 -> 2 (one output per horizon).
  During training dropout zeroes each of the 32 inputs with probability 0.1 and scales survivors by 1/0.9; in eval mode
  it is the identity.

```python
    def forward(self, x):                    # x: (batch, time, features)
        out, (h, c) = self.lstm(x)           # h: final hidden state (layers, batch, hidden)
        return self.head(h[-1])
```
`out` holds `h_t` for every t (batch, 24, 32); `h` and `c` hold the final states `h_24`, `c_24` with a leading
layer axis. `h[-1]` is the last layer's final hidden state, shape (batch, 32): a learned 32-dimensional summary of the
24-month history. The forecast is a linear function of it. The final cell state `c` is not used by the head; it
influences the forecast only through `h_24 = o_24 * tanh(c_24)`. This is a **direct multi-horizon** forecast: one
network predicts h = 1 and h = 12 jointly from the same summary, rather than iterating one-step forecasts 12 times
(which compounds errors).

**Parameter count (my arithmetic, matches `sum(p.numel() for p in net.parameters())`):**

| Tensor | Shape | Count |
|---|---|---|
| `lstm.weight_ih_l0` | (4 x 32, 5) = (128, 5) | 640 |
| `lstm.weight_hh_l0` | (128, 32) | 4,096 |
| `lstm.bias_ih_l0` + `lstm.bias_hh_l0` | 2 x (128,) | 256 |
| `head.1.weight` + `head.1.bias` | (2, 32) + (2,) | 66 |
| **Total** | `4H(n_in + H) + 8H + 2H + 2` with H = 32, n_in = 5 | **5,058** |

### 4.3 The training loop
```python
def fit_predict_nn(kind: str, Xtr, Ytr, Xte, seed: int) -> np.ndarray:
    torch, nn, LSTMNet, TSTransformer = _torch_models()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
```
The seed fixes the weight initialisation, the batch order (`torch.randperm`) and the dropout masks. Importing torch
inside the function keeps `import finintel.re.forecast` light for code that does not need it. Four threads keep CPU
runs reproducible in speed; bit-for-bit reproducibility across machines is not guaranteed by PyTorch.

```python
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-8          # scale targets too: both horizons get comparable weight
    xt = torch.tensor((Xtr - mu) / sd)
    yt = torch.tensor((Ytr - ymu) / ysd, dtype=torch.float32)
```
* `Xtr.reshape(-1, 5)` stacks all (window, month) positions, so `mu` and `sd` are per-feature statistics over the
  **training** windows only. The test windows are scaled with the same `mu`, `sd` later: no information from the test
  year enters the scaler. The `+ 1e-8` avoids division by zero.
* Why scale inputs: in the training data up to December 2024 the 10-year yield has standard deviation 1.96
  (percentage points) while monthly returns have 0.0087 (my computation from `tabular()`). Unscaled, the yield would
  dominate the pre-activations and saturate the gates (section 2.1) before training starts.
* Why scale targets: over the same data the 1-month change has standard deviation 0.0087 and the 12-month change
  0.0854 (my computation), so unscaled MSE would be about 100 times more sensitive to the 12-month output and the
  1-month head would be almost ignored. After scaling both outputs have unit variance and equal weight in the loss.

```python
    if kind == "lstm":
        net = LSTMNet(Xtr.shape[-1], cfg["hidden"], cfg["layers"], cfg["dropout"], Ytr.shape[1])
    ...
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    loss_fn = nn.MSELoss()
```
AdamW and the cosine schedule of section 2.3; `CosineAnnealingLR(opt, 40)` with `eta_min = 0` by default.

```python
    n = len(xt)
    for _ in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n)
        for b in range(0, n, 256):
            i = perm[b: b + 256]
            opt.zero_grad()
            loss = loss_fn(net(xt[i]), yt[i])
            loss.backward()                                  # backpropagation (through time for the LSTM)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # guards against exploding gradients
            opt.step()
        sched.step()
```
Line by line: `net.train()` turns dropout on; `randperm` shuffles the windows every epoch (shuffling across time is
fine *inside* the training set because every training target ended before `fit_end`); `opt.zero_grad()` clears the
gradients accumulated by the previous batch (PyTorch adds into `.grad` by default); the forward pass builds the graph;
`loss.backward()` runs BPTT through all 24 steps; `clip_grad_norm_` caps the global gradient norm at 1.0; `opt.step()`
applies AdamW; `sched.step()` lowers the learning rate once per epoch. With 3,269 training windows (2008 refit) an epoch
is 13 mini-batches, 520 updates in total; with 7,349 windows (2025 refit) 29 mini-batches, 1,160 updates (my count).

```python
    net.eval()
    with torch.no_grad():
        p = net(torch.tensor((Xte - mu) / sd)).numpy()
    return p * ysd + ymu
```
`net.eval()` turns dropout off; `torch.no_grad()` skips graph construction. The test windows use the **training**
`mu`, `sd`, and predictions are mapped back to log-change units with the training `ysd`, `ymu`.

### 4.4 Where it is called
```python
tr_rows = d[(d.date + pd.DateOffset(months=12) <= fit_end) & valid_seq & d.y1.notna() & d.y12.notna()]
ok_seq = valid_seq.to_numpy()[te_all.row.to_numpy()]
Xtr, Ytr = sequences(d, tr_rows.row.to_numpy()), tr_rows[["y1", "y12"]].to_numpy(np.float32)
Xte = sequences(d, te_all.row.to_numpy()[ok_seq])
for kind in ("lstm", "transformer"):
    ps = np.mean([fit_predict_nn(kind, Xtr, Ytr, Xte, s) for s in (SEEDS[:1] if fast else SEEDS)], axis=0)
```
`date + 12 months <= fit_end` is the no-look-ahead rule: the 12-month target of a training origin must be realised by
the refit date. Because the head is joint, the stricter 12-month rule also applies to the 1-month target, so the
neural nets do not see the last 11 months of 1-month targets that LightGBM (fitted per horizon) can use. Test origins
whose window is incomplete get NaN (`ok_seq` false). The seed ensemble is a plain average of three predictions.

## 5. Input data and expected output

**Data.** 20 metros (the Case-Shiller 20-city panel; composites excluded,
`test_panel_is_twenty_metros`), monthly from January 1990 to September 2026 in the current data, 441 months
(my count); Atlanta and Detroit start in January 1991, Dallas in January 2000; 8,655 metro-months of returns in total
(my count).

**Tensor shapes in one refit (my counts from running `panel()`, `tabular()` and the training-row rule; no models fitted):**

| Object | Shape | Notes |
|---|---|---|
| `Xtr` | (3,269, 24, 5) at the 2008 refit; (7,349, 24, 5) at the 2025 refit | windows x months x features |
| `Ytr` | (N, 2) | columns y1, y12 (log changes) |
| `Xte` | (240, 24, 5) in most years | 12 origins x 20 metros; 200 in 2025 (see below) |
| LSTM gate pre-activations per step | (batch, 128) | 4 gates x 32 units |
| `out` | (batch, 24, 32) | `h_t` for every month |
| `h`, `c` | (1, batch, 32) | final states, one layer |
| `h[-1]` | (batch, 32) | input to the head |
| prediction | (batch, 2) | scaled; times `ysd` plus `ymu` gives log changes |

In 2025 only 200 of the 240 test windows are complete: the CPI value used for the November 2025 origins is missing
in the macro data, which invalidates the November and December 2025 windows (my check of the data). Over the 18 test
years that gives 18 x 240 - 40 = 4,280 one-month forecasts (my arithmetic), exactly the `n` of 4,280 in the results.

**Expected output** (`artifacts/re/forecast_results.json`, identical evaluation set for every model):

| Model | 1m RMSE % | 1m skill vs RW | 1m direction | 12m RMSE % | 12m skill vs RW | 12m DM p vs RW |
|---|---|---|---|---|---|---|
| Random walk | 1.016 | 0.000 | - | 9.331 | 0.000 | - |
| Drift (last 12m) | 0.772 | 0.240 | 0.790 | 9.151 | 0.019 | 0.671 |
| AR(2) | 0.517 | 0.491 | 0.856 | 7.327 | 0.215 | 0.026 |
| Damped-trend ETS | 0.520 | 0.489 | 0.854 | 7.409 | 0.206 | 0.069 |
| LightGBM | 0.518 | 0.491 | 0.865 | 8.552 | 0.084 | 0.421 |
| **LSTM** | **0.641** | **0.369** | **0.851** | **8.926** | **0.043** | **0.700** |
| Transformer | 0.540 | 0.468 | 0.862 | 8.945 | 0.041 | 0.852 |

n = 4,280 (1 month) and 4,259 (12 months). RMSE is in percentage points of log change. Skill = 1 - RMSE / RMSE(random walk).

## 6. How to train
* **Fixed configuration, declared before results.** Hidden size 32, 1 layer, 40 epochs, lr 3e-3, dropout 0.1, batch 256,
  weight decay 1e-4, cosine schedule, clip norm 1.0, 3 seeds. There is no validation-based early stopping: with an
  annual expanding window and few independent observations, a held-out validation year would be one more noisy
  number; the cosine schedule ending at a near-zero rate is the substitute for stopping.
* **Expanding window, annual refit.** 18 refits x 3 seeds x 2 neural models = 108 neural fits. The whole experiment
  took 1,991.7 seconds (`runtime_seconds`), including the statistical and LightGBM models.
* **Resumable.** Each finished year is cached in `artifacts/re/forecast_parts/{year}.csv.gz`; delete the cache to refit.
* **Smoke run.** `python -m finintel.re.forecast --fast` runs the last three years with one seed. It writes the same
  output file, so do not run it if you want to keep the full results.
* **To experiment on one year without touching artifacts**, call `fit_predict_nn("lstm", Xtr, Ytr, Xte, seed)`
  yourself on the arrays built as in section 4.4 for a single `fit_end`.
* **Size the model to the data.** 5,058 parameters against 3,269-7,349 heavily overlapping windows (each window shares
  23 of 24 months with its neighbour, and 12-month targets overlap) is already generous. More hidden units or layers
  would need much stronger regularisation.

## 7. How to evaluate
**Metrics.** RMSE and MAE in log points; skill versus the random walk (which forecasts "no change", so its RMSE is the
RMS of the realised change); direction accuracy (share of forecasts with the correct sign); Diebold-Mariano (DM) test
of equal squared-error loss versus the random walk, computed on the cross-sectional average error per origin date
(20 metro forecasts made on the same date are correlated) with a Newey-West variance using h-1 lags (overlapping
12-month targets); RMSE by regime.

**What the LSTM achieved (all from `forecast_results.json`):**
* **1 month: real but inferior skill.** RMSE 0.641% versus 1.016% for the random walk (skill 0.369, DM statistic -9.44,
  p-value reported as 0.0, i.e. below floating-point resolution). But it is the **worst of the five estimated models**
  at one month: AR(2) 0.517, LightGBM 0.518, ETS 0.520, Transformer 0.540, LSTM 0.641. Only the two naive rules
  (random walk 1.016, drift 0.772) are worse. Its MAE (0.435%) is also the worst of the five.
* **12 months: no significant skill.** RMSE 8.926% versus 9.331% for the random walk (skill 0.043), DM statistic -0.386,
  p = 0.70: not distinguishable from "no change". AR(2), with 3 parameters per metro, reaches 7.327% (p = 0.026).
  Direction accuracy at 12 months is 0.730, the lowest of all non-random-walk models.
* **By regime (12-month RMSE %):**

| Period | n | Random walk | AR(2) | LightGBM | LSTM | Transformer |
|---|---|---|---|---|---|---|
| 2008-2011 crash | 960 | 10.68 | 10.75 | 13.79 | 14.05 | 11.81 |
| 2012-2019 recovery | 1920 | 7.62 | 4.15 | 5.60 | 6.51 | 6.28 |
| 2020-2022 pandemic boom | 600 | 15.06 | 10.77 | 7.97 | 8.20 | 5.91 |
| 2022-2025 rate shock | 779 | 4.18 | 4.38 | 6.26 | 6.00 | 11.89 |

The LSTM is the worst model of all in the 2008-2011 crash (14.05%) and worse than the random walk after the 2022 rate
shock (6.00% versus 4.18%); it beats AR(2) only in the pandemic boom. At one month the LSTM's crash-period RMSE is
1.023% versus 0.753% for AR(2).

**Interpretation (mine, not tested in the project).** Plausible reasons: (1) the data are small and dominated by three
regimes, so the flexible model fits the regimes it saw (module RE-07 makes the same point for the Transformer);
(2) the joint head throws away the most recent 11 months of 1-month targets (section 4.4), which matters
most for the 1-month horizon where AR(2) and LightGBM use them; (3) house-price returns are close to an AR process with
strong momentum, a structure that AR(2) encodes exactly and the LSTM must learn from data.

## 8. How to debug

### 8.1 NaN losses and all-NaN predictions (a real bug in this project)
**Symptom.** Every LSTM and Transformer prediction was NaN. **Cause.** Some training windows contained NaN: the
first 12 months of `dust12` (a 12-month difference) are undefined, so is the first month of `r_lag0` (a difference)
and of `cpi_yoy` (lagged one month), Atlanta and Detroit (from 1991) and Dallas (from 2000) start late, and one recent
CPI value is missing (section 5). Reconstructing the bug with the current code but
without the `valid_seq` mask, 254 of the candidate training windows contain at least one NaN at both the 2008 and the
2025 refit (my count). **Mechanism.** One NaN is enough to poison everything, in two ways:
1. `Xtr.mean(0)` with a NaN in a feature returns NaN, so after scaling **every** input of that feature is NaN.
2. Even with a NaN-free scaler, a single NaN window in a batch makes the MSE NaN; `backward()` writes NaN into every
   gradient; `clip_grad_norm_` computes a NaN norm and scales all gradients by NaN; AdamW writes NaN into every weight.
   From then on every forward pass returns NaN.

**Fix.** The `valid_seq` mask (section 4.1) for training rows and `ok_seq` for test rows. **Guards to add when you
write your own:** `assert np.isfinite(Xtr).all() and np.isfinite(Ytr).all()` before training;
`if not torch.isfinite(loss): raise RuntimeError(...)` inside the loop; `torch.autograd.set_detect_anomaly(True)`
to find the first operation producing NaN (slow; debug only). **Second-order symptom:** `evaluate()` drops every row
where *any* model is NaN (`F.dropna(subset=[f"y{h}", *cols])`), so an all-NaN model silently empties or shrinks the
evaluation set for all models. Always check `n` (4,280 and 4,259 here) against the count you expect.

### 8.2 Exploding gradients
Symptoms: loss jumps to very large values or oscillates; weights become huge; predictions far outside the target
range. `clip_grad_norm_` returns the pre-clipping total norm: log it per batch. If it is above the 1.0 threshold
most of the time, the learning rate is too high or the inputs are unscaled; if it is occasionally above, clipping is
doing its job. Lower lr, check scaling, keep clipping.

### 8.3 Vanishing gradients
Symptoms: the loss stalls early near the variance of the target (the model predicts roughly the mean); gradients of
`weight_ih` are many orders of magnitude smaller than those of the head. Check that inputs are scaled (saturated gates
have near-zero derivatives), consider a forget-gate bias of 1, a shorter window, or fewer layers.

### 8.4 Forgetting to scale
Unscaled inputs: the yield (standard deviation about 1.96) swamps returns (about 0.0087) and saturates gates (section
4.3). Unscaled targets: the 12-month output dominates the loss and the 1-month forecasts degrade. Scaling with
statistics from the full sample instead of the training window is a leak (next point). Forgetting to *unscale*
predictions gives forecasts in standard-deviation units: errors about 100 times too large at one month.

### 8.5 Leakage across the time split
Places it can enter, and how this code prevents it:
* Training targets that end after the refit date: the `date + 12 months <= fit_end` rule
  (`test_training_rows_end_before_refit_date`).
* Features dated after the origin: `sequences()` takes rows i-23..i only; CPI is lagged one month in `panel()`
  (`test_targets_are_future_changes_and_features_are_past`).
* Scalers fitted on test data: `mu`, `sd`, `ymu`, `ysd` come from `Xtr`, `Ytr` only.
* Windows crossing metros in the stacked frame: excluded by the per-metro rolling `valid_seq`.
* Hyperparameter tuning on the test period: none; configuration fixed in `NN_CFG`.
* Remaining, documented caveat (VR finding FC-F4): Case-Shiller is published with about a two-month lag, which the
  origins do not simulate, so real-time accuracy will be lower.

### 8.6 Seed variance
A neural network's result depends on the random initialisation, batch order and dropout masks. The project averages
three seeds; per-seed results are not saved in the artifact, so the seed spread is **not reported**. To measure it,
fit one refit year with seeds 0-9 and report the standard deviation of the test RMSE across seeds. If it is of the
same order as the gap to AR(2), any ranking between the neural models is noise. Never pick the best seed on the test
period.

### 8.7 Shape and gate-order bugs
`batch_first=False` (the default) with (batch, time, feature) input silently treats the batch as time. `h` has a
leading layer axis; using `h` instead of `h[-1]` breaks the head for more than one layer. When porting weights, check
the gate order (i, f, g, o).

## 9. How to validate
The independent review is `docs/models/VR_RE-FC-001.md` (generated by `python -m finintel.re.validation_fc`;
validator independence is simulated, finding FC-F6). Its recommendation: *"Approve AR(2) / damped ETS as the baseline
forecast for scenario inputs with interval bands to be added; LightGBM, LSTM and Transformer as challengers only
(no use) until they beat AR(2) out of sample across regimes."*

Findings relevant to the LSTM:
* **FC-F1 (High): Deep learning adds no reliable 12-month skill.** "At 12 months the LSTM and Transformer do not beat
  the random walk (DM p = 0.70 and 0.85); AR(2) is the best model (7.33% RMSE, p = 0.026)." The LSTM beats the random
  walk in 70% of metros at 12 months versus 95% for AR(2).
* **FC-F3 (Medium): no uncertainty quantification.** Point forecasts only; scenario use needs intervals (quantile loss
  or conformal intervals).
* **FC-F4 (Medium): publication lag not simulated.**
* **FC-F5 (Low): small cross-section, overlapping targets.** "Effective sample size is far below the 4,259 forecast
  count."

Validation steps mapped to model-risk practice:
* *Conceptual soundness:* recurrence and a learned state are reasonable for a momentum-driven series, but the
  equivalent linear structure (AR) is available and interpretable. The LSTM must therefore justify itself by
  out-of-sample accuracy; it does not.
* *Benchmarking:* against random walk, drift, AR(2), ETS and LightGBM on an identical evaluation set.
* *Outcomes analysis:* DM tests with dependence-robust variance; regime breakdown.
* *Stability:* seed averaging; regime table; a seed-spread study is a gap (section 8.6).
* *Ongoing monitoring (from the VR):* after each index release append realised errors and recompute the rolling
  24-month RMSE versus the random walk; trigger a review if a challenger's regime error exceeds 1.5x the random walk.
  The LSTM's 2008-2011 12-month RMSE (14.05% versus 10.68%, 1.32x) would be close to that trigger (my arithmetic).

## 10. Explaining it to a PhD-level colleague
"The LSTM is a gated non-linear state-space model: the cell state evolves as `c_t = f_t * c_{t-1} + i_t * g_t`, so
along the direct path the Jacobian `dc_t/dc_{t-1}` is the diagonal of the forget gate rather than a weight matrix
times a squashing derivative. That is why it can propagate gradient information across the 24-month window where a
tanh RNN's product of Jacobians decays geometrically; clipping handles the opposite, explosive case. We fit a one-layer,
32-unit network with a direct two-horizon linear head on the final hidden state, globally across 20 metros, with
per-feature and per-horizon standardisation estimated on the training window, AdamW with a cosine schedule, and a
three-seed ensemble, refitted annually on an expanding window. Out of sample from 2008 to 2025 it has a highly
significant one-month gain over the random walk but is the weakest of the estimated models, and at twelve months its
gain is 4% of RMSE with a DM p-value of 0.70. Given 5,058 parameters, a few thousand overlapping windows and
essentially three housing regimes, that is the expected bias-variance outcome: an AR(2), which hard-codes the momentum
structure the LSTM must learn, dominates. The model stays a challenger."

## 11. Hands-on exercise (do this yourself)
Open `exercises/ex06_lstm_cell.py` and implement `lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh)` in numpy **without
looking at PyTorch's source**: one step of the cell of section 2.6, batched, with PyTorch's gate order (i, f, g, o) and
both bias vectors. Return `(h_new, c_new)`. Write a numerically stable sigmoid.

Then run `python exercises/check.py 06`. It builds a `torch.nn.LSTMCell` in float64 for 50 random sizes (batch 1-16,
1-8 inputs, 1-32 hidden units), copies the same random weights into your function and into PyTorch's cell, and
compares `h_new` and `c_new` (tolerance 1e-5); every tenth case uses large weights so that gates saturate. If you
fail, it tries common gate-order mistakes and tells you which one you made.

Stretch:
* Write `lstm_sequence(X, ...)` that loops your cell over 24 steps from zero states and compare the final `h` with
  `torch.nn.LSTM(5, 32, batch_first=True)` on a (8, 24, 5) input after copying `weight_ih_l0` etc.
* Reproduce the worked example of section 2.2 by hand, then with `torch.autograd`.
* Numerically compute `dc_24/dc_1` and `dh_24/dh_1` for a random LSTM and for a tanh RNN with the same hidden size
  (use `torch.autograd.functional.jacobian`) and plot their norms against the lag: you should see the RNN decay
  geometrically.
* Measure seed variance (section 8.6) for one refit year with `fit_predict_nn` and decide whether the LSTM-Transformer
  gap at one month is larger than the seed noise.
