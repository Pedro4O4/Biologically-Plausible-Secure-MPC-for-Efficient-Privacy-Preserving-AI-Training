"""
Plaintext emulation of the fixed-point arithmetic of the secure versions
(MP-SPDZ sfix, 16 fractional bits, 64-bit ring).

A real number x is stored as the integer r = round(x * 2^f) (f = 16 by default). Everything below works on
integer ("raw") tensors, so the emulation is exact: no floating-point rounding hides in the emulated arithmetic.
The only floating-point operation is the matrix product, done in float64 on integer-valued entries; it is
exact because every partial sum stays far below 2^53 (the helpers check this).

What is emulated and what is not:
  * emulated: quantisation of the constants (weights, theta, beta, threshold, pixels, biases) to the nearest multiple
    of 2^-f; the rounding after every product of two fixed-point numbers (membrane * beta, matrix products of the ANN),
    with the rounding mode selectable; exact integer sums (a spike is 0/1, so spike @ W needs no rounding).
  * not emulated: MP-SPDZ's default PROBABILISTIC truncation (it rounds up or down at random, depending on the
    dropped bits). Two deterministic modes bracket it: "nearest" (round half up) and "floor" (always round down).
  * not emulated: the secure STDP training itself. Here the weights are trained in float and only the forward pass
    (inference) is fixed point.
"""

import torch

FRAC_BITS = 16
# MP-SPDZ sfix.set_precision(16, 31): values must stay below 2^(k - f) = 2^15 in absolute value.
MAX_ABS_VALUE = 2.0 ** (31 - 16)

_BIG_NEG = torch.iinfo(torch.int64).min // 2


def to_raw(x, frac_bits=FRAC_BITS, mode="nearest"):
    """Real tensor (or number) -> int64 tensor r with r * 2^-f closest to x ('nearest', ties up) or just below ('floor')."""
    scaled = torch.as_tensor(x).to(torch.float64) * (2.0 ** frac_bits)   # exact: power-of-two scaling
    if mode == "nearest":
        scaled = scaled + 0.5
    elif mode != "floor":
        raise ValueError(f"unknown rounding mode {mode!r}")
    return torch.floor(scaled).to(torch.int64)


def from_raw(r, frac_bits=FRAC_BITS):
    """int64 raw tensor -> float64 tensor r * 2^-f (exact)."""
    return torch.as_tensor(r).to(torch.float64) / (2.0 ** frac_bits)


def quantize(x, frac_bits=FRAC_BITS, mode="nearest"):
    """x rounded to a multiple of 2^-f, as float64. Error is at most 2^-(f+1) ('nearest') or below 2^-f ('floor')."""
    return from_raw(to_raw(x, frac_bits, mode), frac_bits)


def rescale(product, frac_bits=FRAC_BITS, mode="nearest"):
    """
    Drop f fractional bits from the raw product of two fixed-point numbers (which has 2f fractional bits).
    'nearest' = round half up, 'floor' = truncate towards minus infinity. Integer arithmetic only.
    """
    if mode == "nearest":
        return (product + (1 << (frac_bits - 1))) >> frac_bits
    if mode == "floor":
        return product >> frac_bits
    raise ValueError(f"unknown rounding mode {mode!r}")


def exact_matmul(a_raw, b_raw):
    """Exact integer matrix product of two int64 tensors via float64 BLAS (all entries/partial sums < 2^53)."""
    out = a_raw.to(torch.float64) @ b_raw.to(torch.float64)
    return out.round().to(torch.int64)


# ---------------------------------------------------------------- SNN hidden layer
def snn_fixed_params(layer, learning_threshold, frac_bits=FRAC_BITS, mode="nearest"):
    """
    Quantise the constants of a LIFLayer (weights, theta, beta) and the learning threshold to the nearest multiple of
    2^-f (the secure programs get their constants as round(v * 2^f)). `mode` is the rounding of the PRODUCTS (u * beta).
    """
    return {"W": to_raw(layer.W, frac_bits), "theta": to_raw(layer.theta, frac_bits),
            "beta": int(to_raw(layer.beta, frac_bits)), "thr": int(to_raw(learning_threshold, frac_bits)),
            "frac_bits": frac_bits, "mode": mode}


def snn_fixed_counts(spikes, params, stats=None):
    """
    Winner-take-all forward pass in fixed point, the same rule as LIFLayer.spike_counts:
        u = round(u * beta) + W^T s ;  margin = u - (thr + theta) ;  the neuron with the largest margin >= 0 wins
        (lowest index on a tie) ; every membrane is reset to 0 after a winning step.
    spikes: (T, B, n_in) of 0/1. Returns hidden spike counts (B, H) as float32. If a dict is passed as `stats`,
    the largest |membrane| seen (in real units) is stored in stats["max_abs_u"] (running maximum).
    """
    f, mode = params["frac_bits"], params["mode"]
    T, B, _ = spikes.shape
    W, beta = params["W"], params["beta"]
    thr = params["thr"] + params["theta"]
    H = W.shape[1]
    u = torch.zeros(B, H, dtype=torch.int64)
    counts = torch.zeros(B, H)
    rows = torch.arange(B)
    max_u = 0
    for t in range(T):
        u = rescale(u * beta, f, mode) + exact_matmul(spikes[t], W)
        max_u = max(max_u, int(u.abs().max()))
        margin = u - thr
        fired = margin >= 0
        winner = torch.where(fired, margin, torch.full_like(margin, _BIG_NEG)).argmax(1)
        any_fired = fired.any(1)
        counts[rows[any_fired], winner[any_fired]] += 1
        u = torch.where(any_fired[:, None], torch.zeros_like(u), u)
    if stats is not None:
        stats["max_abs_u"] = max(stats.get("max_abs_u", 0.0), max_u / 2.0 ** f)
    return counts


def readout_fixed_scores(features, W, b, frac_bits=FRAC_BITS, mode="nearest"):
    """Linear readout on quantised features and weights: round(f @ W) + b, all raw integers. Returns raw scores."""
    f_raw, W_raw, b_raw = to_raw(features, frac_bits), to_raw(W, frac_bits), to_raw(b, frac_bits)
    return rescale(exact_matmul(f_raw, W_raw), frac_bits, mode) + b_raw


# ---------------------------------------------------------------- ANN 784 -> H (ReLU) -> 10
def ann_fixed_logits(model, X, frac_bits=FRAC_BITS, mode="nearest", batch=2000, stats=None):
    """
    Forward pass with weights, biases, pixels and activations on the 2^-f grid (constants and pixels rounded to nearest).
    One rounding (`mode`) after each matrix product (the product of two fixed-point numbers has 2f fractional bits),
    then the bias is added exactly; ReLU is exact.
    Returns the raw integer logits (N, 10); divide by 2^f for real units. `stats["max_abs_value"]` = largest
    |hidden activation or logit| seen.
    """
    W1, b1 = to_raw(model.fc1.weight.detach().t(), frac_bits), to_raw(model.fc1.bias.detach(), frac_bits)
    W2, b2 = to_raw(model.fc2.weight.detach().t(), frac_bits), to_raw(model.fc2.bias.detach(), frac_bits)
    out, max_v = [], 0
    for i in range(0, len(X), batch):
        x = to_raw(X[i:i + batch], frac_bits)
        h = torch.clamp(rescale(exact_matmul(x, W1), frac_bits, mode) + b1, min=0)
        o = rescale(exact_matmul(h, W2), frac_bits, mode) + b2
        max_v = max(max_v, int(h.abs().max()), int(o.abs().max()))
        out.append(o)
    if stats is not None:
        stats["max_abs_value"] = max(stats.get("max_abs_value", 0.0), max_v / 2.0 ** frac_bits)
    return torch.cat(out)
