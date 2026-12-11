"""
Stage 2: the small conventional network (784 -> H -> 10, ReLU) trained and evaluated on secret shares in MP-SPDZ,
and checked against the plaintext network (src/ann_model.py).

Same MPC setting as the SNN (Phases 6-7): 3 parties on this machine, replicated ring, honest majority, semi-honest,
64-bit ring, fixed point with 16 fractional bits.

Roles (mpc/secure_ann.mpc):
    party 0  data owner   : the images and the labels
    party 1  model owner  : the weights W1, W2 (the last row of each is the bias)
    party 2  no input, but takes part in every computation

What the secure program does (one SGD step on a batch, all on shares):
    z1 = X W1     h = relu(z1)     z2 = [h 1] W2     d2 = z2 - y        (squared error on the linear outputs)
    d1 = (d2 W2^T) * [z1 > 0]      dW1 = [X 1]^T d1  dW2 = [h 1]^T d2   W <- W - (lr/B) dW
FixedMLP below is the SAME arithmetic on plaintext integers, with the truncation noise of the secure protocol
modelled. It is how the accuracy of the secure training is measured on the whole data set (a secure epoch costs far too
much to run for every experiment) and what the secure run is validated against.

Two kinds of runs, as in Phases 6-7:
    full      opens the logits, pre-activations and final weights. It exists only to VALIDATE the secure result.
    the rest  measure the cost: cost(operation) = cost(mode) - cost("base"), where "base" only shares the same inputs
              and opens one value. All parties run on this machine, so ROUNDS and DATA SENT are meaningful, time on
              a real network is not.
"""

import argparse
import json
import math
import re
import time

import torch

import mpc_real

SPDZ, PROGRAM = mpc_real.SPDZ, mpc_real.ROOT / "mpc" / "secure_ann.mpc"
FRAC_BITS = 16
SCALE = 2 ** FRAC_BITS
LIMIT = 2 ** 15                       # sfix(16, 31): magnitudes must stay below 2^15
PRODUCT_LIMIT = 2 ** 46               # a raw product (scale 2^32) is truncated as a 47-bit signed number

# (mode, label, how it is done on shares). Every part happens once per training step (one batch).
PARTS = (
    ("fwd1", "Layer 1  z1 = X·W1", "matrix product (secret × secret), then one truncation per output"),
    ("relu", "ReLU  h = z1·[z1 > 0]", "one secure comparison per hidden value, then bit × value (a secret multiplication)"),
    ("fwd2", "Layer 2  z2 = h·W2", "matrix product, then one truncation per output"),
    ("loss", "Output error  d2 = z2 - y", "local: the squared-error loss on linear outputs has no softmax"),
    ("bwd2", "Gradient dW2 = hᵀ·d2", "matrix product (scale 2^32, truncated later together with the learning rate)"),
    ("delta1", "Hidden error  d1 = (d2·W2ᵀ)·[z1 > 0]", "matrix product, one truncation per output, then bit × value"),
    ("bwd1", "Gradient dW1 = Xᵀ·d1", "matrix product (scale 2^32)"),
    ("update", "Update  W -= (lr/B)·dW", "one truncation per weight; lr/B is a power of two, so it is a shift"),
)
LOSS_PARTS = (
    ("loss", "Squared error on linear outputs (used)", "d2 = z2 - y"),
    ("loss_relunorm", "ReLU-normalised softmax (SecureML)", "ReLU on the 10 outputs, a sum, one reciprocal per sample, products"),
    ("loss_softmax", "Softmax (MP-SPDZ library)", "exponentials and a division per sample"),
)


# ------------------------------------------------------------------------------------ plaintext emulation
def to_raw(x):
    """Real numbers -> raw fixed-point integers (x * 2^16, rounded), stored as float64 so matrix products stay exact."""
    return torch.round(torch.as_tensor(x, dtype=torch.float64) * SCALE)


def augment(raw_x):
    """Append the constant input 1.0 (the bias input) as a last column."""
    return torch.cat([raw_x, torch.full((raw_x.shape[0], 1), float(SCALE), dtype=torch.float64)], dim=1)


def weights_from_ann(model):
    """nn.Linear weights -> ((N+1) x H, (H+1) x C) real matrices whose last row is the bias."""
    w1 = torch.cat([model.fc1.weight.detach().T, model.fc1.bias.detach()[None]], dim=0).double()
    w2 = torch.cat([model.fc2.weight.detach().T, model.fc2.bias.detach()[None]], dim=0).double()
    return w1, w2


def shift_for(lr, batch):
    """The learning rate and 1/B are folded into one truncation: lr/B must be a power of two. Returns the shift."""
    q = lr / batch
    e = -math.log2(q)
    if abs(e - round(e)) > 1e-9:
        raise ValueError(f"lr/B = {q} is not a power of two: the update would need a second truncation")
    return FRAC_BITS + round(e)


class FixedMLP:
    """
    The secure training step on plaintext integers. Everything is a raw fixed-point integer (x * 2^16) held in a
    float64 (exact below 2^53). trunc_mode:
        "prob"    probabilistic truncation: floor(a/2^m) + 1 with probability (a mod 2^m)/2^m  (MP-SPDZ's default)
        "nearest" round half up (MP-SPDZ's round_nearest: exact but dearer, and not "leaky")
        "floor"   what an ordinary fixed-point library does; shown for comparison
    loss: "mse" is what the secure program does. "relunorm" and "softmax" are for the accuracy study only: the
    output error is computed in floating point from the fixed-point logits and then rounded.
    """

    def __init__(self, w1, w2, batch, lr, trunc_mode="prob", loss="mse", seed=0, strict=True):
        self.strict, self.overflows = strict, 0           # strict: a gradient too big for the secure program is an error
        self.W1, self.W2 = to_raw(w1), to_raw(w2)
        self.batch, self.lr = batch, lr
        self.shift = shift_for(lr, batch)
        self.mode, self.loss = trunc_mode, loss
        self.gen = torch.Generator().manual_seed(seed)

    def trunc(self, v, m):
        if self.mode == "prob":
            u = torch.rand(v.shape, generator=self.gen, dtype=torch.float64)
        elif self.mode == "nearest":
            u = 0.5
        elif self.mode == "floor":
            u = 0.0
        else:
            raise ValueError(self.mode)
        return torch.floor(v / 2.0 ** m + u)

    def forward(self, xa):
        z1 = self.trunc(xa @ self.W1, FRAC_BITS)
        mask = (z1 > 0).double()
        ha = torch.cat([z1 * mask, torch.full((z1.shape[0], 1), float(SCALE), dtype=torch.float64)], dim=1)
        z2 = self.trunc(ha @ self.W2, FRAC_BITS)
        return {"z1": z1, "mask": mask, "ha": ha, "z2": z2}

    def output_error(self, z2, y_raw):
        if self.loss == "mse":
            return z2 - y_raw
        z = z2 / SCALE
        if self.loss == "relunorm":
            r = torch.relu(z)
            p = r / (r.sum(1, keepdim=True) + 2.0 ** -8)
        elif self.loss == "softmax":
            p = torch.softmax(z, dim=1)
        else:
            raise ValueError(self.loss)
        return torch.round((p - y_raw / SCALE) * SCALE)

    def step(self, xa, y_onehot):
        """One SGD step on a batch. xa: raw, augmented (B x (N+1)); y_onehot: 0/1 (B x C). Returns the forward values."""
        f = self.forward(xa)
        d2 = self.output_error(f["z2"], y_onehot.double() * SCALE)
        g2 = f["ha"].T @ d2
        d1 = self.trunc(d2 @ self.W2[:-1].T, FRAC_BITS) * f["mask"]
        g1 = xa.T @ d1
        if max(float(g1.abs().max()), float(g2.abs().max())) >= PRODUCT_LIMIT:
            if self.strict:
                raise RuntimeError("a gradient does not fit the 47-bit truncation of the secure program")
            self.overflows += 1                            # the secure program would wrap around here
        self.W1 = self.W1 - self.trunc(g1, self.shift)
        self.W2 = self.W2 - self.trunc(g2, self.shift)
        f["d2"], f["d1"] = d2, d1
        return f

    def predict(self, xa, chunk=2000):
        out = []
        for i in range(0, len(xa), chunk):
            out.append(self.forward(xa[i:i + chunk])["z2"].argmax(1))
        return torch.cat(out)


def float_reference(w1, w2, x, y_onehot, lr, batch, steps):
    """
    The same training in float64 (no fixed point). x: (steps*B, N) real, already quantised like the secure input.
    Returns the final weights, the pre-activations of the last step and the logits of every sample (before its step).
    """
    w1, w2 = w1.double().clone(), w2.double().clone()
    logits, z1 = [], None
    for s in range(steps):
        xb = x[s * batch:(s + 1) * batch].double()
        xa = torch.cat([xb, torch.ones(len(xb), 1, dtype=torch.float64)], dim=1)
        z1 = xa @ w1
        mask = (z1 > 0).double()
        ha = torch.cat([z1 * mask, torch.ones(len(xb), 1, dtype=torch.float64)], dim=1)
        z2 = ha @ w2
        logits.append(z2)
        d2 = z2 - y_onehot[s * batch:(s + 1) * batch].double()
        d1 = (d2 @ w2[:-1].T) * mask
        w1, w2 = w1 - lr / batch * (xa.T @ d1), w2 - lr / batch * (ha.T @ d2)
    return w1, w2, z1, torch.cat(logits)


# ------------------------------------------------------------------------------------ MP-SPDZ runner
def schedule_name(mode, B, N, H, C, shift, steps, rn=False):
    parts = [mode, B, N, H, C, shift, steps] + (["rn"] if rn else [])
    return "secure_ann-" + "-".join(str(p) for p in parts)


def compile_mode(mode, B, N, H, C, shift, steps, rn=False):
    name = schedule_name(mode, B, N, H, C, shift, steps, rn)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, *[str(a) for a in (B, N, H, C, shift, steps)]]
    code, out = mpc_real.sh(cmd + (["rn"] if rn else []), 1800)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-600:])
    return name


def _ints(t):
    return " ".join(str(int(v)) for v in t.reshape(-1).tolist())


def write_inputs(xs_raw, y_onehot, w1_raw, w2_raw, helpers):
    """xs_raw (steps*B, N) raw; y_onehot (steps*B, C) 0/1; w1_raw ((N+1), H); w2_raw ((H+1), C); helpers: dict of raw tensors."""
    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_text(_ints(xs_raw) + " " + _ints(y_onehot) + "\n")
    order = ("z1", "m", "ha", "z2", "d2", "d1")
    (pd / "Input-P1-0").write_text(" ".join([_ints(w1_raw), _ints(w2_raw)] + [_ints(helpers[k]) for k in order]) + "\n")
    (pd / "Input-P2-0").write_text("")


BIG_BATCH = ["-b", "1000000"]          # preprocessing batch size (default 10000): see "rounds" in the report


def run_program(name, extra=()):
    last = ""
    for _ in range(3):                                   # ring.sh picks a random port; retry if it is taken
        code, out = mpc_real.sh(["bash", "Scripts/ring.sh", name, *extra], 3600)
        if mpc_real.parse_costs(out):
            return out
        last = out[-400:]
        time.sleep(1)
    raise RuntimeError(f"MP-SPDZ run '{name}' failed: {last}")


def _signed(v):
    return v - 2 ** 64 if v >= 2 ** 63 else v


def parse_table(text, tag, rows, cols):
    """'TAG i: v v v' lines -> tensor of raw signed integers (rows x cols)."""
    found = {}
    for m in re.finditer(rf"^{tag} (\d+):(.*)$", text, re.M):
        found[int(m.group(1))] = [_signed(int(v)) for v in m.group(2).split()]
    if sorted(found) != list(range(rows)) or any(len(v) != cols for v in found.values()):
        raise RuntimeError(f"secure run printed an incomplete {tag} table")
    return torch.tensor([found[i] for i in range(rows)], dtype=torch.float64)


def parse_full(text, B, steps, N, H, C):
    return {"z1": parse_table(text, "Z1", B, H), "z2": parse_table(text, "Z2", steps * B, C),
            "w1": parse_table(text, "W1", N + 1, H), "w2": parse_table(text, "W2", H + 1, C)}


def parse_pred(text, B):
    m = re.search(r"PRED (.*)", text)
    if not m:
        raise RuntimeError("secure inference printed no prediction")
    vals = [int(v) for v in re.findall(r"-?\d+", m.group(1))]
    return vals


def helper_values(sim, xa, y_onehot):
    """The values the earlier part of a step produces, for the one-operation benchmarks (taken from the emulation)."""
    f = FixedMLP.forward(sim, xa)
    d2 = f["z2"] - y_onehot.double() * SCALE
    d1 = torch.floor((d2 @ sim.W2[:-1].T) / SCALE + 0.5) * f["mask"]
    return {"z1": f["z1"], "m": f["mask"], "ha": f["ha"], "z2": f["z2"], "d2": d2, "d1": d1}


def _err(a, b):
    e = (a - b).abs() / SCALE
    return {"max": float(e.max()), "mean": float(e.mean())}


def run_secure_ann(w1, w2, x, labels, lr, batch, steps=1, n_classes=10, with_losses=True, with_rn=True, with_infer=True,
                   epoch_samples=5000, progress=lambda phase, frac: None):
    """
    w1 ((N+1) x H), w2 ((H+1) x C): real weight matrices (last row = bias). x: (steps*batch, N) real in [0, 1].
    labels: (steps*batch,) ints. The caller must hold mpc_real.RUN_LOCK.
    Validates `steps` SGD steps on shares against the float and the fixed-point emulation, then measures the cost of
    one step, operation by operation.
    """
    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    if not PROGRAM.exists():
        raise RuntimeError("mpc/secure_ann.mpc is missing")
    B, C = batch, n_classes
    N, H = w1.shape[0] - 1, w1.shape[1]
    if x.shape != (steps * B, N) or len(labels) != steps * B:
        raise ValueError("x must have steps*batch rows")
    shift = shift_for(lr, B)
    y1 = torch.nn.functional.one_hot(torch.as_tensor(labels), C).double()
    xs_raw = to_raw(x)
    w1_raw, w2_raw = to_raw(w1), to_raw(w2)
    peak = max(float(w1_raw.abs().max()), float(w2_raw.abs().max()), float(xs_raw.abs().max())) / SCALE
    if peak >= LIMIT:
        raise RuntimeError(f"values up to {peak:.0f} do not fit in the fixed-point format (limit {LIMIT})")

    # the plaintext side: float on the same quantised numbers, and the fixed-point emulation
    xq = xs_raw / SCALE
    f1, f2, z1_last, z2_float = float_reference(w1_raw / SCALE, w2_raw / SCALE, xq, y1, lr, B, steps)
    sim = FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, lr, "prob", "mse", seed=0)
    helpers = helper_values(sim, augment(xs_raw[:B]), y1[:B])
    emu = FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, lr, "prob", "mse", seed=1)
    z2_emu = torch.cat([emu.step(augment(xs_raw[s * B:(s + 1) * B]), y1[s * B:(s + 1) * B])["z2"] for s in range(steps)])

    write_inputs(xs_raw, y1, w1_raw, w2_raw, helpers)
    progress("compiling the validation run", 0.02)
    full = compile_mode("full", B, N, H, C, shift, steps)
    progress("validation run: training on shares", 0.1)
    out = run_program(full)
    sec = parse_full(out, B, steps, N, H, C)
    check = {
        "steps": steps, "batch": B, "lr": lr, "shift": shift, "lsb": 1.0 / SCALE,
        "z2_vs_float": _err(sec["z2"], z2_float * SCALE),
        "z2_vs_fixed_emulation": _err(sec["z2"], z2_emu),
        "w1_vs_float": _err(sec["w1"], f1 * SCALE), "w2_vs_float": _err(sec["w2"], f2 * SCALE),
        "w1_vs_fixed_emulation": _err(sec["w1"], emu.W1), "w2_vs_fixed_emulation": _err(sec["w2"], emu.W2),
        "w1_moved": _err(sec["w1"], w1_raw), "w2_moved": _err(sec["w2"], w2_raw),
        "z1_last_vs_float": _err(sec["z1"], z1_last * SCALE),
        "pred_agree_with_float": float((sec["z2"].argmax(1) == (z2_float).argmax(1)).double().mean()),
        "costs_of_full": mpc_real.parse_costs(out),
    }

    costs = {"full": mpc_real.parse_costs(out)}
    modes = [m for m, _, _ in PARTS] + ["base", "run"]
    if with_losses:
        modes += ["loss_relunorm", "loss_softmax"]
    modes += ["argmax"]
    names, skipped = {}, {}
    for k, m in enumerate(modes):
        progress(f"compiling {m}", 0.2 + 0.2 * k / len(modes))
        try:
            names[m] = compile_mode(m, B, N, H, C, shift, 1)
        except RuntimeError as e:
            skipped[m] = str(e)
    if with_rn:
        names["run_rn"] = compile_mode("run", B, N, H, C, shift, 1, rn=True)
    pred = None
    if with_infer:
        names["infer"] = compile_mode("infer", B, N, H, C, shift, 1)

    # cost runs use a one-step input file (the validation run above used `steps`)
    write_inputs(xs_raw[:B], y1[:B], w1_raw, w2_raw, helpers)
    todo = [m for m in names if m != "full"]
    for k, m in enumerate(todo):
        progress(f"measuring cost: {m}", 0.45 + 0.5 * k / max(len(todo), 1))
        text = run_program(names[m])
        costs[m] = mpc_real.parse_costs(text)
        if m == "infer":
            pred = parse_pred(text, B)
    for m in ("base", "run", "infer"):                    # the same runs with big preprocessing batches
        if m in names:
            costs[m + "_bigbatch"] = mpc_real.parse_costs(run_program(names[m], BIG_BATCH))
    b = costs["base"]
    delta = lambda m, ref="base": {"rounds": costs[m]["rounds"] - costs[ref]["rounds"],
                                   "global_bytes": costs[m]["global_bytes"] - costs[ref]["global_bytes"],
                                   "party0_bytes": costs[m]["party0_bytes"] - costs[ref]["party0_bytes"]}
    parts = []
    for mode, label, how in PARTS:
        d = delta(mode)
        parts.append({"mode": mode, "name": label, "how": how, "per_step": d})
    total = delta("run")
    sum_bytes = sum(p["per_step"]["global_bytes"] for p in parts)
    sum_rounds = sum(p["per_step"]["rounds"] for p in parts)
    forward_modes = ("fwd1", "relu", "fwd2")
    fwd = {"rounds": sum(delta(m)["rounds"] for m in forward_modes), "global_bytes": sum(delta(m)["global_bytes"] for m in forward_modes)}
    result = {
        "shape": {"batch": B, "n_in": N, "hidden": H, "classes": C, "lr": lr, "shift": shift},
        "fixed_point": {"fractional_bits": FRAC_BITS, "ring_bits": 64, "max_abs": LIMIT, "lsb": 1.0 / SCALE},
        "check": check, "costs": costs, "parts": parts, "total_per_step": total,
        "sum_of_parts": {"rounds": sum_rounds, "global_bytes": sum_bytes},
        "forward_only_per_batch": fwd,
        "protocol": "replicated-ring-party.x (3 parties, honest majority, semi-honest), 64-bit ring",
        "skipped": skipped,
    }
    if with_losses:
        result["loss_alternatives"] = [{"mode": m, "name": n, "how": h, "per_batch": delta(m)} for m, n, h in LOSS_PARTS if m in costs or m == "loss"]
    if "run_rn" in costs:
        result["round_nearest_per_step"] = delta("run_rn")
    if "run_bigbatch" in costs:
        result["per_step_big_preprocessing_batch"] = delta("run_bigbatch", "base_bigbatch")
        if "infer_bigbatch" in costs:
            result["infer_big_preprocessing_batch"] = delta("infer_bigbatch", "base_bigbatch")
    if "argmax" in costs:
        result["argmax_per_batch"] = delta("argmax")
    if pred is not None:
        z2p = FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, lr, "prob", "mse", seed=2).forward(augment(xs_raw[:B]))["z2"]
        result["inference"] = {"predicted": pred, "plain_predicted": z2p.argmax(1).tolist(),
                               "agree": int(sum(1 for a, c in zip(pred, z2p.argmax(1).tolist()) if a == c)), "of": B,
                               "per_batch": delta("infer")}
    result["per_sample"] = {"rounds_per_step": total["rounds"], "bytes_per_sample": total["global_bytes"] / B}
    result["operation_counts"] = operation_counts(B, N, H, C)
    result["epoch_estimate"] = epoch_estimate(total, B, epoch_samples)
    progress("done", 1.0)
    return result


def operation_counts(B, N, H, C):
    """
    Secure operations of ONE training step, counted from the shapes (derived, not measured).
    A matrix product costs one reshare per OUTPUT (the dot product itself is local), a truncation costs far more.
    """
    outputs = {"fwd1": B * H, "fwd2": B * C, "bwd2": (H + 1) * C, "delta1": B * (H + 1), "bwd1": (N + 1) * H}
    trunc = {"fwd1": B * H, "fwd2": B * C, "delta1": B * H, "update": (N + 1) * H + (H + 1) * C}
    local_mults = (B * (N + 1) * H + B * (H + 1) * C + (H + 1) * B * C + B * C * (H + 1) + (N + 1) * B * H)
    return {"comparisons": B * H, "bit_times_value_multiplications": 2 * B * H,
            "matrix_product_outputs": outputs, "matrix_product_outputs_total": sum(outputs.values()),
            "truncations": trunc, "truncations_total": sum(trunc.values()),
            "scalar_multiplications_inside_matrix_products": local_mults,
            "label": "derived from the shapes: the comparison count is B*H, a truncation count is one per output that leaves scale 2^32"}


def epoch_estimate(per_step, batch, samples):
    """ESTIMATE: an epoch is `samples / batch` identical steps (the cost does not depend on the data)."""
    steps = samples / batch
    return {"label": "estimate (steps x measured cost of one step), not a measurement",
            "samples": samples, "steps": steps, "rounds": per_step["rounds"] * steps,
            "global_bytes": per_step["global_bytes"] * steps}


def step_cost(B, N, H, C, lr, steps=1, rn=False, w1=None, w2=None, x=None, labels=None):
    """Cost of `steps` whole SGD steps (mode 'run' minus mode 'base'), with MP-SPDZ's default and with a big preprocessing batch."""
    shift = shift_for(lr, B)
    g = torch.Generator().manual_seed(0)
    w1 = torch.randn(N + 1, H, generator=g, dtype=torch.float64) * 0.05 if w1 is None else w1
    w2 = torch.randn(H + 1, C, generator=g, dtype=torch.float64) * 0.1 if w2 is None else w2
    x = torch.rand(steps * B, N, generator=g, dtype=torch.float64) if x is None else x
    labels = torch.randint(0, C, (steps * B,), generator=g) if labels is None else labels
    y1 = torch.nn.functional.one_hot(torch.as_tensor(labels), C).double()
    zeros = {"z1": torch.zeros(B, H), "m": torch.zeros(B, H), "ha": torch.zeros(B, H + 1), "z2": torch.zeros(B, C),
             "d2": torch.zeros(B, C), "d1": torch.zeros(B, H)}
    write_inputs(to_raw(x), y1, to_raw(w1), to_raw(w2), zeros)
    base = compile_mode("base", B, N, H, C, shift, steps)
    run = compile_mode("run", B, N, H, C, shift, steps, rn)
    out = {}
    for tag, extra in (("default", ()), ("big_preprocessing_batch", BIG_BATCH)):
        b0 = mpc_real.parse_costs(run_program(base, extra))
        r0 = mpc_real.parse_costs(run_program(run, extra))
        out[tag] = {"rounds": r0["rounds"] - b0["rounds"], "global_bytes": r0["global_bytes"] - b0["global_bytes"],
                    "party0_bytes": r0["party0_bytes"] - b0["party0_bytes"], "seconds": r0["seconds"]}
    return {"batch": B, "steps": steps, "round_nearest": rn, "per_run": out}


def run_secure_training(w1, w2, x, labels, lr, batch, steps, evals, n_classes=10, progress=lambda phase, frac: None):
    """
    Train `steps` SGD steps on secret shares (the weights stay shared between the steps), then open the final weights
    (VALIDATION: a real deployment would not) and measure what the trained model is worth. Also measures the real cost of
    the whole run (mode 'run' minus 'base'), which is the measured counterpart of the per-step extrapolation.
    evals: {name: (x_real (n, N), labels)}. The caller must hold mpc_real.RUN_LOCK.
    """
    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    B, C = batch, n_classes
    N, H = w1.shape[0] - 1, w1.shape[1]
    shift = shift_for(lr, B)
    y1 = torch.nn.functional.one_hot(torch.as_tensor(labels), C).double()
    xs_raw, w1_raw, w2_raw = to_raw(x), to_raw(w1), to_raw(w2)
    zeros = {"z1": torch.zeros(B, H), "m": torch.zeros(B, H), "ha": torch.zeros(B, H + 1), "z2": torch.zeros(B, C),
             "d2": torch.zeros(B, C), "d1": torch.zeros(B, H)}
    write_inputs(xs_raw, y1, w1_raw, w2_raw, zeros)

    progress("compiling", 0.02)
    full = compile_mode("full", B, N, H, C, shift, steps)
    base = compile_mode("base", B, N, H, C, shift, steps)
    run = compile_mode("run", B, N, H, C, shift, steps)
    progress(f"training {steps} steps on shares (validation run, opens the final weights)", 0.1)
    t0 = time.time()
    sec = parse_full(run_program(full), B, steps, N, H, C)
    full_seconds = time.time() - t0
    progress("measuring the cost of the same training without opening anything", 0.5)
    costs = {}
    for tag, extra in (("default", ()), ("big_preprocessing_batch", BIG_BATCH)):
        b0 = mpc_real.parse_costs(run_program(base, extra))
        r0 = mpc_real.parse_costs(run_program(run, extra))
        costs[tag] = {"rounds": r0["rounds"] - b0["rounds"], "global_bytes": r0["global_bytes"] - b0["global_bytes"],
                      "party0_bytes": r0["party0_bytes"] - b0["party0_bytes"], "seconds": r0["seconds"]}

    progress("emulation and float reference", 0.8)
    emu = FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, lr, "prob", "mse", seed=1)
    for s in range(steps):
        emu.step(augment(xs_raw[s * B:(s + 1) * B]), y1[s * B:(s + 1) * B])
    f1, f2, _, _ = float_reference(w1_raw / SCALE, w2_raw / SCALE, xs_raw / SCALE, y1, lr, B, steps)

    def fixed_acc(w1r, w2r, xe, ye):
        net = FixedMLP(w1r / SCALE, w2r / SCALE, B, lr, "prob", "mse", seed=3)
        return float((net.predict(augment(to_raw(xe))) == ye).double().mean())

    def float_acc(a1, a2, xe, ye):
        xa = torch.cat([xe.double(), torch.ones(len(xe), 1, dtype=torch.float64)], 1)
        h = torch.relu(xa @ a1)
        pred = (torch.cat([h, torch.ones(len(xe), 1, dtype=torch.float64)], 1) @ a2).argmax(1)
        return float((pred == ye).double().mean())

    acc = {}
    for name, (xe, ye) in evals.items():
        acc[name] = {"initial": fixed_acc(w1_raw, w2_raw, xe, ye), "secure_trained": fixed_acc(sec["w1"], sec["w2"], xe, ye),
                     "fixed_emulation_trained": fixed_acc(emu.W1, emu.W2, xe, ye), "float_trained": float_acc(f1, f2, xe, ye),
                     "n": len(ye)}
    err = {"w1_vs_float": _err(sec["w1"], f1 * SCALE), "w2_vs_float": _err(sec["w2"], f2 * SCALE),
           "w1_vs_fixed_emulation": _err(sec["w1"], emu.W1), "w2_vs_fixed_emulation": _err(sec["w2"], emu.W2),
           "w1_moved": _err(sec["w1"], w1_raw), "lsb": 1.0 / SCALE}
    progress("done", 1.0)
    return {"shape": {"batch": B, "steps": steps, "samples": steps * B, "n_in": N, "hidden": H, "classes": C, "lr": lr, "shift": shift},
            "measured_cost_of_the_whole_run": costs, "validation_run_seconds_on_this_machine": round(full_seconds, 1),
            "weight_errors": err, "accuracy": acc,
            "protocol": "replicated-ring-party.x (3 parties, honest majority, semi-honest), 64-bit ring"}


# ------------------------------------------------------------------------------------ several epochs in one secure run
def run_secure_epochs(w1, w2, x, labels, order, lr, batch, evals, n_classes=10, progress=lambda phase, frac: None):
    """
    Train on shares for len(order) // batch SGD steps. x (n, N) and labels (n,) are shared ONCE; `order` is the public list of
    image indices of all steps (so several epochs cost no extra memory). Opens the final weights (VALIDATION).
    Cost = mode 'efull' minus 'ebase', so it includes opening the final weights (24 bytes per weight).
    The caller must hold mpc_real.RUN_LOCK.
    """
    import mpc_e2e                                       # its runner kills a run before the machine runs out of memory

    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    B, C = batch, n_classes
    N, H = w1.shape[0] - 1, w1.shape[1]
    NIMG, steps = len(x), len(order) // B
    if len(order) != steps * B or min(order) < 0 or max(order) >= NIMG:
        raise ValueError("order must hold whole batches of valid image indices")
    shift = shift_for(lr, B)
    y1 = torch.nn.functional.one_hot(torch.as_tensor(labels), C)
    xs_raw, w1_raw, w2_raw = to_raw(x), to_raw(w1), to_raw(w2)

    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_text(" ".join([_ints(xs_raw), _ints(y1), " ".join(map(str, order))]) + "\n")
    (pd / "Input-P1-0").write_text(_ints(w1_raw) + " " + _ints(w2_raw) + "\n")
    (pd / "Input-P2-0").write_text("")

    names = {}
    for mode in ("efull", "ebase"):
        progress(f"compiling {mode}", 0.02)
        name = "secure_ann-" + "-".join(str(a) for a in (mode, B, N, H, C, shift, steps, NIMG))
        sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
        if not (sch.exists() and sch.stat().st_size > 0 and sch.stat().st_mtime >= PROGRAM.stat().st_mtime):
            cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, *[str(a) for a in (B, N, H, C, shift, steps, NIMG)]]
            code, out = mpc_real.sh(cmd, 1800)
            if code != 0 or not sch.exists():
                raise RuntimeError("MP-SPDZ compile failed: " + out[-600:])
        names[mode] = name

    progress(f"training {steps} steps on shares (silent until it finishes; about 30 s per 78 steps on this machine)", 0.05)
    t0 = time.time()
    text, stats = mpc_e2e.run_mpc(names["efull"], timeout=7200)
    seconds = time.time() - t0
    r1, r0 = mpc_real.parse_costs(text), mpc_real.parse_costs(mpc_e2e.run_mpc(names["ebase"])[0])
    s1, s2 = parse_table(text, "W1", N + 1, H), parse_table(text, "W2", H + 1, C)

    progress("plaintext emulation and float reference on the same order", 0.9)
    emu = FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, lr, "prob", "mse", seed=1)
    idx = torch.tensor(order)
    xa, yd = augment(xs_raw), y1.double()
    f1, f2 = w1_raw / SCALE, w2_raw / SCALE
    for s in range(steps):
        i = idx[s * B:(s + 1) * B]
        emu.step(xa[i], yd[i])
        f1, f2, _, _ = float_reference(f1, f2, xs_raw[i] / SCALE, yd[i], lr, B, 1)

    def accuracy(a1, a2, xe, ye):
        net = FixedMLP(a1 / SCALE, a2 / SCALE, B, lr, "prob", "mse", seed=3)
        return float((net.predict(augment(to_raw(xe))) == ye).double().mean())

    acc = {name: {"secure_trained": accuracy(s1, s2, xe, ye), "fixed_emulation_trained": accuracy(emu.W1, emu.W2, xe, ye),
                  "float_trained": accuracy(f1 * SCALE, f2 * SCALE, xe, ye), "n": len(ye)} for name, (xe, ye) in evals.items()}
    progress("done", 1.0)
    result = {"shape": {"batch": B, "steps": steps, "images": NIMG, "samples": steps * B, "n_in": N, "hidden": H, "classes": C, "lr": lr},
              "measured_cost_of_the_whole_run": {k: r1[k] - r0[k] for k in ("rounds", "global_bytes", "party0_bytes")},
              "cost_note": "efull minus ebase; includes opening the final weights once; MP-SPDZ default preprocessing batch",
              "run_seconds_on_this_machine": round(seconds, 1), "peak_rss_mb_sum": stats.get("peak_rss_mb_sum"),
              "weight_errors": {"w1_vs_float": _err(s1, f1 * SCALE), "w2_vs_float": _err(s2, f2 * SCALE)},
              "accuracy": acc, "protocol": "replicated-ring-party.x (3 parties, honest majority, semi-honest), 64-bit ring"}
    return result, (s1 / SCALE, s2 / SCALE)


def _model_and_data(hidden, inputs, seed=0):
    from ann_model import ANN
    import data
    from config_loader import load_config
    cfg = load_config()
    torch.manual_seed(seed)
    model = ANN(inputs, hidden, 10)
    return cfg, weights_from_ann(model), data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task", choices=["validate", "train", "epochs", "sweep"],
                    help="validate: steps on shares vs plaintext + cost of every operation; "
                         "train: one or more epochs on shares, then the accuracy of the trained model; "
                         "epochs: the same, but each image is shared once, so many epochs fit in memory (use this for > 1); "
                         "sweep: the cost of one step for several batch sizes")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--batches", default="1,4,16,64,128")
    ap.add_argument("--inputs", type=int, default=784)
    ap.add_argument("--lr", type=float, default=0.125)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg, (w1, w2), data = _model_and_data(a.hidden, a.inputs)
    progress = lambda p, f: print(f"[{f:4.0%}] {p}", flush=True)
    if a.task == "validate":
        X, y = data.load_mnist(train=True)
        x, labels = X[:a.steps * a.batch, :a.inputs], y[:a.steps * a.batch]
        with mpc_real.RUN_LOCK:
            r = run_secure_ann(w1, w2, x, labels, a.lr, a.batch, a.steps, progress=progress)
        show = ("shape", "check", "total_per_step", "epoch_estimate")
    elif a.task == "train":
        splits = data.make_splits(cfg)
        (xtr, ytr) = splits["train"]
        shuffler = torch.Generator().manual_seed(0)              # the same order as experiments/secure_ann/study.py, seed 0
        idx = torch.cat([torch.randperm(len(xtr), generator=shuffler)[:len(xtr) // a.batch * a.batch] for _ in range(a.epochs)])
        steps = len(idx) // a.batch if a.steps == 1 else a.steps
        idx = idx[:steps * a.batch]
        evals = {"validation": splits["val"], "test": splits["test"]}
        with mpc_real.RUN_LOCK:
            r = run_secure_training(w1, w2, xtr[idx], ytr[idx], a.lr, a.batch, steps, evals, progress=progress)
        show = tuple(r)
    elif a.task == "epochs":
        splits = data.make_splits(cfg)
        (xtr, ytr) = splits["train"]
        shuffler = torch.Generator().manual_seed(0)              # the same order as `train` and experiments/secure_ann/study.py
        order = torch.cat([torch.randperm(len(xtr), generator=shuffler)[:len(xtr) // a.batch * a.batch] for _ in range(a.epochs)]).tolist()
        with mpc_real.RUN_LOCK:
            r, (t1, t2) = run_secure_epochs(w1, w2, xtr, ytr, order, a.lr, a.batch,
                                            {"validation": splits["val"], "test": splits["test"]}, progress=progress)
        r["shape"]["epochs"] = a.epochs
        if a.out:
            from pathlib import Path
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w1": t1, "w2": t2}, Path(a.out).with_suffix(".pt"))     # the opened model, for the dashboard
        show = tuple(r)
    else:
        rows = []
        with mpc_real.RUN_LOCK:
            for B in [int(v) for v in a.batches.split(",")]:
                row = step_cost(B, a.inputs, a.hidden, 10, B / 256)             # lr/B = 2^-8 for every B
                rows.append(row)
                print(json.dumps(row), flush=True)
        r = {"hidden": a.hidden, "inputs": a.inputs, "lr_over_batch": 1 / 256, "rows": rows}
        show = tuple(r)
    text = json.dumps(r, indent=1)
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(json.dumps({k: r[k] for k in show}, indent=1))


if __name__ == "__main__":
    main()
