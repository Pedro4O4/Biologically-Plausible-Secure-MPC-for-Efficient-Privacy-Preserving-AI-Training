"""
Secure readout: a supervised linear classifier (100 hidden spike counts -> 10 classes) trained on secret shares.

Roles (3 parties, replicated ring, 64-bit, fixed point with 16 fractional bits), as in Phases 6-7:
    party 0  data owner  : hidden spike counts (integers 0..T) and the labels (one-hot bits)
    party 1  model owner : the readout weights and bias
    party 2  no input, takes part in every computation

This module has two halves.

1. A PLAINTEXT EMULATION of exactly the integer arithmetic of mpc/secure_readout.mpc (raw fixed-point integers with
   16 fractional bits, probabilistic truncation emulated by stochastic rounding) next to a float reference. It is how the
   approximations of softmax / cross-entropy are compared on accuracy BEFORE any of them is paid for in MPC.
2. The MPC runner: write inputs, compile, run, parse, validate the secure result against the emulation and measure
   cost(operation) = cost(mode) - cost("base") (rounds and bytes, all three parties summed).

Parametrisation (identical to the dashboard's LinearReadout, written in the units of the integer spike counts):
    LinearReadout scores  z = (counts / T) @ W_f + b.    Here   z = counts @ W_c + b   with   W_c = W_f / T.
    One SGD step of the same loss, in counts units:  W_c -= lr * counts^T (p - y) / B,   b -= lr * sum(p - y) / B.
    This equals LinearReadout with W_f = T * W_c, a learning rate lr * T^2 for W_f and lr for b (tests/test_mpc_readout.py).
    The bias is the weight of a constant feature 1, stored as the last column of the weight matrix.
"""

import math
import os
import random
import re
import signal
import socket
import subprocess
import time

import torch

import mpc_real

SPDZ, PROGRAM = mpc_real.SPDZ, mpc_real.ROOT / "mpc" / "secure_readout.mpc"
F = 16
SCALE = 1 << F
LIMIT = 2 ** 15                        # sfix(16, 31): magnitudes must stay below 2^15
SHIFT = 24                             # the learning-rate constant is an integer K / 2^24
POLY_R = 4                             # polysoftmax: (1 + d/16)^16
LOG2E_RAW = int(round(math.log2(math.e) * SCALE))
FEATURE_SEEDS = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}      # the dashboard's encoding seeds

# (algo, short name, how the error p - y is obtained)
ALGOS = (
    ("softmax", "exact softmax", "stable softmax: maximum, exp (MP-SPDZ exp2_fx), one secure division per sample"),
    ("polysoftmax", "softmax, polynomial exp", "exp(d) ~ (1 + d/16)^16 (4 squarings, base clamped at 0), division as above"),
    ("hardsig", "hard sigmoid (one-vs-all)", "p = clip(0.5 + z, 0, 1): two comparisons per score, no division"),
    ("mse", "squared error (one-vs-all)", "E = z - y: no nonlinearity, no comparison"),
    ("perceptron", "perceptron (argmax)", "E = onehot(argmax z) - y: C-1 comparisons per sample"),
)


# ============================================================================ features
def compute_features(cfg=None, stdp_path=None):
    """Hidden spike counts (integers 0..T) of the dashboard's STDP layer on train / val / test, with the dashboard's seeds."""
    from config_loader import load_config
    from data import make_splits
    from encoding import rate_encode
    from lif_model import LIFLayer
    cfg = cfg or load_config()
    stdp_path = stdp_path or mpc_real.ROOT / "results" / "stdp" / "model.pt"
    a, T = cfg["architecture"], cfg["simulation"]["num_steps"]
    layer = LIFLayer(a["num_inputs"], a["num_hidden"], cfg["neuron"], cfg["seed"])
    ck = torch.load(stdp_path)
    layer.W, layer.theta = ck["W"], ck["theta"]
    splits = make_splits(cfg)
    out = {}
    for name, seed in FEATURE_SEEDS.items():
        X, y = splits[name]
        chunks = []
        for i in range(0, len(X), 500):
            torch.manual_seed(seed + i)
            spikes = torch.stack([rate_encode(x, T) for x in X[i:i + 500]], dim=1)
            chunks.append(layer.spike_counts(spikes, threshold=cfg["learning"]["threshold"]))
        out[name] = (torch.cat(chunks).to(torch.int64), y)
    out["T"] = T
    return out


def load_features(cache=None):
    """compute_features(), cached in results/experiments/secure_readout/features.pt (small: integer counts)."""
    cache = cache or mpc_real.ROOT / "results" / "experiments" / "secure_readout" / "features.pt"
    if cache.exists():
        ck = torch.load(cache)
        return {**{k: (ck[k + "_x"].to(torch.int64), ck[k + "_y"]) for k in FEATURE_SEEDS}, "T": ck["T"]}
    f = compute_features()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{k + "_x": f[k][0].to(torch.uint8) for k in FEATURE_SEEDS}, **{k + "_y": f[k][1] for k in FEATURE_SEEDS}, "T": f["T"]}, cache)
    return f


# ============================================================================ emulation of the secure arithmetic
def trunc(v, m, mode="stochastic", gen=None):
    """Right shift of an int64 tensor by m bits. 'stochastic' = MP-SPDZ's default probabilistic truncation
    (floor + 1 with probability (v mod 2^m) / 2^m), 'floor' = plain shift, 'nearest' = round half up."""
    if mode == "floor":
        return v >> m
    if mode == "nearest":
        return (v + (1 << (m - 1))) >> m
    return (v + torch.randint(0, 1 << m, v.shape, generator=gen, dtype=torch.int64)) >> m


def lr_constant(lr, B):
    """The public integer K with lr / B ~ K / 2^24 and the learning rate the secure program really uses."""
    k = int(round(lr / B * (1 << SHIFT)))
    return k, k * B / (1 << SHIFT)


def _fx_mul(a, b, mode, gen):
    return trunc(a * b, F, mode, gen)


def error_fx(algo, Z, Y, mode="stochastic", gen=None):
    """Raw error matrix E (B x C, int64) from raw scores Z and 0/1 labels Y: the secure program's arithmetic, operation by operation."""
    if algo == "mse":
        return Z - Y * SCALE
    if algo == "hardsig":
        p = torch.where(Z < -SCALE // 2, torch.zeros_like(Z), torch.where(Z > SCALE // 2, torch.full_like(Z, SCALE), Z + SCALE // 2))
        return p - Y * SCALE
    if algo == "perceptron":
        oh = torch.zeros_like(Z)
        oh[torch.arange(len(Z)), Z.argmax(1)] = 1                  # torch: the first maximum on ties, as the tournament
        return (oh - Y) * SCALE
    d = Z - Z.max(1, keepdim=True).values
    if algo == "softmax":
        a = trunc(d * LOG2E_RAW, F, mode, gen).double() / SCALE     # exponent of 2; underflow gives 0 (zero_output)
        e = torch.round(torch.exp2(a) * SCALE).to(torch.int64)
    elif algo == "polysoftmax":
        base = SCALE + trunc(d * (SCALE >> POLY_R), F, mode, gen)    # 1 + d/16
        e = base * (base > 0)
        for _ in range(POLY_R):
            e = _fx_mul(e, e, mode, gen)
    else:
        raise ValueError(algo)
    inv = torch.round(float(SCALE) * SCALE / e.sum(1, keepdim=True).double()).to(torch.int64)        # 1 / sum, raw
    return _fx_mul(e, inv, mode, gen) - Y * SCALE


def error_float(algo, Z, Y):
    """The same error functions in float64 (no quantisation): Z (B x C), Y (B x C) 0/1."""
    if algo == "mse":
        return Z - Y
    if algo == "hardsig":
        return (Z + 0.5).clamp(0, 1) - Y
    if algo == "perceptron":
        oh = torch.zeros_like(Z)
        oh[torch.arange(len(Z)), Z.argmax(1)] = 1
        return oh - Y
    d = Z - Z.max(1, keepdim=True).values
    if algo == "softmax":
        e = torch.exp(d)
    elif algo == "polysoftmax":
        e = (1 + d / (1 << POLY_R)).clamp_min(0) ** (1 << POLY_R)
    else:
        raise ValueError(algo)
    return e / e.sum(1, keepdim=True) - Y


def augment(Xc):
    """(B, H) counts -> (B, H + 1): a constant 1 feature for the bias."""
    return torch.cat([Xc, torch.ones(len(Xc), 1, dtype=Xc.dtype)], dim=1)


def one_hot(y, C):
    return torch.nn.functional.one_hot(y, C).to(torch.int64)


def step_fx(algo, Wt, Xc, y, K, mode="stochastic", gen=None, fold=False):
    """One secure SGD step on raw weights Wt (C x (H+1), int64). Returns the new weights (the input is not modified).
    fold=True: the (B x C) errors are scaled by K and truncated first, then multiplied exactly with the counts."""
    Xa = augment(Xc)
    Z = Xa @ Wt.T                                                   # exact: integer counts x raw weights
    E = error_fx(algo, Z, one_hot(y, Wt.shape[0]), mode, gen)
    if fold:
        return Wt - trunc(E * K, SHIFT, mode, gen).T @ Xa
    G = E.T @ Xa                                                    # exact, C x (H+1)
    return Wt - trunc(G * K, SHIFT, mode, gen)


def step_float(algo, Wt, Xc, y, lr):
    Xa = augment(Xc).double()
    E = error_float(algo, Xa @ Wt.T, one_hot(y, Wt.shape[0]).double())
    return Wt - lr / len(Xc) * (E.T @ Xa)


def make_order(n_samples, B, epochs, seed):
    """(S, B) sample indices: a new permutation every epoch, the last partial batch of an epoch is dropped (compile-time batch size)."""
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        rows.append(perm[: n_samples // B * B].reshape(-1, B))
    return torch.cat(rows)


def evaluate(Wt, Xc, y, T=None):
    """Accuracy of weights Wt (C x (H+1); raw int64 or float) on counts Xc. Scores in float; Wt raw is divided by 2^16."""
    W = Wt.double() / (SCALE if Wt.dtype == torch.int64 else 1)
    Z = augment(Xc).double() @ W.T
    return float((Z.argmax(1) == y).double().mean())


def train(algo, Xtr, ytr, order, lr, arith="fx", mode="stochastic", seed=0, H=None, C=10, Wt0=None, probe=None, probe_every=0, fold=False):
    """
    Train over the batches in `order` (S x B indices into Xtr). arith = 'fx' (the secure arithmetic emulated) or 'float'.
    probe(Wt, step) is called every probe_every steps. Returns the final weights (int64 raw for 'fx', float64 for 'float').
    """
    H = Xtr.shape[1]
    B = order.shape[1]
    gen = torch.Generator().manual_seed(seed)
    if arith == "fx":
        K, _ = lr_constant(lr, B)
        Wt = torch.zeros(C, H + 1, dtype=torch.int64) if Wt0 is None else Wt0.clone()
    else:
        Wt = torch.zeros(C, H + 1, dtype=torch.float64) if Wt0 is None else Wt0.clone().double()
    for s in range(len(order)):
        idx = order[s]
        Wt = step_fx(algo, Wt, Xtr[idx], ytr[idx], K, mode, gen, fold) if arith == "fx" else step_float(algo, Wt, Xtr[idx], ytr[idx], lr)
        if probe and probe_every and (s + 1) % probe_every == 0:
            probe(Wt, s + 1)
    return Wt


# ============================================================================ the secure runs
FLAGS = ("rn", "tp", "fold")


def schedule_name(mode, algo, H, C, B, S, lr, flags=()):
    parts = [mode, algo, H, C, B, S, lr] + [f for f in FLAGS if f in flags]
    return "secure_readout-" + "-".join(str(p) for p in parts)


def compile_mode(mode, algo, H, C, B, S, lr, flags=()):
    """flags: any of 'rn' (round-to-nearest truncation), 'tp' (protocol-level truncation), 'fold' (truncate the errors, not the update)."""
    name = schedule_name(mode, algo, H, C, B, S, lr, flags)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, algo, str(H), str(C), str(B), str(S), str(lr)] + [f for f in FLAGS if f in flags]
    code, out = mpc_real.sh(cmd, 1800)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-600:])
    return name


def write_inputs(Xs, Ys, Wt, ZS=None, E0=None):
    """
    Xs (S, B, H) integer counts, Ys (S, B) labels, Wt (C, H+1) raw int64 weights. ZS, E0 (C, B) raw helper matrices
    for the one-operation modes (zeros if not given). Party 0 gets the data, party 1 the model.
    """
    mpc_real.ensure_ssl()
    S, B, H = Xs.shape
    C = Wt.shape[0]
    zeros = torch.zeros(C, B, dtype=torch.int64)
    ZS = zeros if ZS is None else ZS
    E0 = zeros if E0 is None else E0
    X = torch.cat([Xs, torch.zeros(S, B, 1, dtype=Xs.dtype)], dim=2)                   # the secure program overwrites column H with 1
    Yt = one_hot(Ys.reshape(-1), C).reshape(S, B, C).permute(0, 2, 1)                  # (S, C, B), class-major
    flat = lambda t: " ".join(str(int(v)) for v in t.reshape(-1).tolist())
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_text(flat(X) + " " + flat(Yt) + "\n")
    (pd / "Input-P1-0").write_text(" ".join([flat(Wt), flat(ZS), flat(E0)]) + "\n")
    (pd / "Input-P2-0").write_text("")


def parse_matrix(text, tag, rows, cols):
    """Lines '<tag> i: v v v ...' -> int64 tensor (rows x cols)."""
    out = []
    for i in range(rows):
        m = re.search(rf"^{tag} {i}:(.*)$", text, re.M)
        if not m:
            raise RuntimeError(f"secure run printed an incomplete {tag} table")
        row = [int(v) for v in m.group(1).split()]
        if len(row) != cols:
            raise RuntimeError(f"secure run printed a malformed {tag} row")
        out.append(row)
    return torch.tensor(out, dtype=torch.int64)


def parse_preds(text, B):
    got = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"^PRED (\d+) (-?\d+)", text, re.M)}
    if sorted(got) != list(range(B)):
        raise RuntimeError("secure run printed an incomplete prediction list")
    return torch.tensor([got[i] for i in range(B)])


PREPROC_BATCH = None        # None = MP-SPDZ's default preprocessing batch (10,000); 1000000 = the "big batch" convention of src/mpc_ann.py


def _free_port():
    """A base port whose three party ports (pn, pn+1, pn+2) can all be bound right now. Range 21000-31900: above the 10000-20000 that
    ring.sh uses (another job may hold one of those) and below Linux's ephemeral range (32768+), which other processes' outgoing
    connections occupy at random."""
    for _ in range(200):
        pn = random.randint(21000, 31900)
        socks, ok = [], True
        for k in range(3):
            sk = socket.socket()
            socks.append(sk)                      # closed below even when the bind fails
            try:
                sk.bind(("0.0.0.0", pn + k))
            except OSError:
                ok = False
                break
        for sk in socks:
            sk.close()
        if ok:
            return pn
    raise RuntimeError("no free port range found")


def run_mpc(name, timeout=120, tries=3):
    """
    Run `Scripts/ring.sh <name>` (3 parties on this machine). ring.sh picks a random port in 10000-20000, which can collide
    with another job on the same machine and then hangs; so this picks its own free port range (21000-31900), kills the whole process
    group on a timeout and tries again. The rounds MP-SPDZ prints include the rounds of preprocessing, generated in batches of 10,000
    (default); set PREPROC_BATCH = 1000000 (`-b 1000000`, as src/mpc_ann.py::BIG_BATCH) to see the online depth better. A run can still hang when a party dies at start-up ("error in network setup: insufficient
    data", seen once with another job's traffic on the machine); the short default timeout bounds the loss. Returns MP-SPDZ's text.
    """
    last = ""
    for _ in range(tries):
        p = subprocess.Popen(["bash", "Scripts/ring.sh", name] + (["-b", str(PREPROC_BATCH)] if PREPROC_BATCH else []), cwd=SPDZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PORT": str(_free_port())}, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            last = "timeout"
            continue
        if mpc_real.parse_costs(out):
            return out
        last = out[-400:]
        time.sleep(1)
    raise RuntimeError(f"MP-SPDZ run '{name}' failed: {last}")


def cost_of(text):
    c = mpc_real.parse_costs(text)
    if c is None:
        raise RuntimeError("could not read the costs of the secure run")
    return c


def diff(c, base):
    return {"rounds": c["rounds"] - base["rounds"], "global_bytes": c["global_bytes"] - base["global_bytes"],
            "party0_bytes": c["party0_bytes"] - base["party0_bytes"]}


def helper_matrices(algo, Wt, Xc, y, K, mode="stochastic", gen=None):
    """ZS (scores) and E0 (error) of a real batch, as raw (C x B) matrices: realistic helper inputs for the one-operation modes."""
    Xa = augment(Xc)
    Z = Xa @ Wt.T
    E = error_fx(algo, Z, one_hot(y, Wt.shape[0]), mode, gen)
    return Z.T.contiguous(), E.T.contiguous()


def _emul_mode(flags):
    return "nearest" if "rn" in flags else "stochastic"


def check_range(B, lr, xmax, wmax=0.0):
    """Refuse parameters whose integers cannot fit: the ring has 64 bits, the truncation is specified for 62-bit values (see sfix)."""
    K, _ = lr_constant(lr, B)
    if K < 1:
        raise RuntimeError(f"lr / B = {lr / B:g} is below 2^-24: the learning-rate constant rounds to zero")
    bound = B * xmax * 2 * SCALE * K                      # |counts^T E| <= B * xmax * 2 (|E| <= 2 in value) times K
    if bound >= 2 ** 60:
        raise RuntimeError(f"the weight update could reach {bound:.3g} >= 2^60: lower the learning rate or the batch")
    if wmax >= LIMIT:
        raise RuntimeError(f"weights up to {wmax:.0f} do not fit in the fixed-point format (limit {LIMIT})")


def run_predict(H, C, B, Xc, Wt, flags=()):
    """Secure scores and argmax of one batch; OPENS the predicted class of every sample (VALIDATION ONLY)."""
    write_inputs(Xc[None], torch.zeros(1, B, dtype=torch.int64), Wt)
    return parse_preds(run_mpc(compile_mode("predcheck", "mse", H, C, B, 1, 0.1, flags)), B)


def measure_ops(algo, H, C, B, lr, Xc, y, Wt, flags=(), modes=("fwd", "err", "grad", "step", "predict"), progress=lambda m: None):
    """
    cost(operation) = cost(mode) - cost("base") for ONE batch (S = 1), on a real batch (Xc (B,H) counts, y (B,), Wt raw weights).
    The helper matrices of the one-operation modes (ZS = scores, E0 = errors) come from the emulation on the same batch.
    Returns {mode: {"rounds", "global_bytes", "party0_bytes"}, "base": the cost of sharing the inputs and opening one value}.
    """
    K, _ = lr_constant(lr, B)
    ZS, E0 = helper_matrices(algo, Wt, Xc, y, K, _emul_mode(flags))
    write_inputs(Xc[None], y[None], Wt, ZS, E0)
    costs = {m: cost_of(run_mpc(compile_mode(m, algo, H, C, B, 1, lr, flags))) for m in ("base",) + tuple(modes)}
    return {"base": costs["base"], **{m: diff(costs[m], costs["base"]) for m in modes}}


def check_error(algo, H, C, B, lr, Z, y, flags=()):
    """Open the error matrix of the secure program on raw scores Z (B x C) and compare it with the emulation and with float."""
    write_inputs(torch.zeros(1, B, H, dtype=torch.int64), y[None], torch.zeros(C, H + 1, dtype=torch.int64), Z.T.contiguous(), None)
    out = run_mpc(compile_mode("errcheck", algo, H, C, B, 1, lr, flags))
    E = parse_matrix(out, "E", C, B).T
    Yh = one_hot(y, C)
    Eref = error_fx(algo, Z, Yh, "nearest")
    Efl = error_float(algo, Z.double() / SCALE, Yh.double())
    return {"max_lsb_vs_emulation": int((E - Eref).abs().max()), "max_abs_vs_float": float((E.double() / SCALE - Efl).abs().max()),
            "score_min": float(Z.min()) / SCALE, "score_max": float(Z.max()) / SCALE}


def run_training(algo, H, C, B, S, lr, Xtr, ytr, order, Wt0, flags=(), opened=True, cost=True, seed=0, timeout=240):
    """
    S secure SGD steps on the batches `order` (S x B indices into Xtr/ytr) starting from raw weights Wt0.
    opened=True: the 'full' run OPENS the final weights (VALIDATION ONLY) and they are compared with the emulation of the same
    integer arithmetic and with the float reference. cost=True: the 'run' mode (opens one aggregate) minus 'base' (same inputs).
    Returns a dict; "weights" holds the opened weights.
    """
    assert order.shape == (S, B)
    check_range(B, lr, float(Xtr.max()), float(Wt0.abs().max()) / SCALE)
    write_inputs(Xtr[order], ytr[order], Wt0)
    out = {"algo": algo, "H": H, "C": C, "B": B, "S": S, "lr": lr, "lr_effective": lr_constant(lr, B)[1], "flags": list(flags)}
    if opened:
        t = time.time()
        text = run_mpc(compile_mode("full", algo, H, C, B, S, lr, flags), timeout=timeout)
        W = parse_matrix(text, "W", C, H + 1)
        out["seconds_full"] = round(time.time() - t, 1)
        out["weights"] = W
        out["full_cost"] = cost_of(text)
        emu = train(algo, Xtr, ytr, order, lr, arith="fx", mode=_emul_mode(flags), seed=seed, Wt0=Wt0, fold="fold" in flags)
        flt = train(algo, Xtr, ytr, order, lr, arith="float", Wt0=Wt0.double() / SCALE)
        out["check"] = {"max_lsb_vs_emulation": int((W - emu).abs().max()), "mean_lsb_vs_emulation": float((W - emu).abs().double().mean()),
                        "max_abs_vs_float": float((W.double() / SCALE - flt).abs().max()), "max_weight": float(W.abs().max()) / SCALE}
    if cost:
        run_c = cost_of(run_mpc(compile_mode("run", algo, H, C, B, S, lr, flags), timeout=timeout))
        base_c = cost_of(run_mpc(compile_mode("base", algo, H, C, B, S, lr, flags), timeout=timeout))
        out["cost"] = diff(run_c, base_c)
        out["inputs_cost"] = base_c
    return out

