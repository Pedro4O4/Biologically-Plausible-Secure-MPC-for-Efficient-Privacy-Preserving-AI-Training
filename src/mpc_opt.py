"""
Stage 5 (worker F): the optimisation variants of the secure STDP chain (mpc/secure_stdp_opt.mpc), measured in ONE harness.

Every variant is the same program compiled with a different set of flags (see the header of mpc/secure_stdp_opt.mpc):
    tl  trace + lr as public constants (local, one truncation instead of three)      exact up to the quantisation of the constants
    cl  lower clamp only                                                             CHANGES the rule when a weight is above w_max
    ck  24-bit comparisons in both clamps                                            exact (range proven: weights >= 0, column sum w_norm)
    nn  never rescale the columns                                                    CHANGES the rule (accuracy measured in plaintext)
    wp  pending write-back (one matrix product per image instead of one per step)    exact (integer arithmetic only)
    nt  rescale only the columns that won                                            exact if every column starts the image at w_norm
    rn  round-to-nearest truncation, tp  program.use_trunc_pr                        trade-off variants (threat-model L7)

The runner reuses the helpers of src/mpc_train.py (plaintext chain, input files, parsing, comparison) and of src/mpc_ann.py
(run with a big preprocessing batch). cost(chain) = cost(run) - cost(base), in both round conventions: MP-SPDZ's default
preprocessing batch (10,000) and `-b 1000000`. Bytes are the sum over the three parties; compare rounds only inside one convention.

Also here: EMULATIONS of the arithmetic of the variants in plaintext (no MP-SPDZ), used by the tests and by the experiments to
separate "the arithmetic of the variant" from "a winner flipped".
"""

import torch

import mpc_ann
import mpc_lif
import mpc_real
import mpc_train

SPDZ, PROGRAM = mpc_real.SPDZ, mpc_real.ROOT / "mpc" / "secure_stdp_opt.mpc"
SCALE, SCALE24 = 2 ** 16, 2 ** 24
BIG = mpc_ann.BIG_BATCH
ALL_FLAGS = ("tl", "cl", "ck", "wp", "nt", "nn", "rn", "tp")


# ---------------------------------------------------------------- compile and run
def schedule_name(mode, NI, T, N, H, args, flags):
    return "secure_stdp_opt-" + "-".join(str(p) for p in [mode, NI, T, N, H, *args, *sorted(flags)])


def compile_mode(mode, NI, T, N, H, args, flags=()):
    for f in flags:
        if f not in ALL_FLAGS:
            raise ValueError(f"unknown flag {f}")
    name = schedule_name(mode, NI, T, N, H, args, flags)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, str(NI), str(T), str(N), str(H),
           *[str(a) for a in args], *sorted(flags)]
    code, out = mpc_real.sh(cmd, 3600)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-1500:])
    return name


def check_preconditions(layer, learn, T, flags):
    """The optimisations are only correct under the assumptions written in mpc/secure_stdp_opt.mpc; refuse to run otherwise."""
    flags = set(flags)
    W = layer.W
    if float(learn["mu"]) != 1.0:
        raise RuntimeError("the secure program implements the soft bound with mu = 1 only")
    if "tl" in flags:
        k_max = float(learn["lr"]) * ((1 - float(learn["trace_decay"]) ** T) / (1 - float(learn["trace_decay"])) - float(learn["x_target"]))
        if k_max >= 1.0 or float(learn["lr"]) * float(learn["x_target"]) >= 1.0:
            raise RuntimeError("tl: lr * (trace - x_target) must stay below 1 (the product A * (w_max - w) is sized for it)")
    if "ck" in flags:
        if float(W.min()) < 0 or float(W.max()) * 1.05 >= 2 ** 7:
            raise RuntimeError("ck: 24-bit comparisons need 0 <= weights and weights * 1.05 < 128")
    if "nt" in flags:
        sums = W.sum(0)
        if float((sums - layer.w_norm).abs().max()) > 1e-3 * float(layer.w_norm):
            raise RuntimeError("nt: every column must sum to w_norm at the start (the columns that do not win are not rescaled)")


def run_variant(layer, learn, spike_list, flags=(), validate=True, measure_cost=True, big=True, progress=lambda p, f: None):
    """
    Same contract as mpc_train.train_secure_stdp, for the program with `flags`. The caller must hold mpc_real.RUN_LOCK.
    Returns {"check": ..., "costs": {"default": {...}, "big": {...}}, "per_image": ..., ...}.
    """
    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    T, N = spike_list[0].shape
    NI, H = len(spike_list), layer.n_hid
    args = mpc_train._args(layer, learn)
    flags = tuple(sorted(flags))
    check_preconditions(layer, learn, T, flags)
    progress("plaintext reference chain", 0.01)
    norm = "nn" not in flags                                    # 'nn' changes the rule: its reference must not rescale either
    plain = mpc_train.plain_chain(layer, learn, spike_list) if norm else plain_chain_no_rescale(layer, learn, spike_list)
    mpc_train.write_inputs(spike_list, layer.W, layer.theta)
    res = {"flags": list(flags), "images": NI, "T": T, "n_in": N, "H": H, "spdz_root": str(SPDZ)}
    if validate:
        progress(f"compiling full {flags}", 0.05)
        name = compile_mode("full", NI, T, N, H, args, flags)
        progress("validation run", 0.3)
        out = mpc_lif.run_program(name)
        winners, thetas, Ws = mpc_train.parse_full(out, NI, T, N, H)
        forced = (mpc_train.plain_chain(layer, learn, spike_list, forced=winners) if norm
                  else plain_chain_no_rescale(layer, learn, spike_list, forced=winners))
        res["check"] = mpc_train.compare(plain, forced, winners, thetas, Ws)
        res["secure"] = {"W": Ws, "theta": thetas[-1], "winners": winners}
        res["costs_full"] = mpc_real.parse_costs(out)
    if measure_cost:
        names = {m: compile_mode(m, NI, T, N, H, args, flags) for m in ("base", "run")}
        costs = {}
        for tag, extra in (("default", ()),) + ((("big", BIG),) if big else ()):
            progress(f"measuring cost ({tag})", 0.6)
            b = mpc_real.parse_costs(mpc_ann.run_program(names["base"], extra))
            r = mpc_real.parse_costs(mpc_ann.run_program(names["run"], extra))
            costs[tag] = {"rounds": r["rounds"] - b["rounds"], "global_bytes": r["global_bytes"] - b["global_bytes"],
                          "party0_bytes": r["party0_bytes"] - b["party0_bytes"], "seconds_one_machine": r["seconds"]}
        res["costs"] = costs
        res["per_image"] = {t: {"rounds": c["rounds"] / NI, "global_bytes": c["global_bytes"] / NI} for t, c in costs.items()}
    return res


# ---------------------------------------------------------------- plaintext emulation of the variants
def _trunc(v, m, mode="nearest", gen=None):
    """Integer truncation by m bits of a float64 tensor holding integers (exact below 2^53)."""
    if mode == "nearest":
        u = 0.5
    elif mode == "floor":
        u = 0.0
    else:                                                          # probabilistic: floor(v / 2^m + uniform(0, 1))
        u = torch.rand(v.shape, generator=gen, dtype=torch.float64)
    return torch.floor(v / 2.0 ** m + u)


def emulate_chain(layer, learn, spike_list, flags=(), trunc="nearest", seed=0, forced=None):
    """
    The arithmetic of mpc/secure_stdp_opt.mpc on plaintext integers (raw fixed point, 16 fractional bits), for the flags that
    change the arithmetic: tl, cl, nt. (wp and ck do not change the result: they are exact restructurings / range-proven.)
    trunc: "nearest", "floor" or "prob". forced: winners to follow (as in mpc_train.plain_chain).
    Returns {"W", "theta", "winners"} with real numbers (raw / 2^16).
    """
    flags = set(flags)
    gen = torch.Generator().manual_seed(seed)
    q = lambda x: torch.round(torch.as_tensor(x, dtype=torch.float64) * SCALE)
    W, th = q(layer.W), q(layer.theta)
    N, H = W.shape
    beta_r, decay_r, thr_r = int(q(layer.beta)), int(q(learn["trace_decay"])), int(q(learn["threshold"]))
    lr_r, xt_r, wmax_r, tp_r, wn_r = int(q(learn["lr"])), int(q(learn["x_target"])), int(q(learn["w_max"])), int(q(learn["theta_plus"])), int(q(layer.w_norm))
    T = spike_list[0].shape[0]
    pw24 = [round(float(learn["lr"]) * float(learn["trace_decay"]) ** j * SCALE24) for j in range(T)]
    xt24 = round(float(learn["lr"]) * float(learn["x_target"]) * SCALE24)
    winners = []
    for img, spikes in enumerate(spike_list):
        s_all = spikes.double()
        u, tr = torch.zeros(H, dtype=torch.float64), torch.zeros(N, dtype=torch.float64)
        row, touched = [], []
        for t in range(T):
            s = s_all[t]
            if "tl" in flags:
                A = sum(s_all[k] * pw24[t - k] for k in range(t + 1)) - xt24            # raw, 24 fractional bits
            else:
                tr = _trunc(tr * decay_r, 16, trunc, gen) + s * SCALE
            u = _trunc(u * beta_r, 16, trunc, gen) + s @ W
            margin = u - (thr_r + th)
            fired = margin >= 0
            if forced is None:
                j = int(torch.where(fired, margin, torch.full_like(margin, -1e18)).argmax()) if fired.any() else -1
            else:
                j = int(forced[img][t])
            if j >= 0:
                col = W[:, j].clone()
                if "tl" in flags:
                    delta = _trunc(A * (wmax_r - col), 24, trunc, gen)
                else:
                    a = _trunc((tr - xt_r * 1.0) * lr_r, 16, trunc, gen)
                    delta = _trunc(a * (wmax_r - col), 16, trunc, gen)
                new = col + delta
                new = torch.where(new < 0, torch.zeros_like(new), new)
                if "cl" not in flags:
                    new = torch.where(new > wmax_r, torch.full_like(new, wmax_r), new)
                W[:, j] = new
                th[j] += tp_r
                u = torch.zeros_like(u)
                touched.append(j)
            row.append(j)
        cols = [] if "nn" in flags else sorted(set(touched)) if "nt" in flags else range(H)
        for c in cols:
            sm = W[:, c].sum()
            if sm > 0:
                f = torch.round(wn_r * SCALE / sm)                           # the factor, 16 fractional bits
                W[:, c] = _trunc(W[:, c] * f, 16, trunc, gen)
        winners.append(row)
    return {"W": W / SCALE, "theta": th / SCALE, "winners": winners}


# ---------------------------------------------------------------- plaintext reference without the rescaling ('nn')
def plain_chain_no_rescale(layer, learn, spike_list, forced=None):
    """mpc_train.plain_chain with the per-image rescaling to w_norm left out (the reference of the 'nn' variant). Same return value."""
    W, theta = layer.W.clone(), layer.theta.clone()
    n_in, H = W.shape
    winners, thetas, risks, peak = [], [], [], 0.0
    for k, spikes in enumerate(spike_list):
        u, trace = torch.zeros(H), torch.zeros(n_in)
        row = []
        for t in range(spikes.shape[0]):
            s_in = spikes[t]
            trace = learn["trace_decay"] * trace + s_in
            u = layer.beta * u + s_in @ W
            thr = learn["threshold"] + theta
            fired = u >= thr
            m = u - thr
            top = torch.topk(m, 2).values if H > 1 else torch.cat([m, m - 1e9])
            m1, m2 = float(top[0]), float(top[1])
            risks.append(abs(m1) if m1 < 0 else min(m1, m1 - m2))
            peak = max(peak, float(u.abs().max()))
            if forced is None:
                j = int(torch.where(fired, m, torch.full_like(m, -1e9)).argmax()) if fired.any() else -1
            else:
                j = int(forced[k][t])
            if j >= 0:
                col = W[:, j].clone()
                dw = learn["lr"] * (trace - learn["x_target"]) * (learn["w_max"] - col) ** learn["mu"]
                W[:, j] = (col + dw).clamp(0.0, learn["w_max"])
                theta[j] += learn["theta_plus"]
                u = torch.zeros_like(u)
            row.append(j)
        winners.append(row)
        thetas.append(theta.clone())
    return {"W": W, "theta": theta, "winners": winners, "thetas": thetas, "risks": risks,
            "peak_u": peak, "peak_theta": float(theta.max() + learn["threshold"])}


# ---------------------------------------------------------------- the secure ANN with truncation options (mpc/secure_ann_opt.mpc)
ANN_PROGRAM = mpc_real.ROOT / "mpc" / "secure_ann_opt.mpc"


def ann_schedule_name(mode, B, N, H, C, shift, steps, opts=()):
    return "secure_ann_opt-" + "-".join(str(p) for p in [mode, B, N, H, C, shift, steps, *sorted(opts)])


def ann_compile_mode(mode, B, N, H, C, shift, steps, opts=()):
    """opts: any of 'rn', 'tp', 'k<bits>' (see the header of mpc/secure_ann_opt.mpc)."""
    name = ann_schedule_name(mode, B, N, H, C, shift, steps, opts)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= ANN_PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(ANN_PROGRAM), mode, *[str(a) for a in (B, N, H, C, shift, steps)], *sorted(opts)]
    code, out = mpc_real.sh(cmd, 3600)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-1500:])
    return name
