"""
Secure STDP training on a CHAIN of images: W and theta stay secret-shared from one image to the next.

This is Phase 7 (one image, src/mpc_stdp.py) repeated N times inside ONE MP-SPDZ run (mpc/secure_stdp_multi.mpc).
Roles (3 parties, replicated ring, 64-bit, fixed point with 16 fractional bits), as in Phases 6 and 7:
    party 0  data owner  : the spike trains of all N images
    party 1  model owner : the initial weights W and thresholds theta
    party 2  no input, takes part in every computation

What the secure program does between two images is exactly what src/stdp.py::STDPTrainer does: membranes and input
traces start from zero, W and theta carry over, and after every image each neuron's weights are rescaled to w_norm.

Two kinds of runs:
    full  OPENS the winner of every step, theta after every image and the final W. It exists only to VALIDATE the
          secure chain against the plaintext one. A real deployment would never open them.
    run   the same computation, opens one number (how many steps had a winner). cost(chain) = cost(run) - cost(base),
          where "base" only shares the same inputs and opens one value.

The model that is passed in is NEVER modified. All parties run on this machine, so ROUNDS and DATA SENT are meaningful,
time on a real network is not.
"""

import re
import time
from types import SimpleNamespace

import torch

import mpc_lif
import mpc_real

SPDZ, PROGRAM = mpc_real.SPDZ, mpc_real.ROOT / "mpc" / "secure_stdp_multi.mpc"
SCALE = 2 ** 16
LIMIT = 2 ** 15                       # sfix(16, 31): magnitudes must stay below 2^15


# ---------------------------------------------------------------- compiling
def _args(layer, learn):
    return [float(layer.beta), float(learn["threshold"]), float(learn["trace_decay"]), float(learn["lr"]),
            float(learn["x_target"]), float(learn["w_max"]), float(learn["theta_plus"]), float(layer.w_norm)]


def schedule_name(mode, NI, T, N, H, args, rn=False):
    parts = [mode, NI, T, N, H, *args] + (["rn"] if rn else [])
    return "secure_stdp_multi-" + "-".join(str(p) for p in parts)


def compile_mode(mode, NI, T, N, H, args, rn=False):
    name = schedule_name(mode, NI, T, N, H, args, rn)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, str(NI), str(T), str(N), str(H),
           *[str(a) for a in args]] + (["rn"] if rn else [])
    code, out = mpc_real.sh(cmd, 1800)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-500:])
    return name


# ---------------------------------------------------------------- plaintext reference
def plain_chain(layer, learn, spike_list, forced=None):
    """
    STDPTrainer.train_sample applied to the images one after the other, step by step, on COPIES of the model
    (tests check that it equals STDPTrainer itself). Besides W and theta it records, for every step, how close the
    decision was: that is where a fixed-point error could flip a winner.

    forced: None, or the winner of every step (list per image, -1 = nobody). Then the plaintext run FOLLOWS those
    winners instead of choosing its own. Used to separate "the arithmetic is slightly different" from "a winner flipped".
    """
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
            risks.append(abs(m1) if m1 < 0 else min(m1, m1 - m2))        # distance to a flipped decision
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
        W = W * (layer.w_norm / W.sum(0, keepdim=True).clamp_min(1e-8))
        winners.append(row)
        thetas.append(theta.clone())
    return {"W": W, "theta": theta, "winners": winners, "thetas": thetas, "risks": risks,
            "peak_u": peak, "peak_theta": float(theta.max() + learn["threshold"])}


# ---------------------------------------------------------------- inputs / outputs of the secure run
def _raw(t):
    return [str(int(round(v * SCALE))) for v in t.reshape(-1).tolist()]


def write_inputs(spike_list, W, theta):
    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    flat = torch.cat([s.reshape(-1) for s in spike_list]).tolist()
    (pd / "Input-P0-0").write_text(" ".join(str(int(v)) for v in flat) + "\n")
    (pd / "Input-P1-0").write_text(" ".join(_raw(W) + _raw(theta)) + "\n")
    (pd / "Input-P2-0").write_text("")


def parse_full(text, NI, T, N, H):
    """WIN k / THETA k / NWIN / W i lines -> (winners per image, theta after every image, final W)."""
    if not re.search(r"^NWIN (\d+)", text, re.M):
        raise RuntimeError("secure run printed an incomplete result")
    winners, thetas = [], []
    for k in range(NI):
        m = re.search(rf"^WIN {k}:(.*)$", text, re.M)
        th = re.search(rf"^THETA {k}:(.*)$", text, re.M)
        if not (m and th):
            raise RuntimeError(f"secure run printed an incomplete table for image {k}")
        codes = [int(v) for v in m.group(1).split()]
        tv = [int(v) / SCALE for v in th.group(1).split()]
        if len(codes) != T or len(tv) != H or any(c < 0 or c > H for c in codes):
            raise RuntimeError(f"secure run printed a malformed row for image {k}")
        winners.append([c - 1 for c in codes])                  # 0 = nobody -> -1, j + 1 -> j
        thetas.append(torch.tensor(tv))
    rows = []
    for i in range(N):
        m = re.search(rf"^W {i}:(.*)$", text, re.M)
        if not m:
            raise RuntimeError("secure run printed an incomplete weight table")
        rows.append([int(v) / SCALE for v in m.group(1).split()])
    return winners, thetas, torch.tensor(rows)


# ---------------------------------------------------------------- comparison
def compare(plain, forced, winners, thetas, W):
    """
    plain  : plain_chain, free running.   forced: plain_chain that follows the secure run's winners.
    free   = the real question ("does the secure chain end in the same model?"). A single flipped winner
             changes everything that follows, so a large error there is a flip, not an arithmetic problem.
    forced = the arithmetic error alone (same winners, so the same updates, only the fixed-point differs).
    """
    NI = len(winners)
    T = len(winners[0])
    bad = [(k, t) for k in range(NI) for t in range(T) if plain["winners"][k][t] != winners[k][t]]
    first_img = bad[0][0] if bad else None
    flat_risk = plain["risks"]
    ew, et = (plain["W"] - W).abs(), (plain["theta"] - thetas[-1]).abs()
    fw, ft = (forced["W"] - W).abs(), (forced["theta"] - thetas[-1]).abs()
    per_image_theta_err = [float((plain["thetas"][k] - thetas[k]).abs().max()) for k in range(NI)]
    colsum = (W.sum(0) - plain["W"].sum(0)).abs()                     # how exactly the secure division normalised the columns
    return {
        "images": NI, "steps": NI * T,
        "winning_steps_plain": sum(1 for r in plain["winners"] for x in r if x >= 0),
        "winning_steps_secure": sum(1 for r in winners for x in r if x >= 0),
        "winner_mismatches": len(bad), "first_mismatch": list(bad[0]) if bad else None,
        "images_all_winners_equal": NI - len({k for k, _ in bad}),
        "mismatch_risks": [{"image": k, "step": t, "plain_winner": plain["winners"][k][t], "secure_winner": winners[k][t],
                            "plain_margin_gap": flat_risk[k * T + t]} for k, t in bad[:20]],
        "free": {"max_weight_error": float(ew.max()), "mean_weight_error": float(ew.mean()), "max_theta_error": float(et.max()),
                 "theta_error_after_each_image": per_image_theta_err},
        "forced": {"max_weight_error": float(fw.max()), "mean_weight_error": float(fw.mean()), "max_theta_error": float(ft.max())},
        "column_sum_error": {"max": float(colsum.max()), "mean": float(colsum.mean())},
        "decision_gap": {"smallest": min(flat_risk), "steps_below_1e-3": sum(1 for r in flat_risk if r < 1e-3),
                         "steps_below_1e-4": sum(1 for r in flat_risk if r < 1e-4),
                         "steps_below_1e-5": sum(1 for r in flat_risk if r < 1e-5)},
        "lsb": 1.0 / SCALE,
    }


# ---------------------------------------------------------------- the whole experiment
def train_secure_stdp(layer, learn, spike_list, progress=lambda phase, frac: None, rn=False, validate=True, measure_cost=True):
    """
    layer: LIFLayer holding the state (W, theta) to start from; it is not modified.
    learn: the `learning` section of the config. spike_list: list of (T, n_in) 0/1 tensors, one per image.
    rn: round-to-nearest truncation instead of MP-SPDZ's default (an open decision, see docs/threat-model.md).
    validate: one run that OPENS the winners, theta per image and the final W, compared with the plaintext chain.
    measure_cost: runs "base" and "run" (nothing but one aggregate is opened). cost(chain) = run - base.
    The caller must hold mpc_real.RUN_LOCK. Returns a dict (secure W and theta only when validate=True).
    """
    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    if not PROGRAM.exists():
        raise RuntimeError("mpc/secure_stdp_multi.mpc is missing")
    if float(learn["mu"]) != 1.0:
        raise RuntimeError("the secure program implements the soft bound with mu = 1 only")
    if not spike_list:
        raise RuntimeError("spike_list is empty")
    shapes = {tuple(s.shape) for s in spike_list}
    if len(shapes) != 1:
        raise RuntimeError("every image must have the same shape (a fixed number of steps T)")
    T, N = spike_list[0].shape
    NI, H = len(spike_list), layer.n_hid
    if N != layer.n_in:
        raise RuntimeError("the spike trains do not match the number of inputs of the layer")
    args = _args(layer, learn)

    progress("plaintext reference chain", 0.01)
    plain = plain_chain(layer, learn, spike_list)
    peak = max(float(layer.W.abs().max()), float((layer.theta + learn["threshold"]).abs().max()), plain["peak_u"],
               plain["peak_theta"], float(layer.w_norm) * 2)
    if peak >= LIMIT:
        raise RuntimeError(f"values up to {peak:.0f} do not fit in the fixed-point format (limit {LIMIT})")

    write_inputs(spike_list, layer.W, layer.theta)
    modes = (["full"] if validate else []) + (["base", "run"] if measure_cost else [])
    names = {}
    for k, m in enumerate(modes):
        progress(f"compiling {m} (N={NI})", 0.05 + 0.15 * k / len(modes))
        names[m] = compile_mode(m, NI, T, N, H, args, rn)

    res = {"images": NI, "T": T, "n_in": N, "H": H, "rn": bool(rn), "beta": float(layer.beta), "w_norm": float(layer.w_norm),
           "learning": {k: float(learn[k]) for k in ("threshold", "lr", "trace_decay", "x_target", "w_max", "theta_plus")},
           "fixed_point": {"fractional_bits": 16, "ring_bits": 64, "max_abs": LIMIT, "lsb": 1.0 / SCALE},
           "protocol": "replicated-ring-party.x (3 parties, honest majority, semi-honest), 64-bit ring",
           "plain": {"winners": plain["winners"], "theta": plain["theta"].tolist()}}
    if validate:
        progress(f"running {NI} images on shares (validation run)", 0.25)
        t0 = time.time()
        out = mpc_lif.run_program(names["full"])
        winners, thetas, Ws = parse_full(out, NI, T, N, H)
        forced = plain_chain(layer, learn, spike_list, forced=winners)
        res["check"] = compare(plain, forced, winners, thetas, Ws)
        res["secure"] = {"winners": winners, "theta": thetas[-1].tolist(), "W": Ws, "wall_seconds": round(time.time() - t0, 2)}
        res["costs_full"] = mpc_real.parse_costs(out)
    if measure_cost:
        costs = {}
        for k, m in enumerate(["base", "run"]):
            progress(f"measuring cost: {m} (N={NI})", 0.5 + 0.45 * k / 2)
            costs[m] = mpc_real.parse_costs(mpc_lif.run_program(names[m]))
        b, r = costs["base"], costs["run"]
        total = {"rounds": r["rounds"] - b["rounds"], "global_bytes": r["global_bytes"] - b["global_bytes"],
                 "party0_bytes": r["party0_bytes"] - b["party0_bytes"], "seconds_one_machine": r["seconds"]}
        res["costs"] = costs
        res["total"] = total
        res["per_image"] = {"rounds": total["rounds"] / NI, "global_bytes": total["global_bytes"] / NI}
        res["inputs_bytes"] = b["global_bytes"]
    progress("done", 1.0)
    return res


def as_layer(W, theta, beta, w_norm):
    """A minimal stand-in for LIFLayer (tests and experiments that only need the state)."""
    return SimpleNamespace(W=W.clone(), theta=theta.clone(), beta=beta, w_norm=w_norm, n_in=W.shape[0], n_hid=W.shape[1])
