"""
Stage 5 (worker F): the secure ANN step (784-100-10, batch 64) under different truncation choices, and how much headroom the
shorter truncation has on real data.

    MPSPDZ_ROOT=/home/pedro/spdz-copies/chain .venv/bin/python experiments/optimisation/ann_truncation.py [headroom] [cost]

headroom  plaintext only: the fixed-point emulation (mpc_ann.FixedMLP, probabilistic truncation) trains one epoch on real MNIST
          and records the largest number that each truncation of the step has to hold (bits). A truncation with k bits is only
          correct if every truncated number is below 2^(k-1): a DATA-DEPENDENT assumption.
cost      on shares: options default, k<bits>, tp, rn. For each: two SGD steps on real images (validation: logits and weights against
          the fixed-point emulation and float64) and the cost of one step and of the weight update alone (run - base, and
          update - base), in both round conventions.
Output: results/experiments/optimisation/ann_headroom.json and ann_truncation.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_ann  # noqa: E402
import mpc_opt  # noqa: E402
import mpc_real  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402

OUT = ROOT / "results" / "experiments" / "optimisation"
B, N, H, C, LR = 64, 784, 100, 10, 0.25                            # lr / B = 2^-8, as in docs/reports/secure_ann.md
SCALE = mpc_ann.SCALE


def start(cfg):
    from ann_model import ANN
    torch.manual_seed(0)
    return mpc_ann.weights_from_ann(ANN(N, H, C))


def headroom(cfg):
    w1, w2 = start(cfg)
    X, y = make_splits(cfg)["train"]
    sim = mpc_ann.FixedMLP(w1, w2, B, LR, "prob", "mse", seed=0, strict=False)
    y1 = torch.nn.functional.one_hot(y, C).double()
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    steps = len(X) // B
    peak = {"gradient_dW1": 0.0, "gradient_dW2": 0.0, "z1": 0.0, "z2": 0.0, "d1": 0.0, "d2": 0.0}
    for s in range(steps):
        idx = order[s * B:(s + 1) * B]
        xa = mpc_ann.augment(mpc_ann.to_raw(X[idx]))
        f = sim.step(xa, y1[idx])
        g1, g2 = xa.T @ f["d1"], f["ha"].T @ f["d2"]
        for k, v in (("gradient_dW1", g1), ("gradient_dW2", g2), ("z1", f["z1"]), ("z2", f["z2"]), ("d1", f["d1"]), ("d2", f["d2"])):
            peak[k] = max(peak[k], float(v.abs().max()))
    bits = {k: (float(torch.log2(torch.tensor(v))) if v > 0 else 0.0) for k, v in peak.items()}
    res = {"epoch_steps": steps, "batch": B, "lr": LR, "largest_abs_raw": peak, "log2_of_largest": bits,
           "bits_needed_signed": {k: int(v) + 2 for k, v in bits.items()},
           "note": "the weight update truncates the two gradients (scale 2^32); bits_needed_signed is log2 + sign + rounding. The "
                   "program uses 47. Measured on ONE epoch of the real data from the default initialisation: it is not a bound."}
    (OUT / "ann_headroom.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cost(cfg):
    w1, w2 = start(cfg)
    X, y = make_splits(cfg)["train"]
    steps = 2
    x, labels = X[:steps * B], y[:steps * B]
    y1 = torch.nn.functional.one_hot(labels, C).double()
    shift = mpc_ann.shift_for(LR, B)
    xs_raw, w1_raw, w2_raw = mpc_ann.to_raw(x), mpc_ann.to_raw(w1), mpc_ann.to_raw(w2)
    f1, f2, _, z2_float = mpc_ann.float_reference(w1_raw / SCALE, w2_raw / SCALE, xs_raw / SCALE, y1, LR, B, steps)
    emu = mpc_ann.FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, LR, "prob", "mse", seed=1)
    z2_emu = torch.cat([emu.step(mpc_ann.augment(xs_raw[s * B:(s + 1) * B]), y1[s * B:(s + 1) * B])["z2"] for s in range(steps)])
    helpers = mpc_ann.helper_values(mpc_ann.FixedMLP(w1_raw / SCALE, w2_raw / SCALE, B, LR, "prob", "mse", seed=0),
                                    mpc_ann.augment(xs_raw[:B]), y1[:B])
    zeros = {k: torch.zeros_like(v) for k, v in helpers.items()}
    out = {}
    path = OUT / "ann_truncation.json"
    for name, opts in (("default", ()), ("k41", ("k41",)), ("k38", ("k38",)), ("tp", ("tp",)), ("rn", ("rn",))):
        mpc_ann.write_inputs(xs_raw, y1, w1_raw, w2_raw, helpers)
        names = {m: mpc_opt.ann_compile_mode(m, B, N, H, C, shift, steps if m == "full" else 1, opts) for m in ("full", "base", "run", "update")}
        text = mpc_ann.run_program(names["full"])
        sec = mpc_ann.parse_full(text, B, steps, N, H, C)
        check = {"z2_vs_float_lsb": float((sec["z2"] - z2_float * SCALE).abs().max()),
                 "z2_vs_emulation_lsb": float((sec["z2"] - z2_emu).abs().max()),
                 "w1_vs_float_lsb": float((sec["w1"] - f1 * SCALE).abs().max()), "w2_vs_float_lsb": float((sec["w2"] - f2 * SCALE).abs().max()),
                 "w1_vs_emulation_lsb": float((sec["w1"] - emu.W1).abs().max()), "w2_vs_emulation_lsb": float((sec["w2"] - emu.W2).abs().max()),
                 "pred_agree_with_float": float((sec["z2"].argmax(1) == z2_float.argmax(1)).double().mean())}
        mpc_ann.write_inputs(xs_raw[:B], y1[:B], w1_raw, w2_raw, helpers)
        costs = {}
        for tag, extra in (("default", ()), ("big", mpc_ann.BIG_BATCH)):
            c = {m: mpc_real.parse_costs(mpc_ann.run_program(names[m], extra)) for m in ("base", "run", "update")}
            costs[tag] = {"step_bytes": c["run"]["global_bytes"] - c["base"]["global_bytes"], "step_rounds": c["run"]["rounds"] - c["base"]["rounds"],
                          "update_bytes": c["update"]["global_bytes"] - c["base"]["global_bytes"], "update_rounds": c["update"]["rounds"] - c["base"]["rounds"]}
        out[name] = {"options": list(opts), "check": check, "costs": costs}
        path.write_text(json.dumps(out, indent=1))
        print(name, json.dumps({"check": {k: round(v, 3) for k, v in check.items()}, "costs": costs}), flush=True)


def main():
    which = sys.argv[1:] or ["headroom", "cost"]
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    if "headroom" in which:
        headroom(cfg)
    if "cost" in which:
        if not mpc_real.RUN_LOCK.acquire(blocking=False):
            raise SystemExit("another MP-SPDZ job holds the lock")
        cost(cfg)


if __name__ == "__main__":
    main()
