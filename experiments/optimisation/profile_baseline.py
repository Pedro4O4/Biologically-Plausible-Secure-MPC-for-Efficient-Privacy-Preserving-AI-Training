"""
Stage 5, step 1 (worker F): PROFILE. Where do the bytes and rounds of one secure STDP image and one secure ANN step go,
with BOTH round conventions (MP-SPDZ's default preprocessing batch of 10,000, and `-b 1000000`)?

    MPSPDZ_ROOT=/tmp/spdz-chain .venv/bin/python experiments/optimisation/profile_baseline.py [stdp] [ann]

Everything is a re-run of the EXISTING programs (mpc/secure_stdp.mpc and mpc/secure_ann.mpc), through the existing
runners, so the numbers are comparable with the README and with docs/reports/secure_ann.md. Bytes are the sum over the
three parties; cost(operation) = cost(mode) - cost("base"). Output: results/experiments/optimisation/profile_{stdp,ann}.json.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_ann  # noqa: E402
import mpc_real  # noqa: E402
import mpc_stdp  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

OUT = ROOT / "results" / "experiments" / "optimisation"
BIG = mpc_ann.BIG_BATCH


def _delta(c, b):
    return {"rounds": c["rounds"] - b["rounds"], "global_bytes": c["global_bytes"] - b["global_bytes"]}


def profile_stdp():
    cfg = load_config()
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    X, _ = make_splits(cfg)["train"]
    T = cfg["simulation"]["num_steps"]
    torch.manual_seed(0)
    spikes = rate_encode(X[0], T)                                  # the same first image as experiments/secure_chain
    learn = cfg["learning"]
    t0 = time.time()
    res = mpc_stdp.run_secure_stdp(layer, learn, spikes, lambda p, f: print(f"  [stdp] {p}", flush=True))
    print(f"  [stdp] default convention done in {time.time() - t0:.0f}s", flush=True)
    N, H = spikes.shape[1], layer.n_hid
    args = mpc_stdp._args(layer, learn)
    big = {}
    for m in ["base"] + [p[0] for p in mpc_stdp.PARTS] + ["current_trunc", "clamp_all", "run"]:
        name = mpc_stdp.schedule_name(m, T, N, H, args)
        big[m] = mpc_real.parse_costs(mpc_ann.run_program(name, BIG))
        print(f"  [stdp] big batch: {m}", flush=True)
    rows = []
    for mode, label, per, how in mpc_stdp.PARTS:
        d, db = _delta(res["costs"][mode], res["costs"]["base"]), _delta(big[mode], big["base"])
        times = T if per == "step" else 1
        rows.append({"mode": mode, "name": label, "per": per, "times": times,
                     "bytes_per_unit": d["global_bytes"], "rounds_default_per_unit": d["rounds"], "rounds_big_per_unit": db["rounds"],
                     "bytes_per_image": d["global_bytes"] * times, "rounds_default_per_image": d["rounds"] * times,
                     "rounds_big_per_image": db["rounds"] * times})
    total = _delta(res["costs"]["run"], res["costs"]["base"])
    total_big = _delta(big["run"], big["base"])
    out = {"what": "one secure STDP image, mpc/secure_stdp.mpc, untrained 784-100 layer, first training image",
           "T": T, "n_in": N, "H": H, "spdz_root": str(mpc_real.SPDZ), "rows": rows,
           "sum_of_parts_bytes": sum(r["bytes_per_image"] for r in rows),
           "total_default": total, "total_big": total_big, "inputs_bytes": res["costs"]["base"]["global_bytes"],
           "check": res["check"], "current_trunc": res["current_trunc"], "naive_clamp": res["naive_clamp"],
           "total_nearest_default": res["total_nearest"], "costs_big": big}
    (OUT / "profile_stdp.json").write_text(json.dumps(out, indent=1))
    print(f"STDP image: {total['global_bytes']:,} bytes, rounds default {total['rounds']:,} / big {total_big['rounds']:,}")
    for r in sorted(rows, key=lambda r: -r["bytes_per_image"]):
        print(f"  {r['mode']:10s} {r['bytes_per_image'] / 1e6:8.2f} MB  rounds default {r['rounds_default_per_image']:6d} big {r['rounds_big_per_image']:6d}")


def profile_ann():
    B, N, H, C, lr = 64, 784, 100, 10, 1 / 4                       # lr/B = 2^-8, as docs/reports/secure_ann.md
    shift = mpc_ann.shift_for(lr, B)
    g = torch.Generator().manual_seed(0)
    w1 = torch.randn(N + 1, H, generator=g, dtype=torch.float64) * 0.05
    w2 = torch.randn(H + 1, C, generator=g, dtype=torch.float64) * 0.1
    x = torch.rand(B, N, generator=g, dtype=torch.float64)
    y1 = torch.nn.functional.one_hot(torch.randint(0, C, (B,), generator=g), C).double()
    zeros = {"z1": torch.zeros(B, H), "m": torch.zeros(B, H), "ha": torch.zeros(B, H + 1), "z2": torch.zeros(B, C),
             "d2": torch.zeros(B, C), "d1": torch.zeros(B, H)}
    mpc_ann.write_inputs(mpc_ann.to_raw(x), y1, mpc_ann.to_raw(w1), mpc_ann.to_raw(w2), zeros)
    modes = ["base"] + [p[0] for p in mpc_ann.PARTS] + ["run"]
    costs = {}
    for m in modes:
        name = mpc_ann.compile_mode(m, B, N, H, C, shift, 1)
        costs[m] = {"default": mpc_real.parse_costs(mpc_ann.run_program(name)), "big": mpc_real.parse_costs(mpc_ann.run_program(name, BIG))}
        print(f"  [ann] {m}", flush=True)
    rows = []
    for mode, label, how in mpc_ann.PARTS:
        d, db = _delta(costs[mode]["default"], costs["base"]["default"]), _delta(costs[mode]["big"], costs["base"]["big"])
        rows.append({"mode": mode, "name": label, "how": how, "bytes": d["global_bytes"], "rounds_default": d["rounds"], "rounds_big": db["rounds"]})
    total = _delta(costs["run"]["default"], costs["base"]["default"])
    total_big = _delta(costs["run"]["big"], costs["base"]["big"])
    out = {"what": "one secure ANN training step, mpc/secure_ann.mpc, 784-100-10, batch 64, lr/B = 2^-8, random weights",
           "shape": {"B": B, "N": N, "H": H, "C": C, "shift": shift}, "spdz_root": str(mpc_real.SPDZ), "rows": rows,
           "total_default": total, "total_big": total_big, "sum_of_parts_bytes": sum(r["bytes"] for r in rows)}
    (OUT / "profile_ann.json").write_text(json.dumps(out, indent=1))
    print(f"ANN step: {total['global_bytes']:,} bytes, rounds default {total['rounds']:,} / big {total_big['rounds']:,}")
    for r in sorted(rows, key=lambda r: -r["bytes"]):
        print(f"  {r['mode']:8s} {r['bytes'] / 1e6:8.2f} MB  rounds default {r['rounds_default']:5d} big {r['rounds_big']:5d}")


def main():
    which = sys.argv[1:] or ["stdp", "ann"]
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock")
    if "stdp" in which:
        profile_stdp()
    if "ann" in which:
        profile_ann()


if __name__ == "__main__":
    main()
