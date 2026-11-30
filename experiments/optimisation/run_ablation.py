"""
Stage 5 (worker F): every optimisation of mpc/secure_stdp_opt.mpc, one by one and combined, on REAL images, in one harness.

    MPSPDZ_ROOT=/home/pedro/spdz-copies/chain .venv/bin/python experiments/optimisation/run_ablation.py --n 1 \
        [--variants base tl cl ... tl+wp+nt]

For N images (the first N training images, rate encoded with seed 1000*k, an UNTRAINED 784-100 layer as start state: the same
inputs as experiments/secure_chain/run.py, so 'base' must reproduce its bytes) it runs, per variant: the validation run (opens the
winners, theta and W; compared with the plaintext chain) and the cost runs (run - base) in both round conventions.
Output: results/experiments/optimisation/ablation_N{n}.json, rewritten after every variant (a crash or reboot loses nothing).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "secure_chain"))

import torch  # noqa: E402

import mpc_opt  # noqa: E402
import mpc_real  # noqa: E402
from config_loader import load_config  # noqa: E402
from lif_model import LIFLayer  # noqa: E402
from run import images  # noqa: E402  (experiments/secure_chain/run.py)

OUT = ROOT / "results" / "experiments" / "optimisation"
DEFAULT = ["base", "tl", "cl", "ck", "wp", "nt", "tl+wp", "tl+wp+nt", "tl+ck+wp+nt", "tl+cl+ck+wp+nt", "rn", "tp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--variants", nargs="+", default=DEFAULT)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    spikes, _ = images(cfg, a.n)
    path = OUT / f"ablation_N{a.n}{a.tag}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock")
    for v in a.variants:
        if v in res:
            continue
        flags = () if v == "base" else tuple(v.split("+"))
        t0 = time.time()
        r = mpc_opt.run_variant(layer, cfg["learning"], spikes, flags, validate=not a.no_validate,
                                progress=lambda p, f: print(f"  [{v}] {p}", flush=True))
        row = {"flags": list(flags), "images": a.n, "costs": r["costs"], "per_image": r["per_image"],
               "seconds": round(time.time() - t0)}
        if "check" in r:
            c = r["check"]
            row["check"] = {"winner_mismatches": c["winner_mismatches"], "free": c["free"], "forced": c["forced"],
                            "column_sum_error": c["column_sum_error"], "winning_steps_plain": c["winning_steps_plain"],
                            "winning_steps_secure": c["winning_steps_secure"], "decision_gap": c["decision_gap"]}
        res[v] = row
        path.write_text(json.dumps(res, indent=1))
        b = row["costs"]["default"]["global_bytes"]
        ck = row.get("check", {})
        print(f"{v}: {b / 1e6:.1f} MB  rounds default {row['costs']['default']['rounds']} big {row['costs']['big']['rounds']}  "
              f"mismatches {ck.get('winner_mismatches')}  W err max {ck.get('free', {}).get('max_weight_error')}  ({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
