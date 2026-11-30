"""
Stage 5 (worker F): quick correctness + cost check of every flag of mpc/secure_stdp_opt.mpc on a TINY model (seconds per variant).

    MPSPDZ_ROOT=/home/pedro/spdz-copies/chain .venv/bin/python experiments/optimisation/tiny_check.py [flags-as-a+b ...]

Each argument is one variant, flags joined by '+', 'base' = no flag. Default: every single flag and the full combination.
Prints winner mismatches against the plaintext chain, the weight error, and the bytes of the chain in both round conventions.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_opt  # noqa: E402
import mpc_real  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

NEURON = {"beta": 0.9, "threshold": 3.0, "reset": "subtract", "w_norm": 4.0}
LEARN = {"threshold": 3.0, "lr": 0.05, "trace_decay": 0.8, "x_target": 2.0, "w_max": 1.0, "mu": 1.0, "theta_plus": 0.5}
T, N, H = 8, 16, 6


def images(k, seed=5, p=0.6):
    return [(torch.rand(T, N, generator=torch.Generator().manual_seed(seed + i)) < p).float() for i in range(k)]


def main():
    variants = sys.argv[1:] or ["base", "tl", "cl", "ck", "wp", "nt", "tl+cl+ck+wp+nt", "rn", "tp"]
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock")
    layer = LIFLayer(N, H, NEURON, seed=1)
    out = {}
    for v in variants:
        flags = () if v == "base" else tuple(v.split("+"))
        r = mpc_opt.run_variant(layer, LEARN, images(3), flags)
        c = r["check"]
        out[v] = {"winner_mismatches": c["winner_mismatches"], "max_weight_error": c["free"]["max_weight_error"],
                  "max_weight_error_forced": c["forced"]["max_weight_error"], "theta_err": c["free"]["max_theta_error"],
                  "default": r["costs"]["default"], "big": r["costs"]["big"], "column_sum_error": c["column_sum_error"]["max"]}
        print(v, json.dumps({k: (v2 if not isinstance(v2, dict) else {a: b for a, b in v2.items() if a in ("rounds", "global_bytes")})
                             for k, v2 in out[v].items()}), flush=True)


if __name__ == "__main__":
    main()
