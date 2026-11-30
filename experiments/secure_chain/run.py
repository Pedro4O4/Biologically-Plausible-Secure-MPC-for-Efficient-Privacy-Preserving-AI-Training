"""
Secure STDP chain on real MNIST images (worker C1). One command:

    MPSPDZ_ROOT=/tmp/spdz-chain .venv/bin/python experiments/secure_chain/run.py --n 1 2 5 20 100

For every N: the first N training images (rate encoded, seed 1000*k), an UNTRAINED layer (seed 0) as the start state,
the plaintext chain, the secure chain (validation run + cost runs), and a JSON file in results/experiments/secure_chain/.
It never touches results/stdp, results/mpc, ... (the dashboard state).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_real  # noqa: E402
import mpc_train  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

OUT = ROOT / "results" / "experiments" / "secure_chain"


def images(cfg, n):
    X, y = make_splits(cfg)["train"]
    T = cfg["simulation"]["num_steps"]
    out = []
    for k in range(n):
        torch.manual_seed(1000 * k)
        out.append(rate_encode(X[k], T))
    return out, [int(v) for v in y[:n]]


def jsonable(r):
    r = dict(r)
    sec = dict(r.get("secure", {}))
    if "W" in sec:
        W = sec.pop("W")
        sec["W_summary"] = {"min": float(W.min()), "max": float(W.max()), "col_sum_mean": float(W.sum(0).mean())}
    if sec:
        r["secure"] = sec
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 5, 20, 100])
    ap.add_argument("--rn", action="store_true", help="round-to-nearest truncation instead of the default probabilistic one")
    ap.add_argument("--no-validate", action="store_true", help="cost runs only (nothing is opened but one aggregate)")
    ap.add_argument("--no-cost", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output files (a repeated run does not overwrite the first one)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    spikes, labels = images(cfg, max(a.n))
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock")
    for n in a.n:
        t0 = time.time()
        res = mpc_train.train_secure_stdp(layer, cfg["learning"], spikes[:n], lambda p, f: print(f"  [{n}] {p}", flush=True),
                                          rn=a.rn, validate=not a.no_validate, measure_cost=not a.no_cost)
        res["labels"] = labels[:n]
        res["spdz_root"] = str(mpc_real.SPDZ)
        name = f"chain_N{n}{'_rn' if a.rn else ''}{'_costonly' if a.no_validate else ''}{a.tag}.json"
        (OUT / name).write_text(json.dumps(jsonable(res)))
        if "W" in res.get("secure", {}):
            torch.save({"W_secure": res["secure"]["W"], "theta_secure": torch.tensor(res["secure"]["theta"])}, OUT / name.replace(".json", ".pt"))
        c = res.get("check", {})
        print(f"N={n}: {time.time() - t0:.0f}s  mismatches={c.get('winner_mismatches')}  total={res.get('total')}", flush=True)
        if c:
            print(f"   free err W max {c['free']['max_weight_error']:.2e} mean {c['free']['mean_weight_error']:.2e}  "
                  f"forced err W max {c['forced']['max_weight_error']:.2e}  theta err {c['free']['max_theta_error']}", flush=True)


if __name__ == "__main__":
    main()
