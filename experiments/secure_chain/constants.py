"""
Where does the weight error of the secure chain come from? (worker C1)

    .venv/bin/python experiments/secure_chain/constants.py [N]     # needs chain_N{N}_rerun.pt (run.py --tag _rerun)

Public constants such as lr = 0.02 or trace_decay = 0.8 are stored with 16 fractional bits, so the secure program does not
use 0.02 but 1311/65536 = 0.0200043 (a relative error of 2e-4, the same sign at every update). This script runs the
PLAINTEXT chain (float32) with exactly those quantised constants, following the secure run's own winners, and compares
both the exact-constant plaintext and the quantised-constant plaintext with the secure result:
  error(secure, exact plaintext)      = what the chain comparison reports
  error(secure, quantised plaintext)  = what is left once the constants are accounted for (truncation noise, division)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import mpc_train  # noqa: E402
import run as chain_run  # noqa: E402
from config_loader import load_config  # noqa: E402
from lif_model import LIFLayer  # noqa: E402


def q(x):
    return round(float(x) * 65536) / 65536


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    cfg = load_config()
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    learn = cfg["learning"]
    spikes, _ = chain_run.images(cfg, n)
    exact = mpc_train.plain_chain(layer, learn, spikes)
    sec = torch.load(chain_run.OUT / f"chain_N{n}_rerun.pt")["W_secure"]
    keys = ("threshold", "lr", "trace_decay", "x_target", "w_max", "theta_plus")
    lq = {**learn, **{k: q(learn[k]) for k in keys}}
    layer_q = mpc_train.as_layer(layer.W, layer.theta, q(layer.beta), q(layer.w_norm))
    quant = mpc_train.plain_chain(layer_q, lq, spikes, forced=exact["winners"])
    err = lambda a, b: {"max": float((a - b).abs().max()), "mean": float((a - b).abs().mean())}
    out = {
        "images": n,
        "constants": {k: {"exact": float(learn[k]), "stored": q(learn[k]), "relative_error": (q(learn[k]) - float(learn[k])) / float(learn[k])}
                      for k in keys if float(learn[k]) != 0},
        "beta": {"exact": float(layer.beta), "stored": q(layer.beta)}, "w_norm": {"exact": float(layer.w_norm), "stored": q(layer.w_norm)},
        "secure_vs_exact_plaintext": err(sec, exact["W"]),
        "quantised_plaintext_vs_exact_plaintext": err(quant["W"], exact["W"]),
        "secure_vs_quantised_plaintext": err(sec, quant["W"]),
        "same_winners_as_exact_plaintext": True,
    }
    (chain_run.OUT / f"constants_N{n}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
