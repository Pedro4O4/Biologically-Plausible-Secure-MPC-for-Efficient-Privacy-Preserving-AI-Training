"""
Why can a secure weight differ from the float weight by ~27 LSB although every product is accurate to 1 LSB?
A hidden unit whose pre-activation is within a few LSB of zero can get the OPPOSITE ReLU sign in fixed point (the truncation
noise decides), and then its whole contribution to the gradient changes. This script counts those sign flips in the
emulation of the secure program (FixedMLP) against float64, for the same weights and batch as the real-shape validation
run (784-100-10, batch 64, 2 steps, lr 1/4), and the weight error with and without flips. Plaintext only, a few seconds.

    .venv/bin/python experiments/secure_ann/relu_flips.py
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import data                      # noqa: E402
import mpc_ann                   # noqa: E402
from ann_model import ANN        # noqa: E402

torch.set_num_threads(2)
S, LSB = mpc_ann.SCALE, 2.0 ** -mpc_ann.FRAC_BITS
torch.manual_seed(0)
w1, w2 = mpc_ann.weights_from_ann(ANN(784, 100, 10))
X, y = data.load_mnist(train=True)
B, steps, lr = 64, 2, 0.25
x, y1 = X[:B * steps].double(), torch.nn.functional.one_hot(y[:B * steps], 10).double()
xr, w1r, w2r = mpc_ann.to_raw(x), mpc_ann.to_raw(w1), mpc_ann.to_raw(w2)
f1, f2, _, _ = mpc_ann.float_reference(w1r / S, w2r / S, xr / S, y1, lr, B, steps)
rows = []
for seed in range(20):
    emu = mpc_ann.FixedMLP(w1r / S, w2r / S, B, lr, "prob", seed=seed)
    fw1, fw2, flips = w1r / S, w2r / S, 0
    for s in range(steps):
        xb, yb = xr[s * B:(s + 1) * B], y1[s * B:(s + 1) * B]
        xa = torch.cat([xb / S, torch.ones(B, 1, dtype=torch.float64)], 1)
        float_mask = (xa @ fw1) > 0
        f = emu.step(mpc_ann.augment(xb), yb)
        flips += int((float_mask != (f["mask"] > 0)).sum())
        fw1, fw2, _, _ = mpc_ann.float_reference(fw1, fw2, xb / S, yb, lr, B, 1)
    rows.append({"noise_seed": seed, "relu_sign_flips": flips, "max_w1_error_lsb": float((emu.W1 / S - f1).abs().max() / LSB)})
with_f = [r["max_w1_error_lsb"] for r in rows if r["relu_sign_flips"]]
without = [r["max_w1_error_lsb"] for r in rows if not r["relu_sign_flips"]]
out = {"cells_per_run": steps * B * 100, "runs": rows,
       "max_w1_error_lsb_runs_with_flips": [min(with_f), max(with_f)] if with_f else None,
       "max_w1_error_lsb_runs_without_flips": [min(without), max(without)] if without else None}
dest = ROOT / "results" / "experiments" / "secure_ann"
dest.mkdir(parents=True, exist_ok=True)
(dest / "relu_flips.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
