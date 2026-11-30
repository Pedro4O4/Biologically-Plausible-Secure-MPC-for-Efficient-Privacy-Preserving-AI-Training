"""
Plaintext study for the secure ANN (worker B): what do the MPC-friendly choices cost in ACCURACY?

The secure network (mpc/secure_ann.mpc) differs from the plaintext baseline (src/ann_model.py, Adam + softmax
cross-entropy) in three ways, each chosen for its price under MPC:
    1. plain SGD instead of Adam         (Adam needs a square root and a division per weight)
    2. a loss without exp/division       (squared error on the linear outputs; or SecureML's ReLU-normalised softmax)
    3. 16-bit fixed point with MP-SPDZ's truncation (probabilistic by default) instead of floating point
This script isolates each step on the SAME split, initialisation and batch order, with the fixed-point part run by
FixedMLP (the plaintext emulation of the secure program, validated against real MP-SPDZ runs in tests/test_mpc_ann.py).

Selection of the learning rate uses the validation set only; the test set is read once, at the end of each run.

    .venv/bin/python experiments/secure_ann/study.py            # everything (about 20 minutes on 2 threads)
    .venv/bin/python experiments/secure_ann/study.py --quick    # a few seconds, only to check that it runs
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import mpc_ann                                   # noqa: E402
from ann_model import ANN, train_ann              # noqa: E402
from config_loader import load_config             # noqa: E402
from data import make_splits                      # noqa: E402

OUT = ROOT / "results" / "experiments" / "secure_ann"
LR_GRID = [2 ** -k for k in range(1, 7)]          # 1/2 ... 1/64: lr/B stays a power of two for B = 64
BATCH = 64


def onehot(y):
    return torch.nn.functional.one_hot(y, 10).double()


def float_step(w1, w2, xb, yb, lr, loss):
    """One float64 SGD step. loss: mse | softmax | relunorm. Same network as the secure one (bias = last row)."""
    xa = torch.cat([xb, torch.ones(len(xb), 1, dtype=torch.float64)], 1)
    z1 = xa @ w1
    mask = (z1 > 0).double()
    ha = torch.cat([z1 * mask, torch.ones(len(xb), 1, dtype=torch.float64)], 1)
    z2 = ha @ w2
    if loss == "mse":
        d2 = z2 - yb
    elif loss == "softmax":
        d2 = torch.softmax(z2, 1) - yb
    else:
        r = torch.relu(z2)
        d2 = r / (r.sum(1, keepdim=True) + 2.0 ** -8) - yb
    d1 = (d2 @ w2[:-1].T) * mask
    return w1 - lr / len(xb) * (xa.T @ d1), w2 - lr / len(xb) * (ha.T @ d2)


def float_predict(w1, w2, x):
    xa = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)
    h = torch.relu(xa @ w1)
    return (torch.cat([h, torch.ones(len(x), 1, dtype=torch.float64)], 1) @ w2).argmax(1)


def train_variant(kind, loss, lr, seed, splits, epochs, trunc_mode="prob", test=False):
    """kind: 'float' or 'fixed'. Returns per-epoch validation accuracy and (if test) the final test accuracy."""
    torch.manual_seed(seed)
    w1, w2 = mpc_ann.weights_from_ann(ANN(784, 100, 10))
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["val"], splits["test"]
    xtr, xva, xte = xtr.double(), xva.double(), xte.double()
    shuffler = torch.Generator().manual_seed(seed)
    if kind == "fixed":
        net = mpc_ann.FixedMLP(w1, w2, BATCH, lr, trunc_mode, loss, seed=seed, strict=False)
        qtr, qva, qte = (mpc_ann.augment(mpc_ann.to_raw(x)) for x in (xtr, xva, xte))
    val_curve = []
    for epoch in range(epochs):
        order = torch.randperm(len(xtr), generator=shuffler)
        for i in range(0, len(xtr) - BATCH + 1, BATCH):               # whole batches only: the secure program has a fixed B
            idx = order[i:i + BATCH]
            if kind == "float":
                w1, w2 = float_step(w1, w2, xtr[idx], onehot(ytr[idx]), lr, loss)
            else:
                net.step(qtr[idx], onehot(ytr[idx]))
        pred = float_predict(w1, w2, xva) if kind == "float" else net.predict(qva)
        val_curve.append(float((pred == yva).double().mean()))
    out = {"val_curve": val_curve, "val_final": val_curve[-1]}
    if kind == "fixed":
        out["overflow_steps"] = net.overflows          # steps in which the secure program would have wrapped around
    if test:
        pred = float_predict(w1, w2, xte) if kind == "float" else net.predict(qte)
        out["test_acc"] = float((pred == yte).double().mean())
    return out


VARIANTS = [   # (name, kind, loss, trunc_mode)
    ("float SGD, softmax cross-entropy", "float", "softmax", None),
    ("float SGD, squared error (linear outputs)", "float", "mse", None),
    ("float SGD, ReLU-normalised softmax", "float", "relunorm", None),
    ("fixed SGD, squared error, probabilistic truncation  [= the secure program]", "fixed", "mse", "prob"),
    ("fixed SGD, squared error, round-to-nearest truncation", "fixed", "mse", "nearest"),
    ("fixed SGD, squared error, floor truncation (ordinary fixed-point library)", "fixed", "mse", "floor"),
    ("fixed SGD, ReLU-normalised softmax, probabilistic truncation", "fixed", "relunorm", "prob"),
    ("fixed SGD, softmax cross-entropy, probabilistic truncation", "fixed", "softmax", "prob"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-adam", action="store_true", help="skip the Adam reference (about 1 minute per seed)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = load_config()
    splits = make_splits(cfg)
    epochs, seeds = (2, 1) if a.quick else (a.epochs, a.seeds)
    grid = LR_GRID[:2] if a.quick else LR_GRID
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"setup": {"train": len(splits["train"][1]), "val": len(splits["val"][1]), "test": len(splits["test"][1]),
                        "batch": BATCH, "epochs": epochs, "seeds": list(range(seeds)), "lr_grid": grid,
                        "note": "whole batches only (78 per epoch); lr chosen on validation accuracy at the last epoch, seed 0"},
              "variants": []}
    t0 = time.time()
    for name, kind, loss, tm in VARIANTS:
        grid_runs = []
        for lr in grid:
            r = train_variant(kind, loss, lr, 0, splits, epochs, tm or "prob")
            grid_runs.append({"lr": lr, "val_final": r["val_final"]})
            print(f"{name[:60]:60s} lr={lr:<8.5f} val={r['val_final']:.4f}  [{time.time() - t0:5.0f}s]", flush=True)
        best = max(grid_runs, key=lambda g: g["val_final"])["lr"]
        runs = [train_variant(kind, loss, best, s, splits, epochs, tm or "prob", test=True) for s in range(seeds)]
        accs = torch.tensor([r["test_acc"] for r in runs])
        curve = torch.tensor([r["val_curve"] for r in runs]).mean(0).tolist()
        result["variants"].append({"name": name, "kind": kind, "loss": loss, "trunc": tm, "lr": best, "grid": grid_runs,
                                   "test_acc": [r["test_acc"] for r in runs], "test_mean": float(accs.mean()), "overflow_steps": [r.get("overflow_steps") for r in runs],
                                   "test_std": float(accs.std()) if seeds > 1 else None, "val_curve_mean": curve})
        print(f"  -> lr {best}: test {accs.mean():.4f} +- {accs.std() if seeds > 1 else 0:.4f}", flush=True)
        (OUT / ("accuracy_quick.json" if a.quick else "accuracy.json")).write_text(json.dumps(result, indent=1))
    if not a.no_adam and not a.quick:
        base = []
        for s in range(seeds):
            c = dict(cfg, seed=s)
            _, m = train_ann(c, splits)
            base.append({"seed": s, "test_acc": m["test"]["accuracy"], "epochs": m["epochs_run"]})
            print("adam + cross-entropy baseline, seed", s, m["test"]["accuracy"], flush=True)
        result["adam_baseline"] = {"runs": base, "test_mean": sum(b["test_acc"] for b in base) / len(base),
                                   "note": "src/ann_model.py::train_ann with configs/experiment_config.yaml (Adam 1e-3, batch 64, 20 epochs)"}
    (OUT / ("accuracy_quick.json" if a.quick else "accuracy.json")).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
