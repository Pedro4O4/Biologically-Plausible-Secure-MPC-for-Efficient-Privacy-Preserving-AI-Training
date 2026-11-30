"""
Secure readout, step 1 of 2: the PLAINTEXT side. Accuracy of the softmax / cross-entropy approximations with the secure
arithmetic emulated (16 fractional bits, probabilistic truncation as stochastic rounding), BEFORE any of them is paid for in MPC.

    .venv/bin/python experiments/secure_readout/run_plaintext.py [--quick]

Writes results/experiments/secure_readout/plaintext_study.json and prints the tables used in docs/reports/secure_readout.md.
Features: the hidden spike counts of the dashboard's STDP layer (results/stdp/model.pt, read only), the dashboard's encoding seeds.
Learning rates are chosen on the validation split (float arithmetic, three data orders that are not used afterwards); the test
split (10,000 images) is used only for the reported numbers.
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import mpc_readout as R                                   # noqa: E402
from readout import LinearReadout, classification_metrics  # noqa: E402

OUT = ROOT / "results" / "experiments" / "secure_readout" / "plaintext_study.json"
B = 50                                                     # 5000 / 50 = 100 steps per epoch exactly
LR_GRID = {"softmax": (0.01, 0.03, 0.1, 0.3, 1.0), "polysoftmax": (0.01, 0.03, 0.1, 0.3, 1.0),
           "hardsig": (0.01, 0.03, 0.1, 0.3, 1.0), "mse": (0.01, 0.03, 0.1, 0.3, 1.0), "perceptron": (0.3, 1.0)}
TUNE_SEEDS, EVAL_SEEDS = (100, 101, 102), (0, 1, 2, 3, 4)
EPOCHS = (1, 5)


def mean_std(v):
    t = torch.tensor(v, dtype=torch.float64)
    return {"mean": float(t.mean()), "std": float(t.std(unbiased=True)) if len(v) > 1 else 0.0, "min": float(t.min()), "max": float(t.max()), "n": len(v)}


def metrics(Wt, X, y):
    W = Wt.double() / (R.SCALE if Wt.dtype == torch.int64 else 1)
    pred = (R.augment(X).double() @ W.T).argmax(1)
    m = classification_metrics(y, pred, 10)
    return m["accuracy"], m["macro_f1"], pred


def main(quick=False):
    torch.set_num_threads(2)
    t0 = time.time()
    f = R.load_features()
    (Xtr, ytr), (Xva, yva), (Xte, yte), T = f["train"], f["val"], f["test"], f["T"]
    n = len(Xtr)
    seeds_eval = EVAL_SEEDS[:2] if quick else EVAL_SEEDS
    res = {"B": B, "T": T, "n_train": n, "steps_per_epoch": n // B, "eval_seeds": list(seeds_eval), "tune_seeds": list(TUNE_SEEDS)}

    # ---- the reference of the repository: LinearReadout, full-batch Adam (config readout: 300 steps, lr 0.05)
    ro = LinearReadout(Xtr.shape[1], 10)
    ro.fit(Xtr.float() / T, ytr, Xva.float() / T, yva, 300, 0.05, 10)
    pred = ro.predict(Xte.float() / T)
    m = classification_metrics(yte, pred, 10)
    res["adam_reference"] = {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"], "steps": 300, "lr": 0.05,
                             "sample_gradients": 300 * n, "optimizer": "Adam, full batch (LinearReadout.fit)"}
    print(f"LinearReadout (Adam, 300 full-batch steps, lr 0.05): test acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")

    # ---- learning-rate choice on the validation split (float arithmetic, 5 epochs)
    tuning, chosen = {}, {}
    for algo, _, _ in R.ALGOS:
        tuning[algo] = {}
        for lr in LR_GRID[algo]:
            accs = [metrics(R.train(algo, Xtr, ytr, R.make_order(n, B, 5, s), lr, arith="float"), Xva, yva)[0] for s in TUNE_SEEDS]
            tuning[algo][lr] = sum(accs) / len(accs)
        chosen[algo] = max(tuning[algo], key=lambda k: (tuning[algo][k], -k))      # best validation accuracy, smaller lr on ties
    res["lr_tuning_val_acc"] = {a: {str(k): v for k, v in d.items()} for a, d in tuning.items()}
    res["lr_chosen"] = chosen
    print("chosen learning rates (validation, float):", chosen)

    # ---- the main comparison: float vs the secure arithmetic emulated, 5 data orders, 1 and 5 epochs
    rows = {}
    for algo, name, _ in R.ALGOS:
        lr = chosen[algo]
        for ep in EPOCHS:
            r = {"float": [], "fx": [], "fx_f1": [], "float_f1": [], "fx_floor": [], "fx_nearest": [], "fx_fold": [], "max_dW_fx_vs_float": [],
                 "pred_differs_from_softmax_fx": []}
            for s in seeds_eval:
                order = R.make_order(n, B, ep, s)
                Wf = R.train(algo, Xtr, ytr, order, lr, arith="float")
                Wx = R.train(algo, Xtr, ytr, order, lr, arith="fx", seed=s)
                af, ff, _ = metrics(Wf, Xte, yte)
                ax, fx1, px = metrics(Wx, Xte, yte)
                r["float"].append(af)
                r["float_f1"].append(ff)
                r["fx"].append(ax)
                r["fx_f1"].append(fx1)
                r["max_dW_fx_vs_float"].append(float((Wx.double() / R.SCALE - Wf).abs().max()))
                if ep == EPOCHS[-1]:
                    r["fx_floor"].append(metrics(R.train(algo, Xtr, ytr, order, lr, arith="fx", mode="floor", seed=s), Xte, yte)[0])
                    r["fx_nearest"].append(metrics(R.train(algo, Xtr, ytr, order, lr, arith="fx", mode="nearest", seed=s), Xte, yte)[0])
                    r["fx_fold"].append(metrics(R.train(algo, Xtr, ytr, order, lr, arith="fx", seed=s, fold=True), Xte, yte)[0])
                r.setdefault("_pred", []).append(px)
            rows[(algo, ep)] = r
        print(f"{algo:12s} lr {lr:<5}  " + "  ".join(f"{ep}ep: float {sum(rows[(algo, ep)]['float']) / len(seeds_eval):.4f} fx {sum(rows[(algo, ep)]['fx']) / len(seeds_eval):.4f}" for ep in EPOCHS))
    ref = rows[("softmax", EPOCHS[-1])]["_pred"]
    for algo, _, _ in R.ALGOS:
        for ep in EPOCHS:
            r = rows[(algo, ep)]
            if ep == EPOCHS[-1]:
                r["pred_differs_from_softmax_fx"] = [int((p != q).sum()) for p, q in zip(r["_pred"], ref)]
            del r["_pred"]
    res["main"] = {f"{a}|{ep}": {"lr": chosen[a], **{k: (mean_std(v) if v else None) for k, v in rows[(a, ep)].items()}} for a, ep in rows}

    # ---- where fixed point bites: small learning rates and the rounding of the truncation (mse and softmax, 5 epochs, seed 0)
    small = {}
    for algo in ("mse", "softmax"):
        for lr in (0.0001, 0.001, 0.01):
            order = R.make_order(n, B, 5, 0)
            small[f"{algo}|{lr}"] = {
                "float": metrics(R.train(algo, Xtr, ytr, order, lr, arith="float"), Xte, yte)[0],
                **{mode: metrics(R.train(algo, Xtr, ytr, order, lr, arith="fx", mode=mode), Xte, yte)[0] for mode in ("stochastic", "floor", "nearest")},
                "lr_effective": R.lr_constant(lr, B)[1]}
    res["small_lr"] = small
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"\nwritten {OUT}  ({res['seconds']} s)")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
