"""
Final check, plaintext part: the plaintext ANN and the plaintext SNN, several seeds, with the repository's own pipeline
(experiments/plaintext/pipeline.py). For each seed it records the test accuracy, the macro-F1 and the TIME of

    training    ANN: 20 epochs of Adam.  SNN: STDP over the training images + hidden features of the training and validation
                images + the readout fit.
    inference   the 10,000 test images: ANN forward pass; SNN rate encoding + LIF layer + readout.

Nothing is written except --out. Run it on an otherwise idle machine, 3 torch threads (the project rule; other counts change
the numbers slightly).

    .venv/bin/python experiments/final_check/plaintext_measure.py --seeds 0 1 2 3 4 --out results/final_check/plaintext.json
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import pipeline as P  # noqa: E402
from ann_model import evaluate  # noqa: E402
from readout import classification_metrics  # noqa: E402


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def ann_run(cfg, splits):
    model, ann = P.run_ann(cfg, splits)
    Xte, yte = splits["test"]
    runs = [timed(lambda: evaluate(model, Xte, yte))[1] for _ in range(3)]       # the forward pass over the 10,000 test images
    return {"test_accuracy": ann["test_accuracy"], "test_macro_f1": ann["test_macro_f1"],
            "train_seconds": ann["train_seconds"], "inference_seconds_test_set": statistics.median(runs),
            "inference_runs": runs, "parameters": ann["parameters"]}


def snn_run(cfg, splits):
    T, thr = cfg["simulation"]["num_steps"], cfg["learning"]["threshold"]
    n_out = cfg["architecture"]["num_outputs"]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    layer, info = P.stdp_train(cfg, splits)                                       # labels are never used here

    def features(X, base_seed):                                                   # = pipeline.features, with the two parts timed
        enc = lif = 0.0
        out = []
        for i in range(0, len(X), 500):
            spikes, dt = timed(lambda: P.encode_batch(X[i:i + 500], base_seed + i, T))
            enc += dt
            counts, dt = timed(lambda: layer.spike_counts(spikes, threshold=thr))
            lif += dt
            out.append(counts / T)
        return torch.cat(out), enc, lif

    f_tr, e1, l1 = features(Xtr, P.FEATURE_SEEDS["train"])
    f_va, e2, l2 = features(Xva, P.FEATURE_SEEDS["val"])
    (ro, _), fit_s = timed(lambda: P.fit_readout(f_tr, ytr, f_va, yva, cfg))
    f_te, e3, l3 = features(Xte, P.FEATURE_SEEDS["test"])
    pred, pred_s = timed(lambda: ro.predict(f_te))
    m = classification_metrics(yte, pred, n_out)
    train_total = info["seconds"] + e1 + l1 + e2 + l2 + fit_s
    return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
            "stdp_seconds": info["seconds"], "hidden_features_train_val_seconds": e1 + l1 + e2 + l2,
            "readout_fit_seconds": fit_s, "train_total_seconds": train_total,
            "inference": {"encode_seconds": e3, "lif_seconds": l3, "readout_seconds": pred_s, "total_seconds": e3 + l3 + pred_s},
            "avg_winning_steps_per_training_image": info["avg_winning_steps_per_training_image"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P.set_threads(a.threads)
    rows = []
    for seed in a.seeds:
        cfg = P.make_config(seed=seed)
        splits = P.make_splits(cfg)
        ann = ann_run(cfg, splits)
        snn = snn_run(cfg, splits)
        rows.append({"seed": seed, "ann": ann, "snn": snn})
        print(f"seed {seed}  ANN acc {ann['test_accuracy']:.4f}  train {ann['train_seconds']:.1f} s  inference {ann['inference_seconds_test_set']:.2f} s"
              f"   |   SNN acc {snn['test_accuracy']:.4f}  train {snn['train_total_seconds']:.1f} s (STDP {snn['stdp_seconds']:.1f} s)"
              f"  inference {snn['inference']['total_seconds']:.1f} s", flush=True)
    agg = {}
    for kind, keys in (("ann", ("test_accuracy", "test_macro_f1", "train_seconds", "inference_seconds_test_set")),
                       ("snn", ("test_accuracy", "test_macro_f1", "stdp_seconds", "readout_fit_seconds", "train_total_seconds"))):
        agg[kind] = {k: P.stats([r[kind][k] for r in rows]) for k in keys}
    agg["snn"]["inference_total_seconds"] = P.stats([r["snn"]["inference"]["total_seconds"] for r in rows])
    result = {"what": "plaintext ANN and SNN, accuracy and time, one idle machine", "seeds": a.seeds, "per_seed": rows, "aggregate": agg,
              "config": {"num_train": cfg["data"]["num_train"], "num_val": cfg["data"]["num_val"], "T": cfg["simulation"]["num_steps"],
                         "ann": cfg["ann"], "learning": cfg["learning"], "readout": cfg["readout"]},
              "environment": {"python": platform.python_version(), "torch": torch.__version__, "threads": a.threads,
                              "machine": platform.machine(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
