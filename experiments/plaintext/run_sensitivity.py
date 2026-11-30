"""
Task 3: small STDP sensitivity study on seed 0 (one setting changed at a time, 11 extra STDP + readout runs).

    .venv/bin/python experiments/plaintext/run_sensitivity.py [--quick] [--threads 3]

Only evidence for a recommendation: the official defaults in configs/experiment_config.yaml are NOT changed (the config is
copied and overridden in memory). Validation accuracy is reported next to test accuracy because choosing a setting by its
TEST accuracy would tune on the test set.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

# (label, overrides). 11 runs; the default setting is the seed-0 SNN of run_multiseed.py (not counted).
SETTINGS = [
    ("learning.lr = 0.005", {"learning.lr": 0.005}),
    ("learning.lr = 0.01", {"learning.lr": 0.01}),
    ("learning.lr = 0.04", {"learning.lr": 0.04}),
    ("learning.theta_plus = 0.1", {"learning.theta_plus": 0.1}),
    ("learning.theta_plus = 0.25", {"learning.theta_plus": 0.25}),
    ("learning.theta_plus = 1.0", {"learning.theta_plus": 1.0}),
    ("learning.theta_plus = 2.0", {"learning.theta_plus": 2.0}),
    ("learning.epochs = 2", {"learning.epochs": 2}),
    ("learning.epochs = 3", {"learning.epochs": 3}),
    ("learning.threshold = 10", {"learning.threshold": 10.0}),
    ("learning.threshold = 25", {"learning.threshold": 25.0}),
]
QUICK_SETTINGS = SETTINGS[1:2]


def binomial_se(p, n):
    return math.sqrt(p * (1 - p) / n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one setting only; results go to results/experiments/plaintext/quick/")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    P.set_threads(args.threads)
    t0 = time.time()
    settings = QUICK_SETTINGS if args.quick else SETTINGS

    cfg0 = P.make_config(seed=0)
    splits = P.make_splits(cfg0)

    def run(label, overrides):
        cfg = P.make_config(overrides, seed=0)
        _, _, s = P.snn_experiment(cfg, splits)
        row = {"setting": label, "overrides": overrides, "test_accuracy": s["test_accuracy"], "test_macro_f1": s["test_macro_f1"],
               "val_accuracy": s["val_accuracy"], "train_accuracy": s["train_accuracy"],
               "avg_hidden_spikes": s["activity"]["avg_hidden_spikes"], "neurons_ever_fired": s["activity"]["neurons_ever_fired"],
               "theta_mean": s["stdp"]["theta_mean"], "stdp_seconds": s["stdp"]["seconds"]}
        print(f"[sensitivity] {label:30s} val {100 * row['val_accuracy']:.1f}  test {100 * row['test_accuracy']:.2f}  "
              f"F1 {100 * row['test_macro_f1']:.2f}  spikes {row['avg_hidden_spikes']:.2f}  ever fired {row['neurons_ever_fired']}  "
              f"({row['stdp_seconds']} s)", flush=True)
        return row

    # default setting: reuse the seed-0 SNN of the multi-seed run when available (identical by construction), else run it
    try:
        ms = P.load_json("multiseed.json", quick=args.quick)
        d = ms["per_seed"][0]["snn"]
        default = {"setting": "default (lr 0.02, theta_plus 0.5, epochs 1, threshold 15)", "overrides": {},
                   "test_accuracy": d["test_accuracy"], "test_macro_f1": d["test_macro_f1"], "val_accuracy": d["val_accuracy"],
                   "train_accuracy": d["train_accuracy"], "avg_hidden_spikes": d["activity"]["avg_hidden_spikes"],
                   "neurons_ever_fired": d["activity"]["neurons_ever_fired"], "theta_mean": d["stdp"]["theta_mean"],
                   "stdp_seconds": d["stdp"]["seconds"], "source": "run_multiseed.py, seed 0"}
    except FileNotFoundError:
        default = run("default (lr 0.02, theta_plus 0.5, epochs 1, threshold 15)", {})
        default["source"] = "run here"
    rows = [default] + [run(label, ov) for label, ov in settings]
    out = {"seed": 0, "n_extra_runs": len(settings), "rows": rows,
           "test_set_binomial_se": binomial_se(default["test_accuracy"], 10000),
           "val_set_binomial_se": binomial_se(default["val_accuracy"], 1000),
           "env": P.environment(), "seconds": round(time.time() - t0, 1)}
    path = P.save_json("sensitivity.json", out, quick=args.quick)
    print(f"[sensitivity] wrote {path}  ({out['seconds']} s)")
    return out


if __name__ == "__main__":
    main()
