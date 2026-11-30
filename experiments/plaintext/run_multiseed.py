"""
Task 1: multi-seed plaintext results (ANN, STDP SNN + readout, untrained control + readout).

    .venv/bin/python experiments/plaintext/run_multiseed.py [--seeds 0 1 2 3 4] [--quick] [--threads 3]

For each seed the ANN, the SNN and the control are run exactly like the dashboard does (see pipeline.py).
Writes results/experiments/plaintext/multiseed.json and models/seed<k>.pt (trained weights, used by run_fixedpoint.py).
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

# Test set re-encoded with other encoding seeds (the dashboard always uses 3_000_000 + i): isolates encoder noise.
NOISE_SEEDS = [4_000_000, 5_000_000, 6_000_000]


def run_seed(seed, noise=True, quick=False, log=print):
    cfg = P.make_config(seed=seed)
    splits = P.make_splits(cfg)
    t0 = time.time()

    model, ann = P.run_ann(cfg, splits)
    log(f"  seed {seed}  ANN      acc {ann['test_accuracy']:.4f}  F1 {ann['test_macro_f1']:.4f}")

    layer, snn_res, snn = P.snn_experiment(cfg, splits)
    log(f"  seed {seed}  SNN      acc {snn['test_accuracy']:.4f}  F1 {snn['test_macro_f1']:.4f}  "
        f"hidden spikes {snn['activity']['avg_hidden_spikes']:.2f}  ever fired {snn['activity']['neurons_ever_fired']}  "
        f"(STDP {snn['stdp']['seconds']} s)")

    ctrl_layer, ctrl_res, ctrl = P.control_experiment(cfg, splits)
    log(f"  seed {seed}  control  acc {ctrl['test_accuracy']:.4f}  F1 {ctrl['test_macro_f1']:.4f}  "
        f"hidden spikes {ctrl['activity']['avg_hidden_spikes']:.2f}  ever fired {ctrl['activity']['neurons_ever_fired']}")

    entry = {"seed": seed, "ann": ann, "snn": snn, "control": ctrl}
    if noise:
        entry["test_encoding_noise"] = {
            "encoding_seeds": NOISE_SEEDS,
            "snn": [P.test_accuracy_on_new_encoding(layer, snn_res["readout"], splits, cfg, s) for s in NOISE_SEEDS],
            "control": [P.test_accuracy_on_new_encoding(ctrl_layer, ctrl_res["readout"], splits, cfg, s) for s in NOISE_SEEDS],
        }
    entry["seconds"] = round(time.time() - t0, 1)

    models = P.out_dir_models(quick)
    torch.save({"W": layer.W, "theta": layer.theta, "readout_W": snn_res["readout"].W.detach(),
                "readout_b": snn_res["readout"].b.detach(), "ann": model.state_dict()}, models / f"seed{seed}.pt")
    return entry


def aggregate(entries):
    def col(model, key):
        return [e[model][key] for e in entries]

    agg = {}
    for model in ("ann", "snn", "control"):
        agg[model] = {"test_accuracy": P.stats(col(model, "test_accuracy")),
                      "test_macro_f1": P.stats(col(model, "test_macro_f1")),
                      "val_accuracy": P.stats(col(model, "val_accuracy")),
                      "per_class_recall_mean": torch.tensor(col(model, "per_class_recall")).mean(0).tolist(),
                      "per_class_recall_min": torch.tensor(col(model, "per_class_recall")).min(0).values.tolist(),
                      "per_class_recall_max": torch.tensor(col(model, "per_class_recall")).max(0).values.tolist()}
    for model in ("snn", "control"):
        for key in ("avg_hidden_spikes", "neurons_ever_fired", "firing_rate", "avg_input_spikes"):
            agg[model][key] = P.stats([e[model]["activity"][key] for e in entries])
    agg["snn"]["theta_mean_after_stdp"] = P.stats([e["snn"]["stdp"]["theta_mean"] for e in entries])
    agg["snn"]["winning_steps_per_training_image"] = P.stats(
        [e["snn"]["stdp"]["avg_winning_steps_per_training_image"] for e in entries])
    # paired difference SNN - control on the same seed (same split, same readout procedure)
    agg["snn_minus_control_accuracy"] = P.stats([e["snn"]["test_accuracy"] - e["control"]["test_accuracy"] for e in entries])
    agg["ann_minus_snn_accuracy"] = P.stats([e["ann"]["test_accuracy"] - e["snn"]["test_accuracy"] for e in entries])
    if all("test_encoding_noise" in e for e in entries):
        for model in ("snn", "control"):
            within = [torch.tensor([e[model]["test_accuracy"]] + e["test_encoding_noise"][model]).std().item() for e in entries]
            agg[model]["test_encoding_std_within_seed_mean"] = float(torch.tensor(within).mean())
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true", help="1 seed (seed 0), results go to results/experiments/plaintext/quick/")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    P.set_threads(args.threads)
    seeds = [0] if args.quick else args.seeds

    print(f"[multiseed] seeds {seeds}, {args.threads} threads")
    t0 = time.time()
    entries = [run_seed(s, noise=True, quick=args.quick) for s in seeds]
    result = {"seeds": seeds, "per_seed": entries, "aggregate": aggregate(entries),
              "env": P.environment(), "seconds": round(time.time() - t0, 1),
              "config": {k: P.make_config()[k] for k in ("architecture", "simulation", "data", "ann", "neuron", "learning", "readout")}}
    path = P.save_json("multiseed.json", result, quick=args.quick)
    a = result["aggregate"]
    for m in ("ann", "snn", "control"):
        s = a[m]["test_accuracy"]
        print(f"[multiseed] {m:8s} accuracy {100 * s['mean']:.2f} +- {100 * s['std']:.2f}  (min {100 * s['min']:.2f}, max {100 * s['max']:.2f})")
    print(f"[multiseed] wrote {path}  ({result['seconds']} s)")
    return result


if __name__ == "__main__":
    main()
