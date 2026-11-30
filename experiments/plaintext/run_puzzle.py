"""
Task 2: why did the untrained control give EXACTLY 55.68 % on two dashboard runs (config seed 0 and seed 1)?

    .venv/bin/python experiments/plaintext/run_puzzle.py [--quick] [--threads 3]

The control is: LIFLayer with random weights (seed = config seed), theta = 0, features = hidden spike counts / T at the
learning threshold, readout trained on the seed's training split, accuracy on the full test set (app_server._readout_run).
This script computes it with the dashboard's exact procedure for seeds 0..4 and then tests the hypotheses:

  H1 pipeline bug: both seeds use the same hidden layer          -> compare weights and features
  H2 same predictions                                            -> compare predictions image by image, confusion, macro-F1
  H3 property of the setup (accuracy does not depend on seed)    -> other seeds, and a weight-seed x split-seed grid
  H4 coincidence of two integers (5568 correct images of 10000)  -> how often do two seeds tie among 25 seeds?
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
from readout import classification_metrics  # noqa: E402


class ControlLab:
    """Control accuracy for any (hidden-layer seed, split seed) pair, with the dashboard's procedure."""

    def __init__(self, threads_log=print):
        self.splits, self.cfgs, self.layers, self.test_feats = {}, {}, {}, {}

    def drop(self, seed):
        for d in (self.cfgs, self.splits, self.layers, self.test_feats):
            d.pop(seed, None)

    def cfg(self, seed):
        if seed not in self.cfgs:
            self.cfgs[seed] = P.make_config(seed=seed)
            self.splits[seed] = P.make_splits(self.cfgs[seed])
        return self.cfgs[seed]

    def layer(self, wseed):
        if wseed not in self.layers:
            self.layers[wseed] = P.new_layer(self.cfg(wseed), seed=wseed)
        return self.layers[wseed]

    def test_features(self, wseed):
        if wseed not in self.test_feats:
            cfg = self.cfg(wseed)
            self.test_feats[wseed] = P.features(self.layer(wseed), self.splits[wseed]["test"][0], P.FEATURE_SEEDS["test"], cfg)[0]
        return self.test_feats[wseed]

    def cell(self, wseed, sseed):
        """Hidden layer with weight seed `wseed`, readout trained on the split of seed `sseed`."""
        cfg, splits, layer = self.cfg(sseed), self.splits[sseed], self.layer(wseed)
        (Xtr, ytr), (Xva, yva), (_, yte) = splits["train"], splits["val"], splits["test"]
        f_tr = P.features(layer, Xtr, P.FEATURE_SEEDS["train"], cfg)[0]
        f_va = P.features(layer, Xva, P.FEATURE_SEEDS["val"], cfg)[0]
        f_te = self.test_features(wseed)
        ro, hist = P.fit_readout(f_tr, ytr, f_va, yva, cfg)
        pred = ro.predict(f_te)
        m = classification_metrics(yte, pred, 10)
        return {"weight_seed": wseed, "split_seed": sseed, "correct": int((pred == yte).sum()), "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"], "per_class_recall": m["per_class"], "confusion": m["confusion"],
                "val_accuracy": hist[-1]["val_acc"], "train_accuracy": hist[-1]["train_acc"], "_pred": pred}


def split_indices(seed, n_train=5000):
    """Indices of the training images that make_splits(seed) draws from the 60,000 MNIST training images."""
    return torch.randperm(60000, generator=torch.Generator().manual_seed(seed))[:n_train].tolist()


def expected_tie_pairs(correct_counts):
    """Normal approximation: P(two seeds give the same integer count) ~ 1 / (2 sigma sqrt(pi)); times the number of pairs."""
    n = len(correct_counts)
    sigma = float(torch.tensor(correct_counts, dtype=torch.float64).std())
    p_pair = 1.0 / (2.0 * sigma * math.sqrt(math.pi))
    return {"sigma_correct_images": sigma, "p_tie_per_pair": p_pair, "pairs": n * (n - 1) // 2,
            "expected_tie_pairs": p_pair * n * (n - 1) / 2}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="seeds 0 and 1 only, no grid, no extra seeds")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    P.set_threads(args.threads)
    t0 = time.time()
    lab = ControlLab()
    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]

    # ---- 1. the dashboard procedure, seeds 0..4
    diag = {}
    for s in seeds:
        diag[s] = lab.cell(s, s)
        print(f"[puzzle] seed {s}: control accuracy {diag[s]['accuracy']:.10f}  ({diag[s]['correct']} of 10000 correct)  macro-F1 {diag[s]['macro_f1']:.4f}", flush=True)
    repeat = lab.cell(0, 0)
    deterministic = repeat["correct"] == diag[0]["correct"] and torch.equal(repeat["_pred"], diag[0]["_pred"])

    # ---- 2. what differs between seed 0 and seed 1
    l0, l1 = lab.layer(0), lab.layer(1)
    f0, f1 = lab.test_features(0), lab.test_features(1)
    p0, p1 = diag[0]["_pred"], diag[1]["_pred"]
    y = lab.splits[0]["test"][1]
    c0, c1 = p0 == y, p1 == y
    pair01 = {
        "weights_identical": bool(torch.equal(l0.W, l1.W)),
        "weights_max_abs_difference": float((l0.W - l1.W).abs().max()),
        "weights_correlation": float(torch.corrcoef(torch.stack([l0.W.flatten(), l1.W.flatten()]))[0, 1]),
        "test_images_with_identical_feature_vector": float((f0 == f1).all(1).float().mean()),
        "mean_abs_feature_difference": float((f0 - f1).abs().mean()),
        "test_images_with_identical_prediction": float((p0 == p1).float().mean()),
        "correct_in_both": int((c0 & c1).sum()), "correct_only_seed0": int((c0 & ~c1).sum()),
        "correct_only_seed1": int((~c0 & c1).sum()), "wrong_in_both": int((~c0 & ~c1).sum()),
        "confusion_matrices_identical": diag[0]["confusion"] == diag[1]["confusion"],
        "macro_f1": [diag[0]["macro_f1"], diag[1]["macro_f1"]],
        "per_class_recall_seed0": diag[0]["per_class_recall"], "per_class_recall_seed1": diag[1]["per_class_recall"],
        "train_images_shared_by_the_two_splits": len(set(split_indices(0)) & set(split_indices(1))),
    }
    # image-level agreement between all pairs of the 5 seeds
    agree = {f"{a}-{b}": float((diag[a]["_pred"] == diag[b]["_pred"]).float().mean()) for a in seeds for b in seeds if a < b}

    # ---- 3. weight seed x split seed grid
    grid = None
    if not args.quick:
        gs = [0, 1, 2]
        grid = {"seeds": gs, "correct": [[lab.cell(w, s)["correct"] for s in gs] for w in gs]}
        for w in gs:
            print(f"[puzzle] grid, hidden-layer seed {w}: correct images for split seeds {gs} = {grid['correct'][w]}", flush=True)

    # ---- 4. 25 seeds: how often do two seeds tie?
    many = None
    if not args.quick:
        many_seeds = list(range(25))
        correct = []
        for s in many_seeds:
            if s in diag:
                correct.append(diag[s]["correct"])
            else:
                correct.append(lab.cell(s, s)["correct"])
                lab.drop(s)                             # keep memory small
        ties = [(a, b, correct[a]) for a in many_seeds for b in many_seeds if a < b and correct[a] == correct[b]]
        many = {"seeds": many_seeds, "correct": correct, "accuracy_mean": sum(correct) / len(correct) / 10000,
                "accuracy_min": min(correct) / 10000, "accuracy_max": max(correct) / 10000,
                "tied_pairs": ties, "n_tied_pairs": len(ties), **expected_tie_pairs(correct)}
        print(f"[puzzle] 25 seeds: min {min(correct)} max {max(correct)} tied pairs {ties}", flush=True)

    out = {"seeds": seeds,
           "diagonal": {str(s): {k: v for k, v in d.items() if k != "_pred"} for s, d in diag.items()},
           "same_seed_rerun_identical": deterministic, "seed0_vs_seed1": pair01, "prediction_agreement_between_seeds": agree,
           "grid_hidden_layer_seed_by_split_seed": grid, "many_seeds": many, "seconds": round(time.time() - t0, 1)}
    path = P.save_json("puzzle.json", out, quick=args.quick)
    print(f"[puzzle] wrote {path}  ({out['seconds']} s)")
    return out


if __name__ == "__main__":
    main()
