"""
Stage 6, task 2: why do two reports give different numbers for the SAME Adam + cross-entropy ANN?

    docs/reports/plaintext.md   (experiments/plaintext/pipeline.py::run_ann via run_multiseed.py)   seeds 0, 1, 2: 92.96, 92.51, 93.41   (3 torch threads)
    docs/reports/secure_ann.md  (experiments/secure_ann/study.py, "adam_baseline")                  seeds 0, 1, 2: 92.92, 92.83, 93.20   (2 torch threads)

Reading the two scripts shows two differences in the setup, not in the training loop (both call src/ann_model.py::train_ann with the same config):

    1. the DATA SPLIT. run_multiseed.py builds the splits per seed (`make_config(seed=s)` then `make_splits(cfg)`), so seed s trains on a different 5,000 / 1,000
       image subset of the MNIST training set for every s. study.py builds `splits = make_splits(cfg)` ONCE with the config seed 0 and then calls
       `train_ann(dict(cfg, seed=s), splits)`: the initialisation and the batch order follow the seed, the split stays that of seed 0.
    2. the number of torch THREADS (3 against 2), which changes the order of floating-point additions (plaintext.md: seed 0 gives 92.94 / 92.92 / 92.96 with 1 / 2 / 3 threads).

This script tests both by running the ANN for the four combinations of {split of seed 0, split of seed s} x {2 threads, 3 threads} for seeds 0, 1, 2 (seed 0: the two splits
coincide). Everything is plaintext, CPU only; the output is results/experiments/recording/ann_discrepancy.json.

    .venv/bin/python experiments/recording/ann_discrepancy.py
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))
import pipeline as P                                   # noqa: E402

OUT = ROOT / "results" / "experiments" / "recording" / "ann_discrepancy.json"
SEEDS = (0, 1, 2)
THREADS = (2, 3)
REPORTED = {"plaintext.md (split of seed s, 3 threads)": {0: 0.9296, 1: 0.9251, 2: 0.9341},
            "secure_ann.md (split of seed 0, 2 threads)": {0: 0.9292, 1: 0.9283, 2: 0.9320}}


def main():
    res = {"what": "Adam + cross-entropy ANN 784-100-10, 20 epochs, batch 64, lr 1e-3 (src/ann_model.py): test accuracy over the split used and the number of threads",
           "reported": {k: {str(s): v for s, v in d.items()} for k, d in REPORTED.items()}, "runs": [], "split_overlap": {}, "complete": False}
    cfg0 = P.make_config(seed=0)
    splits0 = P.make_splits(cfg0)
    t0 = time.time()
    for seed in SEEDS:
        cfg_s = P.make_config(seed=seed)
        splits_s = P.make_splits(cfg_s)
        same_split = bool(torch.equal(splits0["train"][0], splits_s["train"][0])) and bool(torch.equal(splits0["val"][0], splits_s["val"][0]))
        # how many of the 5,000 training images does the split of seed s share with the split of seed 0? (the permutation of data.make_splits, recomputed)
        perm = lambda sd: torch.randperm(60000, generator=torch.Generator().manual_seed(sd))
        tr0, trs = set(perm(0)[:5000].tolist()), set(perm(seed)[:5000].tolist())
        res["split_overlap"][str(seed)] = {"identical_to_seed0_split": same_split, "train_images_shared_with_seed0_split": len(tr0 & trs)}
        for split_name, splits in (("seed0", splits0), ("seed_s", splits_s)):
            if seed == 0 and split_name == "seed_s":
                continue                                    # identical to seed0
            for threads in THREADS:
                torch.set_num_threads(threads)
                _, ann = P.run_ann(P.make_config(seed=seed), splits)    # the config seed controls the init and the batch order, `splits` the data
                res["runs"].append({"seed": seed, "split": "seed 0" if split_name == "seed0" else f"seed {seed}", "threads": threads,
                                    "test_accuracy": ann["test_accuracy"], "test_macro_f1": ann["test_macro_f1"], "val_accuracy": ann["val_accuracy"],
                                    "train_accuracy": ann["train_accuracy"]})
                print(f"seed {seed}  split of {res['runs'][-1]['split']}  {threads} threads  acc {100 * ann['test_accuracy']:.2f}  [{time.time() - t0:.0f}s]", flush=True)
                OUT.write_text(json.dumps(res, indent=1))
    res["seconds"] = round(time.time() - t0, 1)
    res["complete"] = True
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
