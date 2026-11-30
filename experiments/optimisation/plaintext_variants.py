"""
Stage 5 (worker F): what do the optimisations that CHANGE the learning rule cost in ACCURACY? (plaintext, float32, no MP-SPDZ)

    .venv/bin/python experiments/optimisation/plaintext_variants.py [--seeds 0 1 2] [--variants base nt cl ...]

Same pipeline as the dashboard (experiments/plaintext/pipeline.py): 5,000 training images, one STDP epoch, readout, full 10,000-image
test set. The STDP loop is re-implemented here with switches:
    base     exactly STDPTrainer (checked against it)
    nt       rescale only the columns that won in the image (should equal base: untouched columns already sum to w_norm)
    cl       no upper clamp at w_max (the upper clamp is NOT dead code: see check_assumptions.json)
    k5/k25   rescale all columns only every 5th / 25th image
    never    never rescale (the weights drift)
    win      rescale only the winner's column, right after each win, and not at the end of the image
Output: results/experiments/optimisation/plaintext_variants.json (rewritten after every run, so a crash loses nothing).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))

import torch  # noqa: E402

import pipeline  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from stdp import STDPTrainer  # noqa: E402

OUT = ROOT / "results" / "experiments" / "optimisation" / "plaintext_variants.json"
VARIANTS = {"base": {}, "nt": {"norm": "touched"}, "cl": {"upper": False}, "k5": {"norm": "every", "k": 5},
            "k25": {"norm": "every", "k": 25}, "never": {"norm": "never"}, "win": {"norm": "win"}}


def train(cfg, X, upper=True, norm="all", k=1):
    L, T, w_norm = cfg["learning"], cfg["simulation"]["num_steps"], cfg["neuron"]["w_norm"]
    seed = cfg["seed"]
    layer = pipeline.new_layer(cfg)
    W, theta = layer.W, layer.theta
    H = W.shape[1]
    order = torch.Generator().manual_seed(seed)
    count = 0
    for _ in range(L["epochs"]):
        for idx in torch.randperm(len(X), generator=order).tolist():
            torch.manual_seed(seed * 100003 + count)
            spikes = rate_encode(X[idx], T)
            u, tr = torch.zeros(H), torch.zeros(W.shape[0])
            touched = set()
            for t in range(T):
                s = spikes[t]
                tr = L["trace_decay"] * tr + s
                u = layer.beta * u + s @ W
                thr = L["threshold"] + theta
                fired = u >= thr
                if fired.any():
                    j = int(torch.where(fired, u - thr, torch.full_like(u, -1e9)).argmax())
                    col = W[:, j].clone()
                    new = col + L["lr"] * (tr - L["x_target"]) * (L["w_max"] - col)
                    new = new.clamp(min=0.0, max=L["w_max"] if upper else None)
                    W[:, j] = new
                    if norm == "win":
                        W[:, j] *= w_norm / W[:, j].sum().clamp_min(1e-8)
                    theta[j] += L["theta_plus"]
                    touched.add(j)
                    u = torch.zeros_like(u)
            count += 1
            if norm == "all" or (norm == "every" and count % k == 0):
                W *= w_norm / W.sum(0, keepdim=True).clamp_min(1e-8)
            elif norm == "touched" and touched:
                idxs = sorted(touched)
                W[:, idxs] *= w_norm / W[:, idxs].sum(0, keepdim=True).clamp_min(1e-8)
    return layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    pipeline.set_threads(2)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for seed in a.seeds:
        cfg = pipeline.make_config(seed=seed)
        splits = make_splits(cfg)
        X = splits["train"][0]
        ref = None
        for name in a.variants:
            key = f"{name}_seed{seed}"
            if key in res:
                continue
            t0 = time.time()
            layer = train(cfg, X, **VARIANTS[name])
            if name == "base":                                         # sanity: equal to the repository's trainer
                chk = pipeline.new_layer(cfg)
                tr = STDPTrainer(chk, cfg["learning"])
                gen = torch.Generator().manual_seed(cfg["seed"])
                for k, idx in enumerate(torch.randperm(len(X), generator=gen).tolist()):
                    torch.manual_seed(cfg["seed"] * 100003 + k)
                    tr.train_sample(rate_encode(X[idx], cfg["simulation"]["num_steps"]))
                same = float((chk.W - layer.W).abs().max())
            else:
                same = None
            fit = pipeline.fit_and_test(layer, splits, cfg)
            m = fit["metrics"]
            if name == "base":
                ref = layer.W.clone()
            res[key] = {"variant": name, "seed": seed, "test_accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                        "max_weight_diff_vs_base": None if ref is None or name == "base" else float((layer.W - ref).abs().max()),
                        "mean_weight_diff_vs_base": None if ref is None or name == "base" else float((layer.W - ref).abs().mean()),
                        "max_weight": float(layer.W.max()), "theta_max": float(layer.theta.max()),
                        "neurons_ever_fired": fit["activity"]["neurons_ever_fired"], "equals_STDPTrainer_max_abs": same,
                        "seconds": round(time.time() - t0)}
            OUT.write_text(json.dumps(res, indent=1))
            print(key, {k: v for k, v in res[key].items() if k not in ("variant", "seed")}, flush=True)


if __name__ == "__main__":
    main()
