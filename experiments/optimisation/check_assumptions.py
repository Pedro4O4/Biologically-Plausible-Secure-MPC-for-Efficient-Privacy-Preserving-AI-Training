"""
Stage 5 (worker F), plaintext checks of the assumptions behind two optimisations. No MP-SPDZ needed.

    .venv/bin/python experiments/optimisation/check_assumptions.py [--images 5000]

1. UPPER CLAMP. The STDP update of the winner's column is  new = col + k * (w_max - col)  with  k = lr * (trace - x_target).
   With trace_decay = 0.8 the trace is at most (1 - 0.8^T) / (1 - 0.8) (= 4.98 for T = 25), so k <= lr * (trace_max - x_target).
   If 0 <= col <= w_max and k <= 1 the result cannot exceed w_max: the upper clamp is dead code. The catch is "col <= w_max":
   the per-image rescaling to w_norm can push a weight above w_max. This script (a) prints the analytic bound and
   (b) runs the plaintext chain over real images and counts how often the UPPER clamp (and the lower one) changes a value,
   and the largest weight ever seen.
2. TRACE. The recursive trace  tr = decay * tr + s  against the closed form  sum_k decay^(t-k) s_k  with public constants:
   the same number in exact arithmetic; here the effect of quantising the constants (16 bits like the baseline, 24 bits as the
   optimised program) on the term  A = lr * (trace - x_target).
Results go to results/experiments/optimisation/check_assumptions.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

OUT = ROOT / "results" / "experiments" / "optimisation"


def analytic(cfg):
    L, T = cfg["learning"], cfg["simulation"]["num_steps"]
    d, lr, xt, wm = L["trace_decay"], L["lr"], L["x_target"], L["w_max"]
    tr_max = (1 - d ** T) / (1 - d)
    k_max, k_min = lr * (tr_max - xt), lr * (0 - xt)
    return {"trace_max": tr_max, "k_max": k_max, "k_min": k_min,
            "upper_clamp_dead_if_col_le_w_max": k_max <= 1.0,
            "lower_clamp_needed": "k_min < 0: a column entry below -k_min/(1-k_min)... falls under 0 after enough updates",
            "smallest_col_that_survives_the_most_negative_k": -k_min * wm / (1 - (-k_min)) if k_min < 0 else 0.0}


def chain(cfg, n_images, seed=0):
    """The plaintext chain (the dashboard's image order and encoding) with counters on the clamp."""
    L, T, w_norm = cfg["learning"], cfg["simulation"]["num_steps"], cfg["neuron"]["w_norm"]
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    X = make_splits(cfg)["train"][0]
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).tolist()
    W, theta = layer.W.clone(), layer.theta.clone()
    H = W.shape[1]
    st = {"wins": 0, "upper_active": 0, "lower_active": 0, "entries_checked": 0, "max_col_before_update": 0.0,
          "max_weight_after_normalisation": 0.0, "max_unclamped_new": -1e9, "min_unclamped_new": 1e9,
          "max_trace": 0.0, "max_over_wmax_after_norm": 0, "images_with_a_weight_above_wmax_after_norm": 0}
    for k, idx in enumerate(order[:n_images]):
        torch.manual_seed(seed * 100003 + k)
        spikes = rate_encode(X[idx], T)
        u, tr = torch.zeros(H), torch.zeros(W.shape[0])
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
                st["wins"] += 1
                st["entries_checked"] += new.numel()
                st["upper_active"] += int((new > L["w_max"]).sum())
                st["lower_active"] += int((new < 0).sum())
                st["max_col_before_update"] = max(st["max_col_before_update"], float(col.max()))
                st["max_unclamped_new"] = max(st["max_unclamped_new"], float(new.max()))
                st["min_unclamped_new"] = min(st["min_unclamped_new"], float(new.min()))
                st["max_trace"] = max(st["max_trace"], float(tr.max()))
                W[:, j] = new.clamp(0.0, L["w_max"])
                theta[j] += L["theta_plus"]
                u = torch.zeros_like(u)
        W = W * (w_norm / W.sum(0, keepdim=True).clamp_min(1e-8))
        mx = float(W.max())
        st["max_weight_after_normalisation"] = max(st["max_weight_after_normalisation"], mx)
        over = int((W > L["w_max"]).sum())
        st["max_over_wmax_after_norm"] = max(st["max_over_wmax_after_norm"], over)
        st["images_with_a_weight_above_wmax_after_norm"] += int(over > 0)
    st["images"] = n_images
    return st


def trace_quantisation(cfg, n=200):
    """
    A = lr * (trace - x_target) for every step, computed four ways on real spike trains, against exact float64:
      baseline_recursive_16bit   what mpc/secure_stdp.mpc does: trace = decay * trace + s with decay and lr quantised to 16 bits and a
                                 truncation after every product (emulated with round-to-nearest; the real one is probabilistic)
      lr_quantised_only          only lr stored in 16 bits (0.0200043), everything else exact
      closed_form_16bit          sum_k round(lr * decay^(t-k) * 2^16) * s_k - round(lr * x_target * 2^16): local, no truncation
      closed_form_24bit          the same with 24 fractional bits (the optimised program)
    """
    L, T = cfg["learning"], cfg["simulation"]["num_steps"]
    d, lr, xt = L["trace_decay"], L["lr"], L["x_target"]
    X = make_splits(cfg)["train"][0]
    S16, S24 = 2 ** 16, 2 ** 24
    c16, lr16, xt16 = round(d * S16), round(lr * S16), round(xt * S16)
    pw24 = [round(lr * d ** j * S24) for j in range(T)]
    pw16 = [round(lr * d ** j * S16) for j in range(T)]
    xt24, xtl16 = round(lr * xt * S24), round(lr * xt * S16)
    worst = {k: 0.0 for k in ("baseline_recursive_16bit", "lr_quantised_only", "closed_form_16bit", "closed_form_24bit")}
    for k in range(n):
        torch.manual_seed(7000 + k)
        sp = rate_encode(X[k], T).double()
        exact = torch.zeros(sp.shape[1], dtype=torch.float64)
        raw = torch.zeros_like(exact)
        for t in range(T):
            exact = d * exact + sp[t]
            a_exact = lr * (exact - xt)
            raw = torch.floor(raw * c16 / S16 + 0.5) + sp[t] * S16                      # raw16 trace, truncation after the product
            a_base = torch.floor((raw - xt16) * lr16 / S16 + 0.5) / S16                  # (tr - xt) * lr, truncated to 16 bits
            worst["baseline_recursive_16bit"] = max(worst["baseline_recursive_16bit"], float((a_base - a_exact).abs().max()))
            worst["lr_quantised_only"] = max(worst["lr_quantised_only"], float((lr16 / S16 * (exact - xt) - a_exact).abs().max()))
            a16 = sum(sp[kk] * pw16[t - kk] for kk in range(t + 1)) - xtl16
            a24 = sum(sp[kk] * pw24[t - kk] for kk in range(t + 1)) - xt24
            worst["closed_form_16bit"] = max(worst["closed_form_16bit"], float((a16 / S16 - a_exact).abs().max()))
            worst["closed_form_24bit"] = max(worst["closed_form_24bit"], float((a24 / S24 - a_exact).abs().max()))
    return {"images": n, "worst_abs_error_of_A": worst,
            "note": "A = lr * (trace - x_target) is between -0.04 and 0.06. One 16-bit weight step is 1.5e-5; the weight change is A * (w_max - w)."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=5000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"analytic": analytic(cfg), "trace_quantisation": trace_quantisation(cfg)}
    print(json.dumps(res["analytic"], indent=1))
    print(json.dumps(res["trace_quantisation"], indent=1))
    res["chain"] = chain(cfg, a.images)
    print(json.dumps(res["chain"], indent=1))
    (OUT / "check_assumptions.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
