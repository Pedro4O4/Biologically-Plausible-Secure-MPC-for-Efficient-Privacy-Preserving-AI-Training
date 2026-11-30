"""
How close were the winner decisions, and could the weight error of the secure chain have flipped one? (worker C1)

    .venv/bin/python experiments/secure_chain/analyze.py [N]       # needs results/experiments/secure_chain/chain_N{N}_rerun.pt

For every step the plaintext chain knows the DECISION GAP: how far the best neuron is from the threshold, or from the
runner-up (whichever is smaller). A fixed-point error smaller than the gap cannot change the decision. This script takes
the weight error that the secure chain really had at the END (secure W minus plaintext W), turns it into an error of the
membrane potential, du = s_t @ dW, for the real spike trains, and counts the steps whose gap is below 2 * max|du| (the best
and the runner-up could move in opposite directions). It is an ESTIMATE from the final-state error, not a measurement:
the real error at an earlier image was smaller, so this is on the cautious side for these N.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import mpc_train  # noqa: E402
import run as chain_run  # noqa: E402
from config_loader import load_config  # noqa: E402
from lif_model import LIFLayer  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    cfg = load_config()
    layer = LIFLayer(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["neuron"], cfg["seed"])
    spikes, _ = chain_run.images(cfg, n)
    plain = mpc_train.plain_chain(layer, cfg["learning"], spikes)
    sec = torch.load(chain_run.OUT / f"chain_N{n}_rerun.pt")
    dW = sec["W_secure"] - plain["W"]
    du = torch.stack([(s[t] @ dW).abs().max() for s in spikes for t in range(s.shape[0])])
    gaps = torch.tensor(plain["risks"])
    q = lambda x, p: float(torch.quantile(x, p))
    wins = torch.zeros(layer.n_hid)                                  # how often each neuron won (its column was updated)
    for row in plain["winners"]:
        for j in row:
            if j >= 0:
                wins[j] += 1
    col_err = dW.abs().max(0).values
    rank = lambda x: x.argsort().argsort().float()
    spearman = float(torch.corrcoef(torch.stack([rank(wins), rank(col_err)]))[0, 1])
    worst = int(col_err.argmax())
    out = {
        "images": n, "steps": len(gaps),
        "error_vs_updates": {"spearman_wins_vs_column_max_error": spearman, "worst_column": worst,
                             "worst_column_wins": int(wins[worst]), "most_wins": int(wins.max()), "mean_wins": float(wins.mean()),
                             "worst_column_max_error": float(col_err[worst]), "median_column_max_error": float(col_err.median())},
        "weight_error_final": {"max": float(dW.abs().max()), "mean": float(dW.abs().mean()),
                               "column_sum_max": float((sec["W_secure"].sum(0) - plain["W"].sum(0)).abs().max())},
        "membrane_error_from_weight_error": {"median": q(du, 0.5), "p99": q(du, 0.99), "max": float(du.max())},
        "decision_gap": {"min": float(gaps.min()), "p1": q(gaps, 0.01), "p10": q(gaps, 0.1), "median": q(gaps, 0.5)},
        "steps_that_could_flip": int((gaps < 2 * du).sum()),
        "steps_with_gap_below_2x_max_du": int((gaps < 2 * float(du.max())).sum()),
    }
    path = chain_run.OUT / f"gap_analysis_N{n}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
