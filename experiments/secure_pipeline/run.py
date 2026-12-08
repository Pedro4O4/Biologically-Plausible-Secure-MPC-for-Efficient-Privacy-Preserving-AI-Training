"""
Step 1 of the fully secure SNN: hidden spike counts, readout training and test predictions on SECRET SHARES, starting from the
hidden layer that the secure STDP chain trained on 100 images (results/experiments/end_to_end/N100), WITHOUT opening it.

    MPSPDZ_ROOT=~/spdz-copies/chain .venv/bin/python experiments/secure_pipeline/run.py            # 100 train + 100 test images

What is compared (validation run `full`, which also opens the counts and the readout weights):
  * secure counts vs LIFLayer.spike_counts with the opened model of the same STDP run (secure_default_model.pt)
  * secure readout weights vs the emulation of the same integer arithmetic (mpc_readout.train, 'fx')
  * secure predictions vs the plaintext pipeline on the same images
Costs: cost(stage) = cost(mode) - cost(previous mode), modes base < feat < ro < run (run opens ONLY the predictions).
The accuracy on 100 test images with a readout trained on 100 images is NOT a result for the thesis: this run checks equality.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPSPDZ_ROOT", str(Path.home() / "spdz-copies" / "chain"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_e2e  # noqa: E402
import mpc_pipeline as P  # noqa: E402
import mpc_readout  # noqa: E402
import mpc_real  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

E2E = ROOT / "results" / "experiments" / "end_to_end" / "N100"
OUT = ROOT / "results" / "experiments" / "secure_pipeline"


def encode(X, seed, T):
    """The dashboard's feature encoding: one torch.manual_seed per chunk, then the images in order (app_server._encode_batch)."""
    torch.manual_seed(seed)
    return [rate_encode(x, T) for x in X]


def diffc(a, b):
    return {k: a[k] - b[k] for k in ("rounds", "global_bytes", "party0_bytes")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntr", type=int, default=100)
    ap.add_argument("--nte", type=int, default=100)
    ap.add_argument("--batch", type=int, default=10, help="readout batch size")
    ap.add_argument("--epochs", type=int, default=5, help="readout epochs")
    ap.add_argument("--lr", type=float, default=0.01, help="readout learning rate (mse, docs/reports/secure_readout.md)")
    ap.add_argument("--state", default=str(E2E / "journal_default" / "state_after_block_1"), help="secret shares of W, theta")
    ap.add_argument("--model", default=str(E2E / "secure_default_model.pt"), help="the opened model of the same STDP run (reference)")
    ap.add_argument("--modes", default="full,base,feat,ro,run")
    args = ap.parse_args()

    cfg = load_config()
    T, N, H = cfg["simulation"]["num_steps"], cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"]
    beta, thr = cfg["neuron"]["beta"], cfg["learning"]["threshold"]
    ntr, nte, B, lr = args.ntr, args.nte, args.batch, args.lr
    mpc_readout.check_range(B, lr, float(T))
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

    splits = make_splits(cfg)
    Xtr, ytr = splits["train"]
    Xte, yte = splits["test"]
    tr = encode(Xtr[:ntr], mpc_readout.FEATURE_SEEDS["train"], T)
    te = encode(Xte[:nte], mpc_readout.FEATURE_SEEDS["test"], T)
    ytr, yte = ytr[:ntr].tolist(), yte[:nte]
    order = mpc_readout.make_order(ntr, B, args.epochs, seed=0).tolist()

    # the hidden layer as secret shares: back up whatever the MP-SPDZ copy holds, then load the STDP chain's final shares
    pers = P.SPDZ / "Persistence"
    if pers.exists():
        bak = P.SPDZ / f"Persistence-backup-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copytree(pers, bak)
        log(f"backed up {pers} to {bak}")
    mpc_e2e.restore_state(args.state)
    log(f"secret shares of W, theta loaded from {args.state}")
    P.write_inputs(tr, ytr, te)

    # plaintext reference with the opened model of the same STDP run
    ref = torch.load(args.model)
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    layer.W, layer.theta = ref["W"].float(), ref["theta"].float()
    ctr, cte = P.plain_counts(layer, tr, thr), P.plain_counts(layer, te, thr)
    w_near = P.plain_readout(ctr, ytr, order, lr, mode="nearest")
    w_stoch = P.plain_readout(ctr, ytr, order, lr, mode="stochastic")
    pred_plain = P.predict_raw(w_near, cte)

    res = {"setup": {"train_images": ntr, "test_images": nte, "T": T, "N": N, "H": H, "beta": beta, "threshold": thr,
                     "readout": {"algo": "mse", "batch": B, "epochs": args.epochs, "steps": len(order), "lr": lr,
                                 "lr_effective": mpc_readout.lr_constant(lr, B)[1]},
                     "state": str(Path(args.state).relative_to(ROOT)), "reference_model": str(Path(args.model).relative_to(ROOT)),
                     "spdz_root": str(P.SPDZ), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "note": "accuracy on 100 test images with a readout trained on 100 images is a sanity number, not a result"},
           "costs": {}, "stats": {}}
    modes = args.modes.split(",")
    for mode in modes:
        log(f"compile + run '{mode}' ...")
        t0 = time.time()
        text, costs, stats = P.run(mode, ntr, nte, T, N, H, beta, thr, B, lr, order)
        res["costs"][mode], res["stats"][mode] = costs, stats
        log(f"'{mode}': {costs['global_bytes'] / 1e6:.1f} MB, {costs['rounds']} rounds, {time.time() - t0:.0f} s wall")
        if mode == "full":
            sc_tr, sc_te = P.parse_table(text, "CNTR", ntr, H), P.parse_table(text, "CNTE", nte, H)
            wsec = P.parse_table(text, "WT", P.C, H + 1)
            pred = P.parse_table(text, "PRED", 1, nte)[0]
            res["validation"] = {
                "counts_train_entries_differ": int((sc_tr != ctr).sum()), "counts_train_images_differ": int((sc_tr != ctr).any(1).sum()),
                "counts_test_entries_differ": int((sc_te != cte).sum()), "counts_test_images_differ": int((sc_te != cte).any(1).sum()),
                "hidden_spikes_per_image_secure": float(torch.cat([sc_tr, sc_te]).sum(1).double().mean()),
                "readout_max_lsb_vs_emulation_nearest": int((wsec - w_near).abs().max()),
                "readout_max_lsb_vs_emulation_stochastic": int((wsec - w_stoch).abs().max()),
                "readout_max_abs_weight": float(wsec.abs().max()) / P.SCALE,
                "predictions_secure_vs_plaintext_differ": int((pred != pred_plain).sum()),
                "predictions_secure_vs_own_opened_weights_differ": int((pred != P.predict_raw(wsec, sc_te)).sum()),
                "sanity_accuracy_secure": float((pred == yte).double().mean()),
                "sanity_accuracy_plaintext": float((pred_plain == yte).double().mean()),
            }
            log("validation: " + json.dumps(res["validation"]))
    c = res["costs"]
    if all(m in c for m in ("base", "feat", "ro", "run")):
        res["stage_costs"] = {"features (train + test images)": diffc(c["feat"], c["base"]),
                              "readout training": diffc(c["ro"], c["feat"]),
                              "test predictions (opened)": diffc(c["run"], c["ro"]),
                              "whole pipeline (run - base)": diffc(c["run"], c["base"])}
        f = res["stage_costs"]["features (train + test images)"]
        res["stage_costs"]["features per image"] = {k: v / (ntr + nte) for k, v in f.items()}
        log("stage costs: " + json.dumps(res["stage_costs"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"N{ntr}_test{nte}.json"
    path.write_text(json.dumps(res, indent=1))
    log(f"saved {path}")


if __name__ == "__main__":
    with mpc_real.RUN_LOCK if hasattr(mpc_real, "RUN_LOCK") else open(os.devnull):
        main()
