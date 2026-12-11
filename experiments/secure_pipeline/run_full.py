"""
The fully secure SNN at full size, after the secure STDP chain over the 5,000 training images:
hidden counts of the 5,000 training images -> readout training -> predictions for the 10,000 test images, all on shares.
Nothing of the model is opened between STDP and the predictions.

    MPSPDZ_ROOT=~/spdz-copies/chain .venv/bin/python experiments/secure_pipeline/run_full.py

Prerequisite: experiments/end_to_end/run.py --n 5000 --block-size 500 --stages plain chain --conventions default
(its final shares: results/experiments/end_to_end/N5000_b500/journal_default/state_after_block_10).

Steps, each logged and resumable (a rebooted machine continues at the last finished block):
  3  fblock  x 10   hidden counts of training images, 500 per block, written as shares       (first block also opens its counts: VALIDATION)
  4  train          squared-error readout, B = 50, lr 0.01, 5 epochs, on the secret counts and labels
     wreveal        opens the readout weights (VALIDATION ONLY: compared with the emulation)
  5  pblock  x 20   counts + scores + argmax of test images, 500 per block: OPENS ONLY the predictions  (first block also opens its counts)
  6  plaintext reference on the same images: the opened STDP model of the same run -> counts -> emulated readout -> predictions;
     and the plaintext STDP model of the same images (the dashboard's recipe) with the same readout.
Images are encoded exactly as the dashboard's features: chunks of 500, torch.manual_seed(seed + chunk start).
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
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402
from readout import classification_metrics  # noqa: E402

E2E = ROOT / "results" / "experiments" / "end_to_end" / "N5000_b500"
OUT = ROOT / "results" / "experiments" / "secure_pipeline" / "full"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def encode_chunk(X, seed, T):
    torch.manual_seed(seed)
    return [rate_encode(x, T) for x in X]


def add(acc, c):
    for k in ("rounds", "global_bytes", "party0_bytes"):
        acc[k] = acc.get(k, 0) + c[k]
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=500)
    ap.add_argument("--ntr", type=int, default=5000)
    ap.add_argument("--nte", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--state", default=str(E2E / "journal_default" / "state_after_block_10"))
    ap.add_argument("--model", default=str(E2E / "secure_default_model.pt"), help="opened model of the same STDP run (reference only)")
    ap.add_argument("--plain-model", default=str(E2E / "plain_model.pt"), help="plaintext STDP on the same images (reference only)")
    args = ap.parse_args()

    cfg = load_config()
    T, N, H = cfg["simulation"]["num_steps"], cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"]
    beta, thr = cfg["neuron"]["beta"], cfg["learning"]["threshold"]
    ntr, nte, blk, B, lr = args.ntr, args.nte, args.block, args.batch, args.lr
    assert ntr % blk == 0 and nte % blk == 0
    mpc_readout.check_range(B, lr, float(T))
    order = P.sequential_order(ntr, B, args.epochs)          # consecutive batches of the (already random) training split
    common = (T, N, H, beta, thr, B, lr, args.epochs)

    splits = make_splits(cfg)
    Xtr, ytr = splits["train"]
    Xte, yte = splits["test"]
    ytr, yte = ytr[:ntr], yte[:nte]
    seeds = mpc_readout.FEATURE_SEEDS

    OUT.mkdir(parents=True, exist_ok=True)
    prog_path = OUT / "progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {"train_blocks": [], "trained": False, "test_blocks": {},
                                                                          "costs": {}, "stats": {}}
    save = lambda: prog_path.write_text(json.dumps(prog, indent=1))
    backup = OUT / "persistence"

    # ---- the shares: the STDP chain's final W, theta (fresh start) or the last finished block of this script (resume)
    if prog["train_blocks"] or prog["trained"]:
        mpc_e2e.restore_state(backup)
        say(f"resumed: {len(prog['train_blocks'])} training blocks, trained={prog['trained']}, {len(prog['test_blocks'])} test blocks done")
    else:
        mpc_e2e.restore_state(args.state)
        say(f"step 3 starts from the secret shares of the secure STDP chain: {args.state}")
    val = {}

    # ---- step 3: training counts, block by block, kept as shares
    if "fbase" not in prog["costs"]:
        P.write_block_spikes(encode_chunk(Xtr[:blk], seeds["train"], T))
        _, c, s = P.run_block("fbase", blk, 0, ntr, *common)
        prog["costs"]["fbase"], prog["stats"]["fbase"] = c, s
        save()
    for off in range(0, ntr, blk):
        if off in prog["train_blocks"]:
            continue
        P.write_block_spikes(encode_chunk(Xtr[off:off + blk], seeds["train"] + off, T))
        flags = ("val",) if off == 0 else ()
        text, c, s = P.run_block("fblock", blk, off, ntr, *common, flags=flags)
        if off == 0:
            torch.save(P.parse_table(text, "CNT", blk, H), OUT / "val_counts_train_block0.pt")
        prog["costs"][f"fblock_{off}"], prog["stats"][f"fblock_{off}"] = c, s
        prog["train_blocks"].append(off)
        mpc_e2e.backup_state(backup)
        save()
        say(f"step 3: training counts {off + blk}/{ntr} on shares  ({c['global_bytes'] / 1e9:.2f} GB, {s['wall_seconds']:.0f} s)")

    # ---- step 4: the readout on the secret counts
    if not prog["trained"]:
        P.write_labels(ytr.tolist())
        _, c, s = P.run_block("train", 1, 0, ntr, *common)
        prog["costs"]["train"], prog["stats"]["train"] = c, s
        prog["trained"] = True
        mpc_e2e.backup_state(backup)
        save()
        say(f"step 4: readout trained on shares, {len(order)} SGD steps ({c['global_bytes'] / 1e9:.2f} GB, {s['wall_seconds']:.0f} s)")
    text, c, _ = P.run_block("wreveal", 1, 0, ntr, *common)
    Wsec = P.parse_table(text, "WT", P.C, H + 1)
    torch.save(Wsec, OUT / "val_readout_weights.pt")
    say("step 4: readout weights opened for VALIDATION only")

    # ---- step 5: test predictions, block by block; only the predictions are opened
    for off in range(0, nte, blk):
        if str(off) in prog["test_blocks"]:
            continue
        P.write_block_spikes(encode_chunk(Xte[off:off + blk], seeds["test"] + off, T))
        flags = ("val",) if off == 0 else ()
        text, c, s = P.run_block("pblock", blk, 0, ntr, *common, flags=flags)
        if off == 0:
            torch.save(P.parse_table(text, "CNT", blk, H), OUT / "val_counts_test_block0.pt")
        prog["test_blocks"][str(off)] = P.parse_table(text, "PRED", 1, blk)[0].tolist()
        prog["costs"][f"pblock_{off}"], prog["stats"][f"pblock_{off}"] = c, s
        save()
        done = len(prog["test_blocks"]) * blk
        acc = float((torch.tensor(sum((prog["test_blocks"][str(o)] for o in range(0, done, blk)), [])) == yte[:done]).double().mean())
        say(f"step 5: test predictions {done}/{nte} (running accuracy {acc * 100:.2f} %, {c['global_bytes'] / 1e9:.2f} GB)")

    # ---- step 6: plaintext reference on the same images
    say("step 6: plaintext reference")
    pred_sec = torch.tensor(sum((prog["test_blocks"][str(o)] for o in range(0, nte, blk)), []))
    def counts(L, X, seed, n):        # encoded chunk by chunk (same seeds as the secure runs), not all kept in memory
        return torch.cat([P.plain_counts(L, encode_chunk(X[o:o + blk], seed + o, T), thr) for o in range(0, n, blk)])

    def pipeline(model):
        L = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
        L.W, L.theta = model["W"].float(), model["theta"].float()
        ctr, cte = counts(L, Xtr, seeds["train"], ntr), counts(L, Xte, seeds["test"], nte)
        Wt = P.plain_readout(ctr, ytr.tolist(), order, lr, mode="nearest")
        return ctr, cte, Wt, P.predict_raw(Wt, cte)

    ctr, cte, Wemu, pred_ref = pipeline(torch.load(args.model))
    _, _, _, pred_plainstdp = pipeline(torch.load(args.plain_model))
    m_sec = classification_metrics(yte, pred_sec)
    m_ref = classification_metrics(yte, pred_ref)
    m_pl = classification_metrics(yte, pred_plainstdp)

    c = prog["costs"]
    feat = {}
    for off in range(0, ntr, blk):
        add(feat, c[f"fblock_{off}"])
    pred = {}
    for off in range(0, nte, blk):
        add(pred, c[f"pblock_{off}"])
    res = {
        "setup": {"train_images": ntr, "test_images": nte, "block": blk, "T": T, "N": N, "H": H, "beta": beta, "threshold": thr,
                  "readout": {"algo": "mse", "batch": B, "epochs": args.epochs, "steps": len(order), "lr": lr},
                  "stdp_shares": str(Path(args.state).relative_to(ROOT)), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "opened": "only the 10,000 predicted classes; for VALIDATION also the counts of the first training and test block "
                            "and the readout weights (mode wreveal)"},
        "accuracy": {"secure_pipeline": m_sec["accuracy"], "secure_macro_f1": m_sec["macro_f1"],
                     "plaintext_same_model_same_readout": m_ref["accuracy"],
                     "plaintext_stdp_model_same_readout": m_pl["accuracy"], "plaintext_stdp_model_macro_f1": m_pl["macro_f1"]},
        "validation": {
            "predictions_secure_vs_plaintext_differ": int((pred_sec != pred_ref).sum()),
            "counts_train_block0_entries_differ": int((torch.load(OUT / "val_counts_train_block0.pt") != ctr[:blk]).sum()),
            "counts_test_block0_entries_differ": int((torch.load(OUT / "val_counts_test_block0.pt") != cte[:blk]).sum()),
            "readout_max_lsb_vs_emulation": int((Wsec - Wemu).abs().max()),
            "hidden_spikes_per_test_image": float(cte.sum(1).double().mean()),
        },
        "costs": {"features_train_5000_images": feat, "inputs_of_one_block (fbase)": c["fbase"], "readout_training": c["train"],
                  "test_10000_images_counts_and_predictions": pred,
                  "per_image_features": {k: v / ntr for k, v in feat.items()}},
        "seconds": {k: v["wall_seconds"] for k, v in prog["stats"].items()},
    }
    (OUT.parent / f"full_N{ntr}_test{nte}.json").write_text(json.dumps(res, indent=1))
    say("RESULT " + json.dumps(res["accuracy"]) + " " + json.dumps(res["validation"]))


if __name__ == "__main__":
    main()
