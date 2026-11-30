"""
End-to-end prototype (worker K): the STDP hidden layer trained ON SHARES over N real MNIST images, then evaluated.
HYBRID pipeline (state it wherever it is quoted):

  secure STDP chain over N images (best exact variant tl+ck+wp+nt, default truncation; W and theta secret-shared throughout,
  kept as shares in each party's persistence file between blocks)  ->  VALIDATION REVEAL of the final W and theta (a deployment
  would decide who receives the model)  ->  hidden spike counts of the train / val / test images in PLAINTEXT with the revealed layer
  (secure inference of the hidden layer is Phase 6, not run: its cost is an estimate)  ->  readout: the repository's plaintext Adam
  readout, and the secure squared-error readout of worker C2 trained on shares from the same counts.
  Also opened, for AUDIT only: the winner of every step (once per block).

One documented command (MP-SPDZ needed for the stages chain and readout):

    export MPSPDZ_ROOT=/home/pedro/spdz-copies/chain           # a private, durable copy: scripts/spdz_copy.sh <dir>, about 6 minutes
    .venv/bin/python experiments/end_to_end/run.py --n 100 500 1000            # the three sizes, one after the other
    .venv/bin/python experiments/end_to_end/run.py --n 5000 --block-size 1000  # a whole epoch in 5 blocks (model kept as shares)
    .venv/bin/python experiments/end_to_end/run.py --quick                     # tiny smoke run, writes to .../end_to_end/quick/

Every result is written to results/experiments/end_to_end/N<n>[_b<block>]/*.json as soon as it exists and a finished stage is skipped on a
rerun (--force redoes it), so a rebooted machine resumes (the secure chain at the last finished block). Stages (--stages, default all):
  plain    the plaintext STDP trainer on the SAME images (dashboard order and encoding), model saved
  chain    the secure chain for every convention in --conventions (default: default and big), with the winner audit
  eval     hidden counts + Adam readout for: untrained control, plaintext STDP, each secure model; paired comparisons
  readout  the secure squared-error readout (B=50, lr 0.01, 5 epochs) on shares from the counts of the first secure model
  spread   plaintext STDP at the same N for seeds 1-4 (the spread to read the differences against)
Costs are rounds and bytes of all three parties together, in two round conventions: MP-SPDZ's default preprocessing batch ("default")
and `-b 1000000` ("big"); bytes are the robust figure. Seconds are one-machine time, not network time.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))

import torch  # noqa: E402

import mpc_e2e as E  # noqa: E402
import mpc_real  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

OUT_ROOT = ROOT / "results" / "experiments" / "end_to_end"
PHASE6_MB_PER_IMAGE = 11.3                    # README, Phase 6: whole secure forward pass of the hidden layer, 25 steps (an ESTIMATE here: not run)
CONVENTIONS = {"default": None, "big": E.BIG_BATCH}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jwrite(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def jread(path):
    return json.loads(Path(path).read_text())


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__, "threads": torch.get_num_threads(), "machine": platform.machine(),
            "cpus": __import__("os").cpu_count(), "spdz_root": str(mpc_real.SPDZ), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


class Ctx:
    """Everything one size N needs: config, splits, the dashboard's images, the untrained start layer, output directory."""

    def __init__(self, n, block_size, quick, seed=0):
        self.cfg = load_config()
        self.cfg["seed"] = seed
        self.quick = quick
        if quick:
            self.cfg["data"].update(num_train=200, num_val=100)
            self.cfg["readout"].update(epochs=30)
        self.splits = make_splits(self.cfg)
        if quick:
            Xte, yte = self.splits["test"]
            self.splits["test"] = (Xte[:500], yte[:500])
        self.n, self.block_size = n, block_size or n
        a = self.cfg["architecture"]
        self.T = self.cfg["simulation"]["num_steps"]
        self.learn = self.cfg["learning"]
        self.layer0 = LIFLayer(a["num_inputs"], a["num_hidden"], self.cfg["neuron"], self.cfg["seed"])   # untrained start state (LIFLayer.reset)
        self.get_spikes, self.labels, self.order = E.dashboard_images(self.cfg, self.splits, n)
        self.dir = (OUT_ROOT / "quick" if quick else OUT_ROOT) / (f"N{n}" if self.block_size >= n else f"N{n}_b{self.block_size}")
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name):
        return self.dir / name


# ---------------------------------------------------------------- stage: plain
def stage_plain(ctx, force=False):
    p = ctx.path("plain_model.pt")
    if p.exists() and not force:
        return torch.load(p)
    t0 = time.time()
    say(f"plaintext STDP over the same {ctx.n} images")
    spikes = ctx.get_spikes(0, ctx.n)
    L = E.plain_stdp(ctx.layer0, ctx.learn, spikes, say)
    m = {"W": L.W, "theta": L.theta, "seconds": round(time.time() - t0, 1)}
    torch.save(m, p)
    return m


# ---------------------------------------------------------------- stage: chain
def stage_chain(ctx, conv, args):
    f = ctx.path(f"secure_{conv}.json")
    if f.exists() and not args.force:
        say(f"chain {conv}: already done ({f.name})")
        return jread(f)
    batch = CONVENTIONS[conv]
    spikes_all_labels = ctx.labels
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock in this process")
    try:
        t0 = time.time()
        res = E.train_blocks(ctx.layer0, ctx.learn, ctx.get_spikes, ctx.n, block_size=ctx.block_size, audit=True, rn=args.rn, batch=batch,
                             journal=ctx.path(f"journal_{conv}"), progress=say, measure_cost=True, floor_mb=args.floor_mb)
    finally:
        mpc_real.RUN_LOCK.release()
    wall = round(time.time() - t0, 1)
    W, theta = res["model"]["W"], res["model"]["theta"]
    torch.save({"W": W, "theta": theta}, ctx.path(f"secure_{conv}_model.pt"))
    say(f"audit of the winners ({conv}): plaintext chain vs secure winners")
    spikes = ctx.get_spikes(0, ctx.n)
    au = E.audit_winners(ctx.layer0, ctx.learn, spikes, res["winners"])
    plain = au.pop("plain")
    err = (plain["W"] - W).abs()
    audit = {k: v for k, v in au.items()}
    audit.update({"final_W_max_abs_error_vs_plain_chain": float(err.max()), "final_W_mean_abs_error_vs_plain_chain": float(err.mean()),
                  "final_theta_max_abs_error_vs_plain_chain": float((plain["theta"] - theta).abs().max()),
                  "column_sum_error_max": float((W.sum(0) - float(ctx.layer0.w_norm)).abs().max()),
                  "column_sum_error_mean": float((W.sum(0) - float(ctx.layer0.w_norm)).abs().mean())})
    torch.save({"secure_winners": res["winners"], "plain_winners": plain["winners"]}, ctx.path(f"winners_{conv}.pt"))
    rec = {"convention": conv, "batch_flag": "default (10000)" if batch is None else f"-b {batch}", "images": ctx.n, "block_size": ctx.block_size,
           "blocks": len(res["blocks"]), "variant": "tl+ck+wp+nt (mpc/secure_e2e.mpc), " + ("round-to-nearest" if args.rn else "default truncation"),
           "protocol": "replicated-ring-party.x, 3 parties, honest majority, semi-honest, 64-bit ring, 16 fractional bits",
           "start_state": "untrained LIFLayer (seed %d), columns normalised to w_norm" % ctx.cfg["seed"],
           "reveal_policy": "validation reveal of the final W and theta (a deployment would decide who receives the model); winners opened once per block for AUDIT only",
           "totals": res["totals"], "init": res["init"], "reveal": res["reveal"],
           "blocks_detail": [{k: v for k, v in b.items()} for b in res["blocks"]], "audit": audit, "wall_seconds_total": wall,
           "environment": environment()}
    jwrite(f, rec)
    say(f"chain {conv}: {ctx.n} images, {res['totals'].get('global_bytes', 0) / 1e9:.2f} GB, mismatches {audit['free_running_mismatches']}, "
        f"disagreements {audit['decision_disagreements_following_secure']}, {wall} s")
    return rec


# ---------------------------------------------------------------- stage: eval
def pair_stats(pred_a, pred_b, y, name_a, name_b):
    ca, cb = (pred_a == y), (pred_b == y)
    return {"a": name_a, "b": name_b, "predictions_that_differ": int((pred_a != pred_b).sum()), "of": len(y),
            "a_right_b_wrong": int((ca & ~cb).sum()), "b_right_a_wrong": int((~ca & cb).sum())}


def stage_eval(ctx, args):
    f = ctx.path("eval.json")
    if f.exists() and not args.force:
        say("eval: already done")
        return jread(f)
    plain = stage_plain(ctx)
    models = {"untrained_control": (ctx.layer0.W, ctx.layer0.theta), f"plain_stdp_N{ctx.n}": (plain["W"], plain["theta"])}
    for conv in CONVENTIONS:
        p = ctx.path(f"secure_{conv}_model.pt")
        if p.exists():
            m = torch.load(p)
            models[f"secure_{conv}"] = (m["W"], m["theta"])
    out, preds, counts_store = {}, {}, {}
    for name, (W, th) in models.items():
        say(f"eval {name}")
        L = E.layer_with(ctx.layer0, W, th)
        m, pred, counts = E.evaluate_layer(L, ctx.splits, ctx.cfg)
        out[name] = m
        preds[name] = pred
        counts_store[name] = {k: (v[0].to(torch.uint8), v[1]) for k, v in counts.items()}
        torch.save(counts_store[name], ctx.path(f"counts_{name}.pt"))
        say(f"   {name}: test accuracy {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f}")
    yte = ctx.splits["test"][1]
    plain_key = f"plain_stdp_N{ctx.n}"
    pairs = []
    for name in models:
        if name.startswith("secure_"):
            pairs.append(pair_stats(preds[name], preds[plain_key], yte, name, plain_key))
            pairs[-1].update({"test_accuracy_difference_points": 100 * (out[name]["accuracy"] - out[plain_key]["accuracy"]),
                              "macro_f1_difference_points": 100 * (out[name]["macro_f1"] - out[plain_key]["macro_f1"]),
                              "W_max_abs_difference": float((models[name][0] - plain["W"]).abs().max()),
                              "W_mean_abs_difference": float((models[name][0] - plain["W"]).abs().mean()),
                              "theta_max_abs_difference": float((models[name][1] - plain["theta"]).abs().max())})
    names = [k for k in models if k.startswith("secure_")]
    if len(names) == 2:
        pairs.append(pair_stats(preds[names[0]], preds[names[1]], yte, names[0], names[1]))
        pairs[-1]["test_accuracy_difference_points"] = 100 * (out[names[0]]["accuracy"] - out[names[1]]["accuracy"])
    rec = {"images": ctx.n, "seed": ctx.cfg["seed"], "models": out, "pairs": pairs, "reference_5_seeds_5000_images": reference_5_seeds(),
           "test_images": len(yte), "binomial_standard_error_points_at_80pct": 100 * (0.8 * 0.2 / len(yte)) ** 0.5,
           "note": "readout = the repository's LinearReadout (full-batch Adam, 300 steps) on counts / T; hidden counts computed in PLAINTEXT with the revealed layer",
           "plain_stdp_seconds": plain.get("seconds"), "environment": environment()}
    jwrite(f, rec)
    return rec


def reference_5_seeds():
    f = ROOT / "results" / "experiments" / "plaintext" / "multiseed.json"
    if not f.exists():
        return None
    d = jread(f)
    pick = lambda k, s: {"mean": 100 * d["aggregate"][k][s]["mean"], "std": 100 * d["aggregate"][k][s]["std"], "min": 100 * d["aggregate"][k][s]["min"],
                         "max": 100 * d["aggregate"][k][s]["max"]} if k in d["aggregate"] and s in d["aggregate"][k] else None
    seed0 = [r for r in d["per_seed"] if r["seed"] == 0]
    return {"source": "docs/reports/plaintext.md (results/experiments/plaintext/multiseed.json), trained on 5,000 images, seeds 0-4",
            "snn_accuracy": pick("snn", "test_accuracy"), "snn_macro_f1": pick("snn", "test_macro_f1"),
            "control_accuracy": pick("control", "test_accuracy"), "control_macro_f1": pick("control", "test_macro_f1"),
            "seed0": {"snn_accuracy": 100 * seed0[0]["snn"]["test_accuracy"], "snn_macro_f1": 100 * seed0[0]["snn"]["test_macro_f1"],
                      "control_accuracy": 100 * seed0[0]["control"]["test_accuracy"]} if seed0 else None}


# ---------------------------------------------------------------- stage: readout
def stage_readout(ctx, args):
    first = next((c for c in CONVENTIONS if ctx.path(f"secure_{c}_model.pt").exists()), None)
    if first is None:
        say("readout: no secure model yet (run the stage chain)")
        return None
    cnt = torch.load(ctx.path(f"counts_secure_{first}.pt")) if ctx.path(f"counts_secure_{first}.pt").exists() else None
    if cnt is None:
        say("readout: needs the stage eval first")
        return None
    counts = {k: (v[0].to(torch.int64), v[1]) for k, v in cnt.items()}
    outs = {}
    for conv, batch in CONVENTIONS.items():
        f = ctx.path(f"readout_{conv}.json")
        if f.exists() and not args.force:
            outs[conv] = jread(f)
            continue
        if conv not in args.conventions:
            continue
        say(f"secure readout on shares ({conv}): mse, B=50, lr 0.01, 5 epochs; features from secure_{first}")
        if not mpc_real.RUN_LOCK.acquire(blocking=False):
            raise SystemExit("another MP-SPDZ job holds the lock in this process")
        try:
            r = E.secure_readout_eval(counts, "mse", 50, 0.01, 5 if not ctx.quick else 1, batch=batch, progress=say, floor_mb=args.floor_mb)
        finally:
            mpc_real.RUN_LOCK.release()
        r["features_from"] = f"secure_{first}"
        for k in ("secure", "emulated", "float"):
            if k in r:
                r[k].pop("pred", None)
        r.pop("weights_raw", None)
        r["environment"] = environment()
        jwrite(f, r)
        outs[conv] = r
        say(f"   secure readout ({conv}): test accuracy {r['secure']['accuracy']:.4f} macro-F1 {r['secure']['macro_f1']:.4f}, "
            f"{r['cost']['global_bytes'] / 1e6:.1f} MB, {r['cost']['rounds']} rounds, peak {r['peak_rss_mb_sum']} MB")
    return outs


# ---------------------------------------------------------------- stage: spread (plaintext only)
def stage_spread(ctx, args):
    f = ctx.path("spread.json")
    if f.exists() and not args.force:
        return jread(f)
    runs = []
    for seed in (1, 2, 3, 4):
        c2 = Ctx(ctx.n, ctx.block_size, ctx.quick, seed=seed)
        say(f"spread: plaintext STDP at N={ctx.n}, seed {seed}")
        L = E.plain_stdp(c2.layer0, c2.learn, c2.get_spikes(0, c2.n))
        m, _, _ = E.evaluate_layer(L, c2.splits, c2.cfg)
        runs.append({"seed": seed, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
        jwrite(f.with_suffix(".partial.json"), runs)
    accs = torch.tensor([r["accuracy"] for r in runs]) * 100
    rec = {"images": ctx.n, "runs": runs, "accuracy_mean": float(accs.mean()), "accuracy_std": float(accs.std()),
           "note": "plaintext STDP + Adam readout at the same N for seeds 1-4 (another image subset and order, encoding, hidden init, split)"}
    jwrite(f, rec)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[100])
    ap.add_argument("--block-size", type=int, default=None, help="images per secure block; the model stays secret-shared between blocks (default: one block)")
    ap.add_argument("--stages", nargs="+", default=["plain", "chain", "eval", "readout", "spread"], choices=["plain", "chain", "eval", "readout", "spread"])
    ap.add_argument("--conventions", nargs="+", default=["default", "big"], choices=list(CONVENTIONS))
    ap.add_argument("--quick", action="store_true", help="tiny smoke run: 2 images, small splits, writes to .../end_to_end/quick/")
    ap.add_argument("--force", action="store_true", help="redo finished stages")
    ap.add_argument("--rn", action="store_true", help="round-to-nearest truncation (an open decision: ~1.65x the bytes)")
    ap.add_argument("--floor-mb", type=int, default=E.MEM_FLOOR_MB, help="kill a secure run before MemAvailable drops below this")
    args = ap.parse_args()
    torch.set_num_threads(2)
    sizes = [2] if args.quick else args.n
    if args.quick:
        args.block_size = 1
    for n in sizes:
        ctx = Ctx(n, args.block_size, args.quick)
        say(f"=== N = {n}, block size {ctx.block_size}, output {ctx.dir}")
        if "plain" in args.stages:
            stage_plain(ctx)
        if "chain" in args.stages:
            for conv in args.conventions:
                stage_chain(ctx, conv, args)
        if "eval" in args.stages:
            stage_eval(ctx, args)
        if "readout" in args.stages:
            stage_readout(ctx, args)
        if "spread" in args.stages and not args.quick:
            stage_spread(ctx, args)


if __name__ == "__main__":
    main()
