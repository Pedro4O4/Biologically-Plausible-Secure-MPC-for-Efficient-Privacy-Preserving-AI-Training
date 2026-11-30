"""
Secure readout, step 2 of 2: the MPC side (needs MP-SPDZ; use a PRIVATE copy: export MPSPDZ_ROOT=/tmp/spdz-readout).

    export MPSPDZ_ROOT=/tmp/spdz-readout
    .venv/bin/python experiments/secure_readout/run_secure.py [--big] [stage ...]

--big  run MP-SPDZ with the preprocessing batch -b 1000000 (src/mpc_ann.py::BIG_BATCH) and write the sections with the suffix "_big".
       The rounds MP-SPDZ prints include preprocessing generated in batches of 10,000 (default), so the default counts are not the
       online depth; bytes change a little (more is generated than used). Report both columns.

Stages (default: all, in this order; every stage rewrites only its own section of results/experiments/secure_readout/secure.json):
  tiny    validation on a tiny shape (8 hidden x 3 classes, batch 2, 3 steps): the secure weights against the emulation
  errcheck  the error functions at 100 x 10, batch 50, on realistic and large scores (opens the error matrix: VALIDATION ONLY)
  ops     cost(operation) = cost(mode) - cost(base) for fwd, err, grad, step, predict per algorithm, plus the Adam lower bound
  parts   the building blocks of the softmax error alone: maximum, exp, polynomial exp, one secure division per sample
  flags   the step of the winner and of exact softmax with the truncation variants rn / tp / fold
  batch   cost of one step against the batch size
  epoch   whole epochs on shares: validation (opens the final weights, VALIDATION ONLY) and the measured cost of the run
Costs are rounds and bytes (MP-SPDZ "Global data sent", all three parties summed). Everything runs as three processes on one
machine: the numbers say nothing about network time.
"""

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import mpc_readout as R   # noqa: E402
import mpc_real           # noqa: E402

OUT = ROOT / "results" / "experiments" / "secure_readout" / "secure.json"
STUDY = ROOT / "results" / "experiments" / "secure_readout" / "plaintext_study.json"
H, C, B = 100, 10, 50
ALGOS = [a[0] for a in R.ALGOS]
WINNER = "mse"


def say(*a):
    print(*a, flush=True)


SUFFIX = ""


def save(section, value):
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[section + SUFFIX] = value
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))


def lrs():
    return {k: float(v) for k, v in json.loads(STUDY.read_text())["lr_chosen"].items()}


def realistic_model(Xtr, ytr):
    """A partially trained weight matrix (one epoch of the winner, emulated): realistic scores for the one-operation modes."""
    return R.train(WINNER, Xtr, ytr, R.make_order(len(Xtr), B, 1, 0), 0.03, arith="fx")


def stage_tiny(_):
    h, c, b, s = 8, 3, 2, 3
    g = torch.Generator().manual_seed(1)
    Xs = torch.randint(0, 4, (s, b, h), generator=g)
    ys = torch.randint(0, c, (s, b), generator=g)
    W0 = (torch.randn(c, h + 1, generator=g) * 0.3 * R.SCALE).round().to(torch.int64)
    out = {"shape": {"H": h, "C": c, "B": b, "S": s}, "runs": {}}
    for algo in ALGOS:
        for flags in ((), ("rn",), ("tp",), ("fold",)) if algo in (WINNER, "softmax") else ((), ("rn",)):
            r = R.run_training(algo, h, c, b, s, 0.1, Xs.reshape(s * b, h), ys.reshape(-1), torch.arange(s * b).reshape(s, b), W0,
                               flags, cost=False)
            out["runs"][algo + "".join("+" + f for f in flags)] = r["check"]
            say(f"tiny {algo:12s} {'+'.join(flags) or 'default':8s}  max |secure - emulation| = {r['check']['max_lsb_vs_emulation']} LSB")
    save("tiny", out)


def stage_errcheck(f):
    (Xtr, ytr) = f["train"]
    Wt = realistic_model(Xtr, ytr)
    idx = R.make_order(len(Xtr), B, 1, 0)[0]
    Z0 = R.augment(Xtr[idx]) @ Wt.T
    out = {}
    for label, scale in (("realistic", 1.0), ("x20", 20.0), ("x100", 100.0)):
        Z = (Z0.double() * scale).round().to(torch.int64)
        out[label] = {}
        for algo in ALGOS:
            r = R.check_error(algo, H, C, B, 0.1, Z, ytr[idx])
            out[label][algo] = r
            say(f"errcheck {label:9s} {algo:12s} scores [{r['score_min']:.2f}, {r['score_max']:.2f}]  "
                f"max |E - emulation| = {r['max_lsb_vs_emulation']} LSB   max |E - float| = {r['max_abs_vs_float']:.5f}")
    save("errcheck", out)


def stage_ops(f):
    (Xtr, ytr) = f["train"]
    Wt = realistic_model(Xtr, ytr)
    idx = R.make_order(len(Xtr), B, 1, 0)[0]
    chosen = lrs()
    out = {"shape": {"H": H, "C": C, "B": B}, "per_algo": {}}
    for algo in ALGOS:
        modes = ("fwd", "err", "grad", "step", "predict") if algo == WINNER else ("err", "step")
        out["per_algo"][algo] = R.measure_ops(algo, H, C, B, chosen[algo], Xtr[idx], ytr[idx], Wt, modes=modes)
        say(algo, {m: (v["rounds"], v["global_bytes"]) for m, v in out["per_algo"][algo].items() if m != "base"})
    # Adam: only its secure sqrt and division for every parameter (a lower bound: the moment updates are not counted)
    R.write_inputs(Xtr[idx][None], ytr[idx][None], Wt)
    base = R.cost_of(R.run_mpc(R.compile_mode("base", WINNER, H, C, B, 1, 0.01)))
    adam = R.cost_of(R.run_mpc(R.compile_mode("adamcore", WINNER, H, C, B, 1, 0.01)))
    out["adamcore"] = {**R.diff(adam, base), "parameters": C * (H + 1)}
    say("adamcore", out["adamcore"])
    save("ops", out)


def stage_parts(f):
    (Xtr, ytr) = f["train"]
    Wt = realistic_model(Xtr, ytr)
    idx = R.make_order(len(Xtr), B, 1, 0)[0]
    out = R.measure_ops("softmax", H, C, B, 0.03, Xtr[idx], ytr[idx], Wt, modes=("p_max", "p_exp", "p_polyexp", "p_div"))
    out.pop("base")
    out["shape"] = {"H": H, "C": C, "B": B, "divisions": B, "exps": C * B}
    for k, v in out.items():
        say(k, v)
    save("parts", out)


def stage_flags(f):
    (Xtr, ytr) = f["train"]
    Wt = realistic_model(Xtr, ytr)
    idx = R.make_order(len(Xtr), B, 1, 0)[0]
    chosen = lrs()
    out = {}
    for algo in (WINNER, "softmax"):
        for flags in ((), ("rn",), ("tp",), ("fold",), ("tp", "fold")):
            r = R.measure_ops(algo, H, C, B, chosen[algo], Xtr[idx], ytr[idx], Wt, flags, modes=("step",))
            out[algo + "|" + "+".join(flags or ("default",))] = r["step"]
            say(algo, flags or "default", r["step"])
    save("flags", out)


def stage_batch(f):
    (Xtr, ytr) = f["train"]
    chosen = lrs()
    out = {}
    for algo in (WINNER, "softmax"):
        for b in (10, 25, 50, 100, 250):
            order = R.make_order(len(Xtr), b, 1, 0)
            Wt = R.train(WINNER, Xtr, ytr, order[:20], 0.03, arith="fx")
            r = R.measure_ops(algo, H, C, b, chosen[algo], Xtr[order[0]], ytr[order[0]], Wt, modes=("step",))
            out[f"{algo}|{b}"] = {**r["step"], "B": b, "steps_per_epoch": len(Xtr) // b}
            say(algo, "B =", b, r["step"])
    save("batch", out)


def accuracy(W, X, y):
    return R.evaluate(W, X, y)


def stage_epoch(f):
    (Xtr, ytr), (Xte, yte) = f["train"], f["test"]
    chosen = lrs()
    out = {"steps_per_epoch": len(Xtr) // B, "runs": {}}
    zeros = torch.zeros(C, H + 1, dtype=torch.int64)
    plan = [(a, 1, False) for a in ALGOS] + [(WINNER, 1, True), ("softmax", 1, True), (WINNER, 5, True)]
    for algo, epochs, validate in plan:
        order = R.make_order(len(Xtr), B, epochs, 0)
        t = time.time()
        r = R.run_training(algo, H, C, B, len(order), chosen[algo], Xtr, ytr, order, zeros, opened=validate, cost=True, timeout=240 + 3 * len(order))
        W = r.pop("weights", None)
        if W is not None:
            r["test_accuracy_secure"] = accuracy(W, Xte, yte)
            emu = R.train(algo, Xtr, ytr, order, chosen[algo], arith="fx", seed=0)
            flt = R.train(algo, Xtr, ytr, order, chosen[algo], arith="float")
            r["test_accuracy_emulated"] = accuracy(emu, Xte, yte)
            r["test_accuracy_float"] = accuracy(flt, Xte, yte)
        r["epochs"] = epochs
        r["wall_seconds"] = round(time.time() - t, 1)
        key = f"{algo}|{epochs}ep" + ("|validated" if validate else "")
        out["runs"][key] = r
        say(key, r["cost"], r.get("check"), r.get("test_accuracy_secure"), f"{r['wall_seconds']}s")
        save("epoch", out)


STAGES = {"tiny": lambda f: stage_tiny(f), "errcheck": stage_errcheck, "ops": stage_ops, "parts": stage_parts, "flags": stage_flags, "batch": stage_batch, "epoch": stage_epoch}


def main(names):
    global SUFFIX
    torch.set_num_threads(2)
    if "--big" in names:
        names = [n for n in names if n != "--big"]
        R.PREPROC_BATCH = 1000000
        SUFFIX = "_big"
    ok, why = mpc_real.available()
    if not ok:
        sys.exit(why)
    say("MP-SPDZ root:", mpc_real.SPDZ, "| preprocessing batch:", R.PREPROC_BATCH or "default (10000)")
    f = R.load_features()
    for n in names or STAGES:
        say(f"\n=== stage {n}")
        STAGES[n](f)


if __name__ == "__main__":
    main(sys.argv[1:])
