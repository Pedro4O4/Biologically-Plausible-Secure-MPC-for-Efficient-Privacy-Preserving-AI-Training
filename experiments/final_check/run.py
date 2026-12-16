"""
FINAL CHECK of every number the thesis will quote: measures the four systems (plaintext ANN, plaintext SNN, secure ANN, secure SNN) again,
from scratch, in a COPY of the code, and compares each number with the one measured earlier.

    .venv/bin/python experiments/final_check/run.py --smoke      # 15-25 minutes, tiny sizes: checks that every stage works
    .venv/bin/python experiments/final_check/run.py              # the real thing: about 2.5-3 hours, nothing else should run
    .venv/bin/python experiments/final_check/run.py --list       # what would run, with the estimated minutes
    .venv/bin/python experiments/final_check/run.py --stages plaintext ann      # only some stages
    .venv/bin/python experiments/final_check/run.py --summary-only              # rebuild the summary from what is already measured

Stages (in this order): plaintext, ops, ablation, ann, ann_infer, snn.
    plaintext  5 seeds of the plaintext ANN and SNN: accuracy, macro-F1, training time, inference time on the 10,000 test images
    ops        the cost of add / multiply / compare of two secret 64-bit numbers in MP-SPDZ (the basic costs of the protocol)
    ablation   the secure STDP optimisations, one by one and removed one at a time from the best one (1 image, bytes and rounds)
    ann        the secure ANN trained on shares: 1 epoch (3 runs) and 20 epochs (1 run): accuracy, bytes, rounds, time
    ann_infer  the trained ANN classifies the 10,000 test images on shares: accuracy, bytes, time
    snn        the secure SNN end to end: STDP chain on 5,000 images, hidden counts, readout training, 10,000 test predictions on shares

Nothing existing is touched. The code is copied to ~/final-check/full (or /smoke), the data is linked, MP-SPDZ gets its own copy
(~/spdz-copies/final-check, made from ~/spdz-copies/chain), and every result is written there. Only the summary and the small raw files
are copied back to results/final_check/<date>/ at the end. results/ann, stdp, readout, mpc (the dashboard) and results/experiments are
never written.

Safe to stop (Ctrl+C) and to start again with the same command: a finished stage is skipped, an unfinished secure SNN stage resumes at its
last finished block. --force STAGE [STAGE ...] measures a stage again from nothing.
All numbers are one machine: bytes and rounds are protocol quantities, seconds are not network times. The secure runs use MP-SPDZ's random
truncation, so accuracies of two runs agree to a few hundredths of a point, not to the last digit; bytes and rounds agree exactly.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import summarise  # noqa: E402

PY = sys.executable
HOME = Path.home()
STAGES = ["plaintext", "ops", "ablation", "ann", "ann_infer", "snn"]
NEEDS_SPDZ = {"ops", "ablation", "ann", "ann_infer", "snn"}
CODE_DIRS = ["src", "mpc", "experiments", "configs", "scripts"]
# minutes, from the earlier runs on this machine (an estimate, not a promise)
ESTIMATE = {"plaintext": (4, 1), "ops": (4, 4), "ablation": (10, 2), "ann": (17, 2), "ann_infer": (6, 2), "snn": (125, 15)}
VARIANTS = ["base", "tl", "ck", "wp", "nt", "tl+wp+nt", "ck+wp+nt", "tl+ck+nt", "tl+ck+wp", "tl+ck+wp+nt", "tl+ck+wp+nt+tp", "tl+ck+wp+nt+rn"]
# what a stage writes under <sandbox>/results (removed by --force)
OUTPUTS = {"plaintext": ["final_check/plaintext.json"],
           "ops": ["experiments/recording"],
           "ablation": ["experiments/optimisation"],
           "ann": ["final_check/ann_1epoch_run*", "final_check/ann_20epoch*"],
           "ann_infer": ["final_check/ann_infer.json"],
           "snn": ["experiments/end_to_end", "experiments/secure_pipeline"]}


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_available_mb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024
    return None


class Ctx:
    def __init__(self, sb, spdz, smoke):
        self.sb, self.spdz, self.smoke = sb, spdz, smoke
        self.res = sb / "results"
        self.logs = sb / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    def out(self, rel):
        return self.res / rel

    def run(self, label, argv, log):
        """Run a command in the sandbox, show its output, keep it in logs/<log>.log. Returns the exit code."""
        env = {**os.environ, "MPSPDZ_ROOT": str(self.spdz), "PYTHONUNBUFFERED": "1"}
        say(f"=== {label}")
        print("$ " + " ".join(argv), flush=True)
        t0 = time.time()
        with open(self.logs / f"{log}.log", "a") as lf:
            lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(argv)}\n")
            p = subprocess.Popen(argv, cwd=self.sb, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in p.stdout:
                    sys.stdout.write(line)
                    lf.write(line)
                p.wait()
            except KeyboardInterrupt:                     # Ctrl+C reached the child too; let it clean up (it kills its MP-SPDZ processes)
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
                raise
        say(f"=== {label}: exit code {p.returncode}, {time.time() - t0:.0f} s")
        return p.returncode


# ---------------------------------------------------------------- the stages
def stage_plaintext(c):
    seeds = ["0"] if c.smoke else ["0", "1", "2", "3", "4"]
    return c.run("plaintext ANN and SNN", [PY, "experiments/final_check/plaintext_measure.py", "--seeds", *seeds,
                                           "--out", "results/final_check/plaintext.json"], "plaintext") == 0


def stage_ops(c):
    return c.run("cost of add / multiply / compare", [PY, "experiments/recording/record_baselines.py", "--stages", "phase5"], "ops") == 0


def stage_ablation(c):
    variants = ["base", "tl+ck+wp+nt"] if c.smoke else VARIANTS
    return c.run("STDP optimisations on one image", [PY, "experiments/optimisation/run_ablation.py", "--n", "1", "--variants", *variants], "ablation") == 0


def stage_ann(c):
    ok = True
    for i in range(1, 2 if c.smoke else 4):
        out = f"results/final_check/ann_1epoch_run{i}.json"
        if c.out(f"final_check/ann_1epoch_run{i}.json").exists():
            continue
        ok &= c.run(f"secure ANN, 1 epoch, run {i}", [PY, "src/mpc_ann.py", "epochs", "--hidden", "100", "--batch", "64", "--lr", "0.25",
                                                      "--epochs", "1", "--out", out], "ann") == 0
    if not c.smoke and not c.out("final_check/ann_20epoch.json").exists():
        ok &= c.run("secure ANN, 20 epochs (about 10 minutes of MPC)", [PY, "src/mpc_ann.py", "epochs", "--hidden", "100", "--batch", "64",
                                                                       "--lr", "0.25", "--epochs", "20", "--out", "results/final_check/ann_20epoch.json"], "ann") == 0
    return ok


def stage_ann_infer(c):
    model = c.out("final_check/ann_1epoch_run1.pt" if c.smoke else "final_check/ann_20epoch.pt")
    if not model.exists():
        model = ROOT / "results" / "experiments" / "secure_ann" / "train_20epoch_784-100-10_b64.pt"
        say(f"WARNING: the model of this check's ann stage is missing; using the earlier opened model {model}")
    return c.run("secure ANN inference on shares", [PY, "experiments/final_check/ann_infer.py", "--model", str(model), "--n", "1000" if c.smoke else "10000",
                                                    "--block", "500", "--out", "results/final_check/ann_infer.json"], "ann_infer") == 0


def stage_snn(c):
    n, blk, nte = (100, 50, 100) if c.smoke else (5000, 500, 10000)
    d = c.out(f"experiments/end_to_end/N{n}_b{blk}")
    if c.run(f"secure STDP chain over {n} images (about 45 minutes of MPC in the full run)",
             [PY, "experiments/end_to_end/run.py", "--n", str(n), "--block-size", str(blk), "--stages", "plain", "chain", "--conventions", "default"],
             "snn_chain") != 0:
        return False
    states = sorted(d.glob("journal_default/state_after_block_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
    if not states:
        say(f"ERROR: no journal state under {d}")
        return False
    return c.run(f"secure SNN: hidden counts, readout, {nte} test predictions on shares (about 70-80 minutes in the full run)",
                 [PY, "experiments/secure_pipeline/run_full.py", "--block", str(blk), "--ntr", str(n), "--nte", str(nte), "--state", str(states[-1]),
                  "--model", str(d / "secure_default_model.pt"), "--plain-model", str(d / "plain_model.pt")], "snn_pipeline") == 0


RUN = {"plaintext": stage_plaintext, "ops": stage_ops, "ablation": stage_ablation, "ann": stage_ann, "ann_infer": stage_ann_infer, "snn": stage_snn}


# ---------------------------------------------------------------- set-up
def make_sandbox(sb):
    sb.mkdir(parents=True, exist_ok=True)
    for d in CODE_DIRS:
        subprocess.run(["rsync", "-a", "--delete", "--exclude", "__pycache__", f"{ROOT / d}/", f"{sb / d}/"], check=True)
    link = sb / "data"
    if not link.exists():
        link.symlink_to(ROOT / "data")


def ensure_spdz(fresh):
    dest = HOME / "spdz-copies" / "final-check"
    if fresh and dest.exists():
        shutil.rmtree(dest)
    if (dest / "replicated-ring-party.x").exists():
        return dest
    chain = HOME / "spdz-copies" / "chain"
    if (chain / "replicated-ring-party.x").exists():
        say(f"copying {chain} -> {dest} (compiled programs included; about 1-2 minutes)")
        subprocess.run(["rsync", "-a", "--exclude", "Persistence*", "--exclude", "Transactions-*.data", "--exclude", "Player-Data/Input-*",
                        f"{chain}/", f"{dest}/"], check=True)
    else:
        say(f"no {chain}: making a copy of the repository's MP-SPDZ (about 6 minutes; every program is compiled from scratch afterwards)")
        subprocess.run(["bash", str(ROOT / "scripts" / "spdz_copy.sh"), str(dest)], check=True)
    return dest


def preflight(stages):
    problems = []
    if not (ROOT / "data").exists():
        problems.append(f"{ROOT / 'data'} (the MNIST files) is missing")
    if any(s in NEEDS_SPDZ for s in stages):
        r = subprocess.run(["pgrep", "-f", "replicated-ring-party"], capture_output=True, text=True)
        if r.stdout.strip():
            problems.append("an MP-SPDZ job is already running (replicated-ring-party.x): wait for it or stop it, then start again")
        if not ((HOME / "spdz-copies" / "chain" / "replicated-ring-party.x").exists() or (ROOT / "MP-SPDZ" / "replicated-ring-party.x").exists()):
            problems.append("MP-SPDZ is not built (neither ~/spdz-copies/chain nor MP-SPDZ/replicated-ring-party.x exists)")
    free_gb = shutil.disk_usage(HOME).free / 1e9
    if free_gb < 20:
        problems.append(f"only {free_gb:.0f} GB of disk are free")
    m = mem_available_mb()
    if m is not None and m < 2500:
        problems.append(f"only {m} MB of memory are available: close other programs (the secure runs refuse to start below 1.5 GB)")
    return problems


def print_plan(stages, smoke):
    idx = 1 if smoke else 0
    rows = [[s, f"{ESTIMATE[s][idx]} min"] for s in stages]
    print(summarise.md(["stage", "estimated time" + (" (smoke run)" if smoke else "")], rows))
    print(f"total about {sum(ESTIMATE[s][idx] for s in stages) / 60:.1f} hours" if sum(ESTIMATE[s][idx] for s in stages) > 90
          else f"total about {sum(ESTIMATE[s][idx] for s in stages)} minutes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help="tiny sizes: only checks that every stage works (its numbers mean nothing)")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--force", nargs="*", default=[], choices=STAGES, help="measure these stages again from nothing")
    ap.add_argument("--list", action="store_true", help="show the plan and stop")
    ap.add_argument("--summary-only", action="store_true", help="do not measure; rebuild the summary from the sandbox")
    ap.add_argument("--sandbox", default=None, help="default: ~/final-check/full (or /smoke)")
    ap.add_argument("--fresh-spdz", action="store_true", help="make the MP-SPDZ copy again")
    a = ap.parse_args()
    stages = [s for s in STAGES if s in a.stages]
    sb = Path(a.sandbox) if a.sandbox else HOME / "final-check" / ("smoke" if a.smoke else "full")
    print(f"final check: {'SMOKE RUN' if a.smoke else 'full run'}   sandbox {sb}")
    print_plan(stages, a.smoke)
    if a.list:
        return 0
    if not a.summary_only:
        bad = preflight(stages)
        if bad:
            print("\nCannot start:\n  - " + "\n  - ".join(bad))
            return 2
        make_sandbox(sb)
        lock = open(sb / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("another final check is running in this sandbox")
            return 2
        spdz = ensure_spdz(a.fresh_spdz) if any(s in NEEDS_SPDZ for s in stages) else HOME / "spdz-copies" / "final-check"
        c = Ctx(sb, spdz, a.smoke)
        state_path = c.out("final_check/driver_state.json")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        for s in a.force:
            for pat in OUTPUTS[s]:
                for f in c.res.glob(pat):
                    shutil.rmtree(f) if f.is_dir() else f.unlink()
            state.pop(s, None)
        print("\nKeep Windows awake and do not start anything heavy. Ctrl+C is safe; the same command continues where it stopped.\n", flush=True)
        t_all = time.time()
        try:
            for s in stages:
                if state.get(s, {}).get("ok"):
                    say(f"stage {s}: already done ({summarise.secs(state[s].get('seconds'))}); --force {s} to measure it again")
                    continue
                say(f"##### stage {s}")
                t0 = time.time()
                try:
                    ok = RUN[s](c)
                except Exception as e:                    # one broken stage must not lose the others
                    say(f"stage {s} raised {type(e).__name__}: {e}")
                    ok = False
                prev = state.get(s, {}).get("seconds") or 0
                state[s] = {"ok": bool(ok), "seconds": prev + time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
                state_path.write_text(json.dumps(state, indent=1))
                say(f"##### stage {s}: {'ok' if ok else 'FAILED (the log is in ' + str(c.logs) + '); the other stages continue'}")
        except KeyboardInterrupt:
            say("stopped. Start the same command again to continue.")
            return 130
        say(f"all stages done in {(time.time() - t_all) / 60:.0f} min")
    else:
        state_path = sb / "results" / "final_check" / "driver_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}

    stamp = time.strftime("%Y%m%d-%H%M") + ("-smoke" if a.smoke else "")
    outdir = ROOT / "results" / "final_check" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    text, data = summarise.build(sb, ROOT, a.smoke, state, {"when": time.strftime("Summary written %Y-%m-%d %H:%M.")})
    (outdir / "summary.md").write_text(text)
    (outdir / "summary.json").write_text(json.dumps(data, indent=1, default=str))
    subprocess.run(["rsync", "-a", "--max-size=20M", "--exclude", "persistence", "--exclude", "journal_*", f"{sb / 'results'}/", f"{outdir / 'raw'}/"])
    if (sb / "logs").exists():
        subprocess.run(["rsync", "-a", f"{sb / 'logs'}/", f"{outdir / 'logs'}/"])
    print("\n" + text)
    print(f"\nsummary: {outdir / 'summary.md'}\n         {outdir / 'summary.json'}\nraw results and logs: {outdir}/raw, {outdir}/logs")
    return 0 if all(v.get("ok") for v in state.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
