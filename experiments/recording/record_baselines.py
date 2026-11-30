"""
Stage 6, task 1: re-record the Phase 5, 6 and 7 numbers with a script, in BOTH round conventions.

Until now the thesis quoted Phase 5-7 from the dashboard's state file (results/mpc/secure_stdp.json) and from README text, measured only with
MP-SPDZ's default preprocessing batch of 10,000. The rounds MP-SPDZ prints include the rounds of preparing that preprocessing, so they are
inflated (docs/PLAN.md section 2 rule 4, docs/reports/secure_ann.md section 6.5). This script measures every number twice:

    default   `Scripts/ring.sh <program>`               (MP-SPDZ's default preprocessing batch)
    big       `Scripts/ring.sh <program> -b 1000000`    (the convention of BIG_BATCH in src/mpc_ann.py; closer to the online depth)

and uses the base-difference method everywhere: cost(operation) = cost(mode) - cost(base), where `base` shares the same inputs and opens one value.

Stages (each writes its own JSON file into results/experiments/recording/ the moment it has a result; never into results/mpc):
    phase5   add / mul / cmp of two secret 64-bit integers          (mpc/ops_demo.mpc, helpers of src/mpc_real.py)    -> phase5.json
    phase6   the secure LIF forward pass, per operation and total   (mpc/secure_lif.mpc, helpers of src/mpc_lif.py)   -> phase6.json
    phase7   one secure STDP image, per operation and total         (mpc/secure_stdp.mpc, helpers of src/mpc_stdp.py) -> phase7.json
    mflag    the effect of the compile flag -M on mpc/secure_lif.mpc `run`                                           -> mflag.json
Then `summary.json` collects the cost numbers that differ from the earlier claims (README, thesis, the dashboard's state file).

    export MPSPDZ_ROOT=/home/pedro/spdz-copies/opt-dev          # REQUIRED: a private MP-SPDZ copy (scripts/spdz_copy.sh <dir>)
    .venv/bin/python experiments/recording/record_baselines.py                       # everything (about 30-60 minutes, mostly compiling)
    .venv/bin/python experiments/recording/record_baselines.py --stages phase5       # one stage
    .venv/bin/python experiments/recording/record_baselines.py --quick              # tiny shapes, to check that the script runs

Raw per-run costs are cached in <stage>_raw.json after every single run, so a reboot loses at most one run; --fresh ignores the cache.
No existing file is edited. src/mpc_lif.py and src/mpc_stdp.py are only imported (their compile, input-writing and parsing helpers).
One MP-SPDZ job at a time; a job waits until at least 1.5 GB of memory is available.
All parties run as processes on one machine: rounds and bytes are meaningful, seconds are local compute only and not a network time.
"""

import argparse
import json
import os
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

if "MPSPDZ_ROOT" not in os.environ:
    raise SystemExit("MPSPDZ_ROOT is not set. Use a private MP-SPDZ copy, e.g.\n"
                     "  scripts/spdz_copy.sh /home/pedro/spdz-copies/opt-dev && export MPSPDZ_ROOT=/home/pedro/spdz-copies/opt-dev")

import torch                                      # noqa: E402

torch.set_num_threads(2)

import mpc_lif                                    # noqa: E402
import mpc_real                                   # noqa: E402
import mpc_stdp                                   # noqa: E402
from config_loader import load_config             # noqa: E402
from data import load_mnist                       # noqa: E402
from encoding import rate_encode                  # noqa: E402
from lif_model import LIFLayer                    # noqa: E402

SPDZ = mpc_real.SPDZ
OUT = ROOT / "results" / "experiments" / "recording"
CONVENTIONS = {"default": [], "big": ["-b", "1000000"]}
MIN_FREE_MB = 1500
TRAINED_LAYER = ROOT / "results" / "experiments" / "plaintext" / "models" / "seed0.pt"     # the 5-seed study's seed-0 STDP layer
DASHBOARD_STATE = ROOT / "results" / "mpc"                                                 # READ ONLY: the earlier claims

# ---------------------------------------------------------------------------------------------------- running MP-SPDZ


def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 10 ** 9


def wait_for_memory(min_mb=MIN_FREE_MB, max_wait=1800):
    t0 = time.time()
    while mem_available_mb() < min_mb:
        if time.time() - t0 > max_wait:
            raise RuntimeError(f"less than {min_mb} MB of memory available for {max_wait} s")
        time.sleep(10)


def free_port(lo=21000, hi=31900):
    """A base port whose three consecutive ports are free (ring.sh would pick a random one in 10000-20000, which can collide with another job)."""
    for _ in range(500):
        p = random.randint(lo, hi - 4)
        socks = []
        try:
            for k in range(3):
                s = socket.socket()
                s.bind(("127.0.0.1", p + k))
                socks.append(s)
            return p
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free port range found")


def run_ring(name, extra=(), timeout=1800, tries=3):
    """`Scripts/ring.sh <name> <extra>` (3 parties on this machine); the process group is killed on a timeout, then it retries. Returns MP-SPDZ's text."""
    last = ""
    for _ in range(tries):
        wait_for_memory()
        p = subprocess.Popen(["bash", "Scripts/ring.sh", name, *extra], cwd=SPDZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PORT": str(free_port())}, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            last = "timeout"
            continue
        if mpc_real.parse_costs(out):
            return out
        last = out[-400:]
        time.sleep(1)
    raise RuntimeError(f"MP-SPDZ run '{name}' {list(extra)} failed: {last}")


def compile_capture(args, timeout=3600):
    """`python3 compile.py <args>` in the MP-SPDZ copy; returns (exit code, text, seconds). Unlike the helpers it always compiles."""
    t0 = time.time()
    code, out = mpc_real.sh(["python3", "compile.py", *args], timeout)
    return code, out, round(time.time() - t0, 1)


class Raw:
    """Raw costs of every single run, written to <stage>_raw.json after each run, so that a reboot loses at most one run."""

    def __init__(self, stage, fresh):
        self.path = OUT / f"{stage}_raw.json"
        self.data = {}
        if self.path.exists() and not fresh:
            self.data = json.loads(self.path.read_text())

    def cost(self, key, fn):
        if key not in self.data:
            self.data[key] = fn()
            self.path.write_text(json.dumps(self.data, indent=1))
        return self.data[key]


def run_cost(raw, name, conv, key=None):
    """Raw costs of one program under one convention (cached). `key` distinguishes runs of the same schedule on other inputs."""
    return raw.cost(f"{key or name}|{conv}", lambda: mpc_real.parse_costs(run_ring(name, CONVENTIONS[conv])))


def delta(c, base):
    return {"rounds": c["rounds"] - base["rounds"], "global_bytes": c["global_bytes"] - base["global_bytes"],
            "party0_bytes": c["party0_bytes"] - base["party0_bytes"]}


def environment():
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    mem_gb = None
    try:
        mem_gb = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 1048576, 1)
    except Exception:
        pass
    sub = ""
    try:
        sub = subprocess.run(["git", "-C", str(ROOT / "MP-SPDZ"), "describe", "--tags", "--always"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    return {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": platform.platform(), "cpu_model": cpu, "logical_cpus": os.cpu_count(), "ram_gb": mem_gb,
            "python": platform.python_version(), "torch": torch.__version__, "mpspdz_root": str(SPDZ), "mpspdz_version": sub,
            "protocol": "replicated-ring-party.x (3 parties on localhost, honest majority, semi-honest), 64-bit ring, fixed point with 16 fractional bits",
            "round_conventions": {"default": "MP-SPDZ default preprocessing batch (10,000)", "big": "-b 1000000 (BIG_BATCH of src/mpc_ann.py)"}}


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1))


def done(stage, fresh):
    p = OUT / f"{stage}.json"
    if not fresh and p.exists() and json.loads(p.read_text()).get("complete"):
        print(f"[{stage}] already recorded ({p.name}); use --fresh to redo")
        return True
    return False


def earlier(name):
    p = DASHBOARD_STATE / name
    return json.loads(p.read_text()) if p.exists() else None


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def diff_row(label, earlier_rounds, earlier_bytes, now_rounds, now_bytes, source):
    return {"what": label, "earlier_source": source, "earlier_rounds": earlier_rounds, "earlier_bytes": earlier_bytes,
            "recorded_rounds": now_rounds, "recorded_bytes": now_bytes,
            "rounds_differ": earlier_rounds != now_rounds if earlier_rounds is not None else None,
            "bytes_differ": earlier_bytes != now_bytes if earlier_bytes is not None else None}


# ---------------------------------------------------------------------------------------------------- phase 5
def stage_phase5(args):
    """add / mul / cmp of two secret 64-bit integers: cost(op) = cost(op program) - cost(base program), twice repeated, two operand pairs."""
    if done("phase5", args.fresh):
        return
    raw = Raw("phase5", args.fresh)
    ok, why = mpc_real.available()
    if not ok:
        raise SystemExit(why)
    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    pairs = [(123456789, 987654321), (987654321, 123456789)]
    result = {"what": "Phase 5: one addition, one multiplication, one comparison of two secret 64-bit integers (mpc/ops_demo.mpc)",
              "environment": environment(), "operands": pairs, "complete": False, "runs": {}, "ops": {}}
    for mode in mpc_real.MODES:
        mpc_real._compile(mode)                          # `compile.py -R 64`, exactly as the dashboard's Phase 5
    for pi, (a, b) in enumerate(pairs):
        (pd / "Input-P0-0").write_text(f"{a}\n")
        (pd / "Input-P1-0").write_text(f"{b}\n")
        (pd / "Input-P2-0").write_text("")
        for conv in CONVENTIONS:
            for rep in range(3):
                for mode in mpc_real.MODES:
                    key = f"ops_demo-{mode}|{conv}|pair{pi}|rep{rep}"

                    def go():
                        out = run_ring(f"ops_demo-{mode}", CONVENTIONS[conv])
                        parsed = mpc_real.parse_output(out)
                        if parsed is None:
                            raise RuntimeError("no RESULT line in " + out[-300:])
                        return parsed
                    result["runs"][key] = raw.cost(key, go)
        save("phase5.json", result)
    expected = {"base": lambda a, b: a, "add": lambda a, b: a + b, "mul": lambda a, b: a * b, "cmp": lambda a, b: int(a < b)}
    for conv in CONVENTIONS:
        per_pair = []
        for pi, (a, b) in enumerate(pairs):
            reps = []
            for rep in range(3):
                r = {m: result["runs"][f"ops_demo-{m}|{conv}|pair{pi}|rep{rep}"] for m in mpc_real.MODES}
                reps.append({op: delta(r[op], r["base"]) for op in ("add", "mul", "cmp")})
            per_pair.append(reps)
        # identical over the repeats and the operand pairs?
        flat = [json.dumps(d, sort_keys=True) for reps in per_pair for rep in reps for d in [rep["add"], rep["mul"], rep["cmp"]]]
        stable = {op: len({json.dumps(rep[op], sort_keys=True) for reps in per_pair for rep in reps}) == 1 for op in ("add", "mul", "cmp")}
        result["ops"][conv] = {"cost": {op: per_pair[0][0][op] for op in ("add", "mul", "cmp")},
                               "identical_over_3_repeats_and_2_operand_pairs": stable,
                               "base": {k: result["runs"][f"ops_demo-base|{conv}|pair0|rep0"][k] for k in ("rounds", "global_bytes", "party0_bytes")}}
    # does MP-SPDZ compute what it should? (the revealed RESULT of every mode, both operand pairs)
    chk = []
    for pi, (a, b) in enumerate(pairs):
        for mode in mpc_real.MODES:
            got = result["runs"][f"ops_demo-{mode}|default|pair{pi}|rep0"]["result"]
            want = expected[mode](a, b)
            chk.append({"pair": pi, "mode": mode, "revealed": got, "expected": want, "ok": got == want})
    result["result_check"] = chk
    result["note"] = ("bytes are MP-SPDZ's 'Global data sent' (all three parties summed); the additions and the base program also include the "
                      "opening of one value, which is why every operation is measured as a difference to base.")
    result["complete"] = True
    save("phase5.json", result)
    say("phase5: " + "; ".join(f"{c}: " + ", ".join(f"{op} {v['rounds']} r / {v['global_bytes']} B" for op, v in result['ops'][c]['cost'].items()) for c in CONVENTIONS))


# ---------------------------------------------------------------------------------------------------- phase 6
def dashboard_spikes(images, index, T, resample=0):
    """The dashboard's encoding (app_server._encode): seed index*1000 + resample, then rate_encode of the test image."""
    torch.manual_seed(index * 1000 + int(resample))
    return rate_encode(images[index], T)


def stage_phase6(args):
    if done("phase6", args.fresh):
        return
    raw = Raw("phase6", args.fresh)
    cfg = load_config()
    T = 4 if args.quick else cfg["simulation"]["num_steps"]
    N = 16 if args.quick else cfg["architecture"]["num_inputs"]
    H = 6 if args.quick else cfg["architecture"]["num_hidden"]
    beta, thr = float(cfg["neuron"]["beta"]), float(cfg["neuron"]["threshold"])
    images, labels = load_mnist(train=False)
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    ok, why = mpc_real.available()
    if not ok:
        raise SystemExit(why)
    idxs = args.images6
    modes = ["full", "base", "current", "leak", "thresh", "reset", "run"]
    names = {}
    for m in modes:
        say(f"phase6: compiling {m}")
        names[m] = mpc_lif.compile_mode(m, T, N, H, beta, thr)

    result = {"what": "Phase 6: the secure LIF forward pass (mpc/secure_lif.mpc), 100 hidden neurons, threshold 50, beta 0.9, subtract reset",
              "environment": environment(), "shape": {"T": T, "n_in": N, "H": H, "beta": beta, "threshold": thr},
              "input": "test-set images " + str(idxs) + ", the dashboard's encoding (seed index*1000, resample 0), untrained LIFLayer(seed 0)",
              "images": {}, "complete": False}
    for idx in idxs:
        spikes = dashboard_spikes(images, idx, T)
        if N != 784:
            spikes = spikes[:, :N]
        plain = layer.run(spikes, beta, thr)
        peak = max(float(plain["membrane"].abs().max()), float(plain["current"].abs().max()), float(layer.W.abs().max()))
        if peak >= mpc_lif.LIMIT:
            raise RuntimeError(f"values up to {peak:.0f} do not fit in the fixed-point format")
        ref = T // 2
        u0 = plain["membrane"][ref].clamp(0, mpc_lif.LIMIT - 1)
        mpc_lif.write_inputs(spikes, layer.W, u0, plain["spikes"][ref])
        entry = {"index": idx, "label": int(labels[idx]), "input_spikes": int(spikes.sum()), "hidden_spikes_plain": int(plain["spikes"].sum()), "reference_step": ref}

        say(f"phase6 image {idx}: validation run (`full`, opens everything: validation only)")
        out = run_ring(names["full"])                           # default convention; the opened values do not depend on it
        s_spk, s_mem, s_cur = mpc_lif.parse_full(out, T, H)
        entry["validation"] = mpc_lif.compare(plain, {"spikes": s_spk, "membrane": s_mem, "current": s_cur})
        entry["validation"]["full_run_costs_default_not_a_cost_figure"] = mpc_real.parse_costs(out)

        entry["costs"] = {}
        use = modes[1:] if idx == idxs[0] else ["base", "run"]   # all operations for the first image, base and run for the others (input independence)
        for conv in CONVENTIONS:
            c = {m: run_cost(raw, names[m], conv, key=f"img{idx}|{names[m]}") for m in use}
            entry["costs"][conv] = c
        save("phase6.json", {**result, "images": {**result["images"], str(idx): entry}})
        result["images"][str(idx)] = entry

    first = result["images"][str(idxs[0])]
    summary = {}
    PARTS = {m: (label, how) for m, label, how in mpc_lif.PARTS}
    for conv in CONVENTIONS:
        c = first["costs"][conv]
        b = c["base"]
        parts = []
        for m in ("current", "leak", "thresh", "reset"):
            d = delta(c[m], b)
            parts.append({"mode": m, "name": PARTS[m][0], "per_step": d, "per_image_bytes": d["global_bytes"] * T, "per_image_rounds_if_sequential": d["rounds"] * T})
        total = delta(c["run"], b)
        summary[conv] = {"parts_per_timestep": parts, "whole_forward_pass": total, "inputs_shared_once_bytes": b["global_bytes"], "base": b,
                         "sum_of_parts_bytes": sum(p["per_image_bytes"] for p in parts),
                         "run_seconds_local": c["run"]["seconds"], "base_seconds_local": b["seconds"]}
    # input independence: every image gives the same whole-pass cost
    indep = {}
    for conv in CONVENTIONS:
        totals = {i: delta(e["costs"][conv]["run"], e["costs"][conv]["base"]) for i, e in result["images"].items()}
        indep[conv] = {"per_image_total": totals, "identical": len({json.dumps(t, sort_keys=True) for t in totals.values()}) == 1}
    result["summary"] = summary
    result["input_independence"] = indep

    old = earlier("secure_lif.json")
    rows = []
    if old and not args.quick:
        tot = old["total"]
        rows.append(diff_row("whole forward pass, default batch", tot["rounds"], tot["global_bytes"], summary["default"]["whole_forward_pass"]["rounds"],
                             summary["default"]["whole_forward_pass"]["global_bytes"], "results/mpc/secure_lif.json (dashboard state; README: 314 rounds, 11.3 MB)"))
        for p in old["parts"]:
            now = next(q for q in summary["default"]["parts_per_timestep"] if q["mode"] == p["mode"])
            rows.append(diff_row(f"one time step: {p['mode']}, default batch", p["per_step"]["rounds"], p["per_step"]["global_bytes"],
                                 now["per_step"]["rounds"], now["per_step"]["global_bytes"], "results/mpc/secure_lif.json"))
        rows.append(diff_row("inputs shared once (base), default batch", old["costs"]["base"]["rounds"], old["costs"]["base"]["global_bytes"],
                             summary["default"]["base"]["rounds"], summary["default"]["base"]["global_bytes"], "results/mpc/secure_lif.json"))
        result["earlier_claim_image"] = {"index": old.get("image_index"), "spikes_plain": old["check"]["spikes_plain"]}
    result["comparison_with_earlier_claims"] = rows
    result["complete"] = True
    save("phase6.json", result)
    say("phase6: whole pass " + ", ".join(f"{c}: {summary[c]['whole_forward_pass']['rounds']} r / {summary[c]['whole_forward_pass']['global_bytes']} B" for c in CONVENTIONS))


# ---------------------------------------------------------------------------------------------------- phase 7
def stdp_prepare(layer, learn, spikes, T):
    """The plaintext image and the input files, exactly as mpc_stdp.run_secure_stdp prepares them."""
    plain = mpc_stdp.plain_image(layer, learn, spikes)
    peak = max(float(layer.W.abs().max()), float((layer.theta + learn["threshold"]).abs().max()),
               max(float(s["u"].abs().max()) for s in plain["steps"]), float(plain["theta"].max() + learn["threshold"]), float(layer.w_norm) * 2)
    if peak >= mpc_stdp.LIMIT:
        raise RuntimeError(f"values up to {peak:.0f} do not fit in the fixed-point format")
    ref = next((t for t, s in enumerate(plain["steps"]) if s["winner"] >= 0), T // 2)
    st = plain["steps"][ref]
    H = layer.n_hid
    oh0 = torch.zeros(H)
    oh0[max(st["winner"], 0)] = 1.0
    col0 = st["col"] if st["col"] is not None else layer.W[:, 0]
    mpc_stdp.write_inputs(spikes, layer.W, layer.theta, st["u"], st["trace"], col0, oh0)
    return plain, ref


def stage_phase7(args):
    if done("phase7", args.fresh):
        return
    raw = Raw("phase7", args.fresh)
    cfg = load_config()
    T = 4 if args.quick else cfg["simulation"]["num_steps"]
    N = 16 if args.quick else cfg["architecture"]["num_inputs"]
    H = 6 if args.quick else cfg["architecture"]["num_hidden"]
    learn = cfg["learning"]
    images, labels = load_mnist(train=False)
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    start = "untrained LIFLayer(seed 0)"
    if not args.quick and TRAINED_LAYER.exists():
        m = torch.load(TRAINED_LAYER)
        layer.W, layer.theta = m["W"].clone(), m["theta"].clone()
        start = "trained STDP layer of seed 0 (results/experiments/plaintext/models/seed0.pt: 1 epoch over the 5,000 training images)"
    a = mpc_stdp._args(layer, learn)
    idxs = args.images7
    dash_layer = None                                   # the dashboard's saved STDP layer (READ ONLY): the start state of the earlier README / dashboard record
    dash_path = ROOT / "results" / "stdp" / "model.pt"
    if not args.quick and dash_path.exists():
        dm = torch.load(dash_path)
        dash_layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
        dash_layer.W, dash_layer.theta = dm["W"].clone(), dm["theta"].clone()
    # the programs: every part of one image, plus the variants that the thesis quotes
    part_modes = [p[0] for p in mpc_stdp.PARTS]
    names = {}
    for m in ["full", "base", *part_modes, "current_trunc", "clamp_all", "run"]:
        say(f"phase7: compiling {m}")
        names[m] = mpc_stdp.compile_mode(m, T, N, H, a)
    for m in ["base", "leak", "run"]:
        say(f"phase7: compiling {m} with round-to-nearest truncation")
        names[m + "_rn"] = mpc_stdp.compile_mode(m, T, N, H, a, rn=True)

    result = {"what": "Phase 7: one secure STDP image (mpc/secure_stdp.mpc), winner-take-all with a secret winner, weight update, rescaling",
              "environment": environment(), "shape": {"T": T, "n_in": N, "H": H}, "learning": {k: float(learn[k]) for k in ("threshold", "lr", "trace_decay", "x_target", "w_max", "theta_plus")},
              "start_state": start, "input": f"test-set images {idxs}, the dashboard's encoding (seed index*1000, resample 0)", "images": {}, "complete": False}
    for idx in idxs:
        spikes = dashboard_spikes(images, idx, T)
        if N != 784:
            spikes = spikes[:, :N]
        plain, ref = stdp_prepare(layer, learn, spikes, T)
        entry = {"index": idx, "label": int(labels[idx]), "input_spikes": int(spikes.sum()), "winning_steps_plain": sum(1 for w in plain["winners"] if w >= 0),
                 "reference_step": ref}
        if dash_layer is not None:                      # plaintext only: how many winning steps the image has from the dashboard's own start layer
            dp = mpc_stdp.plain_image(dash_layer, learn, spikes)
            entry["winning_steps_plain_from_dashboard_layer"] = sum(1 for w in dp["winners"] if w >= 0)
        say(f"phase7 image {idx}: validation run (`full`, opens winners, theta and the weights: validation only)")
        out = run_ring(names["full"], timeout=3600)
        winners, th, Ws = mpc_stdp.parse_full(out, T, N, H)
        entry["validation"] = mpc_stdp.compare(plain, winners, th, Ws)
        entry["validation"]["full_run_costs_default_not_a_cost_figure"] = mpc_real.parse_costs(out)
        entry["costs"] = {}
        use = ["base", *part_modes, "current_trunc", "clamp_all", "run", "base_rn", "leak_rn", "run_rn"] if idx == idxs[0] else ["base", "run"]
        for conv in CONVENTIONS:
            c = {}
            for m in use:
                say(f"phase7 image {idx}: cost of {m} [{conv}]")
                c[m] = run_cost(raw, names[m], conv, key=f"img{idx}|{names[m]}")
            entry["costs"][conv] = c
        result["images"][str(idx)] = entry
        save("phase7.json", result)

    first = result["images"][str(idxs[0])]
    summary = {}
    for conv in CONVENTIONS:
        c = first["costs"][conv]
        b, brn = c["base"], c["base_rn"]
        parts = []
        for mode, label, per, how in mpc_stdp.PARTS:
            d = delta(c[mode], b)
            times = T if per == "step" else 1
            parts.append({"mode": mode, "name": label, "per": per, "per_unit": d, "per_image_bytes": d["global_bytes"] * times, "per_image_rounds_if_sequential": d["rounds"] * times})
        total = delta(c["run"], b)
        summary[conv] = {"parts": parts, "whole_image": total, "whole_image_round_to_nearest": delta(c["run_rn"], brn), "leak_step_round_to_nearest": delta(c["leak_rn"], brn),
                         "current_with_truncation_one_step": delta(c["current_trunc"], b), "naive_clamp_every_weight_one_step": delta(c["clamp_all"], b),
                         "sum_of_parts_bytes": sum(p["per_image_bytes"] for p in parts), "inputs_shared_once_bytes": b["global_bytes"], "base": b,
                         "run_seconds_local": c["run"]["seconds"], "base_seconds_local": b["seconds"]}
    indep = {}
    for conv in CONVENTIONS:
        totals = {i: delta(e["costs"][conv]["run"], e["costs"][conv]["base"]) for i, e in result["images"].items()}
        indep[conv] = {"per_image_total": totals, "identical": len({json.dumps(t, sort_keys=True) for t in totals.values()}) == 1}
    result["summary"] = summary
    result["input_independence"] = indep

    old = earlier("secure_stdp.json")
    rows = []
    if old and not args.quick:
        s = summary["default"]
        rows.append(diff_row("whole image, default batch", old["total"]["rounds"], old["total"]["global_bytes"], s["whole_image"]["rounds"], s["whole_image"]["global_bytes"],
                             "results/mpc/secure_stdp.json (dashboard state; README: 5,655 rounds, 312.5 MB)"))
        rows.append(diff_row("whole image, round-to-nearest, default batch", old["total_nearest"]["rounds"], old["total_nearest"]["global_bytes"],
                             s["whole_image_round_to_nearest"]["rounds"], s["whole_image_round_to_nearest"]["global_bytes"], "results/mpc/secure_stdp.json"))
        rows.append(diff_row("naive clamp of every weight, one step, default batch", old["naive_clamp"]["rounds"], old["naive_clamp"]["global_bytes"],
                             s["naive_clamp_every_weight_one_step"]["rounds"], s["naive_clamp_every_weight_one_step"]["global_bytes"], "results/mpc/secure_stdp.json"))
        rows.append(diff_row("synaptic current with truncation, one step, default batch", old["current_trunc"]["rounds"], old["current_trunc"]["global_bytes"],
                             s["current_with_truncation_one_step"]["rounds"], s["current_with_truncation_one_step"]["global_bytes"], "results/mpc/secure_stdp.json"))
        for p in old["parts"]:
            now = next(q for q in s["parts"] if q["mode"] == p["mode"])
            rows.append(diff_row(f"part {p['mode']} (per {p['per']}), default batch", p["per_unit"]["rounds"], p["per_unit"]["global_bytes"],
                                 now["per_unit"]["rounds"], now["per_unit"]["global_bytes"], "results/mpc/secure_stdp.json"))
        result["earlier_claim_image"] = {"index": old.get("image_index"), "start_state": old.get("start_state"), "winning_steps_plain": old["check"]["winning_steps_plain"]}
    result["comparison_with_earlier_claims"] = rows
    result["complete"] = True
    save("phase7.json", result)
    say("phase7: whole image " + ", ".join(f"{c}: {summary[c]['whole_image']['rounds']} r / {summary[c]['whole_image']['global_bytes']} B" for c in CONVENTIONS))


# ---------------------------------------------------------------------------------------------------- the -M compile flag
def stage_mflag(args):
    """Compile mpc/secure_lif.mpc `run` (and `base`, and `full` for the check) with and without -M and compare the schedules and costs."""
    if done("mflag", args.fresh):
        return
    raw = Raw("mflag", args.fresh)
    cfg = load_config()
    T = 4 if args.quick else cfg["simulation"]["num_steps"]
    N = 16 if args.quick else cfg["architecture"]["num_inputs"]
    H = 6 if args.quick else cfg["architecture"]["num_hidden"]
    beta, thr = float(cfg["neuron"]["beta"]), float(cfg["neuron"]["threshold"])
    images, _ = load_mnist(train=False)
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    program = mpc_lif.PROGRAM
    result = {"what": "Effect of the compile flag -M (preserve the order of memory instructions) on mpc/secure_lif.mpc",
              "environment": environment(), "shape": {"T": T, "n_in": N, "H": H},
              "variants": {"with_M": "compile.py -M -R 64 ... M   (the repository's setting; schedule name ends in -M)",
                           "without_M": "compile.py -R 64 ... noM  (a distinct final compile argument, so the two schedules do not overwrite each other)"},
              "complete": False, "compile": {}}
    sched = {}
    for variant, flags, tag in (("with_M", ["-M", "-R", "64"], "M"), ("without_M", ["-R", "64"], "noM")):
        for mode in ("run", "base", "full"):
            name = f"secure_lif-{mode}-{T}-{N}-{H}-{beta}-{thr}-{tag}"
            say(f"mflag: compiling {mode} [{variant}]")
            key = f"compile|{variant}|{mode}"
            res = raw.cost(key, lambda: dict(zip(("exit_code", "text", "seconds"), compile_capture([*flags, str(program), mode, str(T), str(N), str(H), str(beta), str(thr), tag]))))
            if res["exit_code"] != 0 or not (SPDZ / "Programs" / "Schedules" / f"{name}.sch").exists():
                raise RuntimeError("compile failed: " + res["text"][-400:])
            warns = [l.strip() for l in res["text"].splitlines() if "WARNING" in l.upper() or "Order of memory" in l]
            h = re.search(r"Hash: (\w+)", res["text"])
            result["compile"][f"{variant}|{mode}"] = {"schedule": name, "compile_seconds": res["seconds"], "warnings": warns, "has_order_of_memory_warning": any("Order of memory instructions" in w for w in warns),
                                                      "bytecode_hash": h.group(1) if h else None, "compiler_text_tail": res["text"][-600:]}
            sched[(variant, mode)] = name
        save("mflag.json", result)

    # inputs of image 0 as in Phase 6
    spikes = dashboard_spikes(images, 0, T)
    if N != 784:
        spikes = spikes[:, :N]
    plain = layer.run(spikes, beta, thr)
    ref = T // 2
    mpc_lif.write_inputs(spikes, layer.W, plain["membrane"][ref].clamp(0, mpc_lif.LIMIT - 1), plain["spikes"][ref])
    result["costs"] = {}
    for conv in CONVENTIONS:
        out = {}
        for variant in ("with_M", "without_M"):
            r = run_cost(raw, sched[(variant, "run")], conv)
            b = run_cost(raw, sched[(variant, "base")], conv)
            out[variant] = {"run": r, "base": b, "difference": delta(r, b)}
        out["without_M_minus_with_M"] = {k: out["without_M"]["difference"][k] - out["with_M"]["difference"][k] for k in ("rounds", "global_bytes")}
        result["costs"][conv] = out
        save("mflag.json", result)
    # is the result still right without -M? (validation run, opens everything: validation only)
    checks = {}
    for variant in ("with_M", "without_M"):
        txt = raw.cost(f"fulltext|{variant}", lambda: run_ring(sched[(variant, "full")]))
        s_spk, s_mem, s_cur = mpc_lif.parse_full(txt, T, H)
        checks[variant] = mpc_lif.compare(plain, {"spikes": s_spk, "membrane": s_mem, "current": s_cur})
    result["validation_vs_plaintext"] = checks
    result["bytecode_identical_lif"] = {m: result["compile"][f"with_M|{m}"]["bytecode_hash"] == result["compile"][f"without_M|{m}"]["bytecode_hash"] for m in ("run", "base", "full")}
    if not args.skip_stdp_mflag:
        result["secure_stdp_extra"] = mflag_stdp(args, raw, cfg, images)
    result["complete"] = True
    save("mflag.json", result)
    c = result["costs"]
    say("mflag: " + "; ".join(f"{conv}: with -M {c[conv]['with_M']['difference']}, without {c[conv]['without_M']['difference']}" for conv in CONVENTIONS))


def mflag_stdp(args, raw, cfg, images):
    """EXTRA (not asked for): the same -M test on mpc/secure_stdp.mpc, the program where memory order matters most (W is read and written in every step)."""
    T = 4 if args.quick else cfg["simulation"]["num_steps"]
    N = 16 if args.quick else cfg["architecture"]["num_inputs"]
    H = 6 if args.quick else cfg["architecture"]["num_hidden"]
    learn = cfg["learning"]
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    if not args.quick and TRAINED_LAYER.exists():
        m = torch.load(TRAINED_LAYER)
        layer.W, layer.theta = m["W"].clone(), m["theta"].clone()
    a = mpc_stdp._args(layer, learn)
    out = {"what": "the same test on mpc/secure_stdp.mpc (one STDP image): compile with and without -M, compare bytecode, costs and the result", "compile": {}, "costs": {}}
    sched = {}
    for variant, flags, tag in (("with_M", ["-M", "-R", "64"], None), ("without_M", ["-R", "64"], "noM")):
        for mode in ("run", "base", "full"):
            name = mpc_stdp.schedule_name(mode, T, N, H, a) + ("-noM" if tag else "")
            say(f"mflag (stdp): compiling {mode} [{variant}]")
            cmd = [*flags, str(mpc_stdp.PROGRAM), mode, str(T), str(N), str(H), *[str(x) for x in a]] + ([tag] if tag else [])
            res = raw.cost(f"compile|stdp|{variant}|{mode}", lambda: dict(zip(("exit_code", "text", "seconds"), compile_capture(cmd))))
            if res["exit_code"] != 0 or not (SPDZ / "Programs" / "Schedules" / f"{name}.sch").exists():
                raise RuntimeError("compile failed: " + res["text"][-400:])
            warns = [l.strip() for l in res["text"].splitlines() if "WARNING" in l.upper()]
            h = re.search(r"Hash: (\w+)", res["text"])
            out["compile"][f"{variant}|{mode}"] = {"schedule": name, "compile_seconds": res["seconds"], "warnings": warns, "bytecode_hash": h.group(1) if h else None,
                                                   "has_order_of_memory_warning": any("Order of memory instructions" in w for w in warns)}
            sched[(variant, mode)] = name
    out["bytecode_identical"] = {m: out["compile"][f"with_M|{m}"]["bytecode_hash"] == out["compile"][f"without_M|{m}"]["bytecode_hash"] for m in ("run", "base", "full")}
    spikes = dashboard_spikes(images, 0, T)
    if N != 784:
        spikes = spikes[:, :N]
    plain, _ = stdp_prepare(layer, learn, spikes, T)
    for conv in CONVENTIONS:
        o = {}
        for variant in ("with_M", "without_M"):
            r = run_cost(raw, sched[(variant, "run")], conv, key=f"stdp|{sched[(variant, 'run')]}")
            b = run_cost(raw, sched[(variant, "base")], conv, key=f"stdp|{sched[(variant, 'base')]}")
            o[variant] = {"run": r, "base": b, "difference": delta(r, b)}
        o["without_M_minus_with_M"] = {k: o["without_M"]["difference"][k] - o["with_M"]["difference"][k] for k in ("rounds", "global_bytes")}
        out["costs"][conv] = o
    chk = {}
    for variant in ("with_M", "without_M"):
        txt = raw.cost(f"fulltext|stdp|{variant}", lambda: run_ring(sched[(variant, "full")], timeout=3600))
        winners, th, Ws = mpc_stdp.parse_full(txt, T, N, H)
        chk[variant] = mpc_stdp.compare(plain, winners, th, Ws)
    out["validation_vs_plaintext"] = chk
    return out


STAGES = {"phase5": stage_phase5, "phase6": stage_phase6, "phase7": stage_phase7, "mflag": stage_mflag}


def stage_summary():
    """summary.json: the recorded numbers that differ from the earlier claims (rows of comparison_with_earlier_claims with a difference)."""
    out = {"environment": environment(), "differences": [], "stages_found": []}
    for s in ("phase6", "phase7"):
        p = OUT / f"{s}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        out["stages_found"].append(s)
        for r in d.get("comparison_with_earlier_claims", []):
            if r.get("rounds_differ") or r.get("bytes_differ"):
                out["differences"].append({"stage": s, **r})
    save("summary.json", out)
    say(f"summary: {len(out['differences'])} recorded cost numbers differ from the earlier claims")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--fresh", action="store_true", help="ignore recorded stage files and the raw cache")
    ap.add_argument("--quick", action="store_true", help="tiny shapes (T=4, 16 inputs, 6 neurons), only to check that the script runs; writes into results/experiments/recording/quick/")
    ap.add_argument("--skip-stdp-mflag", action="store_true", help="do not repeat the -M test on mpc/secure_stdp.mpc (an extra)")
    ap.add_argument("--images6", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--images7", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    global OUT
    if args.quick:
        OUT = OUT / "quick"
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"MP-SPDZ copy: {SPDZ}   outputs: {OUT}")
    for s in args.stages:
        STAGES[s](args)
    stage_summary()


if __name__ == "__main__":
    main()
