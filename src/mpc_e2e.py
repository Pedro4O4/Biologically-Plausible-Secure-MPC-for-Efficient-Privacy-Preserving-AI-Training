"""
End-to-end prototype (worker K): the STDP hidden layer trained ON SHARES over N real images, then evaluated.

HYBRID pipeline, label it as such wherever it is quoted:
    1. secure STDP chain (mpc/secure_e2e.mpc = the best exact variant `tl+ck+wp+nt` of Stage 5, default truncation) over N images.
       W and theta are secret-shared the whole time. Between blocks of images they are kept as shares in each party's own
       persistence file (MP-SPDZ sint.write_to_file / read_from_file); they are never opened in between.
    2. VALIDATION REVEAL at the end: W and theta are opened so the hidden layer can be evaluated. A deployment would decide who
       receives the model; this is not that decision. (Also opened, for AUDIT only: the winner neuron of every step, once per
       block, so winner mismatches against the plaintext chain can be counted. A deployment would not open them.)
    3. hidden spike counts of the train / val / test images are computed in PLAINTEXT with the revealed layer (the secure version is
       secure inference of the hidden layer, Phase 6: not run here, its cost is an estimate), then the readout is trained
       (plaintext Adam readout of the repository, and the secure squared-error readout of src/mpc_readout.py on shares).

Roles: party 0 = data owner (spike trains of the block), party 1 = model owner (initial W, theta), party 2 = no input.
Candidate protocol, not a final claim: replicated-ring-party.x, 3 parties, honest majority, SEMI-HONEST, 64-bit ring, 16 fractional
bits. All parties run on one machine: rounds and bytes are meaningful, seconds are not a network time.

This module: the MPC runner (compile, inputs, run with a memory monitor, parsing), the block-wise training loop with a durable
journal (a rebooted machine resumes at the last finished block), and the plaintext helpers (the dashboard's image order and
encoding, hidden counts, the audit of the winners). No existing file is edited; everything is imported from them.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

import mpc_opt
import mpc_readout
import mpc_real
import mpc_train

ROOT = mpc_real.ROOT
SPDZ = mpc_real.SPDZ
PROGRAM = ROOT / "mpc" / "secure_e2e.mpc"
SCALE = 2 ** 16
BIG_BATCH = 1_000_000                                   # `-b 1000000`: the second round convention (docs/PLAN.md rule 4)
EXACT_FLAGS = ("tl", "ck", "wp", "nt")                  # the preconditions of the variant that mpc/secure_e2e.mpc implements
MEM_FLOOR_MB = 1500                                     # a run is killed before MemAvailable drops below this (other workers share the machine)
PARTY_BIN = "replicated-ring"                           # comm of replicated-ring-party.x as the kernel truncates it


# ---------------------------------------------------------------- compile
def schedule_name(mode, NI, T, N, H, args, flags=()):
    return "secure_e2e-" + "-".join(str(p) for p in [mode, NI, T, N, H, *args, *sorted(flags)])


def compile_mode(mode, NI, T, N, H, args, flags=()):
    for f in flags:
        if f not in ("aud", "rn"):
            raise ValueError(f"unknown flag {f}")
    name = schedule_name(mode, NI, T, N, H, args, flags)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, str(NI), str(T), str(N), str(H),
           *[str(a) for a in args], *sorted(flags)]
    code, out = mpc_real.sh(cmd, 7200)
    if code != 0 or not sch.exists():
        raise RuntimeError("MP-SPDZ compile failed: " + out[-1500:])
    return name


# ---------------------------------------------------------------- inputs
def write_spikes(spike_list):
    """Input file of party 0: the NI x T x N bits of a block, as text '0 1 0 ...'. Built with numpy: a block is 20 M bits."""
    arr = torch.cat([s.reshape(-1) for s in spike_list])
    if not bool(((arr == 0) | (arr == 1)).all()):
        raise RuntimeError("spikes must be exactly 0 or 1")
    bits = arr.to(torch.uint8).numpy()
    buf = np.full(2 * bits.size, 32, dtype=np.uint8)
    buf[0::2] = bits + 48
    buf[-1] = 10
    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_bytes(buf.tobytes())
    if not (pd / "Input-P2-0").exists():
        (pd / "Input-P2-0").write_text("")


def write_model(W, theta):
    """Input file of party 1: the initial model, raw fixed point (value * 2^16)."""
    mpc_real.ensure_ssl()
    pd = SPDZ / "Player-Data"
    (pd / "Input-P1-0").write_text(" ".join(mpc_train._raw(W) + mpc_train._raw(theta)) + "\n")
    (pd / "Input-P2-0").write_text("")


# ---------------------------------------------------------------- persistence files (each party's own shares)
def persistence_files():
    return [SPDZ / "Persistence" / f"Transactions-P{i}.data" for i in range(3)]


def clear_persistence():
    for f in persistence_files():
        if f.exists():
            f.unlink()


def backup_state(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in persistence_files():
        shutil.copy2(f, dest / f.name)


def restore_state(src):
    (SPDZ / "Persistence").mkdir(exist_ok=True)
    for f in persistence_files():
        shutil.copy2(Path(src) / f.name, f)


# ---------------------------------------------------------------- running MP-SPDZ with a memory monitor
def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return float("inf")


class MemoryFloor(RuntimeError):
    """The run was killed because the machine's available memory fell below the floor (other workers share it)."""


class _Monitor(threading.Thread):
    """Samples the three party processes (same process group as the started ring.sh): peak resident set, lowest MemAvailable."""

    def __init__(self, pgid, floor_mb, interval=0.5):
        super().__init__(daemon=True)
        self.pgid, self.floor, self.interval = pgid, floor_mb, interval
        self.hwm = {}                                   # pid -> highest VmHWM seen (kB)
        self.rss_sum_max = 0.0                          # highest simultaneous sum of VmRSS of the parties (kB)
        self.min_avail = float("inf")
        self.floor_hit = False
        self._stop_evt = threading.Event()

    def sample(self):
        avail = mem_available_mb()
        self.min_avail = min(self.min_avail, avail)
        total = 0
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/stat") as f:
                    stat = f.read()
                comm = stat[stat.index("(") + 1:stat.rindex(")")]
                rest = stat[stat.rindex(")") + 2:].split()
                if int(rest[2]) != self.pgid or not comm.startswith(PARTY_BIN):
                    continue
                kv = {}
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith(("VmHWM:", "VmRSS:")):
                            kv[line.split(":")[0]] = int(line.split()[1])
                self.hwm[pid] = max(self.hwm.get(pid, 0), kv.get("VmHWM", 0))
                total += kv.get("VmRSS", 0)
            except (OSError, ValueError, IndexError):
                continue
        self.rss_sum_max = max(self.rss_sum_max, total)
        if avail < self.floor:
            self.floor_hit = True
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def run(self):
        while not self._stop_evt.is_set():
            self.sample()
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(5)

    def stats(self):
        per = sorted((v / 1024.0 for v in self.hwm.values()), reverse=True)
        return {"peak_rss_mb_per_party": [round(v, 1) for v in per], "peak_rss_mb_sum": round(sum(per), 1),
                "peak_rss_mb_sum_simultaneous": round(self.rss_sum_max / 1024.0, 1),
                "min_mem_available_mb": round(self.min_avail, 0)}


def run_mpc(name, batch=None, timeout=3600, floor_mb=MEM_FLOOR_MB, tries=3, retry_on=("Binding to socket", "network setup", "timeout")):
    """
    Run `Scripts/ring.sh <name> [-b batch]` (3 parties on this machine) on a free port range, with a memory monitor.
    Returns (text, stats): stats = {"wall_seconds", peak resident memory of the party processes, lowest MemAvailable}.
    A run is retried only when it died at start-up (port taken) or timed out; a memory-floor kill raises MemoryFloor.
    """
    last = ""
    for _ in range(tries):
        env = {**os.environ, "PORT": str(mpc_readout._free_port())}
        cmd = ["bash", "Scripts/ring.sh", name] + (["-b", str(batch)] if batch else [])
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=SPDZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
        mon = _Monitor(p.pid, floor_mb)
        mon.start()
        timed_out = False
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
        finally:
            mon.stop()
            try:
                os.killpg(p.pid, signal.SIGKILL)          # nothing may outlive the run
            except ProcessLookupError:
                pass
        stats = {"wall_seconds": round(time.time() - t0, 1), **mon.stats()}
        if mon.floor_hit:
            raise MemoryFloor(f"'{name}' was killed: MemAvailable fell to {mon.min_avail:.0f} MB (floor {floor_mb} MB)")
        if mpc_real.parse_costs(out) and not timed_out:
            return out, stats
        last = "timeout" if timed_out else out[-600:]
        if not any(s in last for s in retry_on):
            break
        time.sleep(2)
    raise RuntimeError(f"MP-SPDZ run '{name}' failed: {last}")


def cost_diff(a, b):
    return {"rounds": a["rounds"] - b["rounds"], "global_bytes": a["global_bytes"] - b["global_bytes"],
            "party0_bytes": a["party0_bytes"] - b["party0_bytes"]}


# ---------------------------------------------------------------- parsing
def _signed(v):
    return v - 2 ** 64 if v >= 2 ** 63 else v


def parse_winners(text, NI, T, H):
    """'WIN i: c c c ...' lines -> list of NI rows of T winners (-1 = nobody, j = neuron j)."""
    rows = []
    for i in range(NI):
        m = re.search(rf"^WIN {i}:(.*)$", text, re.M)
        if not m:
            raise RuntimeError(f"the secure block printed no winners for image {i}")
        codes = [int(v) for v in m.group(1).split()]
        if len(codes) != T or any(c < 0 or c > H for c in codes):
            raise RuntimeError(f"the secure block printed a malformed winner row for image {i}")
        rows.append([c - 1 for c in codes])
    return rows


def parse_model(text, N, H):
    rows = []
    for i in range(N):
        m = re.search(rf"^W {i}:(.*)$", text, re.M)
        if not m:
            raise RuntimeError("the reveal printed an incomplete W table")
        row = [_signed(int(v)) / SCALE for v in m.group(1).split()]
        if len(row) != H:
            raise RuntimeError("the reveal printed a malformed W row")
        rows.append(row)
    m = re.search(r"^THETA 0:(.*)$", text, re.M)
    th = [_signed(int(v)) / SCALE for v in m.group(1).split()] if m else []
    if len(th) != H:
        raise RuntimeError("the reveal printed no (or a malformed) theta")
    return torch.tensor(rows), torch.tensor(th)


# ---------------------------------------------------------------- the block-wise secure training
def blocks_of(n_images, block_size):
    """[(start, stop), ...] covering range(n_images) in blocks of at most block_size."""
    return [(a, min(a + block_size, n_images)) for a in range(0, n_images, block_size)]


def _args(layer, learn):
    return mpc_train._args(layer, learn)


def train_blocks(layer, learn, get_spikes, n_images, block_size=None, audit=True, rn=False, batch=None, journal=None, progress=print,
                 measure_cost=True, floor_mb=MEM_FLOOR_MB):
    """
    Train n_images on shares, in blocks, and reveal the final model (VALIDATION REVEAL).
    layer: the start state (an untrained LIFLayer with normalised columns; check_preconditions must pass), it is not modified.
    get_spikes(a, b): list of (T, N) 0/1 tensors for images a..b-1 (called block by block: memory stays bounded by the block).
    audit: open the winner of every step once per block (AUDIT; a deployment would not) so mismatches can be counted.
    batch: None = MP-SPDZ's default preprocessing batch, or 1000000 (the second round convention).
    journal: a directory; after every finished block its shares are copied there and a JSON line is written, so that a rerun with the
    same journal resumes at the next block (the model is never opened to do so).
    measure_cost: also run `cbase` (same inputs, no chain) before every block; cost of the block = chain - cbase.
    The caller must hold mpc_real.RUN_LOCK. Returns a dict with "blocks", "winners" (if audit), "model" (W, theta), "init", "reveal", "totals".
    """
    ok, why = mpc_real.available()
    if not ok:
        raise RuntimeError(why)
    first = get_spikes(0, 1)
    T, N = first[0].shape
    H = layer.n_hid
    if N != layer.n_in:
        raise RuntimeError("the spike trains do not match the number of inputs of the layer")
    if float(learn["mu"]) != 1.0:
        raise RuntimeError("the secure program implements the soft bound with mu = 1 only")
    mpc_opt.check_preconditions(layer, learn, T, EXACT_FLAGS)
    if max(float(layer.W.abs().max()), float(layer.w_norm) * 2, float((layer.theta + learn["threshold"]).abs().max())) >= mpc_train.LIMIT:
        raise RuntimeError("values do not fit in the fixed-point format")
    block_size = block_size or n_images
    args = _args(layer, learn)
    bl = blocks_of(n_images, block_size)
    flags = (("aud",) if audit else ()) + (("rn",) if rn else ())
    jdir = Path(journal) if journal else None
    jfile = jdir / "journal.json" if jdir else None
    state = {"init": None, "blocks": [], "winners": [], "config": {"n_images": n_images, "block_size": block_size, "audit": audit, "rn": rn,
                                                                       "batch": batch, "spdz_root": str(SPDZ)}}
    if jfile and jfile.exists():
        old = json.loads(jfile.read_text())
        if old["config"] == state["config"]:
            state = old
            progress(f"resuming: {len(state['blocks'])} of {len(bl)} blocks are already done")
        else:
            raise RuntimeError(f"journal {jfile} belongs to another configuration {old['config']}; use a new directory")
    tag = "default" if not batch else f"b{batch}"

    def save():
        if jfile:
            tmp = jfile.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(jfile)

    # ---- init: party 1 shares the model, every party writes its own shares
    if state["init"] is None:
        write_model(layer.W, layer.theta)
        clear_persistence()
        name = compile_mode("init", 1, T, N, H, args, ())
        progress("init: party 1 shares W and theta, shares written to the persistence files")
        text, st = run_mpc(name, batch, 900, floor_mb)
        state["init"] = {"costs": mpc_real.parse_costs(text), "stats": st}
        if jdir:
            backup_state(jdir / "state_after_block_0")
        save()
    done = len(state["blocks"])
    restore_from = jdir / f"state_after_block_{done}" if jdir else None
    if jdir and restore_from.exists():
        restore_state(restore_from)                    # resume (or undo a block that died half way)
    # ---- the blocks
    for b in range(done, len(bl)):
        a, z = bl[b]
        NI = z - a
        spikes = get_spikes(a, z)
        write_spikes(spikes)
        chain_name = compile_mode("chain", NI, T, N, H, args, flags)
        rec = {"block": b, "images": NI, "first_image": a, "batch": batch}
        if measure_cost:
            base_name = compile_mode("cbase", NI, T, N, H, args, flags)
            progress(f"block {b + 1}/{len(bl)}: reference run (inputs, persistence, audit reveal; no chain)")
            btext, bst = run_mpc(base_name, batch, 1800, floor_mb)
            rec["cbase"] = {"costs": mpc_real.parse_costs(btext), "stats": bst}
        progress(f"block {b + 1}/{len(bl)}: {NI} images on shares ({tag})")
        t0 = time.time()
        try:
            text, st = run_mpc(chain_name, batch, 900 + 8 * NI, floor_mb, tries=1)
        except Exception:
            if jdir:
                restore_state(jdir / f"state_after_block_{b}")      # a half-written block must not be the next block's input
            raise
        if "BLOCKDONE" not in text:
            raise RuntimeError("the secure block did not finish")
        rec["chain"] = {"costs": mpc_real.parse_costs(text), "stats": st}
        if measure_cost:
            rec["cost"] = cost_diff(rec["chain"]["costs"], rec["cbase"]["costs"])
            rec["inputs_and_io_cost"] = rec["cbase"]["costs"]
        rec["wall_seconds"] = round(time.time() - t0, 1)
        if audit:
            state["winners"].extend(parse_winners(text, NI, T, H))
        state["blocks"].append(rec)
        if jdir:
            backup_state(jdir / f"state_after_block_{b + 1}")
            old_dir = jdir / f"state_after_block_{b}"
            if b >= 1 and old_dir.exists():
                shutil.rmtree(old_dir)                # keep block 0 (the initial shares) and the latest one
        save()
        progress(f"block {b + 1}/{len(bl)} done in {rec['wall_seconds']} s; cost {rec.get('cost')}; peak memory {st['peak_rss_mb_sum']} MB")
    # ---- validation reveal
    name = compile_mode("reveal", 1, T, N, H, args, ())
    progress("reveal: the final W and theta are opened (VALIDATION REVEAL)")
    text, st = run_mpc(name, batch, 900, floor_mb)
    W, theta = parse_model(text, N, H)
    state["reveal"] = {"costs": mpc_real.parse_costs(text), "stats": st}
    save()
    blocks = state["blocks"]
    tot = {"images": n_images}
    if measure_cost:
        for key in ("rounds", "global_bytes", "party0_bytes"):
            tot[key] = sum(r["cost"][key] for r in blocks)
        tot["inputs_and_io_bytes"] = sum(r["inputs_and_io_cost"]["global_bytes"] for r in blocks)
        tot["inputs_and_io_rounds"] = sum(r["inputs_and_io_cost"]["rounds"] for r in blocks)
        tot["bytes_per_image"] = tot["global_bytes"] / n_images
        tot["rounds_per_image"] = tot["rounds"] / n_images
    tot["chain_seconds_one_machine"] = round(sum(r["chain"]["costs"]["seconds"] or 0 for r in blocks), 1)
    tot["peak_rss_mb_sum_max_block"] = max(r["chain"]["stats"]["peak_rss_mb_sum"] for r in blocks)
    tot["peak_rss_mb_per_party_max_block"] = max(max(r["chain"]["stats"]["peak_rss_mb_per_party"] or [0]) for r in blocks)
    return {"state": state, "blocks": blocks, "init": state["init"], "reveal": state["reveal"], "winners": state["winners"] if audit else None,
            "model": {"W": W, "theta": theta}, "totals": tot, "T": T, "n_in": N, "H": H, "flags": list(flags), "batch": batch}


# ================================================================ plaintext helpers
def dashboard_images(cfg, splits, n):
    """
    The first n images of the dashboard's STDP epoch, with its exact order and encoding (experiments/plaintext/pipeline.stdp_train):
    order = randperm(num_train, Generator(seed)), image k encoded with torch.manual_seed(seed * 100003 + k). Returns
    (get_spikes(a, b), labels, indices). With n = num_train this is the whole dashboard epoch of that seed.
    """
    from encoding import rate_encode
    X, y = splits["train"]
    seed, T = cfg["seed"], cfg["simulation"]["num_steps"]
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).tolist()[:n]

    def get_spikes(a, b):
        out = []
        for k in range(a, b):
            torch.manual_seed(seed * 100003 + k)
            out.append(rate_encode(X[order[k]], T))
        return out
    return get_spikes, [int(y[i]) for i in order], order


def plain_stdp(layer, learn, spike_list, progress=None):
    """The repository's STDPTrainer applied image by image on a COPY of the layer (the layer passed in is not modified)."""
    from lif_model import LIFLayer
    from stdp import STDPTrainer
    L = LIFLayer.__new__(LIFLayer)
    L.__dict__.update(layer.__dict__)
    L.W, L.theta = layer.W.clone(), layer.theta.clone()
    trainer = STDPTrainer(L, learn)
    for k, s in enumerate(spike_list):
        trainer.train_sample(s)
        if progress and (k + 1) % 500 == 0:
            progress(f"plaintext STDP {k + 1}/{len(spike_list)}")
    return L


def layer_with(base, W, theta):
    """A copy of the hidden layer `base` carrying the weights and thresholds W, theta."""
    from lif_model import LIFLayer
    L = LIFLayer.__new__(LIFLayer)
    L.__dict__.update(base.__dict__)
    L.W, L.theta = W.clone().float(), theta.clone().float()
    return L


def follow_and_compare(layer, learn, spike_list, secure_winners):
    """
    Float plaintext chain that FOLLOWS the secure winners (so both have the same history) and records, for every step, which
    neuron it would have chosen itself. Counts the steps where the plaintext decision differs from the secure one (a real flip,
    independent of earlier ones), and the decision gap at those steps. Same arithmetic as mpc_train.plain_chain (float32).
    """
    W, theta = layer.W.clone(), layer.theta.clone()
    n_in, H = W.shape
    flips = []
    n_steps = 0
    for k, spikes in enumerate(spike_list):
        u, trace = torch.zeros(H), torch.zeros(n_in)
        for t in range(spikes.shape[0]):
            s_in = spikes[t]
            trace = learn["trace_decay"] * trace + s_in
            u = layer.beta * u + s_in @ W
            thr = learn["threshold"] + theta
            m = u - thr
            fired = m >= 0
            own = int(torch.where(fired, m, torch.full_like(m, -1e9)).argmax()) if fired.any() else -1
            j = int(secure_winners[k][t])
            n_steps += 1
            if own != j:
                top = torch.topk(m, 2).values
                gap = abs(float(top[0])) if float(top[0]) < 0 else float(top[0] - top[1])
                flips.append({"image": k, "step": t, "plain": own, "secure": j, "plain_gap": gap})
            if j >= 0:
                col = W[:, j].clone()
                dw = learn["lr"] * (trace - learn["x_target"]) * (learn["w_max"] - col) ** learn["mu"]
                W[:, j] = (col + dw).clamp(0.0, learn["w_max"])
                theta[j] += learn["theta_plus"]
                u = torch.zeros_like(u)
        W = W * (layer.w_norm / W.sum(0, keepdim=True).clamp_min(1e-8))
    return {"steps": n_steps, "decision_disagreements": len(flips), "flips": flips[:50]}


def audit_winners(layer, learn, spike_list, secure_winners):
    """
    Free-running plaintext chain vs the secure winners (the first mismatch makes the histories diverge, later mismatches are
    consequences), and the `follow` comparison (every mismatch is an independent decision difference).
    """
    plain = mpc_train.plain_chain(layer, learn, spike_list)
    T = len(secure_winners[0])
    bad = [(k, t) for k in range(len(secure_winners)) for t in range(T) if plain["winners"][k][t] != secure_winners[k][t]]
    follow = follow_and_compare(layer, learn, spike_list, secure_winners)
    return {"images": len(secure_winners), "steps": len(secure_winners) * T,
            "winning_steps_plain": sum(1 for r in plain["winners"] for x in r if x >= 0),
            "winning_steps_secure": sum(1 for r in secure_winners for x in r if x >= 0),
            "free_running_mismatches": len(bad), "first_free_mismatch": list(bad[0]) if bad else None,
            "images_with_a_mismatch": len({k for k, _ in bad}),
            "decision_disagreements_following_secure": follow["decision_disagreements"],
            "disagreements_detail": follow["flips"],
            "smallest_decision_gap_plain": min(plain["risks"]), "plain": plain}


# ---------------------------------------------------------------- hidden counts, readout, metrics
FEATURE_SEEDS = mpc_readout.FEATURE_SEEDS


def hidden_counts(layer, X, base_seed, T, threshold, chunk=500):
    """Integer hidden spike counts (n, H) of the images X with the dashboard's encoding seeds (base_seed + start index)."""
    from encoding import rate_encode
    out = []
    for i in range(0, len(X), chunk):
        torch.manual_seed(base_seed + i)
        spikes = torch.stack([rate_encode(x, T) for x in X[i:i + chunk]], dim=1)
        out.append(layer.spike_counts(spikes, threshold=threshold).to(torch.int64))
    return torch.cat(out)


def all_counts(layer, splits, cfg):
    T, thr = cfg["simulation"]["num_steps"], cfg["learning"]["threshold"]
    return {name: (hidden_counts(layer, splits[name][0], FEATURE_SEEDS[name], T, thr), splits[name][1]) for name in FEATURE_SEEDS}


def adam_readout(counts, cfg):
    """The repository's readout (LinearReadout, full-batch Adam) on counts / T. Returns (readout, history)."""
    from readout import LinearReadout
    T = cfg["simulation"]["num_steps"]
    (ctr, ytr), (cva, yva) = counts["train"], counts["val"]
    H, n_out, r = cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"], cfg["readout"]
    ro = LinearReadout(H, n_out)
    hist = ro.fit(ctr.float() / T, ytr, cva.float() / T, yva, r["epochs"], r["lr"], r["record_every"])
    return ro, hist


def metrics_of(y, pred, n_out=10):
    from readout import classification_metrics
    m = classification_metrics(y, pred, n_out)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "per_class_recall": m["per_class"], "confusion": m["confusion"]}


def evaluate_layer(layer, splits, cfg, counts=None):
    """Hidden counts + plaintext Adam readout + test metrics. Returns (summary, predictions on the test set, counts)."""
    counts = counts or all_counts(layer, splits, cfg)
    T = cfg["simulation"]["num_steps"]
    ro, hist = adam_readout(counts, cfg)
    cte, yte = counts["test"]
    pred = ro.predict(cte.float() / T)
    m = metrics_of(yte, pred)
    m.update({"train_accuracy": hist[-1]["train_acc"], "val_accuracy": hist[-1]["val_acc"],
              "hidden_spikes_per_test_image": float(cte.sum()) / len(cte), "neurons_ever_fired_test": int((cte.sum(0) > 0).sum()),
              "theta_mean": float(layer.theta.mean()), "theta_max": float(layer.theta.max()),
              "W_max": float(layer.W.max()), "W_min": float(layer.W.min())})
    return m, pred, counts


def secure_readout_eval(counts, algo="mse", B=50, lr=0.01, epochs=5, batch=None, seed=0, progress=print, floor_mb=MEM_FLOOR_MB, opened=True):
    """
    The secure squared-error readout of worker C2 (mpc/secure_readout.mpc) trained on shares from `counts` (the hidden spike counts
    of the revealed layer): cost = run - base, validation reveal of the final readout weights, test accuracy / macro-F1 of the secure
    weights, of the emulation of the same integer arithmetic and of the float reference. The caller must hold mpc_real.RUN_LOCK.
    """
    R = mpc_readout
    (Xtr, ytr), (Xte, yte) = counts["train"], counts["test"]
    H = Xtr.shape[1]
    C = 10
    order = R.make_order(len(Xtr), B, epochs, seed)
    S = len(order)
    zeros = torch.zeros(C, H + 1, dtype=torch.int64)
    stats = []
    original = R.run_mpc
    old_batch = R.PREPROC_BATCH

    def monitored(name, timeout=120, tries=3):
        text, st = run_mpc(name, batch, timeout, floor_mb, tries=tries)
        stats.append({"program": name, **st})
        return text
    R.run_mpc = monitored
    try:
        t0 = time.time()
        r = R.run_training(algo, H, C, B, S, lr, Xtr, ytr, order, zeros, opened=opened, cost=True, seed=seed, timeout=600 + 3 * S)
    finally:
        R.run_mpc = original
        R.PREPROC_BATCH = old_batch
    out = {"algo": algo, "B": B, "lr": lr, "epochs": epochs, "steps": S, "batch": batch, "wall_seconds_total": round(time.time() - t0, 1),
           "cost": r["cost"], "inputs_cost": r["inputs_cost"], "full_cost": r.get("full_cost"), "check": r.get("check"),
           "memory": stats, "peak_rss_mb_sum": max(s["peak_rss_mb_sum"] for s in stats),
           "peak_rss_mb_per_party": max(max(s["peak_rss_mb_per_party"] or [0]) for s in stats)}
    W = r.pop("weights", None)
    if W is not None:
        out["secure"] = _readout_metrics(W, Xte, yte)
        emu = R.train(algo, Xtr, ytr, order, lr, arith="fx", seed=seed)
        out["emulated"] = _readout_metrics(emu, Xte, yte)
        flt = R.train(algo, Xtr, ytr, order, lr, arith="float")
        out["float"] = _readout_metrics(flt, Xte, yte)
        out["val_accuracy_secure"] = R.evaluate(W, *counts["val"])
        out["train_accuracy_secure"] = R.evaluate(W, Xtr, ytr)
        out["weights_raw"] = W.tolist()
    return out


def _readout_metrics(Wt, Xte, yte):
    R = mpc_readout
    Wd = Wt.double() / (R.SCALE if Wt.dtype == torch.int64 else 1)
    pred = (R.augment(Xte).double() @ Wd.T).argmax(1)
    m = metrics_of(yte, pred)
    m["pred"] = pred.tolist()
    return m
