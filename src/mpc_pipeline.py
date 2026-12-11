"""
Secure SNN pipeline after STDP (mpc/secure_pipeline.mpc): hidden spike counts, readout training and test predictions, all on
secret shares. The hidden layer (W, theta) is NOT opened: it is read as shares from the persistence files that the secure STDP
chain (src/mpc_e2e.py, mpc/secure_e2e.mpc) left behind. Only the predicted class of every test image is opened, except in the
`full` mode, which also opens the counts and the readout weights to compare them with plaintext (VALIDATION ONLY).

Roles: party 0 = data owner (spike trains and training labels), party 1 = model owner (only for `init`), party 2 = no input.
Candidate protocol, not a final claim: replicated-ring-party.x, 3 parties, honest majority, semi-honest, 64-bit ring, 16 fractional
bits. All parties run on one machine: rounds and bytes are meaningful, seconds are not a network time.

The plaintext reference uses the repository's own code: LIFLayer.spike_counts (the winner-take-all forward pass of the dashboard)
and mpc_readout.train (the integer arithmetic of the secure squared-error readout, emulated).
"""

import hashlib
import json

import numpy as np
import torch

import mpc_e2e
import mpc_readout
import mpc_real

SPDZ = mpc_real.SPDZ
PROGRAM = mpc_real.ROOT / "mpc" / "secure_pipeline.mpc"
C = 10
SCALE = 2 ** 16
MODES = ("init", "base", "feat", "ro", "run", "full")


# ---------------------------------------------------------------- compile
def order_file(order):
    """The public batch order of the readout as JSON next to the inputs. Returns (path, short hash used in the schedule name)."""
    rows = [[int(i) for i in r] for r in order]
    text = json.dumps(rows)
    h = hashlib.sha1(text.encode()).hexdigest()[:10]
    path = SPDZ / "Player-Data" / f"pipeline-order-{h}.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path, h


def schedule_name(mode, ntr, nte, T, N, H, beta, thr, B, lr, order_hash, flags=()):
    return "secure_pipeline-" + "-".join(str(p) for p in [mode, ntr, nte, T, N, H, beta, thr, B, lr, order_hash, *sorted(flags)])


def compile_mode(mode, ntr, nte, T, N, H, beta, thr, B, lr, order, flags=()):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    for f in flags:
        if f != "rn":
            raise ValueError(f"unknown flag {f}")
    path, h = order_file(order)
    name = schedule_name(mode, ntr, nte, T, N, H, beta, thr, B, lr, h, flags)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    # an empty schedule is what an interrupted compile leaves behind: compile again
    if sch.exists() and sch.stat().st_size > 0 and sch.stat().st_mtime >= PROGRAM.stat().st_mtime:
        return name
    cmd = ["python3", "compile.py", "-M", "-R", "64", str(PROGRAM), mode, str(ntr), str(nte), str(T), str(N), str(H),
           str(beta), str(thr), str(B), str(lr), h, *sorted(flags)]
    code, out = mpc_real.sh(cmd, 7200)
    if code != 0 or not sch.exists() or sch.stat().st_size == 0:
        raise RuntimeError("MP-SPDZ compile failed: " + out[-1500:])
    return name


# ---------------------------------------------------------------- inputs
def _bits(spike_list):
    arr = torch.cat([s.reshape(-1) for s in spike_list]) if spike_list else torch.zeros(0)
    if not bool(((arr == 0) | (arr == 1)).all()):
        raise RuntimeError("spikes must be exactly 0 or 1")
    return arr.to(torch.uint8).numpy()


def write_inputs(train_spikes, train_labels, test_spikes):
    """Party 0's file: training spikes (NTR*T x N bits), training labels one-hot (NTR x C), test spikes (NTE*T x N bits)."""
    mpc_real.ensure_ssl()
    a, b = _bits(train_spikes), _bits(test_spikes)
    y = torch.nn.functional.one_hot(torch.as_tensor(train_labels), C).to(torch.uint8).reshape(-1).numpy()
    vals = np.concatenate([a, y, b])
    buf = np.full(2 * vals.size, 32, dtype=np.uint8)
    buf[0::2] = vals + 48
    buf[-1] = 10
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_bytes(buf.tobytes())
    for p in (1, 2):
        f = pd / f"Input-P{p}-0"
        if not f.exists():
            f.write_text("")


# ---------------------------------------------------------------- parsing
def _signed(v):
    return v - 2 ** 64 if v >= 2 ** 63 else v


def parse_table(text, tag, rows, cols):
    """Lines '<tag> i: v v v' -> int64 tensor (rows x cols), values read as signed 64-bit integers."""
    out = {}
    for line in text.splitlines():
        if line.startswith(tag + " ") and ":" in line:
            head, rest = line.split(":", 1)
            try:
                i = int(head[len(tag) + 1:])
            except ValueError:
                continue
            out[i] = [_signed(int(v)) for v in rest.split()]
    if sorted(out) != list(range(rows)) or any(len(r) != cols for r in out.values()):
        raise RuntimeError(f"the secure run printed an incomplete or malformed {tag} table")
    return torch.tensor([out[i] for i in range(rows)], dtype=torch.int64)


# ---------------------------------------------------------------- plaintext reference
def plain_counts(layer, spike_list, threshold):
    """Hidden spike counts with the repository's batched winner-take-all forward pass (LIFLayer.spike_counts), as int64."""
    if not spike_list:
        return torch.zeros(0, layer.n_hid, dtype=torch.int64)
    return layer.spike_counts(torch.stack(spike_list, dim=1), threshold=threshold).round().to(torch.int64)


def predict_raw(Wt, counts):
    """argmax of the exact integer scores (first maximum on ties, as the secure tournament)."""
    return (mpc_readout.augment(counts) @ Wt.T).argmax(1)


def plain_readout(counts, labels, order, lr, mode="stochastic", seed=0):
    """The secure squared-error readout emulated on plaintext integers (mpc_readout.train, arith 'fx'). Returns raw int64 weights."""
    return mpc_readout.train("mse", counts, torch.as_tensor(labels), torch.as_tensor(order), lr, arith="fx", mode=mode, seed=seed)


# ---------------------------------------------------------------- one secure run
def run(mode, ntr, nte, T, N, H, beta, thr, B, lr, order, flags=(), batch=None, timeout=7200):
    """Compile (if needed) and run one mode on the inputs already written. Returns (text, costs, stats)."""
    name = compile_mode(mode, ntr, nte, T, N, H, beta, thr, B, lr, order, flags)
    text, stats = mpc_e2e.run_mpc(name, batch=batch, timeout=timeout)
    if "PIPEDONE" not in text and "INITDONE" not in text:
        raise RuntimeError(f"secure run '{mode}' did not finish: " + text[-800:])
    return text, mpc_real.parse_costs(text), stats


def init_model(W, theta, T, N, H, beta, thr, B, lr, order):
    """Tests only: party 1 shares W and theta and every party stores its shares in its persistence file."""
    mpc_e2e.write_model(W, theta)
    run("init", 1, 1, T, N, H, beta, thr, B, lr, order)


# ================================================================ full size: mpc/secure_pipeline_blocks.mpc
# The same computation split into blocks of images; between blocks the counts and the readout stay as shares in the persistence files.
PROGRAM_BLOCKS = mpc_real.ROOT / "mpc" / "secure_pipeline_blocks.mpc"
BLOCK_MODES = ("init", "fbase", "fblock", "train", "pblock", "wreveal")


def sequential_order(ntot, B, epochs):
    """The readout's batch order of mpc/secure_pipeline_blocks.mpc: consecutive batches, the same ones in every epoch."""
    nb = ntot // B
    return [[(s % nb) * B + k for k in range(B)] for s in range(epochs * nb)]


def compile_block(mode, ni, off, ntot, T, N, H, beta, thr, B, lr, epochs, flags=()):
    if mode not in BLOCK_MODES:
        raise ValueError(f"unknown mode {mode}")
    for f in flags:
        if f not in ("val", "rn"):
            raise ValueError(f"unknown flag {f}")
    args = [mode, ni, off, ntot, T, N, H, beta, thr, B, lr, epochs, *sorted(flags)]
    name = "secure_pipeline_blocks-" + "-".join(str(a) for a in args)
    sch = SPDZ / "Programs" / "Schedules" / f"{name}.sch"
    if sch.exists() and sch.stat().st_size > 0 and sch.stat().st_mtime >= PROGRAM_BLOCKS.stat().st_mtime:
        return name
    code, out = mpc_real.sh(["python3", "compile.py", "-M", "-R", "64", str(PROGRAM_BLOCKS), *[str(a) for a in args]], 7200)
    if code != 0 or not sch.exists() or sch.stat().st_size == 0:
        raise RuntimeError("MP-SPDZ compile failed: " + out[-1500:])
    return name


def write_party0(values):
    """Party 0's input file from a flat sequence of small non-negative integers (bits, one-hot labels)."""
    mpc_real.ensure_ssl()
    vals = np.asarray(values, dtype=np.uint8)
    buf = np.full(2 * max(vals.size, 1), 32, dtype=np.uint8)
    buf[0::2][: vals.size] = vals + 48
    buf[-1] = 10
    pd = SPDZ / "Player-Data"
    (pd / "Input-P0-0").write_bytes(buf.tobytes())
    for p in (1, 2):
        f = pd / f"Input-P{p}-0"
        if not f.exists():
            f.write_text("")


def write_block_spikes(spike_list):
    write_party0(_bits(spike_list))


def write_labels(labels):
    write_party0(torch.nn.functional.one_hot(torch.as_tensor(labels), C).to(torch.uint8).reshape(-1).numpy())


def run_block(mode, ni, off, ntot, T, N, H, beta, thr, B, lr, epochs, flags=(), batch=None, timeout=7200):
    """Compile (if needed) and run one block mode on the inputs already written. Returns (text, costs, stats)."""
    name = compile_block(mode, ni, off, ntot, T, N, H, beta, thr, B, lr, epochs, flags)
    text, stats = mpc_e2e.run_mpc(name, batch=batch, timeout=timeout)
    if "PIPEDONE" not in text:
        raise RuntimeError(f"secure run '{mode}' did not finish: " + text[-800:])
    return text, mpc_real.parse_costs(text), stats


def init_model_blocks(W, theta, T, N, H, beta, thr, B, lr, epochs, ntot):
    """Tests only: W and theta into the persistence files, in the layout of mpc/secure_pipeline_blocks.mpc."""
    mpc_e2e.write_model(W, theta)
    run_block("init", 1, 0, ntot, T, N, H, beta, thr, B, lr, epochs)
