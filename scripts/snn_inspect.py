"""
Terminal inspector for the SNN pipeline. Read only: it never writes to results/.

    python scripts/snn_inspect.py --who                    # what is trained, what is not (with real numbers)
    python scripts/snn_inspect.py --index 5224             # TEST: one test image through the whole pipeline
    python scripts/snn_inspect.py --index 5224 --neuron 8  # ... and follow one hidden neuron step by step
    python scripts/snn_inspect.py --train-demo             # TRAIN: STDP learning on ONE train image (on a copy)
    python scripts/snn_inspect.py --all                    # the whole test set, same seeds as the dashboard

Every step calls the project's own code (encoding.py, lif_model.py, stdp.py, readout.py).
The checkpoints are the ones the dashboard saved: results/stdp/model.pt and results/readout/model.pt.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from config_loader import load_config  # noqa: E402
from data import load_mnist, make_splits  # noqa: E402
from encoding import rate_encode  # noqa: E402
from lif_model import LIFLayer  # noqa: E402
from readout import LinearReadout, classification_metrics  # noqa: E402
from stdp import STDPTrainer  # noqa: E402

SHADES = " .:-=+*#%@"
CFG = load_config()
T = CFG["simulation"]["num_steps"]
N_IN, N_HID, N_OUT = (CFG["architecture"][k] for k in ("num_inputs", "num_hidden", "num_outputs"))
THR = CFG["learning"]["threshold"]            # the base threshold used by STDP training and by inference


def head(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def tile(values, scale=None, signed=False):
    """28 x 28 ASCII picture of 784 numbers."""
    v = list(values)
    if signed:
        m = max(max(abs(a) for a in v), 1e-12)
        sym = lambda a: " " if abs(a) < 0.1 * m else (("+" if a > 0 else "-") if abs(a) < 0.5 * m else ("#" if a > 0 else "="))
    else:
        m = scale if scale else max(max(v), 1e-12)
        sym = lambda a: SHADES[min(9, int(a / m * 9.99))]
    for r in range(28):
        print("  " + "".join(sym(v[r * 28 + c]) * 2 for c in range(28)))


def load_layers():
    s, r = ROOT / "results" / "stdp" / "model.pt", ROOT / "results" / "readout" / "model.pt"
    if not s.exists():
        sys.exit("No STDP checkpoint. Train it first (dashboard, Phase 3).")
    layer = LIFLayer(N_IN, N_HID, CFG["neuron"], CFG["seed"])
    initial_W = layer.W.clone()                       # the random start, same seed as the dashboard
    ck = torch.load(s)
    layer.W, layer.theta = ck["W"], ck["theta"]
    readout = None
    if r.exists():
        rk = torch.load(r)
        readout = LinearReadout(N_HID, N_OUT)
        readout.W, readout.b = rk["W"], rk["b"]
    return layer, initial_W, readout


# --------------------------------------------------------------------------- who is trained
def show_who():
    layer, W0, readout = load_layers()
    head("WHO IS TRAINED AND WHO IS NOT")
    dW = (layer.W - W0).abs()
    rows = [
        ("piece", "learned?", "how", "numbers from the saved checkpoint"),
        ("pixels / 255", "no", "fixed formula", "values in [0, 1]"),
        ("rate encoder", "no", "spike if rand < pixel", f"new random draw each time, T = {T}"),
        ("W (784 x 100)", "YES", "STDP, no labels", f"mean |change| {dW.mean():.4f}, {int((layer.W == 0).sum()):,} weights are exactly 0"),
        ("theta (100)", "YES", f"+{CFG['learning']['theta_plus']} per win (STDP)", f"0 at start; now min {layer.theta.min():.1f}, mean {layer.theta.mean():.1f}, max {layer.theta.max():.1f}"),
        (f"beta {CFG['neuron']['beta']}, threshold {THR}", "no", "config constants", "same for every neuron"),
        ("winner-take-all", "no", "a rule, no parameters", "at most one winner per timestep"),
        ("readout R (100x10), b", "YES", "Adam + cross-entropy", ("trained, |R| mean %.3f" % readout.W.abs().mean()) if readout else "NOT TRAINED YET"),
        ("", "", "(USES THE LABELS)", ""),
        ("argmax", "no", "a rule", "largest of the 10 scores"),
    ]
    print()
    for a, b, c, d in rows:
        print(f"  {a:<23} {b:<9} {c:<24} {d}")
    print(f"""
  Two separate trainings, in this order:
    1) STDP   : 5,000 train images, labels NEVER used, changes W and theta.
    2) Readout: the STDP layer is FROZEN, labels used, changes only R and b.
  Testing changes nothing: it only reads W, theta, R and b.
""")
    print(f"  W column sums (each neuron's incoming weights): min {layer.W.sum(0).min():.2f}  max {layer.W.sum(0).max():.2f}"
          f"   (target w_norm = {CFG['neuron']['w_norm']})")


# --------------------------------------------------------------------------- one test image
def inspect_one(index, resample, neuron):
    layer, W0, readout = load_layers()
    X, y = load_mnist(train=False)
    x, label = X[index], int(y[index])

    head(f"STEP 1. Image #{index} (test set), true digit {label}: 784 numbers = 28 x 28 pixels")
    tile(x.tolist(), scale=1.0)
    print(f"\n  non-zero pixels {int((x > 0).sum())}, mean brightness {x.mean():.3f}")

    head(f"STEP 2. Rate encoding: each pixel -> {T} coin flips; spike if rand < brightness")
    torch.manual_seed(index * 1000 + resample)       # the dashboard's seed rule: same image + same --resample = same spikes
    spikes = rate_encode(x, T)                        # (T, 784)
    per_pixel = spikes.sum(0)
    print(f"  spike train shape {tuple(spikes.shape)}  (time x pixels), total {int(spikes.sum()):,} input spikes (resample #{resample})")
    print("  spike count per pixel (0..25), picture:")
    tile(per_pixel.tolist(), scale=float(T))
    print("\n  input spikes at each timestep:  " + " ".join(f"{int(v)}" for v in spikes.sum(1)))
    bright = (x > 0.9).nonzero().flatten()
    if len(bright):
        sample = bright[:5].tolist()
        print("  a few bright pixels (brightness ~1 -> they fire at almost every step): " +
              ", ".join(f"#{i}: {int(per_pixel[i])}/{T}" for i in sample))

    head("STEP 3. Weights W (784 x 100): random start vs after STDP, for one hidden neuron")
    # choose the neuron to follow after running the LIF below, so run it first
    thr = THR + layer.theta
    u = torch.zeros(N_HID)
    rows, win_t = [], []
    traj = {}
    for t in range(T):
        u_pre, s, cur, thr_now = layer.step(u, spikes[t], layer.beta, THR, wta=True)
        fired = u_pre >= thr_now
        win = int(s.argmax()) if s.any() else None
        rows.append((t, int(spikes[t].sum()), int(fired.sum()), win, u_pre, thr_now, cur))
        u = torch.zeros_like(u_pre) if s.any() else u_pre
        if win is not None:
            win_t.append(win)
    counts = torch.zeros(N_HID)
    for j in win_t:
        counts[j] += 1
    if neuron is None:
        neuron = int(counts.argmax()) if counts.sum() > 0 else 0
    j = neuron
    print(f"  following hidden neuron {j}.   LEFT: its 784 weights at the random start.   RIGHT: after STDP (5,000 images). Same shading scale.\n")
    a, b = W0[:, j].tolist(), layer.W[:, j].tolist()
    m = max(max(a), max(b))
    from io import StringIO
    import contextlib
    bufs = []
    for vals in (a, b):
        buf = StringIO()
        with contextlib.redirect_stdout(buf):
            tile(vals, scale=m)
        bufs.append(buf.getvalue().splitlines())
    for l, r in zip(*bufs):
        print(l[:60].ljust(60) + "  |  " + r[2:62])
    print(f"\n  random start: column sum {W0[:, j].sum():.1f}, max {W0[:, j].max():.3f}      after STDP: sum {layer.W[:, j].sum():.1f}, max {layer.W[:, j].max():.3f}, "
          f"{int((layer.W[:, j] == 0).sum())} weights exactly 0")
    print(f"  theta[{j}] = {float(layer.theta[j]):.1f}   ->  this neuron needs u >= {THR} + {float(layer.theta[j]):.1f} = {THR + float(layer.theta[j]):.1f} to be a candidate")

    head("STEP 4. LIF + winner-take-all, timestep by timestep (trained W and theta, nothing is learned now)")
    print("  each step:  I = spikes_in @ W   ->   u = 0.9*u + I   ->   candidates are neurons with u >= 15 + theta")
    print("              -> WTA keeps the ONE candidate with the largest u - threshold   -> if there is a winner, ALL membranes reset to 0\n")
    print(f"  {'t':>2} {'in spikes':>9} {'candidates':>10} {'winner':>7} {'u_win':>8} {'thr_win':>8} {'margin':>7}   neuron {j}: {'I':>7} {'u':>8} {'thr':>7}")
    for t, nin, ncand, win, u_pre, thr_now, cur in rows:
        if win is None:
            w_txt = f"{'-':>7} {'':>8} {'':>8} {'':>7}"
        else:
            w_txt = f"{win:>7} {float(u_pre[win]):>8.1f} {float(thr_now[win]):>8.1f} {float(u_pre[win] - thr_now[win]):>7.1f}"
        flag = "  <== WIN, reset all" if win is not None else ""
        print(f"  {t:>2} {nin:>9} {ncand:>10} {w_txt}   {'':>6} {float(cur[j]):>7.1f} {float(u_pre[j]):>8.1f} {float(thr_now[j]):>7.1f}{flag}")
    nwin = len(win_t)
    print(f"\n  hidden spikes in total: {nwin} (the {T} steps gave {nwin} winners; the other steps nobody reached the threshold)")

    # the project's own run() and spike_counts() must agree with the table above
    ref = layer.run(spikes, threshold=THR, wta=True)["spikes"].sum(0)
    ref2 = layer.spike_counts(spikes[:, None, :], threshold=THR)[0]
    print(f"  check: layer.run() and layer.spike_counts() give the same counts as this table: {bool((ref == counts).all() and (ref2 == counts).all())}")

    head("STEP 5. Features: hidden spike counts / T  (this is what the readout sees, not the raw spikes)")
    feats = counts / T
    fired = (counts > 0).nonzero().flatten().tolist()
    print(f"  {len(fired)} of {N_HID} neurons spiked: " + ", ".join(f"neuron {k} x{int(counts[k])}" for k in fired))
    print("  feature vector (10 x 10 grid, unit 10*r+c):")
    for r in range(10):
        print("   " + "".join(f"{float(feats[r * 10 + c]):>6.2f}" for c in range(10)))

    head("STEP 6. Readout (labels were used to train R, here it is only applied): scores = features @ R + b")
    if readout is None:
        print("  The readout is not trained yet (dashboard Phase 4, Train readout).")
        return
    with torch.no_grad():
        scores = readout.scores(feats[None])[0]
    print(f"  R shape {tuple(readout.W.shape)}, b shape {tuple(readout.b.shape)}\n")
    print(f"  {'digit':>5} {'score':>8} {'bias':>7}   contributions of the neurons that spiked (feature * R[neuron, digit])")
    for k in range(N_OUT):
        parts = "  ".join(f"n{q}:{float(feats[q]) * float(readout.W[q, k]):+.2f}" for q in fired)
        print(f"  {k:>5} {float(scores[k]):>8.3f} {float(readout.b[k]):>+7.3f}   {parts}")
    probs = torch.softmax(scores, 0)
    pred = int(scores.argmax())
    print("\n  softmax is for display only; the prediction is argmax(scores):")
    for k in range(N_OUT):
        mark = "  <-- predicted" if k == pred else ("  <-- true digit" if k == label else "")
        print(f"  {k}  {float(probs[k]) * 100:6.2f}%  {'#' * int(round(40 * float(probs[k])))}{mark}")
    print(f"\n  predicted {pred}, true {label}  ->  {'CORRECT' if pred == label else 'WRONG'}")
    print(f"  check: LinearReadout.predict gives {int(readout.predict(feats[None])[0])}")
    if len(fired) <= 3:
        print(f"\n  note: only {len(fired)} neuron(s) spiked, so the whole decision rests on {len(fired)} number(s). "
              "Try --resample 1, 2, 3 to see how much a new random spike train changes it.")


# --------------------------------------------------------------------------- one TRAIN image (STDP)
def train_demo(train_image, start):
    layer, W0, _ = load_layers()
    if start == "initial":
        layer.W, layer.theta = W0.clone(), torch.zeros(N_HID)
    learn = CFG["learning"]
    X = make_splits(CFG)["train"][0]
    x = X[train_image]
    head(f"STDP ON ONE TRAIN IMAGE (#{train_image} of the 5,000), starting from the {start} layer. Works on a copy, nothing is saved.")
    print("  The label is not used anywhere in this step.\n")
    tile(x.tolist(), scale=1.0)
    torch.manual_seed(CFG["seed"] * 100003 + 0)
    spikes = rate_encode(x, T)

    ref = LIFLayer(N_IN, N_HID, CFG["neuron"], CFG["seed"])
    ref.W, ref.theta = layer.W.clone(), layer.theta.clone()
    STDPTrainer(ref, learn).train_sample(spikes)          # the project's trainer, for the check at the end

    W_before, th_before = layer.W.clone(), layer.theta.clone()
    u, trace = torch.zeros(N_HID), torch.zeros(N_IN)
    print(f"\n  per timestep:  trace = {learn['trace_decay']}*trace + spikes_in   (a pixel's trace says how recently it fired)")
    print(f"  on a win:      W[:,j] += lr*(trace - {learn['x_target']}) * (w_max - W[:,j]), clamped to [0, {learn['w_max']}];  theta[j] += {learn['theta_plus']};  all membranes reset\n")
    print(f"  {'t':>2} {'in':>5} {'winner':>7} {'pixels trace>x_target':>22} {'weights up':>11} {'down':>6} {'mean change':>12} {'theta':>14}")
    first = None
    for t in range(T):
        s_in = spikes[t]
        trace = learn["trace_decay"] * trace + s_in
        u, s, _, _ = layer.step(u, s_in, layer.beta, THR, wta=True)
        if not s.any():
            print(f"  {t:>2} {int(s_in.sum()):>5} {'-':>7}")
            continue
        j = int(s.argmax())
        col = layer.W[:, j].clone()
        dw = learn["lr"] * (trace - learn["x_target"]) * (learn["w_max"] - col) ** learn["mu"]
        new = (col + dw).clamp(0.0, learn["w_max"])
        layer.W[:, j] = new
        th_old = float(layer.theta[j])
        layer.theta[j] += learn["theta_plus"]
        u = torch.zeros_like(u)
        ch = new - col
        if first is None:
            first = j
        print(f"  {t:>2} {int(s_in.sum()):>5} {j:>7} {int((trace > learn['x_target']).sum()):>22} {int((ch > 0).sum()):>11} {int((ch < 0).sum()):>6} "
              f"{float(ch.mean()):>+12.5f} {th_old:>6.1f}->{float(layer.theta[j]):<6.1f}   <== neuron {j} learns, all membranes reset")
    sums_before = layer.W.sum(0).clone()
    layer.W *= layer.w_norm / layer.W.sum(0, keepdim=True).clamp_min(1e-8)
    changed = ((layer.W - W_before).abs().amax(0) > 1e-7).nonzero().flatten().tolist()
    print(f"\n  after the {T} steps, every column is rescaled to sum {layer.w_norm}.")
    for j in changed[:8]:
        print(f"   neuron {j}: column sum before rescale {float(sums_before[j]):.2f} -> {float(layer.W[:, j].sum()):.2f}")
    print(f"  neurons whose weights changed at all: {len(changed)}  {changed}")
    others = [k for k in range(N_HID) if k not in changed]
    drift = float((layer.W[:, others] - W_before[:, others]).abs().max()) if others else 0.0
    print(f"  the other {len(others)} neurons did not learn: largest weight difference {drift:.1e} (only float rounding of the rescale)")
    print(f"  theta changed only for: {(layer.theta != th_before).nonzero().flatten().tolist()}")
    if first is not None:
        print(f"\n  weight change of neuron {first} (picture; '#','+' = grew, '=','-' = shrank, blank = ~0):")
        tile((layer.W[:, first] - W_before[:, first]).tolist(), signed=True)
        print(f"\n  neuron {first}, mean weight change on pixels where THIS image has ink: {float((layer.W[:, first] - W_before[:, first])[x > 0.5].mean()):+.5f}   "
              f"on blank pixels: {float((layer.W[:, first] - W_before[:, first])[x == 0].mean()):+.5f}")
    same = bool(torch.allclose(layer.W, ref.W, atol=1e-6) and torch.allclose(layer.theta, ref.theta))
    print(f"\n  check: this walk-through ends with the same W and theta as the project's STDPTrainer.train_sample: {same}")


# --------------------------------------------------------------------------- whole test set
def evaluate_all():
    layer, _, readout = load_layers()
    if readout is None:
        sys.exit("The readout is not trained yet.")
    X, y = load_mnist(train=False)
    head(f"WHOLE TEST SET: {len(y):,} images, same encoding seeds as the dashboard (3,000,000 + chunk start)")
    feats, in_total, hid_total, ever = [], 0.0, 0.0, torch.zeros(N_HID, dtype=torch.bool)
    for i in range(0, len(X), 500):
        torch.manual_seed(3_000_000 + i)
        sp = torch.stack([rate_encode(v, T) for v in X[i:i + 500]], dim=1)
        c = layer.spike_counts(sp, threshold=THR)
        in_total += float(sp.sum()); hid_total += float(c.sum()); ever |= c.sum(0) > 0
        feats.append(c / T)
        print(f"\r  {i + 500:>6}/{len(X)}", end="", flush=True)
    feats = torch.cat(feats)
    m = classification_metrics(y, readout.predict(feats), N_OUT)
    print(f"\n\n  accuracy {m['accuracy'] * 100:.2f}%   macro-F1 {m['macro_f1'] * 100:.2f}%")
    print(f"  average input spikes per image {in_total / len(y):.0f}, hidden spikes per image {hid_total / len(y):.2f}, neurons that ever fired {int(ever.sum())}/{N_HID}")
    saved = ROOT / "results" / "readout" / "metrics.json"
    if saved.exists():
        s = json.loads(saved.read_text())["test"]["accuracy"]
        print(f"  dashboard saved accuracy {s * 100:.2f}%  ->  {'same' if abs(s - m['accuracy']) < 1e-6 else 'DIFFERENT (the checkpoints changed since, or another seed)'}")
    print("\n  accuracy per digit:  " + "  ".join(f"{d}:{m['per_class'][d] * 100:.0f}%" for d in range(10)))


def main():
    ap = argparse.ArgumentParser(description="Inspect the SNN pipeline in the terminal (read only).")
    ap.add_argument("--who", action="store_true", help="what is trained and what is not")
    ap.add_argument("--index", type=int, help="test image 0..9999: the full pipeline")
    ap.add_argument("--random", action="store_true", help="a random test image")
    ap.add_argument("--resample", type=int, default=0, help="which random spike train (default 0, same as the dashboard)")
    ap.add_argument("--neuron", type=int, help="hidden neuron to follow (default: the one that wins most)")
    ap.add_argument("--train-demo", action="store_true", help="STDP learning on one train image, on a copy")
    ap.add_argument("--train-image", type=int, default=0, help="which of the 5,000 train images (default 0)")
    ap.add_argument("--from", dest="start", choices=["initial", "trained"], default="initial",
                    help="start the demo from the random layer (default) or from the trained one")
    ap.add_argument("--all", action="store_true", help="evaluate the whole test set")
    a = ap.parse_args()
    if not (a.who or a.index is not None or a.random or a.train_demo or a.all):
        ap.error("give one of --who, --index N, --random, --train-demo, --all")
    if a.neuron is not None and not 0 <= a.neuron < N_HID:
        ap.error(f"--neuron must be 0..{N_HID - 1}")
    if a.who:
        show_who()
    if a.index is not None or a.random:
        idx = random.randrange(10000) if a.random else a.index
        if not 0 <= idx < 10000:
            ap.error("--index must be 0..9999")
        inspect_one(idx, a.resample, a.neuron)
    if a.train_demo:
        if not 0 <= a.train_image < CFG["data"]["num_train"]:
            ap.error(f"--train-image must be 0..{CFG['data']['num_train'] - 1}")
        train_demo(a.train_image, a.start)
    if a.all:
        evaluate_all()


if __name__ == "__main__":
    main()
