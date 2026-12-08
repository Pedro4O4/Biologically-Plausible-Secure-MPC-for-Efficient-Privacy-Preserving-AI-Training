"""
Terminal inspector for the trained plaintext ANN (results/ann/model.pt). Read only.

    python scripts/ann_inspect.py --index 5224          # one test image, every step
    python scripts/ann_inspect.py --random              # a random test image
    python scripts/ann_inspect.py --index 5224 --unit 7 # also spell out hidden unit 7 term by term
    python scripts/ann_inspect.py --all                 # the whole test set: accuracy, per digit, confusion, mistakes

The forward pass is the one in src/ann_model.py:  scores = fc2(relu(fc1(x))).
The script recomputes it by hand with plain Python loops and checks it against PyTorch.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from ann_model import ANN  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import load_mnist  # noqa: E402

SHADES = " .:-=+*#%@"


def load_model(cfg):
    path = ROOT / "results" / "ann" / "model.pt"
    if not path.exists():
        sys.exit("No trained ANN found. Train it first (dashboard, Phase 1 tab, Train).")
    a = cfg["architecture"]
    model = ANN(a["num_inputs"], a["num_hidden"], a["num_outputs"])
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def head(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def show_image(x):
    for r in range(28):
        print("  " + "".join(SHADES[min(9, int(x[r * 28 + c] * 10))] * 2 for c in range(28)))


def inspect_one(model, X, y, index, unit):
    x, label = X[index], int(y[index])
    W1, b1 = model.fc1.weight.detach(), model.fc1.bias.detach()      # (100, 784), (100,)
    W2, b2 = model.fc2.weight.detach(), model.fc2.bias.detach()      # (10, 100), (10,)
    n_hid = W1.shape[0]

    head(f"STEP 0. The input: test image #{index}, true digit {label}")
    show_image(x.tolist())
    nz = int((x > 0).sum())
    print(f"\n  x has {x.numel()} numbers (pixel / 255, so each is in [0, 1]).")
    print(f"  non-zero pixels: {nz}   min {x.min():.3f}   max {x.max():.3f}   mean {x.mean():.4f}")
    print("  There are NO spikes and NO timesteps here: the network reads all 784 numbers at once.")

    head("STEP 1. First Linear layer:  z1 = W1 @ x + b1")
    print(f"  W1 shape {tuple(W1.shape)} = {W1.numel():,} weights, b1 shape {tuple(b1.shape)}")
    print(f"  cost for this image: {W1.numel():,} multiplications (all 784 pixels, even the zero ones)")
    z1 = W1 @ x + b1
    print(f"\n  z1 (100 numbers): min {z1.min():.3f}  max {z1.max():.3f}  mean {z1.mean():.3f}")
    print(f"  negative: {int((z1 < 0).sum())}   positive: {int((z1 > 0).sum())}")

    if unit is not None:
        j = unit
        contrib = W1[j] * x
        order = contrib.abs().argsort(descending=True)[:8].tolist()
        head(f"   Hidden unit {j}, spelled out:  z1[{j}] = sum over 784 pixels of W1[{j},i] * x[i]  +  b1[{j}]")
        print(f"  {'pixel':>6} {'x[i]':>8} {'W1[j,i]':>10} {'product':>10}   (8 biggest |products| out of {nz} non-zero pixels)")
        for i in order:
            print(f"  {i:>6} {x[i]:>8.3f} {W1[j, i]:>10.4f} {contrib[i]:>10.4f}")
        print(f"  sum of all 784 products = {contrib.sum():.4f}")
        print(f"  + bias b1[{j}]          = {b1[j]:.4f}")
        print(f"  = z1[{j}]               = {z1[j]:.4f}   (PyTorch: {z1[j]:.4f})")

    head("STEP 2. ReLU:  h = max(0, z1)     (each ReLU is one comparison  z1 > 0 ?)")
    h = torch.relu(z1)
    print(f"  killed (set to 0): {int((z1 <= 0).sum())}   kept: {int((z1 > 0).sum())}   of {n_hid} hidden units")
    print("  h as a 10 x 10 grid (row r, column c = hidden unit 10*r + c):\n")
    print("        " + "".join(f"{c:>7}" for c in range(10)))
    for r in range(10):
        print(f"  {r * 10:>4}: " + "".join(f"{h[r * 10 + c]:>7.2f}" for c in range(10)))

    head("STEP 3. Second Linear layer:  scores = W2 @ h + b2")
    print(f"  W2 shape {tuple(W2.shape)} = {W2.numel():,} weights   (cost: {W2.numel():,} multiplications)")
    scores = W2 @ h + b2
    print(f"\n  {'digit':>5} {'score':>9}   {'bias':>8}   3 hidden units that push this score most")
    for k in range(10):
        c = W2[k] * h
        top = c.abs().argsort(descending=True)[:3].tolist()
        why = "  ".join(f"h[{i}]={h[i]:.2f}*{W2[k, i]:+.2f}={c[i]:+.2f}" for i in top)
        print(f"  {k:>5} {scores[k]:>9.3f}   {b2[k]:>+8.3f}   {why}")

    head("STEP 4. Softmax (display only) and the decision")
    probs = torch.softmax(scores, dim=0)
    big = float(probs.max())
    print("  The prediction is argmax(scores). Softmax only turns scores into percentages.\n")
    for k in range(10):
        mark = "  <-- predicted" if k == int(scores.argmax()) else ("  <-- true digit" if k == label else "")
        print(f"  {k}  {probs[k] * 100:6.2f}%  {'#' * int(round(40 * float(probs[k]) / big))}{mark}")
    pred = int(scores.argmax())
    print(f"\n  predicted {pred}, true {label}  ->  {'CORRECT' if pred == label else 'WRONG'}")

    head("CHECK. The same forward pass with plain Python loops (no PyTorch maths)")
    xs, w1, w2 = x.tolist(), W1.tolist(), W2.tolist()
    hh = [max(0.0, sum(w1[j][i] * xs[i] for i in range(784)) + float(b1[j])) for j in range(n_hid)]
    ss = [sum(w2[k][j] * hh[j] for j in range(n_hid)) + float(b2[k]) for k in range(10)]
    err = max(abs(a - float(b)) for a, b in zip(ss, scores))
    print(f"  largest difference in the 10 scores: {err:.2e}   ->  {'matches PyTorch' if err < 1e-3 else 'MISMATCH'}")
    print(f"  hand-computed prediction: {max(range(10), key=lambda k: ss[k])}   PyTorch: {pred}")


def inspect_all(model, X, y):
    with torch.no_grad():
        scores = model(X)
    pred = scores.argmax(1)
    acc = (pred == y).float().mean().item()
    head(f"WHOLE TEST SET: {len(y):,} images the ANN never trained on")
    print(f"  accuracy: {acc * 100:.2f}%   ({int((pred == y).sum()):,} right, {int((pred != y).sum()):,} wrong)")
    saved = ROOT / "results" / "ann" / "metrics.json"
    if saved.exists():
        m = json.loads(saved.read_text())["test"]["accuracy"]
        print(f"  dashboard saved accuracy: {m * 100:.2f}%   ->  {'same' if abs(m - acc) < 1e-6 else 'DIFFERENT'}")
    print("\n  accuracy per digit:")
    for d in range(10):
        mask = y == d
        print(f"   {d}: {(pred[mask] == d).float().mean() * 100:6.2f}%   ({int(mask.sum())} images)")
    conf = torch.zeros(10, 10, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        conf[t, p] += 1
    print("\n  confusion matrix (rows = true digit, columns = predicted):\n")
    print("        " + "".join(f"{c:>6}" for c in range(10)))
    for r in range(10):
        print(f"  {r:>4}: " + "".join(f"{int(conf[r, c]) or '.':>6}" for c in range(10)))
    wrong = (pred != y).nonzero().flatten().tolist()
    probs = torch.softmax(scores, dim=1)
    print("\n  10 most confident mistakes (inspect one with --index N):")
    wrong.sort(key=lambda i: -float(probs[i].max()))
    for i in wrong[:10]:
        print(f"   image #{i:<5} true {int(y[i])}  predicted {int(pred[i])}  confidence {float(probs[i].max()) * 100:5.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Inspect the trained plaintext ANN in the terminal.")
    ap.add_argument("--index", type=int, help="test image number, 0..9999")
    ap.add_argument("--random", action="store_true", help="pick a random test image")
    ap.add_argument("--unit", type=int, help="also spell out this hidden unit (0..99) term by term")
    ap.add_argument("--all", action="store_true", help="evaluate the whole test set")
    args = ap.parse_args()
    if not (args.all or args.random or args.index is not None):
        ap.error("give --index N, --random or --all")

    cfg = load_config()
    model = load_model(cfg)
    X, y = load_mnist(train=False)
    if args.unit is not None and not 0 <= args.unit < model.fc1.out_features:
        ap.error(f"--unit must be 0..{model.fc1.out_features - 1}")
    if args.all:
        inspect_all(model, X, y)
    if args.random or args.index is not None:
        index = random.randrange(len(y)) if args.random else args.index
        if not 0 <= index < len(y):
            ap.error(f"--index must be 0..{len(y) - 1}")
        inspect_one(model, X, y, index, args.unit)


if __name__ == "__main__":
    main()
