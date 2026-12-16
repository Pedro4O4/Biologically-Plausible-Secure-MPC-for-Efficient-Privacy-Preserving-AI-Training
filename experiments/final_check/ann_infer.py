"""
Final check, secure ANN inference: the trained 784-100-10 ReLU network classifies the test images ON SHARES.

Roles are those of mpc/secure_ann.mpc: party 0 shares the images (data owner), party 1 shares the weights (model owner), party 2 only
computes. The program mode `infer` opens ONLY the predicted class of each image. The test set goes through in blocks; the cost of a
block is cost(infer) - cost(base), where `base` shares the same inputs and opens one constant (the method of the other cost runs).

    MPSPDZ_ROOT=<private copy> .venv/bin/python experiments/final_check/ann_infer.py \
        --model results/final_check/ann_20epoch.pt --out results/final_check/ann_infer.json

--model is the .pt written by `src/mpc_ann.py epochs --out ...` (the model that was trained on shares and then opened). It is used
here as the model owner's input; nothing is trained. Bytes are all three parties together; the times are one machine, not a network.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

import mpc_ann as A  # noqa: E402
import mpc_e2e  # noqa: E402
import mpc_real  # noqa: E402
from config_loader import load_config  # noqa: E402
from data import make_splits  # noqa: E402


def float_predict(x, w1, w2):
    ones = torch.ones(len(x), 1, dtype=torch.float64)
    h = torch.relu(torch.cat([x.double(), ones], 1) @ w1)
    return (torch.cat([h, ones], 1) @ w2).argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10000, help="test images (the first n of the test set)")
    ap.add_argument("--block", type=int, default=500, help="images per MP-SPDZ run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    ok, why = mpc_real.available()
    if not ok:
        raise SystemExit(why)
    if a.n % a.block:
        raise SystemExit("--n must be a multiple of --block")
    cfg = load_config()
    xte, yte = make_splits(cfg)["test"]
    xte, yte = xte[:a.n], yte[:a.n]
    m = torch.load(a.model)
    w1, w2 = m["w1"].double(), m["w2"].double()                   # real numbers; the last row of each is the bias
    N, H, C, B = w1.shape[0] - 1, w1.shape[1], w2.shape[1], a.block
    w1_raw, w2_raw = A.to_raw(w1), A.to_raw(w2)
    peak = max(float(w1_raw.abs().max()), float(w2_raw.abs().max())) / A.SCALE
    if peak >= A.LIMIT:
        raise SystemExit(f"weights up to {peak:.0f} do not fit the fixed-point format")
    shift = A.shift_for(0.25, 64)                                 # a training constant; it plays no part in `infer`
    helpers = {k: torch.zeros(s) for k, s in (("z1", (B, H)), ("m", (B, H)), ("ha", (B, H + 1)), ("z2", (B, C)), ("d2", (B, C)), ("d1", (B, H)))}
    emu = A.FixedMLP(w1, w2, 64, 0.25, "prob", "mse", seed=1)   # the same arithmetic on plaintext integers, random truncation

    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        raise SystemExit("another MP-SPDZ job holds the lock")
    print(f"compiling infer and base for batch {B} ...", flush=True)
    names = {mode: A.compile_mode(mode, B, N, H, C, shift, 1) for mode in ("infer", "base")}

    base = None
    blocks, pred_all, emu_all = [], [], []
    t_start = time.time()
    for first in range(0, a.n, B):
        xb, yb = xte[first:first + B], yte[first:first + B]
        xs_raw = A.to_raw(xb)
        A.write_inputs(xs_raw, torch.nn.functional.one_hot(yb, C).double(), w1_raw, w2_raw, helpers)
        if base is None:
            text, st = mpc_e2e.run_mpc(names["base"])
            base = {**mpc_real.parse_costs(text), "wall_seconds": st["wall_seconds"]}
        text, st = mpc_e2e.run_mpc(names["infer"])
        c = mpc_real.parse_costs(text)
        pred = A.parse_pred(text, B)
        if len(pred) != B:
            raise RuntimeError(f"block {first}: {len(pred)} predictions for {B} images")
        pred_all += pred
        emu_all += emu.predict(A.augment(xs_raw)).tolist()
        blocks.append({"first_image": first, "rounds": c["rounds"] - base["rounds"], "global_bytes": c["global_bytes"] - base["global_bytes"],
                       "party0_bytes": c["party0_bytes"] - base["party0_bytes"], "wall_seconds": st["wall_seconds"],
                       "mpspdz_seconds": c["seconds"], "peak_rss_mb_sum": st.get("peak_rss_mb_sum"),
                       "correct": int(sum(int(p == int(t)) for p, t in zip(pred, yb.tolist())))})
        done = first + B
        print(f"{time.strftime('%H:%M:%S')} {done}/{a.n} images  running accuracy {100 * sum(b['correct'] for b in blocks) / done:.2f} %  "
              f"{blocks[-1]['global_bytes'] / 1e6:.1f} MB  {st['wall_seconds']:.0f} s", flush=True)
    mpc_real.RUN_LOCK.release()

    y = yte.tolist()
    pred_t, emu_t = torch.tensor(pred_all), torch.tensor(emu_all)
    flt = float_predict(xte, w1, w2)
    tot = lambda k: sum(b[k] for b in blocks)
    n = a.n
    result = {
        "what": "secure inference of the trained 784-100-10 ReLU network on shares, test set in blocks; cost(block) = infer - base",
        "model": str(a.model), "images": n, "block": B,
        "accuracy": {"secure_inference": float((pred_t == torch.tensor(y)).double().mean()),
                     "plaintext_fixed_point_emulation": float((emu_t == torch.tensor(y)).double().mean()),
                     "plaintext_float": float((flt == torch.tensor(y)).double().mean())},
        "predictions_differ": {"secure_vs_fixed_point_emulation": int((pred_t != emu_t).sum()), "secure_vs_float": int((pred_t != flt).sum())},
        "per_image": {"global_bytes": tot("global_bytes") / n, "party0_bytes": tot("party0_bytes") / n, "rounds_per_block": blocks[0]["rounds"]},
        "total": {"global_bytes": tot("global_bytes"), "rounds": tot("rounds"), "wall_seconds": tot("wall_seconds"),
                  "mpspdz_seconds_minus_base": sum((b["mpspdz_seconds"] or 0.0) for b in blocks) - len(blocks) * (base["seconds"] or 0.0),
                  "loop_seconds": time.time() - t_start},
        "base": base, "blocks": blocks,
        "note": "wall_seconds = the whole MP-SPDZ run of a block (start-up, sharing the inputs, inference, opening the predictions); "
                "mpspdz_seconds = MP-SPDZ's own 'Time' of party 0. One machine, no network.",
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine(),
                        "spdz_root": str(mpc_real.SPDZ), "date": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("accuracy", "predictions_differ", "per_image", "total")}, indent=1))


if __name__ == "__main__":
    main()
