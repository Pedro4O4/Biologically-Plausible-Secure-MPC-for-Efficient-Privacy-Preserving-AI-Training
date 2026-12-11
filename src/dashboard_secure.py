"""
Dashboard Phases 8-10: secure ANN, the full secure SNN, and the four systems side by side.

Every number on these tabs is READ from a result file written by an earlier run (results/experiments/...). A missing file
shows as missing; nothing is filled in by hand. The only things computed live are single-image INFERENCE runs on secret
shares. Nothing here trains a model or writes into results/.
"""

import json
import re
import threading
import time
from pathlib import Path

import torch

import mpc_ann
import mpc_pipeline
import mpc_real
from lif_model import LIFLayer

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "results" / "experiments"
ANN_1 = EXP / "secure_ann" / "train_1epoch_784-100-10_b64.json"
ANN_20 = EXP / "secure_ann" / "train_20epoch_784-100-10_b64.json"
ANN_STEP = EXP / "secure_ann" / "full_784-100-10_b64.json"
SNN_FULL = EXP / "secure_pipeline" / "full_N5000_test10000.json"
SNN_SHARES = EXP / "secure_pipeline" / "full" / "persistence"
SNN_READOUT = EXP / "secure_pipeline" / "full" / "val_readout_weights.pt"
SNN_STDP = EXP / "end_to_end" / "N5000_b500" / "secure_default.json"
SNN_MODEL = EXP / "end_to_end" / "N5000_b500" / "secure_default_model.pt"
PLAIN = EXP / "plaintext" / "multiseed.json"

JOB = {"running": False, "which": None, "phase": "", "error": None}
DEMO = {"ann": None, "snn": None}


def _read(path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- saved results
def ann_results():
    runs = []
    for path, epochs in ((ANN_1, 1), (ANN_20, 20)):
        d = _read(path)
        if d:
            c = d["measured_cost_of_the_whole_run"]
            c = c.get("default", c)                                   # the 1-epoch file has two preprocessing conventions
            runs.append({"epochs": epochs, "steps": d["shape"]["steps"], "samples": d["shape"]["samples"],
                         "accuracy": d["accuracy"]["test"]["secure_trained"], "float": d["accuracy"]["test"]["float_trained"],
                         "bytes": c["global_bytes"], "rounds": c["rounds"]})
    step = _read(ANN_STEP)
    out = {"runs": runs, "step": None}
    if step:
        batch = step["shape"]["batch"]
        out["step"] = {"batch": batch, "train": step["total_per_step"], "infer_per_image": step["inference"]["per_batch"]["global_bytes"] / batch,
                       "parts": [{"name": p["name"], "how": p["how"], "bytes": p["per_step"]["global_bytes"], "rounds": p["per_step"]["rounds"]}
                                 for p in step["parts"]]}
    return out


def snn_results():
    full, stdp = _read(SNN_FULL), _read(SNN_STDP)
    if not (full and stdp):
        return None
    c, t = full["costs"], stdp["totals"]
    ntr, nte = full["setup"]["train_images"], full["setup"]["test_images"]
    stages = [
        {"name": "STDP hidden layer (5,000 images)", "bytes": t["global_bytes"] + t["inputs_and_io_bytes"],
         "rounds": t["rounds"] + t["inputs_and_io_rounds"]},
        {"name": "Hidden spike counts of the training images", "bytes": c["features_train_5000_images"]["global_bytes"],
         "rounds": c["features_train_5000_images"]["rounds"]},
        {"name": "Readout training", "bytes": c["readout_training"]["global_bytes"], "rounds": c["readout_training"]["rounds"]},
    ]
    test = c["test_10000_images_counts_and_predictions"]
    return {"setup": full["setup"], "accuracy": full["accuracy"], "validation": full["validation"], "stages": stages,
            "train_bytes": sum(s["bytes"] for s in stages), "train_rounds": sum(s["rounds"] for s in stages),
            "infer_per_image": test["global_bytes"] / nte, "infer_rounds": test["rounds"], "ntr": ntr, "nte": nte}


def comparison():
    """One row per system. None = that number has not been measured."""
    plain, ann, snn = _read(PLAIN), ann_results(), snn_results()
    rows = []

    def row(name, secure, **kw):
        rows.append({"name": name, "secure": secure, **{k: kw.get(k) for k in
                     ("accuracy", "std", "f1", "train_bytes", "train_rounds", "infer_bytes", "note")}})

    pa = plain["aggregate"]["ann"] if plain else None
    ps = plain["aggregate"]["snn"] if plain else None
    row("Plaintext ANN", False, **({"accuracy": pa["test_accuracy"]["mean"], "std": pa["test_accuracy"]["std"],
                                    "f1": pa["test_macro_f1"]["mean"], "note": "Adam, 20 epochs, 5 seeds"} if pa else {}))
    row("Plaintext SNN", False, **({"accuracy": ps["test_accuracy"]["mean"], "std": ps["test_accuracy"]["std"],
                                    "f1": ps["test_macro_f1"]["mean"], "note": "STDP + readout, 5 seeds"} if ps else {}))
    best = ann["runs"][-1] if ann["runs"] else None
    row("Secure ANN", True, **({"accuracy": best["accuracy"], "train_bytes": best["bytes"], "train_rounds": best["rounds"],
                                "infer_bytes": ann["step"]["infer_per_image"] if ann["step"] else None,
                                "note": f"SGD, {best['epochs']} epoch{'s' if best['epochs'] > 1 else ''} on shares, one run"} if best else {}))
    row("Secure SNN", True, **({"accuracy": snn["accuracy"]["secure_pipeline"], "f1": snn["accuracy"]["secure_macro_f1"],
                                "train_bytes": snn["train_bytes"], "train_rounds": snn["train_rounds"],
                                "infer_bytes": snn["infer_per_image"], "note": "STDP (1 pass) + readout on shares, one seed"} if snn else {}))
    return rows


def status():
    ok, why = mpc_real.available()
    return {"available": ok, "reason": why, "ann": ann_results(), "snn": snn_results(), "compare": comparison(),
            "snn_demo_ready": all(p.exists() for p in (SNN_FULL, SNN_MODEL, SNN_READOUT, *(SNN_SHARES / f"Transactions-P{i}.data" for i in range(3)))),
            "job": dict(JOB), "demo": dict(DEMO)}


# ---------------------------------------------------------------- one image on secret shares (inference only)
def _ann_weights(fallback_model):
    """The securely trained 20-epoch model if that run was done, else the dashboard's plaintext ANN."""
    pt = ANN_20.with_suffix(".pt")
    if pt.exists():
        d = torch.load(pt, map_location="cpu")
        return d["w1"], d["w2"], "model trained ON SHARES for 20 epochs (opened at the end)"
    w1, w2 = mpc_ann.weights_from_ann(fallback_model())
    return w1, w2, "your Phase 1 plaintext ANN, shared for this run"


def _ann_demo(index, image, label, fallback_model):
    w1, w2, source = _ann_weights(fallback_model)
    N, H, C, shift = 784, 100, 10, mpc_ann.shift_for(0.25, 1)
    x = image.reshape(1, -1)
    zeros = {"z1": torch.zeros(1, H), "m": torch.zeros(1, H), "ha": torch.zeros(1, H + 1), "z2": torch.zeros(1, C),
             "d2": torch.zeros(1, C), "d1": torch.zeros(1, H)}
    mpc_ann.write_inputs(mpc_ann.to_raw(x), torch.zeros(1, C), mpc_ann.to_raw(w1), mpc_ann.to_raw(w2), zeros)
    JOB["phase"] = "compiling (only the first time)"
    infer = mpc_ann.compile_mode("infer", 1, N, H, C, shift, 1)
    base = mpc_ann.compile_mode("base", 1, N, H, C, shift, 1)
    JOB["phase"] = "3 parties running"
    t0 = time.time()
    text = mpc_ann.run_program(infer)
    seconds = time.time() - t0
    a, b = mpc_real.parse_costs(text), mpc_real.parse_costs(mpc_ann.run_program(base))
    plain = (torch.relu(torch.cat([x.double(), torch.ones(1, 1)], 1) @ w1))
    plain = int((torch.cat([plain, torch.ones(1, 1)], 1) @ w2).argmax())
    return {"index": index, "label": label, "pred": mpc_ann.parse_pred(text, 1)[0], "plain_pred": plain, "source": source,
            "bytes": a["global_bytes"] - b["global_bytes"], "rounds": a["rounds"] - b["rounds"], "seconds": round(seconds, 1)}


def _snn_demo(index, spikes, label, cfg):
    setup = _read(SNN_FULL)["setup"]
    T, N, H = setup["T"], setup["N"], setup["H"]
    r = setup["readout"]
    args = (T, N, H, setup["beta"], setup["threshold"], r["batch"], r["lr"], r["epochs"])
    mpc_real.ensure_ssl()
    JOB["phase"] = "loading the model's secret shares"
    mpc_pipeline.mpc_e2e.restore_state(SNN_SHARES)               # a copy of each party's own share file
    mpc_pipeline.write_block_spikes([spikes])
    JOB["phase"] = "3 parties running (the first time also compiles)"
    t0 = time.time()
    text, costs, _ = mpc_pipeline.run_block("pblock", 1, 0, setup["train_images"], *args)
    seconds = time.time() - t0
    model = torch.load(SNN_MODEL, map_location="cpu")
    layer = LIFLayer(N, H, cfg["neuron"], cfg["seed"])
    layer.W, layer.theta = model["W"].float(), model["theta"].float()
    counts = mpc_pipeline.plain_counts(layer, [spikes], setup["threshold"])
    plain = int(mpc_pipeline.predict_raw(torch.load(SNN_READOUT, map_location="cpu"), counts)[0])
    return {"index": index, "label": label, "pred": int(mpc_pipeline.parse_table(text, "PRED", 1, 1)[0, 0]), "plain_pred": plain,
            "hidden_spikes": int(counts.sum()), "bytes": costs["global_bytes"], "rounds": costs["rounds"], "seconds": round(seconds, 1)}


def _run(which, fn, args):
    try:
        DEMO[which] = fn(*args)
    except Exception as e:
        JOB["error"] = re.sub(r"\s+", " ", f"{type(e).__name__}: {e}")[:600]
    finally:
        JOB.update(running=False, phase="")
        mpc_real.RUN_LOCK.release()


def start(which, args):
    """Run one demo in the background. False if another MP-SPDZ job is running."""
    if not mpc_real.RUN_LOCK.acquire(blocking=False):
        return False
    DEMO[which] = None
    JOB.update(running=True, which=which, phase="starting", error=None)
    threading.Thread(target=_run, args=(which, {"ann": _ann_demo, "snn": _snn_demo}[which], args), daemon=True).start()
    return True
