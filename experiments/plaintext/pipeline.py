"""
Plaintext pipeline used by the experiments of worker "A plaintext".

It replicates, line by line, what the dashboard does in src/app_server.py
(_stdp_run, _encode_batch, _features, _fit_and_test) WITHOUT importing app_server
(importing it would load the dashboard state). The config dict is copied and
overridden in memory; configs/experiment_config.yaml is never edited.

Seeds, exactly as in the dashboard:
  * split (make_splits), ANN init and batch order, hidden-layer init, STDP image order
    and the STDP per-image encoding (seed * 100003 + k) all depend on cfg["seed"];
  * the encodings used to compute hidden features for the readout are FIXED offsets
    (train 1_000_000 + i, val 2_000_000 + i, test 3_000_000 + i) and do not depend on cfg["seed"].
"""

import copy
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ann_model import evaluate, train_ann            # noqa: E402
from config_loader import load_config                # noqa: E402
from data import make_splits                         # noqa: E402
from encoding import rate_encode                     # noqa: E402
from lif_model import LIFLayer                       # noqa: E402
from readout import LinearReadout, classification_metrics  # noqa: E402
from stdp import STDPTrainer                         # noqa: E402

RESULTS_DIR = ROOT / "results" / "experiments" / "plaintext"
REPORT_PATH = ROOT / "docs" / "reports" / "plaintext.md"

# Fixed encoding-seed offsets of the dashboard's _fit_and_test.
FEATURE_SEEDS = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}


def set_threads(n=2):
    torch.set_num_threads(n)


def make_config(overrides=None, seed=None):
    """Deep copy of the official config with in-memory overrides: {"learning.lr": 0.01, ...}."""
    cfg = copy.deepcopy(load_config())
    if seed is not None:
        cfg["seed"] = seed
    for key, value in (overrides or {}).items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key {key}")
        node[parts[-1]] = value
    return cfg


def new_layer(cfg, seed=None):
    a = cfg["architecture"]
    return LIFLayer(a["num_inputs"], a["num_hidden"], cfg["neuron"], cfg["seed"] if seed is None else seed)


# ---------------------------------------------------------------- SNN: STDP training (= _stdp_run)
def stdp_train(cfg, splits):
    """Returns (layer, info). Same loop as app_server._stdp_run (labels are never used)."""
    X = splits["train"][0]
    learn, T, seed = cfg["learning"], cfg["simulation"]["num_steps"], cfg["seed"]
    layer = new_layer(cfg)
    trainer = STDPTrainer(layer, learn)
    order_gen = torch.Generator().manual_seed(seed)
    t0, k, total_spikes = time.time(), 0, 0
    for _ in range(learn["epochs"]):
        for idx in torch.randperm(len(X), generator=order_gen).tolist():
            torch.manual_seed(seed * 100003 + k)
            spikes = rate_encode(X[idx], T)
            total_spikes += trainer.train_sample(spikes)
            k += 1
    info = {"samples": k, "seconds": round(time.time() - t0, 1),
            "avg_winning_steps_per_training_image": total_spikes / max(k, 1),
            "theta_mean": float(layer.theta.mean()), "theta_max": float(layer.theta.max())}
    return layer, info


# ---------------------------------------------------------------- features and readout (= _features, _fit_and_test)
def encode_batch(X, seed, T):
    """(B, 784) images -> (T, B, 784) spike trains, reproducible for a given seed."""
    torch.manual_seed(seed)
    return torch.stack([rate_encode(x, T) for x in X], dim=1)


def iter_encoded(X, base_seed, T, chunk=500):
    """Yields the spike trains chunk by chunk, with the dashboard's seeds (base_seed + start index)."""
    for i in range(0, len(X), chunk):
        yield encode_batch(X[i:i + chunk], base_seed + i, T)


def features(layer, X, base_seed, cfg, chunk=500):
    """Hidden spike counts / T for every image, plus activity totals (= app_server._features)."""
    T, H = cfg["simulation"]["num_steps"], cfg["architecture"]["num_hidden"]
    out, in_total, hid_total, ever = [], 0.0, 0.0, torch.zeros(H, dtype=torch.bool)
    for spikes in iter_encoded(X, base_seed, T, chunk):
        counts = layer.spike_counts(spikes, threshold=cfg["learning"]["threshold"])
        in_total += float(spikes.sum())
        hid_total += float(counts.sum())
        ever |= counts.sum(dim=0) > 0
        out.append(counts / T)
    return torch.cat(out), in_total, hid_total, ever


def fit_readout(f_tr, ytr, f_va, yva, cfg):
    H, n_out, r = cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"], cfg["readout"]
    ro = LinearReadout(H, n_out)
    history = ro.fit(f_tr, ytr, f_va, yva, r["epochs"], r["lr"], r["record_every"])
    return ro, history


def fit_and_test(layer, splits, cfg, test_seed=None):
    """Same as app_server._fit_and_test. Returns a dict with the readout, features and test metrics."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    T, H, n_out = cfg["simulation"]["num_steps"], cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"]
    f_tr, _, _, _ = features(layer, Xtr, FEATURE_SEEDS["train"], cfg)
    f_va, _, _, _ = features(layer, Xva, FEATURE_SEEDS["val"], cfg)
    f_te, in_total, hid_total, ever = features(layer, Xte, FEATURE_SEEDS["test"] if test_seed is None else test_seed, cfg)
    ro, history = fit_readout(f_tr, ytr, f_va, yva, cfg)
    pred = ro.predict(f_te)
    metrics = classification_metrics(yte, pred, n_out)
    n_test = len(yte)
    return {
        "readout": ro, "features": {"train": f_tr, "val": f_va, "test": f_te}, "history": history,
        "metrics": metrics, "pred": pred,
        "train_acc": history[-1]["train_acc"], "val_acc": history[-1]["val_acc"],
        "activity": {"avg_input_spikes": in_total / n_test, "avg_hidden_spikes": hid_total / n_test,
                     "firing_rate": hid_total / (n_test * T * H), "neurons_ever_fired": int(ever.sum())},
    }


def summarise(res):
    """JSON-friendly summary of fit_and_test()."""
    m = res["metrics"]
    return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
            "per_class_recall": m["per_class"], "confusion": m["confusion"],
            "train_accuracy": res["train_acc"], "val_accuracy": res["val_acc"],
            "activity": res["activity"]}


# ---------------------------------------------------------------- ANN
def run_ann(cfg, splits):
    """Train the ANN exactly like the dashboard (train_ann) and report test metrics. Returns (model, summary)."""
    model, metrics = train_ann(cfg, splits)
    Xte, yte = splits["test"]
    _, acc, pred = evaluate(model, Xte, yte)
    m = classification_metrics(yte, pred, cfg["architecture"]["num_outputs"])
    last = metrics["history"][-1]
    return model, {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                   "per_class_recall": m["per_class"], "confusion": m["confusion"],
                   "train_accuracy": last["train_acc"], "val_accuracy": last["val_acc"],
                   "train_seconds": metrics["train_seconds"], "parameters": metrics["cost"]["parameters"]}


def stats(values):
    """mean, sample std (n-1), population std, min, max, n."""
    t = torch.tensor(values, dtype=torch.float64)
    n = len(values)
    return {"mean": float(t.mean()), "std": float(t.std(unbiased=True)) if n > 1 else 0.0,
            "std_pop": float(t.std(unbiased=False)), "min": float(t.min()), "max": float(t.max()), "n": n}


# ---------------------------------------------------------------- composite helpers shared by the run_* scripts
def snn_experiment(cfg, splits):
    """STDP training + readout + test. Returns (layer, fit_result, summary)."""
    layer, info = stdp_train(cfg, splits)
    res = fit_and_test(layer, splits, cfg)
    summary = summarise(res)
    summary["stdp"] = info
    return layer, res, summary


def control_experiment(cfg, splits):
    """Untrained random hidden layer (same seed rule as the dashboard) + the same readout."""
    layer = new_layer(cfg)
    res = fit_and_test(layer, splits, cfg)
    return layer, res, summarise(res)


def test_accuracy_on_new_encoding(layer, readout, splits, cfg, base_seed):
    """Accuracy of a FIXED trained layer + readout on the test set encoded with a different seed."""
    f_te, _, _, _ = features(layer, splits["test"][0], base_seed, cfg)
    pred = readout.predict(f_te)
    return float((pred == splits["test"][1]).float().mean())


# ---------------------------------------------------------------- output files
def out_dir(quick=False):
    d = RESULTS_DIR / "quick" if quick else RESULTS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(name, obj, quick=False):
    import json
    path = out_dir(quick) / name
    path.write_text(json.dumps(obj, indent=1))
    return path


def load_json(name, quick=False):
    import json
    return json.loads((out_dir(quick) / name).read_text())


def environment():
    import platform
    return {"python": platform.python_version(), "torch": torch.__version__, "threads": torch.get_num_threads(),
            "machine": platform.machine()}


def out_dir_models(quick=False):
    d = out_dir(quick) / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d
