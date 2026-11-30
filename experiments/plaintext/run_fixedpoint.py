"""
Task 4: fixed-point study. Emulates, in plaintext and on the FULL 10,000-image test set, the arithmetic of the secure
versions (fixed point, 16 fractional bits) and compares the accuracy with the float result of the same trained model.

    .venv/bin/python experiments/plaintext/run_fixedpoint.py [--seeds 0 1 2 3 4] [--quick] [--threads 3]

Needs the trained weights saved by run_multiseed.py (results/experiments/plaintext/models/seed<k>.pt).

SNN (hidden layer = winner-take-all LIF at learning.threshold, as in the dashboard features):
  weights, theta, beta and the threshold are quantised to multiples of 2^-16; the membrane is rounded to 2^-16 after each
  multiplication by beta; spike @ W is an exact integer sum. The SAME spike trains are used as for the float result, so
  every difference comes from the arithmetic only.
    (i)   float readout (trained on float features) applied to the fixed-point features
    (ii)  readout retrained on fixed-point training features (same procedure and hyper-parameters)
    (iii) as (i) but the readout is fixed point too (features and readout weights on the 2^-16 grid, one rounding after the product)
ANN: weights, biases, pixels and hidden activations on the 2^-16 grid, one rounding after each matrix product.

Two deterministic rounding modes bracket MP-SPDZ's probabilistic truncation: "nearest" (main result) and "floor".
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixedpoint as fx  # noqa: E402
import pipeline as P  # noqa: E402
from ann_model import ANN  # noqa: E402
from readout import LinearReadout, classification_metrics  # noqa: E402

MODES = ("nearest", "floor")


def fixed_and_float_features(layer, X, base_seed, cfg, params_by_mode):
    """Float and fixed-point hidden spike counts / T for the same encodings. Returns (float, {mode: fixed}, {mode: stats})."""
    T = cfg["simulation"]["num_steps"]
    f_float, f_fx = [], {m: [] for m in params_by_mode}
    stats = {m: {} for m in params_by_mode}
    for spikes in P.iter_encoded(X, base_seed, T):
        f_float.append(layer.spike_counts(spikes, threshold=cfg["learning"]["threshold"]) / T)
        for m, params in params_by_mode.items():
            f_fx[m].append(fx.snn_fixed_counts(spikes, params, stats[m]) / T)
    return torch.cat(f_float), {m: torch.cat(v) for m, v in f_fx.items()}, stats


def acc(pred, y):
    return float((pred == y).float().mean())


def snn_study(seed, ck, cfg, splits):
    layer = P.new_layer(cfg)
    layer.W, layer.theta = ck["W"], ck["theta"]
    ro = LinearReadout(cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"])
    ro.W, ro.b = ck["readout_W"], ck["readout_b"]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    params = {m: fx.snn_fixed_params(layer, cfg["learning"]["threshold"], mode=m) for m in MODES}

    ftr_fl, ftr_fx, _ = fixed_and_float_features(layer, Xtr, P.FEATURE_SEEDS["train"], cfg, params)
    fva_fl, fva_fx, _ = fixed_and_float_features(layer, Xva, P.FEATURE_SEEDS["val"], cfg, params)
    fte_fl, fte_fx, stats = fixed_and_float_features(layer, Xte, P.FEATURE_SEEDS["test"], cfg, params)

    float_pred = ro.predict(fte_fl)
    out = {"float_test_accuracy": acc(float_pred, yte), "float_macro_f1": classification_metrics(yte, float_pred)["macro_f1"],
           "quantisation": {
               "weights_max_abs_error": float((layer.W.double() - fx.from_raw(params["nearest"]["W"])).abs().max()),
               "beta_float": layer.beta, "beta_quantised": float(fx.from_raw(params["nearest"]["beta"])),
               "beta_raw": params["nearest"]["beta"], "threshold_raw": params["nearest"]["thr"],
               "theta_exactly_representable": bool(torch.equal(layer.theta.double(), fx.from_raw(params["nearest"]["theta"]))),
               "max_abs_weight": float(layer.W.max())}}
    for m in MODES:
        pred_i = ro.predict(fte_fx[m])
        ro2, _ = P.fit_readout(ftr_fx[m], ytr, fva_fx[m], yva, cfg)
        pred_ii = ro2.predict(fte_fx[m])
        scores = fx.from_raw(fx.readout_fixed_scores(fte_fx[m], ro.W.detach(), ro.b.detach(), mode=m))
        pred_iii = scores.argmax(1)
        same_vec = (fte_fl == fte_fx[m]).all(1).float().mean()
        out[m] = {
            "i_float_readout_on_fixed_features": acc(pred_i, yte),
            "ii_readout_retrained_on_fixed_features": acc(pred_ii, yte),
            "iii_fixed_readout_on_fixed_features": acc(pred_iii, yte),
            "macro_f1_i": classification_metrics(yte, pred_i)["macro_f1"],
            "macro_f1_ii": classification_metrics(yte, pred_ii)["macro_f1"],
            "test_images_with_identical_hidden_counts": float(same_vec),
            "test_images_with_identical_prediction_i": float((pred_i == float_pred).float().mean()),
            "avg_hidden_spikes_float": float(fte_fl.sum(1).mean() * cfg["simulation"]["num_steps"]),
            "avg_hidden_spikes_fixed": float(fte_fx[m].sum(1).mean() * cfg["simulation"]["num_steps"]),
            "max_abs_membrane": stats[m]["max_abs_u"], "value_limit": fx.MAX_ABS_VALUE,
        }
        # control for the retrain row: retraining on FLOAT features gives the float number again
    return out


def ann_study(seed, ck, cfg, splits):
    model = ANN(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"])
    model.load_state_dict(ck["ann"])
    model.eval()
    Xte, yte = splits["test"]
    with torch.no_grad():
        logits = model(Xte)
    float_pred = logits.argmax(1)
    out = {"float_test_accuracy": acc(float_pred, yte), "float_macro_f1": classification_metrics(yte, float_pred)["macro_f1"],
           "parameters_max_abs": max(float(p.detach().abs().max()) for p in model.parameters())}
    for m in MODES:
        stats = {}
        raw = fx.ann_fixed_logits(model, Xte, mode=m, stats=stats)
        pred = raw.argmax(1)
        out[m] = {"test_accuracy": acc(pred, yte), "macro_f1": classification_metrics(yte, pred)["macro_f1"],
                  "test_images_with_identical_prediction": float((pred == float_pred).float().mean()),
                  "max_abs_logit_difference": float((fx.from_raw(raw).to(torch.float32) - logits).abs().max()),
                  "max_abs_value": stats["max_abs_value"], "value_limit": fx.MAX_ABS_VALUE}
    return out


def precision_sweep(ck, cfg, splits, bits=(12, 8, 6, 4, 3, 2, 1)):
    """
    Negative control for the emulation (first seed only): fewer fractional bits, same procedure, rounding to nearest.
    SNN: variant (i) only (float readout on fixed-point features). If the emulation were a no-op, accuracy would not move.
    """
    layer = P.new_layer(cfg)
    layer.W, layer.theta = ck["W"], ck["theta"]
    ro = LinearReadout(cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"])
    ro.W, ro.b = ck["readout_W"], ck["readout_b"]
    Xte, yte = splits["test"]
    model = ANN(cfg["architecture"]["num_inputs"], cfg["architecture"]["num_hidden"], cfg["architecture"]["num_outputs"])
    model.load_state_dict(ck["ann"])
    T = cfg["simulation"]["num_steps"]
    rows = []
    for f in bits:
        params = fx.snn_fixed_params(layer, cfg["learning"]["threshold"], frac_bits=f, mode="nearest")
        feats = torch.cat([fx.snn_fixed_counts(sp, params) / T for sp in P.iter_encoded(Xte, P.FEATURE_SEEDS["test"], T)])
        ann_pred = fx.ann_fixed_logits(model, Xte, frac_bits=f, mode="nearest").argmax(1)
        rows.append({"frac_bits": f, "snn_test_accuracy_i": acc(ro.predict(feats), yte), "ann_test_accuracy": acc(ann_pred, yte),
                     "beta_quantised": float(fx.from_raw(params["beta"], f))})
        print(f"[fixedpoint] precision sweep, {f:2d} fractional bits: SNN (i) {100 * rows[-1]['snn_test_accuracy_i']:.2f}  ANN {100 * rows[-1]['ann_test_accuracy']:.2f}", flush=True)
    return rows


def aggregate(per_seed):
    agg = {"snn": {}, "ann": {}}
    for m in MODES:
        agg["snn"][m] = {k: P.stats([100 * (e["snn"][m][k] - e["snn"]["float_test_accuracy"]) for e in per_seed])
                         for k in ("i_float_readout_on_fixed_features", "ii_readout_retrained_on_fixed_features",
                                   "iii_fixed_readout_on_fixed_features")}
        agg["ann"][m] = {"test_accuracy": P.stats([100 * (e["ann"][m]["test_accuracy"] - e["ann"]["float_test_accuracy"]) for e in per_seed])}
    agg["snn"]["float_test_accuracy"] = P.stats([e["snn"]["float_test_accuracy"] for e in per_seed])
    agg["ann"]["float_test_accuracy"] = P.stats([e["ann"]["float_test_accuracy"] for e in per_seed])
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    P.set_threads(args.threads)
    seeds = [0] if args.quick else args.seeds
    t0 = time.time()
    ms = P.load_json("multiseed.json", quick=args.quick)
    recorded = {e["seed"]: e for e in ms["per_seed"]}

    per_seed = []
    for seed in seeds:
        ck_path = P.out_dir_models(args.quick) / f"seed{seed}.pt"
        if not ck_path.exists():
            raise SystemExit(f"missing {ck_path}: run experiments/plaintext/run_multiseed.py first")
        ck = torch.load(ck_path)
        cfg = P.make_config(seed=seed)
        splits = P.make_splits(cfg)
        entry = {"seed": seed, "snn": snn_study(seed, ck, cfg, splits), "ann": ann_study(seed, ck, cfg, splits)}
        # consistency with run_multiseed.py: the float numbers recomputed here must be the recorded ones
        entry["float_matches_multiseed_run"] = {
            "snn": abs(entry["snn"]["float_test_accuracy"] - recorded[seed]["snn"]["test_accuracy"]) < 1e-6,
            "ann": abs(entry["ann"]["float_test_accuracy"] - recorded[seed]["ann"]["test_accuracy"]) < 1e-6}
        per_seed.append(entry)
        s, a = entry["snn"], entry["ann"]
        print(f"[fixedpoint] seed {seed}  SNN float {100 * s['float_test_accuracy']:.2f}  nearest: (i) {100 * s['nearest']['i_float_readout_on_fixed_features']:.2f} "
              f"(ii) {100 * s['nearest']['ii_readout_retrained_on_fixed_features']:.2f} (iii) {100 * s['nearest']['iii_fixed_readout_on_fixed_features']:.2f}"
              f"   ANN float {100 * a['float_test_accuracy']:.2f}  nearest {100 * a['nearest']['test_accuracy']:.2f}  floor {100 * a['floor']['test_accuracy']:.2f}", flush=True)
    seed0 = seeds[0]
    ck0 = torch.load(P.out_dir_models(args.quick) / f"seed{seed0}.pt")
    cfg0 = P.make_config(seed=seed0)
    sweep = {"seed": seed0, "rows": precision_sweep(ck0, cfg0, P.make_splits(cfg0), bits=(8, 4) if args.quick else (12, 8, 6, 4, 3, 2, 1))}
    out = {"seeds": seeds, "frac_bits": fx.FRAC_BITS, "precision_sweep": sweep, "per_seed": per_seed, "aggregate_difference_in_points": aggregate(per_seed),
           "env": P.environment(), "seconds": round(time.time() - t0, 1)}
    path = P.save_json("fixedpoint.json", out, quick=args.quick)
    print(f"[fixedpoint] wrote {path}  ({out['seconds']} s)")
    return out


if __name__ == "__main__":
    main()
