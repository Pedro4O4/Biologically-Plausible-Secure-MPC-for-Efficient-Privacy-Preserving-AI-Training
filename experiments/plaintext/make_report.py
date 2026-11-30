"""
Builds docs/reports/plaintext.md from the JSON files in results/experiments/plaintext/ (no number is typed by hand
in the tables; the sentences that quote numbers are f-strings over the same data).

    .venv/bin/python experiments/plaintext/make_report.py [--quick]

With --quick the report goes to results/experiments/plaintext/quick/report.md so the real report is never overwritten.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

CLASSES = [str(c) for c in range(10)]


def pc(x, nd=2):
    return f"{100 * x:.{nd}f}"


def pm(s, nd=2):
    """mean +- std (percent)."""
    return f"{pc(s['mean'], nd)} +- {pc(s['std'], nd)}"


def rng(s, nd=2):
    return f"{pc(s['min'], nd)} - {pc(s['max'], nd)}"


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def dashboard_reference():
    """The numbers the dashboard saved earlier (read only): results/ann and results/readout."""
    ref = {}
    try:
        a = json.loads((P.ROOT / "results" / "ann" / "metrics.json").read_text())
        ref["ann"] = {"seed": a["setup"]["seed"], "accuracy": a["test"]["accuracy"]}
        r = json.loads((P.ROOT / "results" / "readout" / "metrics.json").read_text())
        ref["readout"] = {"accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"],
                          "control": r["control"]["accuracy"], "avg_hidden_spikes": r["activity"]["avg_hidden_spikes"],
                          "neurons_ever_fired": r["activity"]["neurons_ever_fired"]}
    except (FileNotFoundError, KeyError):
        pass
    return ref


# ------------------------------------------------------------------ sections
def section_multiseed(ms, ref):
    seeds, per, agg = ms["seeds"], ms["per_seed"], ms["aggregate"]
    out = ["## 1. Multi-seed results (seeds " + ", ".join(map(str, seeds)) + ")", ""]
    out += ["Every number is measured on the full official 10,000-image MNIST test set. Per seed: split, ANN init and batch order,",
            "hidden-layer init, STDP image order and STDP encoding all follow the seed, exactly as in the dashboard. The SNN is 1 STDP epoch",
            "over 5,000 training images plus the supervised readout (300 full-batch Adam steps) on hidden spike counts / T; the control has the",
            "same readout on an UNTRAINED random hidden layer of the same seed. Std is the sample standard deviation (n-1).", ""]
    rows = []
    for e in per:
        rows.append([e["seed"], pc(e["ann"]["test_accuracy"]), pc(e["ann"]["test_macro_f1"]), pc(e["snn"]["test_accuracy"]),
                     pc(e["snn"]["test_macro_f1"]), pc(e["control"]["test_accuracy"]), pc(e["control"]["test_macro_f1"])])
    out += ["**Per seed (percent)**", "",
            table(["seed", "ANN acc", "ANN F1", "SNN acc", "SNN F1", "control acc", "control F1"], rows), ""]
    rows = []
    for name, key in (("ANN 784-100-10 (backprop)", "ann"), ("SNN (STDP + readout)", "snn"), ("Control (random hidden layer + readout)", "control")):
        a = agg[key]
        rows.append([name, pm(a["test_accuracy"]), rng(a["test_accuracy"]), pm(a["test_macro_f1"]), rng(a["test_macro_f1"])])
    out += [f"**Mean +- std and min-max over {len(seeds)} seed(s) (percent)**", "",
            table(["model", "accuracy mean +- std", "accuracy min - max", "macro-F1 mean +- std", "macro-F1 min - max"], rows), ""]
    d = agg["snn_minus_control_accuracy"]
    d2 = agg["ann_minus_snn_accuracy"]
    out += [f"Paired differences, same seed (points): SNN minus control = {100 * d['mean']:.2f} +- {100 * d['std']:.2f} "
            f"(min {100 * d['min']:.2f}, max {100 * d['max']:.2f}); ANN minus SNN = {100 * d2['mean']:.2f} +- {100 * d2['std']:.2f} "
            f"(min {100 * d2['min']:.2f}, max {100 * d2['max']:.2f}).", ""]

    # activity
    rows = []
    for e in per:
        s, c = e["snn"], e["control"]
        rows.append([e["seed"], f"{s['activity']['avg_hidden_spikes']:.2f}", s["activity"]["neurons_ever_fired"],
                     f"{s['stdp']['theta_mean']:.1f}", f"{s['stdp']['avg_winning_steps_per_training_image']:.2f}", f"{s['stdp']['seconds']:.1f}",
                     f"{c['activity']['avg_hidden_spikes']:.2f}", c["activity"]["neurons_ever_fired"]])
    sa, ca = agg["snn"], agg["control"]
    rows.append(["mean +- std", f"{sa['avg_hidden_spikes']['mean']:.2f} +- {sa['avg_hidden_spikes']['std']:.2f}",
                 f"{sa['neurons_ever_fired']['mean']:.1f} +- {sa['neurons_ever_fired']['std']:.1f}",
                 f"{sa['theta_mean_after_stdp']['mean']:.1f} +- {sa['theta_mean_after_stdp']['std']:.1f}",
                 f"{sa['winning_steps_per_training_image']['mean']:.2f}", "",
                 f"{ca['avg_hidden_spikes']['mean']:.2f} +- {ca['avg_hidden_spikes']['std']:.2f}",
                 f"{ca['neurons_ever_fired']['mean']:.1f} +- {ca['neurons_ever_fired']['std']:.1f}"])
    out += ["**SNN activity on the test set (per image; T = 25, 100 hidden neurons)**", "",
            table(["seed", "SNN hidden spikes", "SNN neurons that fired (of 100)", "mean theta after STDP", "STDP winning steps / training image",
                   "STDP seconds", "control hidden spikes", "control neurons that fired"], rows), "",
            f"Input spikes per test image are the same for every seed ({sa['avg_input_spikes']['mean']:.1f}) because the feature encodings do not depend on the seed (see caveats).", ""]

    # per class
    rows = []
    for c in range(10):
        row = [c]
        for key in ("ann", "snn", "control"):
            a = agg[key]
            row.append(f"{pc(a['per_class_recall_mean'][c], 1)} ({pc(a['per_class_recall_min'][c], 1)} - {pc(a['per_class_recall_max'][c], 1)})")
        rows.append(row)
    out += ["**Per-class recall, mean (min - max over seeds), percent**", "",
            table(["digit", "ANN", "SNN", "control"], rows), ""]

    # encoding noise
    if "test_encoding_std_within_seed_mean" in agg["snn"]:
        out += [f"**Evaluation noise from the spike encoder.** The dashboard always encodes the test set with the same seeds. Re-encoding the test set with "
                f"{len(per[0]['test_encoding_noise']['encoding_seeds'])} other encoding seeds and reusing the trained layer and readout changes the SNN accuracy by a "
                f"within-seed std of {100 * agg['snn']['test_encoding_std_within_seed_mean']:.2f} points (control: {100 * agg['control']['test_encoding_std_within_seed_mean']:.2f}), "
                f"averaged over seeds. For comparison the binomial sampling error of a 10,000-image test set at 80 percent is {100 * (0.8 * 0.2 / 10000) ** 0.5:.2f} points.", ""]
        rows = [[e["seed"], pc(e["snn"]["test_accuracy"]), ", ".join(pc(x) for x in e["test_encoding_noise"]["snn"]),
                 pc(e["control"]["test_accuracy"]), ", ".join(pc(x) for x in e["test_encoding_noise"]["control"])] for e in per]
        out += [table(["seed", "SNN (dashboard encoding)", "SNN, 3 other test encodings", "control (dashboard encoding)", "control, 3 other test encodings"], rows), ""]

    # reference to earlier dashboard numbers
    if ref:
        out += ["**Check against the dashboard's saved files (read only).**"]
        by = {e["seed"]: e for e in per}
        if "readout" in ref and 1 in by:
            r = ref["readout"]
            out += [f"`results/readout/metrics.json` (written by an earlier dashboard run; its ANN file says seed {ref['ann']['seed']}): SNN {pc(r['accuracy'])} / F1 {pc(r['macro_f1'])}, "
                    f"control {pc(r['control'])}, {r['avg_hidden_spikes']:.3f} hidden spikes, {r['neurons_ever_fired']} neurons fired. "
                    f"This script, seed 1: SNN {pc(by[1]['snn']['test_accuracy'])} / F1 {pc(by[1]['snn']['test_macro_f1'])}, control {pc(by[1]['control']['test_accuracy'])}, "
                    f"{by[1]['snn']['activity']['avg_hidden_spikes']:.3f} hidden spikes, {by[1]['snn']['activity']['neurons_ever_fired']} neurons fired."]
        if 0 in by:
            out += [f"The README's seed-0 row (ANN 92.96, SNN 80.90 / F1 80.6, control 55.68) versus this script, seed 0: ANN {pc(by[0]['ann']['test_accuracy'])}, "
                    f"SNN {pc(by[0]['snn']['test_accuracy'])} / F1 {pc(by[0]['snn']['test_macro_f1'], 1)}, control {pc(by[0]['control']['test_accuracy'])}."]
        out += [""]
    return "\n".join(out)


def section_puzzle(pz, ms):
    out = ["## 2. The control accuracy puzzle: 55.68 percent on seed 0 and on seed 1", ""]
    diag, p01 = pz["diagonal"], pz["seed0_vs_seed1"]
    rows = []
    for s in pz["seeds"]:
        d = diag[str(s)]
        rows.append([s, d["correct"], f"{d['accuracy']:.10f}", pc(d["macro_f1"], 3), pc(d["val_accuracy"], 1), pc(d["train_accuracy"], 2)])
    out += ["**Control (untrained hidden layer + readout), dashboard procedure, one row per seed**", "",
            table(["seed", "correct test images (of 10,000)", "accuracy", "macro-F1 (%)", "val acc (%)", "train acc (%)"], rows), ""]
    out += [f"Re-running seed 0 gives the identical predictions: {pz['same_seed_rerun_identical']}.", ""]
    out += ["**What differs between seed 0 and seed 1 although both have the same accuracy**", "",
            table(["quantity", "seed 0 vs seed 1"], [
                ["hidden-layer weights identical", p01["weights_identical"]],
                ["max abs difference of the two weight matrices", f"{p01['weights_max_abs_difference']:.4f}"],
                ["correlation of the two weight matrices", f"{p01['weights_correlation']:.4f}"],
                ["test images with an identical 100-dim feature vector", pc(p01["test_images_with_identical_feature_vector"], 2) + " %"],
                ["test images with the same predicted class", pc(p01["test_images_with_identical_prediction"], 2) + " %"],
                ["correct in both / only seed 0 / only seed 1 / wrong in both",
                 f"{p01['correct_in_both']} / {p01['correct_only_seed0']} / {p01['correct_only_seed1']} / {p01['wrong_in_both']}"],
                ["confusion matrices identical", p01["confusion_matrices_identical"]],
                ["macro-F1 (%)", f"{pc(p01['macro_f1'][0], 3)} vs {pc(p01['macro_f1'][1], 3)}"],
                ["training images shared by the two splits (of 5,000)", p01["train_images_shared_by_the_two_splits"]]]), ""]
    rows = [[d, pc(a, 1), pc(b, 1)] for d, (a, b) in enumerate(zip(p01["per_class_recall_seed0"], p01["per_class_recall_seed1"]))]
    out += ["Per-class recall (percent) of the two control runs:", "", table(["digit", "seed 0", "seed 1"], rows), ""]
    if pz.get("grid_hidden_layer_seed_by_split_seed"):
        g = pz["grid_hidden_layer_seed_by_split_seed"]
        rows = [[f"hidden layer seed {w}"] + g["correct"][i] for i, w in enumerate(g["seeds"])]
        out += ["**Which seed matters, the hidden layer or the training split?** Correct test images (of 10,000), readout trained on the split of the column seed:", "",
                table([""] + [f"split seed {s}" for s in g["seeds"]], rows), ""]
    if pz.get("many_seeds"):
        m = pz["many_seeds"]
        ties = ", ".join(f"seeds {a} and {b} (both {c})" for a, b, c in m["tied_pairs"]) or "none"
        out += [f"**Is such a tie rare?** Control accuracy for the {len(m['seeds'])} seeds 0-{m['seeds'][-1]}: min {pc(m['accuracy_min'])}, mean {pc(m['accuracy_mean'])}, "
                f"max {pc(m['accuracy_max'])}; std of the number of correct images {m['sigma_correct_images']:.1f}. Pairs of seeds with exactly the same number of correct images: "
                f"{m['n_tied_pairs']} of {m['pairs']} ({ties}). Under a normal approximation the chance that two given seeds tie is {100 * m['p_tie_per_pair']:.2f} percent "
                f"and the expected number of tied pairs among {m['pairs']} is {m['expected_tie_pairs']:.2f} (an approximation, not a measurement).", ""]
    return "\n".join(out)


def section_sensitivity(sv):
    rows_in = sv["rows"]
    out = ["## 3. STDP sensitivity (seed 0, one setting changed at a time)", ""]
    out += [f"{sv['n_extra_runs']} extra STDP + readout runs (the default row is the seed-0 SNN of section 1, not an extra run). Everything else is at the official default. "
            "The defaults in `configs/experiment_config.yaml` are NOT changed. Single seed: seed-to-seed std of the SNN is about "
            "the size of many of the differences below, so this is a screening, not a tuning result. Validation accuracy (1,000 images) is shown "
            f"so that a setting is not picked by its test accuracy; its binomial standard error is about {100 * sv['val_set_binomial_se']:.1f} points "
            f"(test set: {100 * sv['test_set_binomial_se']:.2f}).", ""]
    base = rows_in[0]
    rows = []
    for r in rows_in:
        rows.append([r["setting"], pc(r["val_accuracy"], 1), pc(r["test_accuracy"]), f"{100 * (r['test_accuracy'] - base['test_accuracy']):+.2f}",
                     pc(r["test_macro_f1"]), f"{r['avg_hidden_spikes']:.2f}", r["neurons_ever_fired"], f"{r['theta_mean']:.1f}", f"{r['stdp_seconds']:.0f}"])
    out += [table(["setting", "val acc (%)", "test acc (%)", "test vs default (points)", "test macro-F1 (%)", "hidden spikes / image", "neurons fired", "mean theta", "STDP s"], rows), ""]
    return "\n".join(out)


def section_fixedpoint(fp):
    per, agg = fp["per_seed"], fp["aggregate_difference_in_points"]
    out = [f"## 4. Fixed-point study ({fp['frac_bits']} fractional bits, full 10,000-image test set)", ""]
    out += ["Plaintext emulation of the arithmetic of the secure programs on integers (`experiments/plaintext/fixedpoint.py`): constants (weights, theta, beta, threshold, pixels, "
            "biases) are rounded to the nearest multiple of 2^-16; after every product of two fixed-point numbers (membrane times beta; the two ANN matrix products) the result is "
            "rounded to 2^-16, either to nearest (main result) or by flooring (second table); `spike @ W` is an exact integer sum because spikes are 0/1. "
            "The weights are trained in FLOAT (the secure STDP training is not emulated), only the forward pass is fixed point. "
            "The same spike trains as in the float evaluation are used, so a difference is caused by the arithmetic only. "
            "MP-SPDZ's default truncation is probabilistic and is not emulated; nearest and floor bracket it (hypothesis: its effect lies between them).", ""]
    out += ["**SNN. Test accuracy (percent) per seed. (i) float readout on fixed-point features, (ii) readout retrained on fixed-point features, "
            "(iii) as (i) with the readout also fixed point. Rounding: nearest**", ""]
    rows = []
    for e in per:
        s, n = e["snn"], e["snn"]["nearest"]
        rows.append([e["seed"], pc(s["float_test_accuracy"]), pc(n["i_float_readout_on_fixed_features"]), pc(n["ii_readout_retrained_on_fixed_features"]),
                     pc(n["iii_fixed_readout_on_fixed_features"]), f"{100 * (n['i_float_readout_on_fixed_features'] - s['float_test_accuracy']):+.2f}",
                     f"{100 * (n['ii_readout_retrained_on_fixed_features'] - s['float_test_accuracy']):+.2f}",
                     f"{100 * (n['iii_fixed_readout_on_fixed_features'] - s['float_test_accuracy']):+.2f}",
                     pc(n["test_images_with_identical_hidden_counts"], 2), f"{n['max_abs_membrane']:.1f}"])
    a = agg["snn"]["nearest"]
    rows.append(["mean +- std", "", "", "", "", f"{100 * 0 + a['i_float_readout_on_fixed_features']['mean']:+.2f} +- {a['i_float_readout_on_fixed_features']['std']:.2f}",
                 f"{a['ii_readout_retrained_on_fixed_features']['mean']:+.2f} +- {a['ii_readout_retrained_on_fixed_features']['std']:.2f}",
                 f"{a['iii_fixed_readout_on_fixed_features']['mean']:+.2f} +- {a['iii_fixed_readout_on_fixed_features']['std']:.2f}", "", ""])
    out += [table(["seed", "float", "(i)", "(ii)", "(iii)", "diff (i)", "diff (ii)", "diff (iii)", "images with identical hidden counts (%)", "max abs membrane"], rows), ""]
    out += ["Differences are fixed-point minus float, in percentage points. 'Max abs membrane' is the largest membrane value reached, to be compared with the "
            f"limit {per[0]['snn']['nearest']['value_limit']:.0f} of the secure `sfix` (16, 31) format.", ""]

    out += ["**SNN, rounding by flooring (truncation towards minus infinity), same columns**", ""]
    rows = []
    for e in per:
        s, n = e["snn"], e["snn"]["floor"]
        rows.append([e["seed"], pc(s["float_test_accuracy"]), pc(n["i_float_readout_on_fixed_features"]), pc(n["ii_readout_retrained_on_fixed_features"]),
                     pc(n["iii_fixed_readout_on_fixed_features"]), pc(n["test_images_with_identical_hidden_counts"], 2)])
    out += [table(["seed", "float", "(i)", "(ii)", "(iii)", "images with identical hidden counts (%)"], rows), ""]

    out += ["**ANN, test accuracy (percent)**", ""]
    rows = []
    for e in per:
        s = e["ann"]
        rows.append([e["seed"], pc(s["float_test_accuracy"]), pc(s["nearest"]["test_accuracy"]), f"{100 * (s['nearest']['test_accuracy'] - s['float_test_accuracy']):+.2f}",
                     pc(s["floor"]["test_accuracy"]), f"{100 * (s['floor']['test_accuracy'] - s['float_test_accuracy']):+.2f}",
                     pc(s["nearest"]["test_images_with_identical_prediction"], 2), f"{s['nearest']['max_abs_logit_difference']:.5f}", f"{s['nearest']['max_abs_value']:.1f}"])
    an, af = agg["ann"]["nearest"]["test_accuracy"], agg["ann"]["floor"]["test_accuracy"]
    rows.append(["mean +- std", "", "", f"{an['mean']:+.2f} +- {an['std']:.2f}", "", f"{af['mean']:+.2f} +- {af['std']:.2f}", "", "", ""])
    out += [table(["seed", "float", "fixed (nearest)", "diff", "fixed (floor)", "diff", "same prediction as float (%)", "max abs logit diff", "max abs value"], rows), ""]
    q = per[0]["snn"]["quantisation"]
    out += [f"Quantisation of the constants (seed 0): largest weight rounding error {q['weights_max_abs_error']:.2e} (bound 2^-17 = {2 ** -17:.2e}); beta 0.9 becomes {q['beta_quantised']:.10f} "
            f"(raw {q['beta_raw']}); the threshold 15 is exact; theta is a multiple of theta_plus = 0.5 and therefore exact: {q['theta_exactly_representable']}.", ""]
    sw = fp.get("precision_sweep")
    if sw:
        f_s, f_a = per[0]["snn"]["float_test_accuracy"], per[0]["ann"]["float_test_accuracy"]
        rows = [[16, pc(per[0]["snn"]["nearest"]["i_float_readout_on_fixed_features"]), pc(per[0]["ann"]["nearest"]["test_accuracy"])]]
        rows += [[r["frac_bits"], pc(r["snn_test_accuracy_i"]), pc(r["ann_test_accuracy"])] for r in sw["rows"]]
        out += [f"**Negative control for the emulation (seed {sw['seed']}, rounding to nearest, fewer fractional bits; SNN = variant (i))**", "",
                table(["fractional bits", "SNN test acc (%)", "ANN test acc (%)"], rows), "",
                f"Float references (seed {sw['seed']}): SNN {pc(f_s)}, ANN {pc(f_a)}. This table only shows that the emulation is not a no-op (accuracy moves when precision is reduced); "
                "it is not a recommendation to use fewer bits.", ""]
    ok = all(all(e["float_matches_multiseed_run"].values()) for e in per)
    out += [f"Consistency check: the float accuracies recomputed in this script equal those recorded by `run_multiseed.py` for all seeds: {ok}.", ""]
    return "\n".join(out)


def build(quick=False):
    ms = P.load_json("multiseed.json", quick)
    pz = P.load_json("puzzle.json", quick)
    sv = P.load_json("sensitivity.json", quick)
    fp = P.load_json("fixedpoint.json", quick)
    ref = dashboard_reference()
    return ms, pz, sv, fp, ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    ms, pz, sv, fp, ref = build(args.quick)
    from report_text import compose  # hand-written framing text around the generated tables
    text = compose(ms, pz, sv, fp, section_multiseed(ms, ref), section_puzzle(pz, ms), section_sensitivity(sv), section_fixedpoint(fp), quick=args.quick)
    path = (P.out_dir(True) / "report.md") if args.quick else P.REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"[report] wrote {path}")


if __name__ == "__main__":
    main()
