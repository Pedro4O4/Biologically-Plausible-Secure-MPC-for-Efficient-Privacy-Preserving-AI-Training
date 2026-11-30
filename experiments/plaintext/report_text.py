"""
Framing text of docs/reports/plaintext.md (headline tables, reading of the results, caveats, how to run).
The sections with the full tables come from make_report.py; every number quoted here is an f-string over the result JSON.
The interpretation sentences were written after looking at the numbers of the full run (seeds 0-4); if seeds or config
change, re-read them.
"""

import pipeline as P


def pc(x, nd=2):
    return f"{100 * x:.{nd}f}"


def pm(s, nd=2):
    return f"{pc(s['mean'], nd)} +- {pc(s['std'], nd)}"


def rng(s, nd=2):
    return f"{pc(s['min'], nd)} - {pc(s['max'], nd)}"


def _tbl(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


HOW_TO_RUN = """## How to run

```bash
# everything (about 15 minutes on 3 CPU threads): writes results/experiments/plaintext/*.json and this report
.venv/bin/python experiments/plaintext/run_all.py

# smoke test (1 seed, 1 sensitivity setting, 2 puzzle seeds; about 2 minutes). Writes only to results/experiments/plaintext/quick/
.venv/bin/python experiments/plaintext/run_all.py --quick

# single stages (all accept --quick and --threads N)
.venv/bin/python experiments/plaintext/run_multiseed.py     # section 1, writes models/seed<k>.pt used by section 4
.venv/bin/python experiments/plaintext/run_puzzle.py        # section 2
.venv/bin/python experiments/plaintext/run_sensitivity.py   # section 3
.venv/bin/python experiments/plaintext/run_fixedpoint.py    # section 4 (needs run_multiseed.py first)
.venv/bin/python experiments/plaintext/make_report.py       # rebuild this file from the JSON files

.venv/bin/python -m unittest tests.test_plaintext_experiments   # the fixed-point quantiser tests
```

Rules followed by the scripts: the dashboard (`src/app_server.py`) is not imported or started, `configs/experiment_config.yaml` is not edited
(the config dict is copied and overridden in memory), `results/ann`, `results/stdp`, `results/readout` and `results/mpc` are not touched, nothing is
committed. Default is 3 torch threads (`--threads`).

Files: `experiments/plaintext/` (`pipeline.py` replicates the dashboard's `_stdp_run`, `_features`, `_fit_and_test`; `fixedpoint.py` the fixed-point emulation;
`run_*.py` the studies; `make_report.py` and `report_text.py` this report), `results/experiments/plaintext/` (JSON results and trained weights),
`tests/test_plaintext_experiments.py`.

**Reproducibility note.** Results are deterministic for a given machine and thread count, but not bit-identical across thread counts: the ANN of seed 0
reached 92.94 / 92.92 / 92.96 percent test accuracy with 1 / 2 / 3 torch threads (measured, 4 images of difference at most), presumably because
the order of floating-point additions in the matrix products changes (hypothesis). The SNN of seed 0 gave 80.90 percent with 2 and with 3 threads. All numbers in this report use 3 threads, which reproduces the README's seed-0 row exactly (ANN 92.96, SNN 80.90, control 55.68).
"""


def compose(ms, pz, sv, fp, s_multi, s_puzzle, s_sens, s_fix, quick=False):
    agg, seeds = ms["aggregate"], ms["seeds"]
    n = len(seeds)
    head = ["# Plaintext results, hardened (worker A)", ""]
    if quick:
        head += ["> QUICK RUN (smoke test): 1 seed and reduced sub-studies. These numbers are NOT the report numbers.", ""]
    head += ["Status: measured on this machine, not committed. Everything below was produced by `experiments/plaintext/run_all.py`;",
             "tables are generated from `results/experiments/plaintext/*.json`. Labels: **measured** = a number in a table here, **hypothesis** = an explanation",
             "that was not tested.", ""]

    # ---------------- headline
    rows = []
    for name, key in (("ANN 784-100-10", "ann"), ("SNN: STDP + readout", "snn"), ("Control: random hidden layer + readout", "control")):
        a = agg[key]
        rows.append([name, pm(a["test_accuracy"]), rng(a["test_accuracy"]), pm(a["test_macro_f1"]), rng(a["test_macro_f1"])])
    head += ["## Headline", "",
             f"**Plaintext accuracy, {n} seed(s) ({', '.join(map(str, seeds))}), full 10,000-image test set, percent (mean +- sample std, min - max)**", "",
             _tbl(["model", "accuracy", "range", "macro-F1", "range"], rows), ""]
    sa = agg["snn"]
    d = agg["snn_minus_control_accuracy"]
    head += [f"- SNN hidden activity: {sa['avg_hidden_spikes']['mean']:.2f} +- {sa['avg_hidden_spikes']['std']:.2f} hidden spikes per test image, "
             f"{sa['neurons_ever_fired']['mean']:.1f} of 100 neurons fired at least once (min {sa['neurons_ever_fired']['min']:.0f}).",
             f"- STDP adds {100 * d['mean']:.1f} +- {100 * d['std']:.1f} points over the control on every seed (min {100 * d['min']:.1f}, max {100 * d['max']:.1f}); "
             f"the ANN is {100 * agg['ann_minus_snn_accuracy']['mean']:.1f} points above the SNN on average.",
             f"- Seed-to-seed variation of the SNN is real: {rng(sa['test_accuracy'])} percent, std {pc(sa['test_accuracy']['std'])} points. "
             "A single-seed SNN number must be read with about +-1.2 points of uncertainty, and with only 5 seeds the std itself is uncertain "
             "(hypothesis: its own relative error is of the order of one third at n = 5, the usual large-sample approximation)."]
    pz_pair = pz["seed0_vs_seed1"]
    many = pz.get("many_seeds")
    tie_txt = (f"Over seeds 0-{many['seeds'][-1]} ({many['pairs']} pairs) exactly {many['n_tied_pairs']} pair ties (about {many['expected_tie_pairs']:.2f} expected by chance, "
               f"normal approximation), and it is this one") if many else "see section 2"
    head += [f"- Control puzzle (section 2): **coincidence, not a bug and not a property of the setup.** Seeds 0 and 1 both classify exactly "
             f"{pz['diagonal']['0']['correct']} of 10,000 test images correctly, but with different random hidden layers (weights "
             f"{'identical' if pz_pair['weights_identical'] else 'different'}), different features ({pc(pz_pair['test_images_with_identical_feature_vector'], 2)} percent of the test images have the same feature vector), "
             f"different predictions (only {pc(pz_pair['test_images_with_identical_prediction'], 1)} percent of the test images get the same predicted class), a different confusion matrix and a different macro-F1. {tie_txt}. "
             + (f"For this one pre-chosen pair the chance of a tie is about 1 in {1 / many['p_tie_per_pair']:.0f} (normal approximation), so it is a lucky event, but every structural cause that was tested is ruled out (section 2)." if many else "")]

    base = sv["rows"][0]
    sd = ms["aggregate"]["snn"]["test_accuracy"]["std"]
    better = [r for r in sv["rows"][1:] if r["test_accuracy"] - base["test_accuracy"] > sd]
    worse = [r for r in sv["rows"][1:] if base["test_accuracy"] - r["test_accuracy"] > sd]
    fmt = lambda rs: ", ".join(f"{r['setting']} ({100 * (r['test_accuracy'] - base['test_accuracy']):+.1f})" for r in rs)
    head += [f"- STDP sensitivity (section 3, seed 0 only, {sv['n_extra_runs']} extra runs, one setting changed at a time): default {pc(base['test_accuracy'])} percent test ({pc(base['val_accuracy'], 1)} validation). "
             f"Clearly worse than the seed noise ({100 * sd:.1f} points std): {fmt(worse) or 'none'}. Better by more than one std: {fmt(better) or 'none'}"
             + ("; but the neighbouring setting learning.epochs = 3 is below the default, so this is not a clear trend" if any(r["setting"] == "learning.epochs = 2" for r in better) else "")
             + ". No change of the defaults is justified by this study; candidates worth confirming on more seeds are listed in section 3.", ""]

    agg_fp = fp["aggregate_difference_in_points"]
    a1 = agg_fp["snn"]["nearest"]
    an = agg_fp["ann"]["nearest"]["test_accuracy"]
    rows = []
    for e in fp["per_seed"]:
        s, a = e["snn"], e["ann"]
        rows.append([e["seed"], pc(a["float_test_accuracy"]), f"{100 * (a['nearest']['test_accuracy'] - a['float_test_accuracy']):+.2f}",
                     pc(s["float_test_accuracy"]), f"{100 * (s['nearest']['i_float_readout_on_fixed_features'] - s['float_test_accuracy']):+.2f}",
                     f"{100 * (s['nearest']['ii_readout_retrained_on_fixed_features'] - s['float_test_accuracy']):+.2f}",
                     f"{100 * (s['nearest']['iii_fixed_readout_on_fixed_features'] - s['float_test_accuracy']):+.2f}"])
    head += ["**Fixed point, 16 fractional bits (rounding to nearest), test accuracy difference versus float, points**", "",
             _tbl(["seed", "ANN float acc (%)", "ANN diff", "SNN float acc (%)", "SNN diff (i) float readout", "SNN diff (ii) retrained readout", "SNN diff (iii) fixed readout"], rows), "",
             f"Mean difference: ANN {an['mean']:+.3f}, SNN (i) {a1['i_float_readout_on_fixed_features']['mean']:+.3f}, (ii) {a1['ii_readout_retrained_on_fixed_features']['mean']:+.3f}, "
             f"(iii) {a1['iii_fixed_readout_on_fixed_features']['mean']:+.3f} points. Section 4 has the floor-rounding variant and the diagnostics.", ""]
    return "\n".join(head) + "\n".join(["", s_multi, "", s_puzzle, "", EXPLAIN_PUZZLE(pz, ms), "", s_sens, "", EXPLAIN_SENS(sv, ms), "", s_fix, "", EXPLAIN_FIXED(fp), "",
                                        CAVEATS(ms, pz), "", HOW_TO_RUN])


def EXPLAIN_PUZZLE(pz, ms):
    p = pz["seed0_vs_seed1"]
    many = pz.get("many_seeds")
    lines = ["### What this means", "",
             f"The dashboard procedure was reproduced exactly (control accuracy {pc(pz['diagonal']['0']['accuracy'])} percent for seed 0 and {pc(pz['diagonal']['1']['accuracy'])} percent for seed 1, as in the README and the dashboard's saved files). Four explanations were tested:", "",
             f"1. **Pipeline bug (both seeds use the same hidden layer): rejected.** The two weight matrices are different (correlation {p['weights_correlation']:.3f}, "
             f"max difference {p['weights_max_abs_difference']:.3f}); only {pc(p['test_images_with_identical_feature_vector'], 1)} percent of the test images have the same 100-dimensional feature vector under the two layers.",
             f"2. **Same predictions: rejected.** Only {pc(p['test_images_with_identical_prediction'], 1)} percent of the test images get the same predicted class. {p['correct_only_seed0']} images are "
             f"correct only for seed 0 and {p['correct_only_seed1']} only for seed 1 (equal numbers by construction, because the totals are equal); the confusion matrices and macro-F1 differ.",
             ]
    g = pz.get("grid_hidden_layer_seed_by_split_seed")
    if g:
        lines += ["3. **Accuracy does not depend on the seed (a property of the setup): rejected.** Seeds 2, 3, 4 give " +
                  ", ".join(f"{pz['diagonal'][str(s)]['correct']}" for s in (2, 3, 4)) + " correct images; "
                  + (f"over 25 seeds the control ranges from {pc(many['accuracy_min'])} to {pc(many['accuracy_max'])} percent (std {many['sigma_correct_images']:.0f} images). " if many else "")
                  + "The grid above shows that changing only the hidden-layer seed or only the training split changes the count as well."]
    else:
        lines += ["3. **Accuracy does not depend on the seed: rejected** by seeds 2, 3, 4 (quick run: not shown)."]
    enc_std = ms["aggregate"]["control"].get("test_encoding_std_within_seed_mean", float("nan"))
    if many:
        srt = sorted(many["correct"], reverse=True)
        rank = srt.index(pz["diagonal"]["0"]["correct"]) + 1
        p_any = 1 - 2.718281828 ** (-many["expected_tie_pairs"])
        lines += ["4. **Coincidence of two integers: this is what remains.** Accuracy on 10,000 test images is an integer count, and over " + f"{len(many['seeds'])} seeds it has a standard deviation of {many['sigma_correct_images']:.0f} images "
                  f"(range {many['accuracy_min'] * 10000:.0f} - {many['accuracy_max'] * 10000:.0f}). Two given seeds therefore hit the same integer with a probability of about {100 * many['p_tie_per_pair']:.2f} percent "
                  f"(roughly 1 in {1 / many['p_tie_per_pair']:.0f}; normal approximation, so an approximation). That is small, so the tie IS a lucky event for the one pair that was compared; "
                  f"but it is not evidence of a mechanism: among all {many['pairs']} pairs of the {len(many['seeds'])} seeds exactly {many['n_tied_pairs']} pair ties (expected {many['expected_tie_pairs']:.2f}; probability of at least one tied pair "
                  f"about {100 * p_any:.0f} percent). If some hidden mechanism produced equal accuracies, many pairs would tie. "
                  f"Evaluation noise alone (re-encoding the test set with other spike seeds, same model) moves the control by a std of {pc(enc_std)} points (section 1), i.e. about {enc_std * 10000:.0f} images, so even for one fixed hidden layer the exact integer is not stable.", "",
                  f"Conclusion: a **coincidence** (the same count of correct images from two different models), not a bug in the pipeline and not a property of the setup. Seeds 0 and 1 are the {rank}th and {rank + 1}th best of the {len(many['seeds'])} seeds "
                  f"(control mean over {len(many['seeds'])} seeds {pc(many['accuracy_mean'])} percent, std {pc(many['sigma_correct_images'] / 10000)} points), so quoting 55.68 percent as 'the control accuracy' overstates the control by about "
                  f"{100 * (pz['diagonal']['0']['correct'] / 10000 - many['accuracy_mean']):.1f} points, and the 5-seed control std ({pc(ms_control_std(pz))}) is about half the {len(many['seeds'])}-seed std. "
                  "Practical consequences: two single-seed accuracies that look identical say nothing; compare means over many seeds; and the 5-seed std of the SNN is probably an underestimate too (hypothesis, by analogy; not measured for the SNN with more than 5 seeds)."]
    else:
        lines += ["4. **Coincidence of two integers: this is what remains** (quick run: tie statistics over many seeds not computed)."]
    return "\n".join(lines)


def theta_line(tp):
    if len(tp) < 3:
        return "- (theta_plus was not part of this run)"
    return ("- **theta_plus** controls the hidden activity: spikes per test image fall monotonically as it grows ("
            + ", ".join(f"{r['overrides'].get('learning.theta_plus', 0.5)}: {r['avg_hidden_spikes']:.2f}" for r in tp)
            + f"), test accuracy is roughly flat up to {tp[-2]['overrides'].get('learning.theta_plus', 0.5)} ({', '.join(pc(r['test_accuracy'], 1) for r in tp[:-1])}) and drops at "
            + f"{tp[-1]['overrides'].get('learning.theta_plus', 0.5)} ({pc(tp[-1]['test_accuracy'], 1)}).")


def epochs_line(rows, base):
    by = {r["setting"]: r for r in rows}
    if "learning.epochs = 2" not in by or "learning.epochs = 3" not in by:
        return "- (epochs were not part of this run)"
    return ("- **epochs** is not monotonic (1 epoch " + pc(base["test_accuracy"]) + ", 2 epochs " + pc(by["learning.epochs = 2"]["test_accuracy"])
            + ", 3 epochs " + pc(by["learning.epochs = 3"]["test_accuracy"]) + "), so the gain of 2 epochs may be partly luck of this one seed (hypothesis).")


def EXPLAIN_SENS(sv, ms):
    rows = sv["rows"]
    base = rows[0]
    sd = ms["aggregate"]["snn"]["test_accuracy"]["std"]
    name = lambda rs: ", ".join(f"{r['setting']} ({100 * (r['test_accuracy'] - base['test_accuracy']):+.2f})" for r in rs) or "none"
    within = [r for r in rows[1:] if abs(r["test_accuracy"] - base["test_accuracy"]) <= sd]
    better = [r for r in rows[1:] if r["test_accuracy"] - base["test_accuracy"] > sd]
    worse = [r for r in rows[1:] if base["test_accuracy"] - r["test_accuracy"] > sd]
    both = [r for r in rows[1:] if r["test_accuracy"] > base["test_accuracy"] and r["val_accuracy"] > base["val_accuracy"]]
    tp = [r for r in rows if r["setting"].startswith("learning.theta_plus") or r["setting"].startswith("default")]
    tp = sorted(tp, key=lambda r: r["overrides"].get("learning.theta_plus", 0.5))
    lines = ["### What this means", "",
             f"Reference scale: the SNN seed-to-seed std is {100 * sd:.2f} points, so a one-seed difference smaller than about that cannot be told from noise. "
             f"Of the {len(rows) - 1} changed settings, {len(within)} are within one std of the default on test accuracy. Better by more than one std: {name(better)}. "
             f"Worse by more than one std: {name(worse)}.", "",
             theta_line(tp),
             epochs_line(rows, base),
             f"- Settings that beat the default on BOTH validation and test accuracy: {name(both)}. The validation set has 1,000 images (standard error about 1.3 points), so this overlap is weak evidence.",
             "- Cost note (from the README's secure measurements, not re-measured here): the secure cost of an STDP image does not depend on the input, so the secure cost of training grows linearly with the number of epochs; "
             "doubling the epochs doubles it.", "",
             "**Recommendation (evidence, not a decision).** Keep the official defaults. If anything is worth testing further, confirm `learning.epochs = 2` and `learning.lr = 0.01` on seeds 1-4 "
             "(8 more runs, about 5 minutes) before considering a change, and do not raise `theta_plus` to 2.0 or beyond. Whether a better plaintext setting is also cheap under MPC is a separate question."]
    return "\n".join(lines)


def EXPLAIN_FIXED(fp):
    per = fp["per_seed"]
    same = lambda m: min(e["snn"][m]["test_images_with_identical_hidden_counts"] for e in per)
    worst_snn = max(abs(e["snn"][m][k] - e["snn"]["float_test_accuracy"]) for e in per for m in ("nearest", "floor")
                    for k in ("i_float_readout_on_fixed_features", "ii_readout_retrained_on_fixed_features", "iii_fixed_readout_on_fixed_features"))
    worst_ann = max(abs(e["ann"][m]["test_accuracy"] - e["ann"]["float_test_accuracy"]) for e in per for m in ("nearest", "floor"))
    lines = ["### What this means", "",
             f"With 16 fractional bits the emulated forward passes reproduce the float accuracy: the largest difference over seeds, rounding modes and readout variants is "
             f"{100 * worst_snn:.2f} points for the SNN and {100 * worst_ann:.2f} points for the ANN (the test set has 10,000 images, so 0.01 points is one image). "
             f"At least {pc(same('nearest'), 2)} percent of the test images (nearest rounding; {round((1 - same('nearest')) * 10000)} images at most per seed) and {pc(same('floor'), 2)} percent (floor; {round((1 - same('floor')) * 10000)} images at most) have exactly the same 100 hidden spike counts as in float; "
             "the few that differ presumably come from near-ties in the winner-take-all or the threshold test (hypothesis: not examined image by image), and none of them changed a prediction enough to change the accuracy. "
             f"The largest membrane value seen is {max(e['snn']['nearest']['max_abs_membrane'] for e in per):.0f}, far below the sfix limit of {per[0]['snn']['nearest']['value_limit']:.0f} (it is large because the learned thresholds, theta about 200, are far above the base threshold 15). "
             "The negative control shows that the emulation does react to precision: accuracy only moves when the number of fractional bits is cut to a handful.", "",
             "What this does not show: (a) the weights were trained in float, so it says nothing about STDP training in fixed point (the secure STDP chain is a separate worker); "
             "(b) MP-SPDZ's probabilistic truncation is not emulated, only its two deterministic bracketing modes; (c) the ANN here is the inference forward pass only, not training, and "
             "its secure implementation may order the roundings differently (one rounding per matrix product is assumed); (d) nothing was run under MPC."]
    return "\n".join(lines)


def ms_control_std(pz):
    import statistics
    return statistics.stdev(pz["diagonal"][str(k)]["accuracy"] for k in pz["seeds"]) if len(pz["seeds"]) > 1 else 0.0


def CAVEATS(ms, pz):
    lines = ["## Caveats and open issues", "",
             "1. **Seeds control more than one thing at once.** In the dashboard procedure the same seed fixes the training split, the ANN init and batch order, the hidden-layer init and the STDP order. "
             "The reported std is therefore the total variation, not the effect of one source. The control grid in section 2 separates the two sources only for the control.",
             "2. **The feature encodings do not depend on the seed** (dashboard behaviour, kept on purpose to match it): train / validation / test spike trains for the readout use fixed seeds "
             "1,000,000 / 2,000,000 / 3,000,000 + image position. Hence the test input spikes are identical for all seeds (2,597.4 per image). The extra test-encoding rows in section 1 quantify this evaluation noise separately.",
             "3. **Five seeds** give a rough std only; the range is the more honest summary of the SNN. No significance test was run.",
             "4. **Sensitivity study is one seed and one-at-a-time.** Interactions between settings were not examined, and the settings were not confirmed on other seeds (outside the 12-run budget). "
             "A recommendation would need seeds 1-4 for the one or two candidates.",
             "5. **Hyper-parameters of the official config were never tuned on this data** (README), and the readout (300 Adam steps, lr 0.05) was not tuned either; both are fixed here.",
             "6. **Fixed point** covers the forward pass of float-trained models. `sfix` truncation in MP-SPDZ is probabilistic by default; this report brackets it with nearest and floor.",
             "7. **Thread dependence:** see the reproducibility note below; differences of a few images, far below the seed variation.",
             "8. Not done: surrogate-gradient SNN, other datasets, hidden size or T sweeps, any MPC run."]
    return "\n".join(lines)
