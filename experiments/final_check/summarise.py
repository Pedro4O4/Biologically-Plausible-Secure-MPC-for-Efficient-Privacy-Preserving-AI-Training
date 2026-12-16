"""
Final check, summary: reads what the final-check run measured (the sandbox) and the numbers measured earlier (this repository's
results/experiments/...), and writes
    - a table of the four systems (accuracy, runtime, communication) for the thesis,
    - every earlier number next to the new one, with a verdict,
    - the optimisation ablation, the cost of the basic operations, the cost ratios.
Standard library only. Nothing is invented: a number that was not measured is shown as "-" and listed under "Problems".

Verdicts:  same        equal (exact quantities: bytes, rounds) or within 0.05 points (accuracy of a deterministic computation)
           close       within 0.3 points (accuracy of a run with MP-SPDZ's random truncation; two runs are not bit-identical)
           DIFFERENT   outside that: look at it before writing the number down
           x1.23       a time, new / earlier (machine state differs: seconds are not exact)
           info        a number that is expected to vary a little from run to run
"""

import json
import statistics
from pathlib import Path


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def dig(d, *keys):
    for k in keys:
        try:
            d = d[k]
        except (KeyError, IndexError, TypeError):
            return None
    return d


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def spread(v):
    v = [x for x in v if x is not None]
    return (min(v), max(v)) if v else (None, None)


# ---------------------------------------------------------------- formatting
def n_(v):
    return "-" if v is None else f"{v:,.0f}"


def pct(v, d=2):
    return "-" if v is None else f"{100 * v:.{d}f} %"


def gb(v, d=2):
    return "-" if v is None else f"{v / 1e9:,.{d}f} GB"


def mb(v, d=1):
    return "-" if v is None else f"{v / 1e6:,.{d}f} MB"


def kb(v, d=0):
    return "-" if v is None else f"{v / 1e3:,.{d}f} KB"


def secs(v):
    if v is None:
        return "-"
    return f"{v:,.1f} s" if v < 600 else f"{v:,.0f} s ({v / 60:,.0f} min)"


def f4(v):
    return "-" if v is None else f"{v:.4f}"


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def verdict(kind, old, new):
    if new is None:
        return "MISSING"
    if old is None:
        return "no earlier value"
    if kind == "exact":
        return "same" if old == new else "DIFFERENT"
    if kind == "acc_det":
        return "same" if abs(new - old) <= 0.0005 else "DIFFERENT"
    if kind == "acc_secure":
        d = abs(new - old)
        return "same" if d <= 0.0005 else ("close" if d <= 0.003 else "DIFFERENT")
    if kind == "rel":                                     # 2 %: a quantity that depends on the model or the batch a little
        return "same" if abs(new - old) <= 0.02 * abs(old) else "DIFFERENT"
    if kind == "time":
        if not old:
            return "-"
        r = new / old
        return f"x{r:.2f}" + ("" if 0.67 <= r <= 1.5 else "  (machine state differs?)")
    return "info"


class Report:
    def __init__(self):
        self.rows = []                    # (section, label, old_str, new_str, verdict)
        self.problems = []

    def add(self, section, label, old, new, kind, fmt=n_):
        v = verdict(kind, old, new)
        self.rows.append((section, label, fmt(old), fmt(new), v))
        return v

    def problem(self, text):
        self.problems.append(text)

    def counts(self):
        c = {}
        for *_, v in self.rows:
            key = "time" if v.startswith("x") else ("same" if v == "same" else v.split("  ")[0])
            c[key] = c.get(key, 0) + 1
        return c


def safe(rep, name):
    def deco(fn):
        try:
            fn()
        except Exception as e:                            # a missing or odd file must not stop the rest of the summary
            rep.problem(f"{name}: {type(e).__name__}: {e}")
        return fn
    return deco


# ---------------------------------------------------------------- the build
def build(sb, ref, smoke=False, driver_state=None, meta=None):
    """sb: the sandbox root of the final check; ref: this repository's root (the earlier numbers). Returns (markdown, data)."""
    sb, ref = Path(sb), Path(ref)
    S = lambda *p: sb.joinpath("results", *p)
    R = lambda *p: ref.joinpath("results", *p)
    rep = Report()
    T = {}                                                # the numbers of the four-system table, also written to the json

    e2e_dir = "N100_b50" if smoke else "N5000_b500"
    full_name = "full_N100_test100.json" if smoke else "full_N5000_test10000.json"
    ntr, nte = (100, 100) if smoke else (5000, 10000)

    pt_new = jload(S("final_check", "plaintext.json"))
    pt_old = jload(R("experiments", "plaintext", "multiseed.json"))
    ops_new = jload(S("experiments", "recording", "phase5.json"))
    ops_old = jload(R("experiments", "recording", "phase5.json"))
    abl_new = jload(S("experiments", "optimisation", "ablation_N1.json"))
    abl_old = jload(R("experiments", "optimisation", "ablation_N1.json"))
    ann1_new = [x for x in (jload(S("final_check", f"ann_1epoch_run{i}.json")) for i in (1, 2, 3)) if x]
    ann20_new = jload(S("final_check", "ann_20epoch.json"))
    ann1_old = jload(R("experiments", "secure_ann", "train_check_1epoch.json"))
    ann1_old_train = jload(R("experiments", "secure_ann", "train_1epoch_784-100-10_b64.json"))
    ann20_old = jload(R("experiments", "secure_ann", "train_20epoch_784-100-10_b64.json"))
    inf_new = jload(S("final_check", "ann_infer.json"))
    inf_old = jload(R("experiments", "secure_ann", "full_784-100-10_b64.json"))
    chain_new = jload(S("experiments", "end_to_end", e2e_dir, "secure_default.json"))
    chain_old = jload(R("experiments", "end_to_end", "N5000_b500", "secure_default.json"))
    full_new = jload(S("experiments", "secure_pipeline", full_name))
    full_old = jload(R("experiments", "secure_pipeline", "full_N5000_test10000.json"))

    # ---------------------------------------------------------- plaintext
    @safe(rep, "plaintext")
    def _():
        if not pt_new:
            rep.problem("plaintext: no plaintext.json (stage not run or failed)")
            return
        an, sn = pt_new["aggregate"]["ann"], pt_new["aggregate"]["snn"]
        T["plaintext_ann"] = {"accuracy_mean": an["test_accuracy"]["mean"], "accuracy_std": an["test_accuracy"]["std"],
                              "f1_mean": an["test_macro_f1"]["mean"], "train_seconds": an["train_seconds"]["mean"],
                              "inference_seconds": an["inference_seconds_test_set"]["mean"], "seeds": an["test_accuracy"]["n"]}
        T["plaintext_snn"] = {"accuracy_mean": sn["test_accuracy"]["mean"], "accuracy_std": sn["test_accuracy"]["std"],
                              "f1_mean": sn["test_macro_f1"]["mean"], "train_seconds": sn["train_total_seconds"]["mean"],
                              "stdp_seconds": sn["stdp_seconds"]["mean"],
                              "inference_seconds": sn["inference_total_seconds"]["mean"], "seeds": sn["test_accuracy"]["n"]}
        if smoke or not pt_old:
            return
        o = pt_old["aggregate"]
        for name, key in (("plaintext ANN", "ann"), ("plaintext SNN", "snn")):
            new = pt_new["aggregate"][key]
            rep.add("Plaintext", f"{name}: test accuracy, mean of 5 seeds", dig(o, key, "test_accuracy", "mean"), new["test_accuracy"]["mean"], "acc_det", pct)
            rep.add("Plaintext", f"{name}: test accuracy, std over seeds", dig(o, key, "test_accuracy", "std"), new["test_accuracy"]["std"], "acc_det", pct)
            rep.add("Plaintext", f"{name}: macro-F1, mean", dig(o, key, "test_macro_f1", "mean"), new["test_macro_f1"]["mean"], "acc_det", pct)
            diff = 0
            for ps_new in pt_new["per_seed"]:
                ps_old = next((p for p in pt_old["per_seed"] if p["seed"] == ps_new["seed"]), None)
                if ps_old and abs(ps_old[key]["test_accuracy"] - ps_new[key]["test_accuracy"]) > 0.0005:
                    diff += 1
            rep.add("Plaintext", f"{name}: seeds whose accuracy differs by more than 0.05 points", 0, diff, "exact")
        t_old_ann = mean([p["ann"]["train_seconds"] for p in pt_old["per_seed"]])
        t_old_stdp = mean([p["snn"]["stdp"]["seconds"] for p in pt_old["per_seed"]])
        rep.add("Plaintext", "ANN training time (20 epochs), mean", t_old_ann, T["plaintext_ann"]["train_seconds"], "time", secs)
        rep.add("Plaintext", "SNN STDP time (5,000 images), mean", t_old_stdp, T["plaintext_snn"]["stdp_seconds"], "time", secs)

    # ---------------------------------------------------------- basic operations
    @safe(rep, "operations")
    def _():
        if not ops_new:
            rep.problem("operations: no phase5.json (stage not run or failed)")
            return
        T["ops"] = ops_new["ops"]
        for conv in ("default", "big"):
            for op in ("add", "mul", "cmp"):
                n = dig(ops_new, "ops", conv, "cost", op)
                o = dig(ops_old, "ops", conv, "cost", op) if ops_old else None
                for what, key in (("bytes", "global_bytes"), ("rounds", "rounds")):
                    rep.add("Basic operations (two secret 64-bit numbers)", f"{op}: {what} ({conv} preprocessing batch)",
                            dig(o, key), dig(n, key), "exact")

    # ---------------------------------------------------------- optimisation ablation
    abl_rows = []

    @safe(rep, "ablation")
    def _():
        if not abl_new:
            rep.problem("ablation: no ablation_N1.json (stage not run or failed)")
            return
        base = dig(abl_new, "base", "per_image", "default", "global_bytes")
        names = {"tl": "trace and learning rate as public constants", "ck": "24-bit comparisons in the clamp",
                 "wp": "pending write-back", "nt": "rescale only the columns that won"}
        final = "tl+ck+wp+nt"
        for v, row in abl_new.items():
            if v.startswith("SUPERSEDED"):
                continue
            b = dig(row, "per_image", "default", "global_bytes")
            r = dig(row, "per_image", "default", "rounds")
            o = dig(abl_old, v, "per_image", "default", "global_bytes") if abl_old else None
            ro = dig(abl_old, v, "per_image", "default", "rounds") if abl_old else None
            mism = dig(row, "check", "winner_mismatches")
            abl_rows.append({"variant": v, "bytes": b, "rounds": r, "vs_base": (b / base if base and b else None), "mismatches": mism,
                             "bytes_earlier": o, "rounds_earlier": ro})
            if not smoke:
                rep.add("Optimisation ablation (one secure STDP image)", f"{v}: bytes", o, b, "exact", mb)
        T["ablation"] = abl_rows
        f_b = dig(abl_new, final, "per_image", "default", "global_bytes")
        T["ablation_saving"] = {"base": base, "final": f_b, "ratio": (base / f_b if base and f_b else None),
                                "removed_one_at_a_time": {k: (dig(abl_new, "+".join(x for x in final.split("+") if x != k), "per_image", "default", "global_bytes"))
                                                          for k in names}}

    # ---------------------------------------------------------- secure ANN training
    @safe(rep, "secure ANN training")
    def _():
        if not ann1_new:
            rep.problem("secure ANN: no 1-epoch run (stage not run or failed)")
        else:
            accs = [dig(x, "accuracy", "test", "secure_trained") for x in ann1_new]
            T["secure_ann_1ep"] = {"runs": len(ann1_new), "accuracy_mean": mean(accs), "accuracy_min": spread(accs)[0], "accuracy_max": spread(accs)[1],
                                   "global_bytes": ann1_new[0]["measured_cost_of_the_whole_run"]["global_bytes"],
                                   "rounds": ann1_new[0]["measured_cost_of_the_whole_run"]["rounds"],
                                   "seconds": mean([x["run_seconds_on_this_machine"] for x in ann1_new]),
                                   "bytes_equal_in_all_runs": len({x["measured_cost_of_the_whole_run"]["global_bytes"] for x in ann1_new}) == 1}
            if not smoke:
                for i, x in enumerate(ann1_new, 1):
                    c, o = x["measured_cost_of_the_whole_run"], ann1_old["measured_cost_of_the_whole_run"]
                    rep.add("Secure ANN, 1 epoch (784-100-10, batch 64, 4,992 samples)", f"run {i}: test accuracy of the trained model",
                            dig(ann1_old, "accuracy", "test", "secure_trained"), dig(x, "accuracy", "test", "secure_trained"), "acc_secure", pct)
                    rep.add("Secure ANN, 1 epoch (784-100-10, batch 64, 4,992 samples)", f"run {i}: bytes", o["global_bytes"], c["global_bytes"], "exact", n_)
                    rep.add("Secure ANN, 1 epoch (784-100-10, batch 64, 4,992 samples)", f"run {i}: rounds", o["rounds"], c["rounds"], "exact", n_)
                    rep.add("Secure ANN, 1 epoch (784-100-10, batch 64, 4,992 samples)", f"run {i}: run time", ann1_old["run_seconds_on_this_machine"],
                            x["run_seconds_on_this_machine"], "time", secs)

    @safe(rep, "secure ANN training, 20 epochs")
    def _():
        if ann20_new:
            c = ann20_new["measured_cost_of_the_whole_run"]
            T["secure_ann_20ep"] = {"accuracy": dig(ann20_new, "accuracy", "test", "secure_trained"),
                                    "accuracy_fixed_emulation": dig(ann20_new, "accuracy", "test", "fixed_emulation_trained"),
                                    "accuracy_float": dig(ann20_new, "accuracy", "test", "float_trained"),
                                    "global_bytes": c["global_bytes"], "rounds": c["rounds"], "seconds": ann20_new["run_seconds_on_this_machine"],
                                    "peak_rss_mb_sum": ann20_new.get("peak_rss_mb_sum")}
            if not smoke and ann20_old:
                s = "Secure ANN, 20 epochs (99,840 samples)"
                o = ann20_old["measured_cost_of_the_whole_run"]
                rep.add(s, "test accuracy of the trained model", dig(ann20_old, "accuracy", "test", "secure_trained"), dig(ann20_new, "accuracy", "test", "secure_trained"), "acc_secure", pct)
                rep.add(s, "test accuracy, fixed-point emulation of the same training", dig(ann20_old, "accuracy", "test", "fixed_emulation_trained"),
                        dig(ann20_new, "accuracy", "test", "fixed_emulation_trained"), "acc_secure", pct)
                rep.add(s, "test accuracy, float training", dig(ann20_old, "accuracy", "test", "float_trained"), dig(ann20_new, "accuracy", "test", "float_trained"), "acc_det", pct)
                rep.add(s, "bytes", o["global_bytes"], c["global_bytes"], "exact", n_)
                rep.add(s, "rounds", o["rounds"], c["rounds"], "exact", n_)
                rep.add(s, "run time", ann20_old["run_seconds_on_this_machine"], ann20_new["run_seconds_on_this_machine"], "time", secs)
        elif not smoke:
            rep.problem("secure ANN: no 20-epoch run (stage not run or failed)")

    # ---------------------------------------------------------- secure ANN inference
    @safe(rep, "secure ANN inference")
    def _():
        if not inf_new:
            rep.problem("secure ANN inference: no ann_infer.json (stage not run or failed)")
            return
        tot = inf_new["total"]
        T["secure_ann_inference"] = {"images": inf_new["images"], "accuracy": inf_new["accuracy"]["secure_inference"],
                                     "accuracy_emulation": inf_new["accuracy"]["plaintext_fixed_point_emulation"],
                                     "accuracy_float": inf_new["accuracy"]["plaintext_float"],
                                     "differ_from_emulation": inf_new["predictions_differ"]["secure_vs_fixed_point_emulation"],
                                     "differ_from_float": inf_new["predictions_differ"]["secure_vs_float"],
                                     "global_bytes_total": tot["global_bytes"], "bytes_per_image": inf_new["per_image"]["global_bytes"],
                                     "rounds_per_block": inf_new["per_image"]["rounds_per_block"], "block": inf_new["block"],
                                     "wall_seconds": tot["wall_seconds"], "mpspdz_seconds": tot["mpspdz_seconds_minus_base"]}
        if smoke:
            return
        s = "Secure ANN inference"
        old_per = dig(inf_old, "inference", "per_batch", "global_bytes")
        old_per = old_per / 64 if old_per else None
        rep.add(s, "bytes per image (earlier: untrained model, batch 64; now: trained model, batch 500)", old_per, inf_new["per_image"]["global_bytes"], "rel", kb)
        rep.add(s, "accuracy of the secure inference, 10,000 test images (earlier: trained model opened and run in plaintext emulation)",
                dig(ann20_old, "accuracy", "test", "secure_trained"), inf_new["accuracy"]["secure_inference"], "acc_secure", pct)
        rep.add(s, "predictions that differ from the plaintext fixed-point emulation", None, inf_new["predictions_differ"]["secure_vs_fixed_point_emulation"], "info")

    # ---------------------------------------------------------- secure SNN
    chain_bytes = chain_rounds = feat_bytes = feat_rounds = ro_bytes = ro_rounds = test_bytes = test_rounds = None
    sec_chain = sec_feat = sec_train = sec_test = None

    @safe(rep, "secure SNN")
    def _():
        nonlocal chain_bytes, chain_rounds, feat_bytes, feat_rounds, ro_bytes, ro_rounds, test_bytes, test_rounds
        nonlocal sec_chain, sec_feat, sec_train, sec_test
        if not chain_new:
            rep.problem("secure SNN: no STDP chain result (stage not run or failed)")
        else:
            t, a = chain_new["totals"], chain_new["audit"]
            chain_bytes = t["global_bytes"] + t.get("inputs_and_io_bytes", 0)
            chain_rounds = t["rounds"] + t.get("inputs_and_io_rounds", 0)
            sec_chain = t["chain_seconds_one_machine"]
            s = "Secure SNN: STDP training on shares"
            if not smoke and chain_old:
                to, ao = chain_old["totals"], chain_old["audit"]
                rep.add(s, "bytes (the chain)", to["global_bytes"], t["global_bytes"], "exact", n_)
                rep.add(s, "rounds (the chain)", to["rounds"], t["rounds"], "exact", n_)
                rep.add(s, "bytes per image", to["bytes_per_image"], t["bytes_per_image"], "exact", n_)
                rep.add(s, "chain time (one machine)", to["chain_seconds_one_machine"], t["chain_seconds_one_machine"], "time", secs)
                rep.add(s, "peak memory per party (MB)", to["peak_rss_mb_per_party_max_block"], t["peak_rss_mb_per_party_max_block"], "info", n_)
                rep.add(s, "winning steps, plaintext chain", ao["winning_steps_plain"], a["winning_steps_plain"], "exact", n_)
                rep.add(s, "winning steps, secure chain", ao["winning_steps_secure"], a["winning_steps_secure"], "info", n_)
                rep.add(s, "steps where the plaintext rule, on the secure history, picks another neuron (near ties)",
                        ao["decision_disagreements_following_secure"], a["decision_disagreements_following_secure"], "info", n_)
                rep.add(s, "smallest decision gap (plaintext)", ao["smallest_decision_gap_plain"], a["smallest_decision_gap_plain"], "info", lambda v: "-" if v is None else f"{v:.5f}")
                rep.add(s, "steps where a free-running plaintext chain picks another neuron (after the first split)",
                        ao["free_running_mismatches"], a["free_running_mismatches"], "info", n_)
                rep.add(s, "largest column-sum error after training", ao["column_sum_error_max"], a["column_sum_error_max"], "info", lambda v: "-" if v is None else f"{v:.5f}")
            T["secure_snn_chain"] = {"images": t["images"], "global_bytes": t["global_bytes"], "inputs_and_io_bytes": t.get("inputs_and_io_bytes"),
                                     "rounds": t["rounds"], "bytes_per_image": t["bytes_per_image"], "seconds": sec_chain,
                                     "peak_rss_mb_per_party": t["peak_rss_mb_per_party_max_block"],
                                     "winning_steps_plain": a["winning_steps_plain"], "winning_steps_secure": a["winning_steps_secure"],
                                     "near_tie_disagreements": a["decision_disagreements_following_secure"], "steps": a["steps"]}
        if not full_new:
            rep.problem("secure SNN: no pipeline result (stage not run or failed)")
            return
        c, sec = full_new["costs"], full_new["seconds"]
        feat, ro, pred = c["features_train_5000_images"], c["readout_training"], c["test_10000_images_counts_and_predictions"]
        feat_bytes, feat_rounds = feat["global_bytes"], feat["rounds"]
        ro_bytes, ro_rounds = ro["global_bytes"], ro["rounds"]
        test_bytes, test_rounds = pred["global_bytes"], pred["rounds"]
        fblocks = [v for k, v in sec.items() if k.startswith("fblock_")]
        pblocks = [v for k, v in sec.items() if k.startswith("pblock_")]
        sec_feat, sec_train, sec_test = sum(fblocks), sec.get("train"), sum(pblocks)
        slow = [(k, v) for k, v in sec.items() if k[:6] in ("fblock", "pblock") and v > 2 * statistics.median(fblocks if k.startswith("f") else pblocks)]
        for k, v in slow:
            rep.problem(f"secure SNN: block {k} took {v:.0f} s, more than twice the median of its kind "
                        f"({statistics.median(fblocks if k.startswith('f') else pblocks):.0f} s): the machine was busy or asleep; "
                        f"quote the time without it (test time without slow blocks is shown in the table) or run again")
        pb_clean = sum(v for v in pblocks if v <= 2 * statistics.median(pblocks))
        a = full_new["accuracy"]
        val = full_new["validation"]
        T["secure_snn_pipeline"] = {"accuracy": a["secure_pipeline"], "macro_f1": a["secure_macro_f1"],
                                    "accuracy_plain_same_model": a["plaintext_same_model_same_readout"],
                                    "accuracy_plain_stdp": a["plaintext_stdp_model_same_readout"],
                                    "predictions_differ_from_plaintext": val["predictions_secure_vs_plaintext_differ"],
                                    "hidden_spikes_per_test_image": val["hidden_spikes_per_test_image"],
                                    "features_bytes": feat_bytes, "features_rounds": feat_rounds, "features_seconds": sec_feat,
                                    "readout_bytes": ro_bytes, "readout_rounds": ro_rounds, "readout_seconds": sec_train,
                                    "test_bytes": test_bytes, "test_rounds": test_rounds, "test_seconds": sec_test,
                                    "test_seconds_without_slow_blocks": pb_clean, "test_images": nte,
                                    "bytes_per_test_image": test_bytes / nte, "bytes_per_train_image_features": feat_bytes / ntr}
        if smoke or not full_old:
            return
        s = "Secure SNN: features, readout, test (on shares)"
        o = full_old
        co = o["costs"]
        rep.add(s, "accuracy of the secure SNN, 10,000 test images", o["accuracy"]["secure_pipeline"], a["secure_pipeline"], "acc_secure", pct)
        rep.add(s, "macro-F1", o["accuracy"]["secure_macro_f1"], a["secure_macro_f1"], "acc_secure", pct)
        rep.add(s, "plaintext, same model and readout arithmetic: accuracy", o["accuracy"]["plaintext_same_model_same_readout"], a["plaintext_same_model_same_readout"], "acc_secure", pct)
        rep.add(s, "plaintext STDP on the same 5,000 images, same readout arithmetic: accuracy",
                o["accuracy"]["plaintext_stdp_model_same_readout"], a["plaintext_stdp_model_same_readout"], "acc_det", pct)
        rep.add(s, "predictions that differ from the plaintext computation with the same model", o["validation"]["predictions_secure_vs_plaintext_differ"],
                val["predictions_secure_vs_plaintext_differ"], "info", n_)
        rep.add(s, "hidden spikes per test image", o["validation"]["hidden_spikes_per_test_image"], val["hidden_spikes_per_test_image"], "info", lambda v: "-" if v is None else f"{v:.4f}")
        for label, key in (("hidden counts of the 5,000 training images", "features_train_5000_images"), ("readout training (500 steps)", "readout_training"),
                           ("counts and predictions of the 10,000 test images", "test_10000_images_counts_and_predictions")):
            rep.add(s, f"{label}: bytes", co[key]["global_bytes"], c[key]["global_bytes"], "exact", n_)
            rep.add(s, f"{label}: rounds", co[key]["rounds"], c[key]["rounds"], "exact", n_)
        so = o["seconds"]
        rep.add(s, "time: hidden counts of the training images (sum of the 10 blocks)", sum(v for k, v in so.items() if k.startswith("fblock_")), sec_feat, "time", secs)
        rep.add(s, "time: readout training", so.get("train"), sec_train, "time", secs)
        rep.add(s, "time: test predictions (sum of the 20 blocks)", sum(v for k, v in so.items() if k.startswith("pblock_")), sec_test, "time", secs)

    # ---------------------------------------------------------- the four systems
    pa, ps, a1, a20, ai = T.get("plaintext_ann"), T.get("plaintext_snn"), T.get("secure_ann_1ep"), T.get("secure_ann_20ep"), T.get("secure_ann_inference")
    sp = T.get("secure_snn_pipeline")
    snn_train_bytes = snn_train_rounds = snn_train_secs = None
    if None not in (chain_bytes, feat_bytes, ro_bytes):
        snn_train_bytes = chain_bytes + feat_bytes + ro_bytes
        snn_train_rounds = chain_rounds + feat_rounds + ro_rounds
        snn_train_secs = (sec_chain or 0) + sec_feat + (sec_train or 0)
        T["secure_snn_training_total"] = {"global_bytes": snn_train_bytes, "rounds": snn_train_rounds, "seconds": snn_train_secs}

    four = []
    four.append(["Plaintext ANN", (f"{100 * pa['accuracy_mean']:.2f} ± {100 * pa['accuracy_std']:.2f} %  ({pa['seeds']} seeds)" if pa else "-"),
                 secs(pa and pa["train_seconds"]), "0", secs(pa and pa["inference_seconds"]), "0"])
    four.append(["Plaintext SNN", (f"{100 * ps['accuracy_mean']:.2f} ± {100 * ps['accuracy_std']:.2f} %  ({ps['seeds']} seeds)" if ps else "-"),
                 secs(ps and ps["train_seconds"]), "0", secs(ps and ps["inference_seconds"]), "0"])
    four.append(["Secure ANN, 1 epoch", (f"{pct(a1['accuracy_mean'])}  ({a1['runs']} run{'s' if a1['runs'] > 1 else ''}, {pct(a1['accuracy_min'])} to {pct(a1['accuracy_max'])})" if a1 else "-"),
                 secs(a1 and a1["seconds"]), (f"{gb(a1['global_bytes'])}, {n_(a1['rounds'])} rounds" if a1 else "-"), "(see 20 epochs)", "(see 20 epochs)"])
    four.append(["Secure ANN, 20 epochs", (f"{pct(a20['accuracy'])} (model opened, evaluated in plaintext)" if a20 else "-"),
                 secs(a20 and a20["seconds"]), (f"{gb(a20['global_bytes'])}, {n_(a20['rounds'])} rounds" if a20 else "-"),
                 (f"{secs(ai['wall_seconds'])} for {n_(ai['images'])} images; accuracy {pct(ai['accuracy'])}" if ai else "-"),
                 (f"{gb(ai['global_bytes_total'])} = {kb(ai['bytes_per_image'])} per image" if ai else "-")])
    four.append(["Secure SNN", (f"{pct(sp['accuracy'])} (secure inference, 1 run)" if sp else "-"),
                 secs(snn_train_secs), (f"{gb(snn_train_bytes, 1)}, {n_(snn_train_rounds)} rounds" if snn_train_bytes else "-"),
                 (f"{secs(sp['test_seconds'])} for {n_(sp['test_images'])} images" + (f" ({secs(sp['test_seconds_without_slow_blocks'])} without slow blocks)"
                                                                                    if abs(sp['test_seconds'] - sp['test_seconds_without_slow_blocks']) > 1 else "") if sp else "-"),
                 (f"{gb(sp['test_bytes'], 1)} = {mb(sp['bytes_per_test_image'], 2)} per image" if sp else "-")])

    ratios = []
    if snn_train_bytes and a1 and a20:
        ratios += [["Secure SNN training bytes / secure ANN 1 epoch", f"{snn_train_bytes / a1['global_bytes']:.1f} x"],
                   ["Secure SNN training bytes / secure ANN 20 epochs", f"{snn_train_bytes / a20['global_bytes']:.2f} x"],
                   ["Secure SNN training time / secure ANN 1 epoch", f"{snn_train_secs / a1['seconds']:.1f} x"],
                   ["Secure SNN training time / secure ANN 20 epochs", f"{snn_train_secs / a20['seconds']:.2f} x"]]
    if sp and ai:
        ratios += [["Secure SNN inference bytes per image / secure ANN", f"{sp['bytes_per_test_image'] / ai['bytes_per_image']:.1f} x"]]
    if sp and a20:
        ratios += [["Accuracy: secure ANN 20 epochs minus secure SNN", f"{100 * (a20['accuracy'] - sp['accuracy']):.2f} points"]]
    if sp and a1:
        ratios += [["Accuracy: secure ANN 1 epoch minus secure SNN", f"{100 * (a1['accuracy_mean'] - sp['accuracy']):.2f} points"]]
    if pa and ps:
        ratios += [["Plaintext: SNN training time / ANN training time", f"{ps['train_seconds'] / pa['train_seconds']:.1f} x"],
                   ["Plaintext: SNN inference time / ANN inference time", f"{ps['inference_seconds'] / pa['inference_seconds']:.0f} x"]]
    if pa and a20:
        ratios += [["Secure ANN 20 epochs / plaintext ANN, training time", f"{a20['seconds'] / pa['train_seconds']:.0f} x"]]
    if ps and snn_train_secs:
        ratios += [["Secure SNN / plaintext SNN, training time", f"{snn_train_secs / ps['train_seconds']:.0f} x"]]

    # ---------------------------------------------------------- the document
    lines = ["# Final check of the thesis numbers", ""]
    mode = "SMOKE RUN (tiny sizes: only checks that every stage works; the numbers mean nothing)" if smoke else "FULL RUN"
    lines.append(f"**{mode}**.  " + (meta or {}).get("when", ""))
    lines += ["", "Candidate protocol throughout: MP-SPDZ `replicated-ring-party.x`, 3 parties, honest majority, **semi-honest**, 64-bit ring, fixed point with "
              "16 fractional bits, MP-SPDZ's default probabilistic truncation. All parties are processes on ONE machine: bytes and rounds are protocol "
              "quantities, **seconds are one-machine times, not network times**. Bytes are all three parties together (MP-SPDZ's \"Global data sent\").", ""]
    if driver_state:
        lines += ["## Stages", "", md(["stage", "result", "time"], [[k, "ok" if v.get("ok") else "FAILED", secs(v.get("seconds"))] for k, v in driver_state.items()]), ""]
    if not smoke:
        lines += ["## 1. The four systems (new measurements)", "",
                  md(["System", "Test accuracy", "Training time", "Training communication", "Inference time (test set)", "Inference communication"], four), "",
                  "How to read it: plaintext = no communication. Secure ANN accuracy is that of the model trained on shares and then opened (the same way for the "
                  "earlier numbers); the secure ANN inference row is a separate run that classifies the test set on shares with that model. The secure SNN "
                  "accuracy is the secure inference of the whole pipeline (the model is never opened between STDP and the predictions; "
                  "only the predicted classes are). Secure SNN training = STDP chain + hidden counts of the training images + readout training. "
                  "The plaintext ANN is trained with Adam and softmax, the secure ANN with SGD and squared error; the plaintext SNN fits its readout with "
                  "Adam, the secure SNN with squared-error SGD.", "",
                  "### Ratios", "", md(["quantity", "value"], ratios), ""]
        if T.get("ablation_saving"):
            sv = T["ablation_saving"]
            lines += ["## 2. Ablation of the STDP optimisations (one secure STDP image, bytes, default batch)", "",
                      f"Baseline {mb(sv['base'])} → best exact variant {mb(sv['final'])} = {sv['ratio']:.2f}x less." if sv.get("ratio") else "",
                      "", md(["variant", "MB per image", "vs baseline", "rounds", "winner mismatches"],
                             [[r["variant"], f"{r['bytes'] / 1e6:.1f}" if r["bytes"] else "-", f"{r['vs_base']:.2f}x" if r["vs_base"] else "-",
                               n_(r["rounds"]), r["mismatches"]] for r in abl_rows]), ""]
        lines += ["## 3. Every earlier number next to the new one", ""]
        sections = []
        for s_, *_ in rep.rows:
            if s_ not in sections:
                sections.append(s_)
        for s_ in sections:
            lines += [f"### {s_}", "", md(["quantity", "earlier", "now", "verdict"], [[l, o, nw, v] for (s2, l, o, nw, v) in rep.rows if s2 == s_]), ""]
        c = rep.counts()
        lines += ["**Tally:** " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items())), ""]
    else:
        lines += ["## Smoke results (sizes are tiny; only the fact that every stage produced numbers matters)", "",
                  "```", json.dumps({k: v for k, v in T.items() if k != "ablation"}, indent=1, default=str)[:6000], "```", ""]
    lines += ["## Problems", ""]
    lines += [f"- {p}" for p in rep.problems] if rep.problems else ["none"]
    if any(v.startswith("DIFFERENT") for *_, v in rep.rows):
        lines += ["", "**DIFFERENT rows:** " + "; ".join(f"{l} (earlier {o}, now {nw})" for (_, l, o, nw, v) in rep.rows if v.startswith("DIFFERENT"))]
    lines.append("")
    return "\n".join(lines), {"tables": T, "rows": [dict(section=a, label=b, earlier=c_, now=d, verdict=e) for (a, b, c_, d, e) in rep.rows],
                              "problems": rep.problems, "tally": rep.counts(), "mode": "smoke" if smoke else "full"}
