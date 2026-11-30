"""
Stage 5 (worker F): turn the JSON files of results/experiments/optimisation/ into the Markdown tables of docs/reports/optimisation.md.

    .venv/bin/python experiments/optimisation/summarise.py > results/experiments/optimisation/tables.md

Nothing is computed here that is not in a JSON file; "derived" columns are plain arithmetic and are labelled.
"""

import json
import statistics
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent.parent / "results" / "experiments" / "optimisation"
CHAIN = Path(__file__).resolve().parent.parent.parent / "results" / "experiments" / "secure_chain"
MB = 1e6


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def profile_stdp():
    d = load("profile_stdp.json")
    if not d:
        return
    print("### Profile of one secure STDP image (mpc/secure_stdp.mpc, measured)\n")
    print("| operation | per image (MB) | share | rounds, default batch | rounds, `-b 1000000` |")
    print("|---|---:|---:|---:|---:|")
    tot = d["total_default"]["global_bytes"]
    for r in sorted(d["rows"], key=lambda r: -r["bytes_per_image"]):
        print(f"| {r['name']} | {r['bytes_per_image'] / MB:.2f} | {100 * r['bytes_per_image'] / tot:.1f} % | "
              f"{r['rounds_default_per_image']:,} | {r['rounds_big_per_image']:,} |")
    print(f"| **whole image (run - base)** | **{tot / MB:.2f}** | | **{d['total_default']['rounds']:,}** | **{d['total_big']['rounds']:,}** |")
    print(f"\nSum of the parts: {d['sum_of_parts_bytes'] / MB:.2f} MB. Inputs shared once: {d['inputs_bytes'] / MB:.2f} MB.\n")


def profile_ann():
    d = load("profile_ann.json")
    if not d:
        return
    print("### Profile of one secure ANN step (mpc/secure_ann.mpc, batch 64, measured)\n")
    print("| operation | per step (MB) | share | rounds, default | rounds, `-b 1000000` |")
    print("|---|---:|---:|---:|---:|")
    tot = d["total_default"]["global_bytes"]
    for r in sorted(d["rows"], key=lambda r: -r["bytes"]):
        print(f"| {r['name']} | {r['bytes'] / MB:.2f} | {100 * r['bytes'] / tot:.1f} % | {r['rounds_default']:,} | {r['rounds_big']:,} |")
    print(f"| **whole step** | **{tot / MB:.2f}** | | **{d['total_default']['rounds']:,}** | **{d['total_big']['rounds']:,}** |\n")


def ablation(n):
    d = load(f"ablation_N{n}.json")
    if not d:
        return
    base = d.get("base")
    print(f"### Variants on {n} real image(s), start state = untrained 784-100 layer (measured)\n")
    print("| variant (flags) | MB per image | vs base (derived) | rounds default / big (whole run) | winner mismatches | max weight error | mean weight error |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k, v in d.items():
        if k.startswith("SUPERSEDED"):
            continue
        c = v["costs"]
        b = c["default"]["global_bytes"] / v["images"]
        rel = f"{b / (base['costs']['default']['global_bytes'] / base['images']):.2f}x" if base else ""
        ck = v.get("check", {})
        print(f"| {k} | {b / MB:.1f} | {rel} | {c['default']['rounds']:,} / {c['big']['rounds']:,} | {ck.get('winner_mismatches', '')} | "
              f"{ck.get('free', {}).get('max_weight_error', float('nan')):.2e} | {ck.get('free', {}).get('mean_weight_error', float('nan')):.2e} |")
    print()


def plaintext_variants():
    d = load("plaintext_variants.json")
    if not d:
        return
    seeds = sorted({v["seed"] for v in d.values()})
    names = ["base", "nt", "cl", "k5", "k25", "win", "never"]
    print("### Accuracy of the plaintext STDP variants (full 10,000-image test set, percent; measured)\n")
    print("| variant | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | mean diff vs base (same seeds) | largest weight seen |")
    print("|---|" + "---:|" * (len(seeds) + 3))
    base = {s: d[f"base_seed{s}"]["test_accuracy"] for s in seeds if f"base_seed{s}" in d}
    for n in names:
        row = {s: d[f"{n}_seed{s}"] for s in seeds if f"{n}_seed{s}" in d}
        if not row:
            continue
        acc = [100 * row[s]["test_accuracy"] if s in row else None for s in seeds]
        have = [s for s in seeds if s in row and s in base]
        diff = statistics.mean(100 * (row[s]["test_accuracy"] - base[s]) for s in have) if have else float("nan")
        mean = statistics.mean(a for a in acc if a is not None)
        mw = max(v["max_weight"] for v in row.values())
        print(f"| {n} | " + " | ".join("" if a is None else f"{a:.2f}" for a in acc) + f" | {mean:.2f} | {diff:+.2f} | {mw:.2f} |")
    print()


def ann_trunc():
    d = load("ann_truncation.json")
    if not d:
        return
    print("### Secure ANN step under truncation options (batch 64, measured)\n")
    print("| option | step (MB) | weight update alone (MB) | rounds default / big (step) | z2 error vs float (LSB) | pred. agree |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, v in d.items():
        c = v["costs"]
        print(f"| {k} | {c['default']['step_bytes'] / MB:.1f} | {c['default']['update_bytes'] / MB:.1f} | "
              f"{c['default']['step_rounds']} / {c['big']['step_rounds']} | {v['check']['z2_vs_float_lsb']:.0f} | {v['check']['pred_agree_with_float']:.2f} |")
    print()


if __name__ == "__main__":
    profile_stdp()
    profile_ann()
    for n in (1, 5, 20, 100):
        ablation(n)
    plaintext_variants()
    ann_trunc()
