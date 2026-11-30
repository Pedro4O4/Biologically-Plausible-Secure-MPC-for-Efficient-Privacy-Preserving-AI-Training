# Secure STDP on a chain of images (worker C1)

Every number below was measured on this machine with MP-SPDZ `replicated-ring-party.x` (3 parties, honest majority,
semi-honest, 64-bit ring, 16 fractional bits), unless it says **estimate**. This protocol is still a *candidate* until the
supervisor approves it (`docs/supervisor-questions.md`). All parties run as processes on one machine, so **rounds and bytes
are meaningful; seconds are not a network time** (and they were taken while other workers were also using the machine).

## 1. Summary

* **It works.** N images are trained in **one** MP-SPDZ run, with `W` and `theta` staying secret-shared from one image to the
  next. N = 1, 2, 5, 20 and 100 were validated against the plaintext trainer on real MNIST images: **0 winner mismatches in
  2,500 steps (N = 100, 1,754 of them with a winner), `theta` identical, final `W` within 8.3e-4 (54 LSB) max and 2.4e-5 (1.6 LSB) mean.**
* **Cost is linear in N and independent of the data:** 5,653.4 rounds and 312.29 MB (all three parties together) per image
  (N = 100: 565,342 rounds, 31.23 GB). N = 1 reproduces the Phase 7 single image (5,655 rounds, 312.48 MB). Chaining adds nothing
  and saves nothing; the cost of the chain is N times the cost of an image.
* **Extrapolation, labelled estimate:** one epoch of 5,000 images is about **1.56 TB and 28.3 M rounds** with the default
  truncation (about **2.98 TB and 72.8 M rounds** with round-to-nearest). The measured range is N <= 100.
* **The weight error grows with N** (mean 4.5e-6 at N = 1, 2.4e-5 at N = 100). Most of the *maximum* error is **not** computation
  noise: it is the 16-bit representation of the public constant `lr = 0.02` (stored as 0.0200043, +0.021%). See section 5.
* **No winner flipped, but flips become likely on longer chains** (estimate, section 6). A secure run of thousands of images will
  probably *not* end with the bit-identical model of the plaintext run, so that comparison has to be made on accuracy.

## 2. What was built (new files only; no existing file was edited)

| File | What it is |
|---|---|
| `mpc/secure_stdp_multi.mpc` | The Phase 7 image (`mpc/secure_stdp.mpc`) inside `for_range(NI)`. Modes `full` (validation, opens things), `run` (cost run), `base` (inputs only). Optional `rn` = round-to-nearest truncation. |
| `src/mpc_train.py` | `train_secure_stdp(layer, learn, spike_list, progress, rn=False, validate=True, measure_cost=True)`, `plain_chain` (the plaintext reference, with winner forcing and per-step decision gaps), `compare`, `parse_full`, `compile_mode`. |
| `tests/test_mpc_train.py` | 14 tests: plaintext chain equals `STDPTrainer` image after image; parsing and guards; and (needs MP-SPDZ) the secure chain equals plaintext, theta is carried between images, cost does not depend on the spikes and grows linearly, `rn` runs and costs more. |
| `experiments/secure_chain/run.py` | The experiment on real MNIST (`--n 1 2 5 20 100`, `--rn`, `--no-validate`, `--tag`). |
| `experiments/secure_chain/analyze.py`, `constants.py` | Decision-gap analysis and the separation of constant-quantisation error from noise. |
| `results/experiments/secure_chain/` | `chain_N*.json` (all results), `*.pt` (final secure `W`, `theta`), `gap_analysis_N*.json`, `constants_N*.json`, logs. The dashboard state (`results/ann|stdp|readout|mpc`) was not touched. |

`.venv/bin/python -m unittest tests.test_mpc_train` passes (14 tests) and so does the whole suite (101 tests) with
`MPSPDZ_ROOT=/tmp/spdz-chain`.

## 3. How the chain works

Parties as in Phases 6 and 7: party 0 (data owner) shares the spike trains of **all** N images as one stream of N·T rows;
party 1 (model owner) shares the initial `W` (784 x 100) and `theta` (100); party 2 has no input. For each image the program
(a) sets the membranes `u` and the input traces to 0, (b) runs the T = 25 steps exactly like Phase 7 (current from integer spikes x
raw fixed-point weights without truncation, leak, margin to the threshold `15 + theta`, winner-take-all by tree maximum and
first-one tie break, gather the winner's column, STDP delta, clamp on that column only, write back, `theta += 0.5` on the winner,
reset), and (c) rescales every column of `W` to sum to `w_norm` with one secure division per neuron. **`W` and `theta` are never
opened between images.** `src/stdp.py::STDPTrainer` does nothing else between images (no decay, no homeostasis), so there was
nothing else to replicate.

What is public: N, T, input size, number of neurons, all hyper-parameters, the loop bounds, the `rn` option. The program has no
`if`/`while` on secret values, only `for_range` over public bounds.

What is opened:

| Mode | Opens | Use |
|---|---|---|
| `run` (cost) | one number: how many steps had a winner (1,754 for N = 100). This is a data-dependent aggregate; it is only there so the run has an output. | cost runs |
| `base` | `theta[0]` (0 at the start). | cost runs (subtracted) |
| `full` (validation) | the winner index of every step, `theta` after every image, the final `W`. **Validation only: a real run would never open them.** | comparison with plaintext |

At the end of a real training `W` and `theta` stay secret-shared. Handing the model to its owner or evaluating it is a release
decision that is not part of this program (supervisor question 4).

## 4. Does the secure chain end in the same model? (validation, default truncation)

Setup: the first N MNIST training images (`make_splits`), `rate_encode` with seed `1000·k`, an **untrained** layer
(784 -> 100, seed 0, `theta = 0`) as start state, `learning` section of the config (threshold 15, lr 0.02, decay 0.8,
x_target 2, w_max 1, theta_plus 0.5, w_norm 78.4), T = 25. LSB = 1/65536 = 1.53e-5. The plaintext reference is
`plain_chain` (float32, equal to `STDPTrainer` applied image by image; tested).

| N | steps | steps with a winner (plain / secure) | winner mismatches | final `theta` error | `W` max error | `W` mean error |
|---|---|---|---|---|---|---|
| 1 | 25 | 19 / 19 | 0 | 0 | 1.28e-4 | 4.5e-6 |
| 2 | 50 | 44 / 44 | 0 | 0 | 1.69e-4 | 5.3e-6 |
| 5 | 125 | 95 / 95 | 0 | 0 | 1.68e-4 (2nd run 5.04e-4) | 6.7e-6 (6.8e-6) |
| 20 | 500 | 369 / 369 | 0 | 0 | 5.46e-4 (4.69e-4) | 1.24e-5 (1.29e-5) |
| 100 | 2,500 | 1,754 / 1,754 | 0 | 0 | 8.78e-4 (8.25e-4) | 2.44e-5 (2.41e-5) |

"2nd run" = the repeated validation run (`*_rerun.json`). The truncation is random, so two runs of the same input differ:
the **maximum** error varied up to 3x between runs at small N (N = 5), the **mean** error by under 5%. Both runs are kept.

The winner of every step and the `theta` after every image (not only the last one) agree in all runs. Because no winner
flipped, the "free" comparison and the "forced" comparison (the plaintext made to follow the secure winners) give the same
error, and `images_all_winners_equal` = N in every run.

The normalisation is not exact: the secure column sums differ from the plaintext ones (78.4) by 7e-4 on average and 2.5e-3 at most
(N = 100; relative 1e-5 and 3e-5). That is the secure division plus the truncation of 784 products per column.

## 5. Where does the weight error come from? (measured)

`experiments/secure_chain/constants.py` runs the plaintext chain with only the **stored** 16-bit constants
(`lr` 0.02 -> 0.0200043, +2.1e-4 relative; `trace_decay` 0.8 -> 0.8000031; `beta` 0.9 -> 0.8999939; `w_norm` 78.4 -> 78.39999;
`threshold`, `x_target`, `w_max`, `theta_plus` are exact) and the secure run's winners:

| N | secure vs exact plaintext (max / mean) | **quantised-constant plaintext** vs exact plaintext (max / mean) | secure vs quantised-constant plaintext (max / mean) |
|---|---|---|---|
| 20 | 4.69e-4 / 1.29e-5 | 4.89e-4 / 6.7e-7 | 2.52e-4 / 1.26e-5 |
| 100 | 8.25e-4 / 2.41e-5 | 6.60e-4 / 1.8e-6 | 5.32e-4 / 2.33e-5 |

* The **maximum** error is mostly the constants: the plaintext with only the stored constants already differs by 6.6e-4 at N = 100
  (80% of 8.25e-4). The bias has the same sign at every STDP update, so it is largest in the columns that win most
  (the worst column, 66, won 120 of the 1,754 winning steps; mean 17.5 wins per neuron; Spearman correlation between wins and
  column error 0.38 at N = 100, 0.25 at N = 20).
* The **mean** error is mostly noise of the secure arithmetic (truncation and the division): 2.3e-5 of 2.4e-5.
* Round-to-nearest truncation lowers the mean error and the column-sum error but leaves the maximum alone (section 8), which is
  what this split predicts.

Consequence for the thesis: validating the secure arithmetic against a plaintext model that uses *exactly* 0.02 mixes two things.
Either define the plaintext baseline with the stored constants (`lr = 1311/65536`) or report both comparisons, as above.

## 6. Could a winner flip? (decision gaps)

For every step the plaintext chain records the *decision gap*: the distance of the best neuron to the threshold (when nobody
fires) or to the runner-up (when somebody wins), whichever is smaller. A fixed-point error smaller than the gap cannot change the
decision. Over the 2,500 steps of N = 100: smallest gap **4.3e-4**, 1% of steps below 0.12, 10% below 1.44, median 7.97;
2 steps below 1e-3, none below 1e-4 (`gap_analysis_N100.json`).

*Estimate, from the error at the end of the chain:* the final weight error corresponds to a membrane error `du = s·dW` of median
2.3e-3, 99th percentile 5.6e-3, max 6.4e-3 (it is on the cautious side for earlier images, whose `W` was more accurate). Steps whose
gap is below `2·|du|`: **3 of 2,500** (5 with the max `du`). **Measured flips: 0.** The error does not necessarily push in the
wrong direction, so being "at risk" does not mean flipping.

*Estimate for a whole epoch:* if 0.1% of steps are at risk and the error keeps growing with N, a run of 5,000 images (125,000 steps)
has on the order of 100 at-risk steps, so a flip somewhere is likely. After a flip the secure and plaintext models follow different
(equally valid) STDP trajectories. The meaningful end-to-end check at that size is the **accuracy of the readout trained on the
secure model**, not the equality of `W`. This has not been measured.

## 7. Cost (rounds and bytes, all three parties together)

`cost(chain) = cost(run) - cost(base)`; `base` shares the same inputs (16.3 MB at N = 100) and opens one value.

| N | rounds | bytes | bytes / image | rounds / image | one-machine seconds (not network time) |
|---|---|---|---|---|---|
| 1 | 5,655 | 312,480,176 | 312.48 MB | 5,655.0 | 2.1 |
| 2 | 11,308 | 624,718,376 | 312.36 MB | 5,654.0 | 3.7 |
| 3 | 16,961 | 936,957,580 | 312.32 MB | 5,653.7 | 4.0 |
| 4 | 22,614 | 1,249,194,780 | 312.30 MB | 5,653.5 | 4.6 |
| 5 | 28,269 | 1,561,677,980 | 312.34 MB | 5,653.8 | 8.1 |
| 10 | 56,536 | 3,123,113,980 | 312.31 MB | 5,653.6 | 11.6 |
| 20 | 113,070 | 6,245,975,980 | 312.30 MB | 5,653.5 | 39.5 |
| 100 | 565,342 | 31,228,892,000 | 312.29 MB | 5,653.4 | 201.1 |

* **Linear.** From N = 20 and N = 100: bytes = 312,286,450 · N + about 0.25 MB, rounds = 5,653.4 · N + 2. Bytes per image stay
  within 0.06% for N = 1..100. Phase 7 (single image, separate program): 5,655 rounds and 312,480,032 B, equal to N = 1 within 144 B.
* **No data dependence.** Two runs of the same N gave identical bytes to the last digit (N = 5: 1,561,677,980 twice; N = 20:
  6,245,975,980 twice). The test also gives identical rounds and bytes for spike probabilities 0.05 and 0.95. Sparse input does not
  make the secure chain cheaper (same finding as Phases 6 and 7).
* The seconds column is only a sanity check: other workers were running at the same time (the N = 5 value is inflated by load).
* One oddity, not explained: on the **tiny** test model (T = 8, 16 inputs, 6 neurons) the per-image bytes are not flat
  (1.55 MB at N = 1 and 2, 1.62 MB at N = 3, 1.60 MB at N = 4, 1.58 MB at N = 6; rounds are exactly linear). On the real model they
  are flat (rows above). The compile-time counts (inputs, bits, triples, dot products) are exactly linear in N. A guess is batching of
  preprocessing in the protocol, which matters only at tiny sizes; I did not test it. The unit test therefore allows 8% on bytes.

**Extrapolation to 5,000 images (estimate; linear model verified for N <= 100 only):**
5,000 x 312.29 MB = **1.56 TB** (about 0.52 TB sent per party), 5,000 x 5,653.4 = **28.3 M rounds**. At the measured 2.0 s per image on this machine
that is about 10,000 s (2.8 h) of localhost time, which says nothing about a real network: there the number of rounds times the
round-trip time and the bytes over the bandwidth decide (worker J's model).

## 8. Default truncation vs round-to-nearest (a trade-off, not a decision)

`rn` is `sfix.round_nearest = True`: MP-SPDZ warns that its default probabilistic truncation "leaks some information"
(`docs/threat-model.md`). Same inputs, same validation:

| | default | round-to-nearest | factor |
|---|---|---|---|
| N = 20: rounds | 113,070 | 291,210 | **2.58x** |
| N = 20: bytes | 6,245,975,980 | 11,925,635,980 | **1.91x** |
| N = 20: one-machine seconds | 39.1 / 39.5 | 117.6 | about 3.0x |
| N = 5: rounds / bytes | 28,269 / 1,561,677,980 | 72,804 / 2,981,587,980 | 2.58x / 1.91x |
| per image (N = 20 and N = 5) | 5,653.4 rounds, 312.29 MB | 14,560.4 rounds, 596.27 MB | |
| Phase 7 single image | 5,655 / 312,480,032 | 14,562 / 596,462,032 | same |
| N = 20: `W` mean error | 1.24e-5 / 1.29e-5 | 4.3e-6 | about 3x lower |
| N = 20: column-sum error (mean / max) | 6.9e-4 / 2.2e-3 | 1.1e-4 / 1.0e-3 | 6x lower mean |
| N = 20: `W` max error | 5.5e-4 / 4.7e-4 | 5.3e-4 | unchanged (constants, section 5) |
| N = 5: `W` mean error | 6.7e-6 / 6.8e-6 | 4.0e-6 | |
| winner mismatches | 0 | 0 | |

Per epoch (estimate): about 2.98 TB and 72.8 M rounds with `rn` against 1.56 TB and 28.3 M rounds by default. `rn` buys a smaller mean
error and removes the documented truncation leakage in exchange for roughly twice the data and 2.6x the rounds. I did not
measure accuracy of a readout trained on either model.

## 9. Open problems

1. **Cost.** 1.56 TB per epoch (estimate) is the dominant problem; the per-operation breakdown is Phase 7's (rescaling 96 MB, clamp 85 MB,
   write-back 94 MB, trace 23 MB per image). Nothing here reduces it. This is worker F's job. Do not enable `use_trunc_pr` as an
   "optimisation" without reading `docs/threat-model.md` (it is also a probabilistic truncation).
2. **Error beyond N = 100 is unknown.** The mean error grew from 4.5e-6 to 2.4e-5 between N = 1 and N = 100; whether it saturates
   or keeps growing over 5,000 images is not measured.
3. **Flips on long chains are likely** (estimate), so equality of `W` with plaintext cannot be the success criterion for a full epoch.
4. **One neuron dominates early training.** With the untrained layer 70% of all steps have a winner (1,754 of 2,500) and the most
   frequent neuron won 141 times in 100 images (mean 17.5). This is plaintext STDP behaviour that the secure chain reproduces, not a
   secure-computation effect, but it concentrates the arithmetic error in a few columns.
5. **The cost run still opens one aggregate** (number of steps with a winner). It could be replaced by opening nothing or a constant;
   I did not measure whether that changes the cost.
6. **Unexplained byte wobble** on tiny models (section 7); irrelevant at the real size but the reason for the loose test margin.
7. **Run-to-run variation** of the maximum error (up to 3x at N = 5) means single runs of this number should not be quoted without
   the repeat.
8. Two practical notes: my private MP-SPDZ copy (`/tmp/spdz-chain`) was lost when the machine rebooted and had to be rebuilt
   (`scripts/spdz_copy.sh`, about 5 min); `N = 100` validation then had to be repeated, which is why `chain_N100_rerun.*` exists.

## 10. Decisions needed

1. **Truncation: default or round-to-nearest** (section 8, about 1.9x data and 2.6x rounds for a 3x lower mean error and no documented
   leakage). Not decided here.
2. **Public constants:** keep `lr = 0.02` etc. in the plaintext baseline (and accept an apparent error of 6.6e-4 at N = 100 that is
   really representation), or define the baseline with the stored 16-bit constants, or give the constants more bits in the secure
   program. Without one of these the secure/plaintext comparison for long chains is not clean.
3. **Success criterion for a full epoch:** equality of `W` (not achievable once a winner flips) or accuracy of the downstream readout
   (needs the model to be opened to the evaluator: reveal policy, supervisor question 4).
4. **How many images the final experiments train securely:** 100 images cost 31.2 GB and about 2.4 min locally; 5,000 images are an
   estimated 1.56 TB and about 2.8 h locally. A subset (for example 200 to 500 images) and an extrapolation may be the honest option.
5. Where the rate encoding runs (still in the clear at the data owner here), and the protocol / number of parties (supervisor).

## 11. Reproduce

```bash
scripts/spdz_copy.sh /tmp/spdz-chain                        # private MP-SPDZ copy, about 5 min
export MPSPDZ_ROOT=/tmp/spdz-chain
.venv/bin/python experiments/secure_chain/run.py --n 1 2 5 20 100          # validation + cost, writes chain_N*.json
.venv/bin/python experiments/secure_chain/run.py --n 5 20 --tag _rerun     # repeat, keeps the first run
.venv/bin/python experiments/secure_chain/run.py --n 5 20 --rn             # round-to-nearest
.venv/bin/python experiments/secure_chain/run.py --n 100 --no-cost --tag _rerun   # needed by the two scripts below
.venv/bin/python experiments/secure_chain/analyze.py 100                   # decision gaps and membrane error
.venv/bin/python experiments/secure_chain/constants.py 100                 # where the weight error comes from
.venv/bin/python -m unittest tests.test_mpc_train
```

API for the dashboard (worker H): hold `mpc_real.RUN_LOCK`, then
`mpc_train.train_secure_stdp(layer, CONFIG["learning"], [spikes_1, ..., spikes_N], progress)` returns a dict with
`check` (mismatches, errors, decision gaps), `secure` (winners, `theta`, `W` tensor), `plain`, `costs`, `total`, `per_image`,
`inputs_bytes`. The layer passed in is never modified.
