# Secure readout (worker C2)

A supervised readout (100 hidden spike counts -> 10 classes) trained on secret shares, compared with the plaintext `LinearReadout`.
Candidate protocol throughout: MP-SPDZ `replicated-ring-party.x`, 3 parties, honest majority, **semi-honest**, 64-bit ring, fixed point with
16 fractional bits. Nothing here is a statement about a stronger adversary. All parties are processes on one machine: **rounds and bytes are
meaningful, wall-clock time is not.** Bytes are MP-SPDZ's "Global data sent" (all three parties summed), MB = 10^6 bytes.

**Two round columns.** The "rounds" MP-SPDZ prints include the rounds of preprocessing, which is generated in batches of 10,000 (docs/reports/
secure_ann.md section 6.5). Every cost below was therefore measured twice on the same compiled programs: with the default batch ("default")
and with `-b 1000000` ("big", the convention of `src/mpc_ann.py::BIG_BATCH`, which is closer to the online depth). Bytes hardly change between
the two (a few percent at most); **rounds can change by a factor of 2 to 5, and the ranking of the cheap candidates changes slightly** (section 5).
Neither is a network latency. Raw numbers: `results/experiments/secure_readout/plaintext_study.json` and `secure.json` (sections with the suffix
`_big` use the big batch). Everything reported was measured by the scripts of section 8, unless marked **estimate**.

## 1. Result in one paragraph

On the hidden spike counts of the dashboard's STDP layer, the softmax / cross-entropy of the readout can be replaced by a **squared error
(delta rule, `E = z - y`)** without a measurable accuracy loss: after 5 epochs the fixed-point emulation reaches 82.99 % test accuracy
(mse) against 82.86 % (exact softmax); the Adam readout of the repository (300 full-batch steps) reaches 83.18 % on the same features.
The squared error needs **no comparison, no exponential and no division**. One secure SGD step (batch 50) costs **1.60 MB and 26 rounds
(default) / 14 rounds (big)**; one epoch (100 steps, measured) **158.9 MB and 2,468 / 1,214 rounds**, against 1,935.9 MB and 24,710 / 10,742
rounds for exact softmax (12x the bytes, 10x / 8.8x the rounds). Training the readout for 5 epochs on shares (measured) costs 794.0 MB and
12,334 / 6,064 rounds and gives 82.98 % test accuracy, equal to the emulation. For scale: one secure STDP image is 312.5 MB (README, Phase 7),
so one readout epoch is about 1/9,800 of the 1.56 TB that README estimates for one STDP epoch of 5,000 images. The caveats (no loss value,
unbounded error, one feature set, truncation) are in section 7.

## 2. What was built

| File | Content |
|---|---|
| `mpc/secure_readout.mpc` | the secure program: 5 error functions, SGD step, modes `full run base fwd err grad step predict errcheck predcheck p_max p_exp p_polyexp p_div adamcore`, compile flags `rn tp fold` |
| `src/mpc_readout.py` | feature cache, integer emulation of the secure arithmetic, float reference, MPC runner (own free-port range, timeouts, optional `-b`), `measure_ops`, `check_error`, `run_training`, `run_predict`, `check_range` |
| `experiments/secure_readout/run_plaintext.py` | the plaintext study (section 4) |
| `experiments/secure_readout/run_secure.py` | the MPC measurements (stages `tiny errcheck ops parts flags batch epoch`, option `--big`) |
| `tests/test_mpc_readout.py` | 15 tests, about 5-10 s with compiled schedules; the 6 MPC tests skip without MP-SPDZ |
| `results/experiments/secure_readout/` | `features.pt`, `plaintext_study.json`, `secure.json`, run logs |

No existing file was edited. (`git status` shows `src/mpc_real.py` as modified: that change was already there when I started.)

## 3. Design

**Roles.** P0 (data owner): the integer hidden spike counts (0..T, T = 25) and the labels as secret one-hot bits. P1 (model owner): the
weights and bias. P2: no input. In a deployment the counts would come from the secure hidden layer and never be opened; here P0 inputs them.
Who owns the labels in a deployment is open (threat-model section 2.3).

**Parametrisation.** `z = counts @ W_c + b`, with the bias as the weight of a constant feature 1 (a compile-time constant, not an input).
This is `LinearReadout` on `counts / T` with `W_f = T * W_c`, a learning rate `lr * T^2` for `W_f` and `lr` for `b`
(`tests/test_mpc_readout.py::test_float_step_equals_linear_readout_in_its_own_units` checks one SGD step against `LinearReadout` and autograd).
Because the features are integers, **the forward product `counts x raw weights` and the gradient product `E x counts` are exact (no
truncation)**. Weights are raw fixed-point integers (value x 2^16) in `sint` matrices.

**Update.** `W -= trunc((E . X) * K, 24)`, with the public integer `K = round(lr / B * 2^24)`: one probabilistic truncation per weight
(1,010 per step). The learning-rate constant is exact to 2^-24 instead of being rounded to 2^-16.

**Optimiser.** Plain mini-batch SGD, not Adam. The repository's `LinearReadout` is full-batch Adam, which would need a secure square root and
division per parameter. Measured lower bound for that part alone (mode `adamcore`, 1,010 parameters, moment updates not counted):
**75.2 MB per step, 566 rounds (default) / 122 rounds (big)**, i.e. 47x the bytes of a whole mse step and 3.9x those of a whole
exact-softmax step. Adam was therefore not implemented; the comparison with the plaintext readout is "same data, same initial weights
(zero), a 5-epoch budget, a different optimiser". The learning rate cannot be "the same 0.05" (Adam's step size is scale free, SGD's is not):
it was tuned on the validation split.

**Error functions** (`E` is what multiplies the features; `error_of` in the .mpc file, `error_fx` in the emulation):

| algo | error | secure operations |
|---|---|---|
| `softmax` | `softmax(z) - y`, stable: maximum, `exp2_fx`, one division per sample | max over classes (C-1 comparisons per sample), 500 exps, 50 divisions |
| `polysoftmax` | same, `exp(d) ~ (1 + d/16)^16` (4 squarings, base clamped at 0) | max, 1 comparison + 4 products per score, 50 divisions |
| `hardsig` | one-vs-all `clip(0.5 + z, 0, 1) - y` | 2 comparisons per score |
| `mse` | one-vs-all `z - y` (delta rule / least mean squares) | none |
| `perceptron` | `onehot(argmax z) - y` (ties: lowest index) | C-1 comparisons per sample + bit products |

The slope of the hard sigmoid does not matter (it is absorbed by the learning rate, because the update uses `p - y`, not a derivative).

## 4. Plaintext side first: accuracy with the secure arithmetic emulated

Setup (`run_plaintext.py`): features = hidden spike counts of the dashboard's STDP layer (`results/stdp/model.pt`, read only; the dashboard's
encoding seeds); 5,000 training images, 1,000 validation (learning-rate choice only), 10,000 test. Batch B = 50 (5,000 / 50 = **100 steps per
epoch**, exactly). The emulation (`mpc_readout.py`) uses raw int64 values, the same operations in the same order and **stochastic rounding
for MP-SPDZ's probabilistic truncation**. Learning rates were chosen on validation accuracy in float (3 data orders, 5 epochs; the curve is
flat, so this choice is nearly arbitrary), then 5 other data orders were run. "+-" is the standard deviation over those 5 data orders only:
**it does not include the test-set sampling error (about 0.4 points for 10,000 images) nor the variation over STDP layers** (one layer, one
seed).

Reference: `LinearReadout` (Adam, lr 0.05, 300 full-batch steps = 1.5 M sample-gradients) on the same cached features: test accuracy
**0.8318**, macro-F1 0.8286. The dashboard's `metrics.json` says 0.834; the saved dashboard readout evaluated on my test features gives exactly
0.834, so the test features are the same, and my re-fit differs by 0.2 points. I did not investigate this.

| algo | lr | test acc, 1 epoch | test acc, 5 epochs (emulated 16-bit) | macro-F1, 5 ep | float, 5 ep | max abs weight difference emulated vs float |
|---|---|---|---|---|---|---|
| softmax (exact) | 0.03 | 0.8250 +- 0.0001 | 0.8286 +- 0.0001 | 0.8254 | 0.8286 | 3.5e-4 |
| polysoftmax | 0.03 | 0.8250 +- 0.0001 | 0.8287 +- 0.0000 | 0.8254 | 0.8287 | 3.1e-4 |
| hardsig | 0.01 | 0.8279 +- 0.0002 | 0.8300 +- 0.0002 | 0.8267 | 0.8299 | 2.4e-4 |
| mse | 0.01 | 0.8280 +- 0.0002 | 0.8299 +- 0.0001 | 0.8266 | 0.8300 | 2.4e-4 |
| perceptron | 1.0 | 0.7665 +- 0.0156 | 0.7457 +- 0.0346 | 0.7443 | 0.7614 | 0.44 |

Findings (all from `plaintext_study.json`):

- **Quantisation to 16 fractional bits does not change accuracy** for the four gradient-like rules (differences of at most 0.0001 between the
  emulated and the float run; weights differ by at most 3.5e-4). The perceptron is the exception: it is a chaotic, scale-free rule, its
  accuracy varies by 3.5 points over data orders, and it is clearly worse (74.6 % vs about 83 %).
- **softmax, polysoftmax, hardsig and mse are indistinguishable here**: the spread is 0.14 points, smaller than the 0.4-point test-set standard
  error. mse and exact softmax give different predictions on about 29 of 10,000 test images.
- The rounding rule of the truncation (floor, nearest, stochastic) and the `fold` variant (section 6) make no difference at the tuned learning
  rates (all within 0.0002 for the four rules). They matter for **very small learning rates**: with lr = 1e-4, exact softmax gets 0.8189
  (stochastic) / 0.8089 (nearest) against 0.8238 in float (`small_lr` in the JSON, one data order, so indicative only).
- The SGD readout needs about 25 k sample-gradients (5 epochs) to reach 82.99 %, against 1.5 M for the Adam reference, which is 0.2 points better.

**Decision rule, and when it was fixed.** I fixed it after seeing these plaintext numbers and before measuring any MPC cost: pick the cheapest
algorithm whose emulated test accuracy is within 1 point of the best. Applied to the measurements of section 5 it selects **mse** under both
round conventions.

## 5. MPC side: validation and cost

### 5.1 The secure program follows the emulation (`secure.json`: `tiny`, `errcheck`, `epoch`)

| check | result |
|---|---|
| tiny shape (8 x 3, batch 2, 3 steps), 5 algorithms, default truncation | largest weight difference to the emulation 2 LSB (3 LSB for polysoftmax, 8 LSB for mse with `fold`) |
| same, round-to-nearest (`rn`) | 0 LSB for polysoftmax, hardsig, mse, perceptron; 1 LSB for exact softmax |
| error matrix at 100 x 10, batch 50, scores up to 0.84 / 16.8 / 84 | mse, hardsig, perceptron: **0 LSB** to the emulation; softmax 2 / 8 / 5 LSB, polysoftmax 3 / 4 / 2 LSB; at most 8e-5 from float |
| training, 100 x 10, B = 50, 1 epoch (100 steps), mse | max weight difference 14 LSB to the emulation, 1.4e-4 to float; test accuracy secure 0.8277 = emulated 0.8277 = float 0.8276 |
| same, exact softmax | 11 LSB, 1.7e-4; test accuracy 0.8248 = 0.8248 = 0.8248 |
| training, mse, 5 epochs (500 steps) | 22 LSB, 1.8e-4; test accuracy **0.8298** secure = emulated = float |

(1 LSB = 2^-16 = 1.5e-5. Probabilistic truncation is random, so "within a few LSB" is the expected comparison, not equality. The big-batch
runs gave the same accuracies and 12-20 LSB.) Weights were opened **only in these validation runs**; the cost runs open one aggregate (the sum
of all weights).

### 5.2 Cost per operation and per training step (B = 50, 100 x 10, base-difference method)

`cost(operation) = cost(mode) - cost(base)`, where base shares the same inputs and opens one value (11 rounds, 60,504 bytes in both
conventions). The helper inputs of the one-operation modes come from a partially trained model. "r" = rounds.

| algo | error stage: r default / big | error stage: MB | **full step: r default / big** | **full step: MB (default / big)** |
|---|---|---|---|---|
| mse | 0 / 0 | 0 | **26 / 14** | **1.598 / 1.589** |
| perceptron | 39 / 37 | 0.984 | 63 / 49 | 2.578 / 2.572 |
| hardsig | 16 / 10 | 2.148 | 40 / 22 | 3.744 / 3.737 |
| polysoftmax | 123 / 85 | 6.616 / 6.599 | 149 / 97 | 8.364 / 8.186 |
| softmax (exact) | 224 / 96 | 17.960 / 17.771 | 248 / 108 | 19.467 / 19.358 |

Operations of the winner (mse), default / big: forward scores 10 / 10 rounds, 12.0 KB; gradient + weight update 16 / 4 rounds, 1.586 / 1.577
MB (of which the 1,010 truncations are essentially all: about 1.57 KB each); prediction of a batch of 50 (scores + argmax, 9 comparisons per
sample) 49 / 47 rounds, 0.996 MB. Building blocks of the softmax error alone (`parts`), default / big rounds: maximum 36 / 34 rounds, 0.97 MB;
**exp of 500 values 144 / 30 rounds, 15.28 / 15.10 MB** (30 KB each); polynomial exp 43 / 19 rounds, 3.94 MB; **division of 50 values 40 / 34
rounds, 1.11 MB** (22 KB each). So the exponential, not the division, is what makes exact softmax expensive in bytes; in rounds under the big
batch the exponential is cheap (30 rounds) and the maximum and the division (about 34 rounds each) dominate, which is why the polynomial
exp saves 2.4x the bytes but only 10 % of the rounds of a step (97 vs 108) under that convention (it saves 40 % under the default one).

### 5.3 Per epoch: measured, and what can only be estimated

Steps per epoch: `data.num_train` = 5,000 (configs/experiment_config.yaml) / B = 50 = **100**. (`ann.batch_size` is 64, which does not
divide 5,000; the secure program has a compile-time batch size and drops a partial last batch, 78 steps.) The epoch runs below are
**measured** (`run` mode minus `base` mode with the same inputs, 100 steps in one program). The step costs of 5.2 times 100 agree with them
within 2.2 % on bytes and within 5 % (default) / 15 % (big, worst for mse) on rounds, the estimate being the larger.

| algo | lr | rounds / epoch: default / big | MB / epoch: default / big | test acc after 5 epochs (emulated) | vs mse, default / big: rounds | vs mse: bytes |
|---|---|---|---|---|---|---|
| mse | 0.01 | 2,468 / 1,214 | 158.9 / 158.8 | 0.8299 | 1x | 1x |
| perceptron | 1.0 | 6,254 / 4,716 | 257.1 / 257.0 | 0.7457 | 2.5x / 3.9x | 1.6x |
| hardsig | 0.01 | 3,904 / 2,020 | 373.6 / 373.6 | 0.8300 | 1.6x / 1.7x | 2.4x |
| polysoftmax | 0.03 | 14,752 / 9,554 | 818.6 / 833.3 | 0.8287 | 6.0x / 7.9x | 5.2x |
| softmax (exact) | 0.03 | 24,710 / 10,742 | 1,935.9 / 1,938.5 | 0.8286 | 10.0x / 8.8x | 12.2x |

Sharing the training data of one epoch (5,000 x 100 integer counts and the labels) costs another 559 rounds / 4.46 MB (the base run).
The 5-epoch mse run (500 steps, measured): 12,334 rounds (default) / 6,064 (big), 794.0 / 798.2 MB.

**Estimates** (steps per epoch x measured per-step cost; *not* run as epochs). The batch size changes the step cost of mse very little (the
same number of rounds for every B) but a lot for exact softmax:

| B | steps / epoch | mse step (default): r, MB | mse epoch **estimate**: default / big | softmax step (default): r, MB | softmax epoch **estimate**: default / big |
|---|---|---|---|---|---|
| 10 | 500 | 26, 1.588 | 13,000 r / 7,000 r, 794 / 790 MB | 146, 5.331 | 73,000 r / 54,000 r, 2.67 / 2.57 GB |
| 25 | 200 | 26, 1.592 | 5,200 r / 2,800 r, 318 / 317 MB | 184, 10.602 | 36,800 r / 21,600 r, 2.12 / 2.09 GB |
| 50 | 100 | 26, 1.598 | 2,600 r / 1,400 r, 160 / 159 MB (measured 2,468 / 1,214 r, 158.9 / 158.8 MB) | 248, 19.467 | 24,800 r / 10,800 r, 1.95 / 1.94 GB (measured 24,710 / 10,742 r) |
| 100 | 50 | 26, 1.610 | 1,300 r / 700 r, 80.5 / 80.0 MB | 376, 37.198 | 18,800 r / 5,500 r, 1.86 / 1.86 GB |
| 250 | 20 | 26, 1.646 | 520 r / 280 r, 32.9 / 32.7 MB | 762, 90.630 | 15,240 r / 2,280 r, 1.81 / 1.81 GB |

Accuracy was **only studied at B = 50**; whether larger batches (with a retuned learning rate) keep 83 % was not measured, so the cheap
large-batch rows are an invitation to test, not a result. An Adam epoch (**estimate, lower bound**): 100 x 75.0-75.2 MB = 7.5 GB and
56,600 (default) / 12,200 (big) rounds, for the secure square root and division alone.

## 6. Truncation variants (decision gate 2 is open; this is a trade-off, not a decision)

All numbers above use MP-SPDZ's default probabilistic truncation, which its compiler flags as leaking some information
(docs/threat-model.md L7). Step cost at B = 50, rounds default / big, bytes default:

| algo | default | `rn` (round to nearest) | `tp` (`use_trunc_pr`, protocol-level) | `fold` (truncate the 500 errors, not the 1,010 weight changes) | `tp` + `fold` |
|---|---|---|---|---|---|
| mse | 26 / 14 r, 1.598 MB | 38 / 26 r, 4.313 MB (2.7x bytes) | 13 / 13 r, 0.0686 MB (23x less bytes) | 20 / 14 r, 0.810 MB (2x less) | 13 / 13 r, 0.0522 MB |
| softmax | 248 / 108 r, 19.467 MB | 423 / 283 r, 48.340 MB (2.5x) | 130 / 124 r, 3.236 MB (6x less) | 242 / 108 r, 18.731 MB | 130 / 124 r, 3.219 MB |

`tp` is also a probabilistic truncation (threat-model note on L7): it is cheaper, it is **not shown to be safer**. Under the big batch it
saves bytes, not rounds (mse 14 -> 13). Correctness of `tp`, `fold` and `rn` was checked on the tiny shape only (2, up to 8 and 0-1 LSB to the
emulation); accuracy with `tp` and `fold` at 100 x 10 was not run in MPC (`fold` was run in the plaintext emulation: no accuracy change at the
tuned learning rates). With `tp` the readout step is nearly free in bytes (69 KB).

## 7. Choice of the approximation, and its limits

**Chosen: squared error (`mse`), SGD, batch 50.** Justification: (1) accuracy statistically equal to exact softmax with the secure
arithmetic emulated and in MPC (82.99 vs 82.86 % emulated; 82.98 % secure after 5 epochs); (2) the only candidate with a zero-cost error
stage and the cheapest whole step and epoch in both bytes and rounds, under both round conventions; (3) the arithmetic of the whole step
except one truncation per weight is exact on integers.

What it costs you, stated plainly:

- **No probabilities and no cross-entropy loss.** A per-epoch loss, calibrated scores or a softmax output are not available. Training is
  monitored by accuracy only. If the thesis needs the loss, exact softmax (or the polynomial version, 2.3x fewer bytes per step and, under the
  big batch, about the same rounds) is the fallback.
- **Unbounded error, silent overflow.** `E = z - y` is unbounded; a learning rate above the stable range would diverge and, under MPC, wrap
  around **without any detection** (no range checks in the secure program; `check_range` only guards the compile-time constants in the clear).
  On this data `lambda_max(mean x x^T) = 1.23`, so lr 0.01 is far inside the stable range (full-batch limit about 1.6; lr 3 diverges in
  float). The bound that follows from public facts only (counts sum to at most T, so `||x||^2 <= 626`) guarantees stability only below
  lr 0.0032; at 0.003 the accuracy is 0.8284 (emulated, mean of 3 orders). `hardsig` (error in [-1, 1], +2.4x bytes per epoch) is the bounded
  alternative.
- **One feature set.** The finding "approximations are equivalent" was measured on one STDP layer / encoding seed. It may not hold for
  features that are harder to separate (the untrained control layer of the dashboard reaches about 55.7 %, not tested here).
- Accuracy is 0.2 points below the Adam reference (82.99 vs 83.18 %).

## 8. How to reproduce

```
.venv/bin/python experiments/secure_readout/run_plaintext.py          # about 1 minute, writes plaintext_study.json
scripts/spdz_copy.sh /tmp/spdz-readout                                # private MP-SPDZ copy, about 6 minutes
export MPSPDZ_ROOT=/tmp/spdz-readout
.venv/bin/python experiments/secure_readout/run_secure.py             # default preprocessing batch, writes secure.json (a few minutes)
.venv/bin/python experiments/secure_readout/run_secure.py --big ops parts flags batch epoch   # -b 1000000, sections *_big
.venv/bin/python -m unittest tests.test_mpc_readout
```

## 9. Leakage and threat-model notes (to merge into docs/threat-model.md section 2.3 and 4)

- **Private** in all runs: features (spike counts), labels, weights, bias, scores, errors, gradients, the maximum, exponentials, divisions.
  **Public**: shapes (H, C, B, S), the learning rate, the algorithm, the truncation variant, the **order of the samples in the batches**
  (chosen by the harness), the constant-1 bias feature.
- **Released in validation runs** (modes `full`, `errcheck`, `predcheck`): the final weights, the error matrix of one batch, the predicted class
  of every sample of one batch. **Released in cost runs**: one aggregate, the sum of all final weights (a function of the model).
  A deployment would release none of these by default; who receives the trained readout is open (L8).
- Rounds and bytes did not depend on the data in the one test made (`test_costs_do_not_depend_on_the_data...`: `hardsig`, tiny shape,
  random vs all-zero counts: identical rounds and bytes for the error stage and the step). For exact softmax and the perceptron this was
  **not** tested; the program contains no `if` or loop on a secret value (all control flow is on compile-time constants and `for_range(S)`).
- All of this uses the default probabilistic truncation (L7). Nothing here protects against malicious or colluding parties.

## 10. Problems met and open items

- **MP-SPDZ runs can hang when a party fails at start-up** ("Binding to socket ... failed (Address already in use)", then "error in network
  setup: insufficient data"; seen 2 times in several hundred runs, with other jobs running on the machine). `Scripts/ring.sh` picks a random
  port in 10000-20000, which can collide with other workers' runs. `mpc_readout.run_mpc` picks a free port range (21000-31900, below Linux's
  ephemeral range), kills the process group after a timeout (120 s default) and retries. The wrappers `mpc_lif.run_program` and
  `mpc_ann.run_program` have no such guard.
- `/tmp/spdz-*` private copies do not survive a reboot: mine was lost and rebuilt with `scripts/spdz_copy.sh` (6 minutes).
- The default round counts of Phases 6-7 and of this report are inflated by preprocessing batching (secure_ann.md section 6.5); compare rounds
  only inside one column.
- Test suite: `.venv/bin/python -m unittest discover -s tests` with `MPSPDZ_ROOT=/tmp/spdz-readout`: see the maintainer note at the end of the
  final message for the last run. My 15 tests passed in every run I made; one earlier run showed a failure in **another worker's** test
  (`test_mpc_train...grows_linearly`, bytes ratio 3.135 instead of 3.0 +- 0.05), which I did not investigate.
- *(Update: the integration and secure inference were done later, see [secure_pipeline.md](secure_pipeline.md).)* Not done at the time of this report: integration with the secure hidden layer (the readout takes integer counts as `sint`; the chain program of C1 would have to
  hand them over, and the labels would have to be shared); inference as a separate secure step (only `predict` cost is measured); secure Adam;
  preprocessing/online split other than the `-b` comparison; accuracy at other batch sizes; other feature sets; correctness of `tp` and `fold` at 100 x 10.

## 11. Decisions needed from the maintainer

1. **Accept squared error (or hardsig / exact softmax) as "the" readout loss** for the thesis comparison, given that it has no loss value and
   an unbounded error. If the secure ANN (worker B) uses squared error on linear outputs (secure_ann.md), the two are now consistent.
2. **Truncation** (gate 2): `tp` makes the step 23x cheaper in bytes; its leakage is unanalysed.
3. **Round convention** for the thesis tables (default vs `-b 1000000`).
4. **Batch size and learning rate** of the readout in the final comparison (50 / 0.01 here; ann.batch_size is 64).
5. **Who owns the labels** and who receives the trained readout.
6. Whether a secure Adam (at least 75 MB per step, lower bound) is worth implementing, or SGD is declared the thesis readout.
