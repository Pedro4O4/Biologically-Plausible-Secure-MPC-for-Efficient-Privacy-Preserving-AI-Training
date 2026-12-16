# Secure ANN baseline (Stage 2, worker B)

Status: measured on this machine, not committed. Labels used below: **measured** = a number printed by MP-SPDZ or by a script in
this repository (file named next to it), **derived** = arithmetic on measured numbers or on the shapes, **estimate** = an
extrapolation (never a measurement), **hypothesis** = an explanation that was not tested.
Costs are **rounds** and **bytes sent by all three parties together** (MP-SPDZ's "Global data sent"). All parties run on one
machine, so nothing here says anything about network time.

## 1. Summary

The small conventional network of the project (784 inputs, 100 hidden ReLU units, 10 outputs, 79,510 parameters) now runs on
secret shares in MP-SPDZ, in the same setting as the secure SNN of Phases 6-7: 3 parties, `replicated-ring-party.x`, 64-bit ring,
fixed point with 16 fractional bits, MP-SPDZ's default probabilistic truncation. It does **inference** and **SGD training steps**
on shares; the weights stay secret-shared between steps.

**Re-run of 2026-12-15** ([final_check.md](final_check.md)): one epoch with the `epochs` task gave 9,792,634,200 bytes, 73,855 rounds and
88.80 % (mean of 3 runs, 88.72 to 88.87 %); 20 epochs gave the same bytes and rounds as below and 94.65 %; classifying the 10,000 test images
on shares with that model gave 94.65 % at 368 KB per image. Accuracies move slightly between runs (probabilistic truncation). The one-epoch
numbers in the table below are from the earlier single run of the `train` task.

| What | Measured result | File |
|---|---|---|
| Secure step equals plaintext | one batch of 64 images, 2 SGD steps on shares: logits within 8 LSB (0.00012) of float64, weights within 28 LSB (0.00042) at the worst cell, all 128 predicted classes equal. The largest weight errors come from ReLU sign flips (shown in the emulation of the same step, section 5.3) | `full_784-100-10_b64.json` |
| Cost of one training step, batch 64 | **125,660,820 bytes**, **948 rounds** (MP-SPDZ default). 74 % of the bytes are the truncation of the weight update | same |
| Cost per sample, batch 64 / batch 1 | 1.96 MB / 96.1 MB (the weight update is paid once per step, whatever the batch) | `sweep_batch_784-100-10.json` |
| **One epoch trained on shares** (78 steps, 4,992 images) | **9,790,719,200 bytes (9.79 GB), 73,854 rounds**, 30 s of compute for the three parties on this machine | `train_1epoch_784-100-10_b64.json` |
| Accuracy of that secure epoch (10,000 test images, opened weights) | secure 88.91 %, fixed-point emulation 88.87 %, float64 88.75 % | same |
| **20 epochs trained on shares** (1,560 steps, one run) | **secure 94.61 %**, fixed-point emulation 94.63 %, float64 94.63 %; **195,811,409,000 bytes (195.8 GB), 1,477,043 rounds**, 576 s on this machine | `train_20epoch_784-100-10_b64.json` |
| Accuracy after 20 epochs (plaintext emulation of the secure program, 3 seeds) | 94.88 +- 0.22 % (float SGD with the same loss: 94.84 +- 0.18 %; Adam + cross-entropy baseline of the repository recipe: 92.98 %) | `accuracy.json` |
| Inference, batch 64 | 23,560,720 bytes, 156 rounds (368 KB per sample), opens only the predicted class of each sample | `full_784-100-10_b64.json` |
| Loss choice | squared error on linear outputs: costs nothing extra, no accuracy loss. The real softmax would add 27.7 MB and 6,728 rounds per batch-64 step; ReLU-normalised softmax is unstable (section 4) | `accuracy.json`, `full_784-100-10_b64.json` |

Compared with the secure SNN (numbers of Phases 6-7 from the README, not re-measured here, and the SNN figure covers the
unsupervised hidden layer only, no readout): one STDP image costs 312.5 MB, this ANN costs 1.96 MB per sample at batch 64
(about 160 times less) and 96.1 MB per sample at batch 1 (3.3 times less). An epoch of 5,000 images is about 1.6 TB (README
estimate) for the SNN versus 9.79 GB (measured, 4,992 images) here. Read section 7 before quoting these.

## 2. What was built

| File | Purpose |
|---|---|
| `mpc/secure_ann.mpc` | the MP-SPDZ program: forward, backward, SGD update, argmax, loss alternatives (cost only), one mode per operation |
| `src/mpc_ann.py` | runner (compile, write inputs, run, parse, cost = mode minus base), `FixedMLP` (the same arithmetic on plaintext integers with the truncation noise modelled), float reference, derived operation counts, CLI (`validate`, `train`, `sweep`) |
| `tests/test_mpc_ann.py` | 13 tests: 11 need only PyTorch, 2 run MP-SPDZ (skipped when it is not built) |
| `experiments/secure_ann/study.py` | accuracy study of the MPC-friendly choices (section 4) |
| `experiments/secure_ann/relu_flips.py` | the ReLU sign-flip check (section 5.3) |
| `results/experiments/secure_ann/*.json` | every number below |

No existing file was edited. The dashboard directories `results/ann|stdp|readout|mpc` were not touched.

### The secure program

```
z1 = [X 1] W1      h = relu(z1)      z2 = [h 1] W2        (the last row of each W is the bias)
d2 = z2 - y        dW2 = [h 1]^T d2  d1 = (d2 W2^T) * [z1 > 0]      dW1 = [X 1]^T d1
W <- W - (lr / B) dW
```

| Step | How it is done on shares |
|---|---|
| matrix products | secret x secret integer matrix product on raw fixed-point values (scale 2^32); replicated sharing makes the dot product local, so a product costs **one reshare per output**, 24 bytes (3 x 8) |
| back to scale 2^16 | one truncation per output of a product (MP-SPDZ's `TruncPr` on 47 bits, probabilistic) |
| ReLU | one secure comparison per hidden value, then bit x value (a secret multiplication) |
| `d2 = z2 - y` | local |
| weight update | `lr/B` is a power of two, so it is folded into **one** truncation of the gradient (shift = 16 + log2(B/lr)); this is why the update costs one truncation per weight, not two |
| predicted class | tree of comparisons over the 10 outputs |

Roles (the same as Phases 6-7): party 0 is the data owner (images, one-hot labels), party 1 the model owner (initial weights),
party 2 has no input but takes part in every computation. Bits and labels are 0/1; every other value is a raw fixed-point integer
(x * 2^16); pixel values are quantised by the data owner in the clear (error at most 2^-17).

### Modes

`full` (validation: opens logits, last-step pre-activations and the final weights), `run` (the same computation, opens only the
constant 0, so a cost run releases nothing about the data), `infer` (forward pass, opens the predicted class of each sample, the
real output of inference), `base` (shares the inputs, opens a constant), one mode per operation (`fwd1 relu fwd2 loss bwd2 delta1
bwd1 update argmax`), and two cost-only modes for the loss alternatives (`loss_relunorm`, `loss_softmax`). The costs of an operation
are `cost(mode) - cost(base)`, built exactly as in Phase 7. The helper values that the one-operation modes need (for example the
ReLU mask for the backward pass) are supplied as extra inputs by party 1; they are taken from the plaintext emulation and do not
change the cost.

## 3. Reproduce

```bash
scripts/spdz_copy.sh /tmp/spdz-ann && export MPSPDZ_ROOT=/tmp/spdz-ann        # a private MP-SPDZ copy, about 3 minutes
.venv/bin/python -m unittest tests.test_mpc_ann                               # 13 tests, about 12 s the first time (compiles)
.venv/bin/python experiments/secure_ann/study.py                              # accuracy study, about 15 minutes, plaintext only
.venv/bin/python experiments/secure_ann/relu_flips.py                         # a few seconds, plaintext only
.venv/bin/python src/mpc_ann.py validate --hidden 16  --batch 2  --lr 0.125 --steps 3 --out results/experiments/secure_ann/small_784-16-10_b2.json
.venv/bin/python src/mpc_ann.py validate --hidden 100 --batch 64 --lr 0.25  --steps 2 --out results/experiments/secure_ann/full_784-100-10_b64.json
.venv/bin/python src/mpc_ann.py sweep    --hidden 100 --batches 1,4,16,64,128 --out results/experiments/secure_ann/sweep_batch_784-100-10.json
.venv/bin/python src/mpc_ann.py train    --hidden 100 --batch 64 --lr 0.25 --epochs 1 --out results/experiments/secure_ann/train_1epoch_784-100-10_b64.json
```

`lr / batch` must be a power of two (the runner refuses anything else, because the update would need a second truncation).
The sweep uses `lr / batch = 1/256` for every batch size.

## 4. The loss / softmax approximation

**Choice: squared error on the linear outputs** (`d2 = z2 - y`), trained with plain SGD. The gradient has the same form as softmax
plus cross-entropy (`output - target`) but no exponential and no division. Adam was also left out: it needs a square root and a
division per weight.

Accuracy effect, **measured** by `experiments/secure_ann/study.py`: 5,000 training / 1,000 validation / 10,000 test images (the
project split, seed 0), batch 64, 20 epochs, the same initialisation and batch order for every variant, 3 seeds (initialisation
and shuffling; the split is the same). The learning rate was chosen from {1/2, 1/4, ..., 1/64} on validation accuracy at the last
epoch of seed 0; the test set was read once per run. Whole batches only (78 per epoch, 4,992 images).

| Variant | lr | Test accuracy, mean +- std (3 seeds) | Notes |
|---|---:|---:|---|
| float SGD, softmax + cross-entropy | 1/2 | 94.54 +- 0.16 | best lr is at the edge of the grid |
| float SGD, squared error, linear outputs | 1/4 | 94.84 +- 0.18 | |
| float SGD, ReLU-normalised softmax | 1/2 | 86.84 +- 4.63 | unstable, one seed at 81.5 |
| **fixed point, squared error, probabilistic truncation (the secure program)** | 1/4 | **94.88 +- 0.22** | no overflow in any step |
| fixed point, squared error, round-to-nearest truncation | 1/4 | 94.90 +- 0.17 | |
| fixed point, squared error, floor truncation | 1/4 | 94.83 +- 0.19 | worse at small learning rates (validation 83.8 % at lr 1/64 against 89.6 %) |
| fixed point, ReLU-normalised softmax, probabilistic truncation | 1/4 | 88.74 +- 0.21 | the secure program would wrap around in 827 to 913 of 1,560 steps |
| fixed point, softmax + cross-entropy (computed in float from the fixed-point logits) | 1/2 | 94.55 +- 0.08 | |
| reference: Adam + cross-entropy, float (`src/ann_model.py`, `configs/experiment_config.yaml`, 20 epochs) | 1e-3 | 92.98 (92.92, 92.83, 93.20) | the existing baseline recipe |

What this supports and what it does not:

- Squared error on linear outputs is **not worse** than softmax + cross-entropy here (94.84 against 94.54, std about 0.2 with
  three seeds), so choosing it costs no accuracy in this setting. The cross-entropy rows are not tuned symmetrically: their best
  learning rate (1/2) is the largest in the grid, so a larger one may do better.
- 16-bit fixed point with MP-SPDZ's truncation costs no accuracy that this study can see (94.88 against 94.84 for float, inside
  the noise). The three truncation rules end within 0.07 points of each other at the best learning rate.
- ReLU-normalised softmax (SecureML's approximation) is unusable as implemented: unstable in float and it overflows the secure
  fixed-point range in over half of the steps.
- The SGD + squared-error recipe beats the repository's Adam + cross-entropy recipe by about 1.9 points at 20 epochs. **This is a
  hypothesis-level observation** (the Adam recipe was not tuned and the study uses a fixed split), but it means that "the plaintext ANN"
  of the final comparison must be named: the Adam number (92.98, or 93.11 +- 0.38 over five seeds in `docs/reports/plaintext.md`) or the
  like-for-like SGD + squared-error number (94.88).

What each alternative would cost, **measured** (batch 64, per step, MP-SPDZ default preprocessing batch; `full_784-100-10_b64.json`):

| Output-layer gradient | Rounds | Bytes (all parties) | Remark |
|---|---:|---:|---|
| squared error (used) | 0 | 0 | local subtraction |
| ReLU-normalised softmax | 188 | 3,568,130 | ReLU on 10 outputs, a sum, one reciprocal per sample, products; +2.8 % of a step |
| softmax (`Compiler.ml.softmax`) | 6,728 | 27,732,520 | exponentials and a division per sample; +22 % bytes, about 7 times the rounds of a whole step. **Cost only: its numerical accuracy under the secure fixed point was not validated** |

So the loss choice is justified by accuracy and by rounds first; in bytes it saves 22 % of a step, not an order of magnitude.

## 5. Validation against plaintext

### 5.1 What is compared

For the same weights and the same batch: (a) float64 on the same quantised numbers, (b) `FixedMLP`, the fixed-point emulation with
modelled probabilistic truncation. Errors are in real units; 1 LSB = 2^-16 = 1.53e-5. The secure result and the emulation differ
because the protocol's truncation noise is random.

### 5.2 Results (measured)

| Run | logits vs float, max (mean) | weights vs float, max (mean) | weights vs emulation, max | predictions equal | file |
|---|---:|---:|---:|---:|---|
| 784-16-10, batch 2, 3 steps | 8.0e-05 (1.2e-05) | W1 3.2e-05, W2 2.4e-05 | W1 4.6e-05, W2 3.1e-05 | 6 of 6 | `small_784-16-10_b2.json` |
| 784-100-10, batch 64, 2 steps | 1.2e-04 (1.3e-05) | W1 4.2e-04 (4.7e-06), W2 2.5e-05 | W1 4.3e-04, W2 4.6e-05 | 128 of 128 | `full_784-100-10_b64.json` |
| 784-100-10, batch 64, 78 steps (one epoch) | not recorded | W1 4.0e-03 (1.8e-04), W2 9.2e-03 (6.5e-04) | W1 5.3e-03, W2 6.2e-03 | accuracy 88.91 % against 88.87 % emulation, 88.75 % float | `train_1epoch_784-100-10_b64.json` |

The weights did move (largest change of W1 0.0083 in the 2-step run, 0.047 in the epoch), so the check is not trivial. Inference
(`infer` mode, untrained weights): predicted classes equal the plaintext ones for 64 of 64 (and 2 of 2) samples.

### 5.3 Why one weight can be 28 LSB off

Every product is accurate to about 1 LSB, yet the worst W1 cell of the 2-step run differs from float by 28 LSB. Measured in
`relu_flips.json` (emulation against float, 20 noise seeds, same weights and batch): when the truncation noise gives a hidden value
within a few LSB of zero the opposite sign, that sample's whole gradient contribution changes. Runs with at least one flip have a
largest W1 error of 14.0 to 27.5 LSB, runs without a flip 1.8 to 2.0 LSB. This is a property of fixed point plus ReLU, not a bug, and
the final accuracy is unaffected (88.91 % against 88.75 % after an epoch).

## 6. Cost

### 6.1 One training step, per operation (batch 64, 784-100-10; measured)

| Operation | Rounds | Bytes (all parties) | Share of bytes |
|---|---:|---:|---:|
| Layer 1 `z1 = X W1` (product + truncation) | 64 | 7,782,920 | 6.2 % |
| ReLU (comparison + bit x value) | 50 | 13,973,020 | 11.1 % |
| Layer 2 `z2 = h W2` | 10 | 768,000 | 0.6 % |
| Output error `d2 = z2 - y` | 0 | 0 | 0 |
| `dW2 = h^T d2` (product) | 1 | 24,240 | 0.02 % |
| Hidden error `d1` (product + truncation + bit x value) | 65 | 7,938,050 | 6.3 % |
| `dW1 = X^T d1` (product) | 1 | 1,884,000 | 1.5 % |
| **Weight update (79,510 truncations)** | 761 | **93,546,020** | **74.3 %** |
| Sum of the parts | 952 | 125,916,250 | |
| **Whole step (`run` mode)** | **948** | **125,660,820** | |

The parts add up to the whole step within 0.2 % (the difference is preprocessing batching). Forward pass only (`fwd1 + relu + fwd2`):
124 rounds, 22,523,940 bytes. The same table for 784-16-10, batch 2 is in `small_784-16-10_b2.json` (whole step 142 rounds, 15,611,872 bytes).

Derived unit costs: one comparison about 2.16 KB (ReLU part minus its multiplications, divided by 6,400), one truncation about 1.18 KB
(update part divided by 79,510), one matrix-product output 24 bytes (the `dW2` and `dW1` rows above are exactly 24 x outputs: 1,010 x 24 =
24,240 and 78,500 x 24 = 1,884,000). Counting the shapes, a step has 92,950 truncations and 6,400 comparisons (**derived**,
`operation_counts` in `full_784-100-10_b64.json`), so the truncations are about 87 % of the bytes (**derived**, an estimate from the unit costs).

### 6.2 Per sample, and the batch size (measured, `sweep_batch_784-100-10.json`, lr/B = 1/256)

| Batch | Rounds per step (default) | Bytes per step | Bytes per sample | Rounds per step, big preprocessing batch |
|---:|---:|---:|---:|---:|
| 1 | 782 | 96,088,276 | 96.1 MB | 26 |
| 4 | 790 | 97,508,016 | 24.4 MB | 26 |
| 16 | 820 | 102,945,376 | 6.43 MB | 28 |
| 64 | 948 | 125,660,820 | 1.96 MB | 28 |
| 128 | 1,116 | 155,626,740 | 1.22 MB | 30 |

The update (79,510 truncations, 93.5 MB) is paid once per step whatever the batch, so a large batch is the cheapest way to use the
network; only the ReLU and the forward/backward products grow with the batch. Cost is identical for different inputs and weights:
the real-shape step costs the same 125,660,820 bytes with uniform random pixels and random weights (sweep) and with MNIST pixels and
the PyTorch initialisation (validation), and the test `test_cost_does_not_depend_on_the_data_or_the_weights` (tiny shape, all-zero
pixels against random pixels, different weights) passes. As for the SNN, sparsity or the content of the image buys nothing here.

### 6.3 Per epoch

| | Bytes | Rounds | Kind |
|---|---:|---:|---|
| One epoch, 78 steps, 4,992 images, batch 64 | **9,790,719,200** | **73,854** | **measured** (`run` minus `base` with 78 steps) |
| 78 steps by multiplication (78 x 125,660,820) | 9,801,544,000 | 73,944 | derived, differs from the measurement by 0.11 % |
| 5,000 images by extrapolation (78.125 steps) | 9,817,251,562 | 74,062 | **estimate** (`epoch_estimate`) |
| 20 epochs, 1,560 steps | 195,811,409,000 | 1,477,043 | **measured** (mode `efull` minus `ebase`, includes opening the final weights once) |

### 6.4 Inference (measured, batch 64)

23,560,720 bytes and 156 rounds for 64 images (368 KB per image), including the argmax (1,250,310 bytes, 36 rounds). Predicting the
10,000 test images this way would cost about 3.7 GB (**estimate**: 10,000 / 64 batches x 23.56 MB). For comparison, the secure SNN's
LIF forward pass alone costs 11.3 MB per image (README, Phase 6).

### 6.5 Rounds: MP-SPDZ counts preprocessing rounds

The "rounds" MP-SPDZ prints include the rounds of preprocessing, generated in batches of 10,000 (`-b`, default). The truncation
needs about 48 random bits per value, so a step needs hundreds of preprocessing batches. **Measured** on the same compiled programs:
the whole step is 1,111 rounds with the default batch and 191 with `-b 1000000` (`costs.run` and `costs.run_bigbatch` in
`full_784-100-10_b64.json`, not yet minus `base`), so the step cost minus `base` is 948 against 28 rounds (the update mode alone gave
924 against 242 rounds in a manual run that is not archived). A larger preprocessing batch lowers rounds
and raises bytes a little (125.66 MB to 133.53 MB per step at batch 64, because more is generated than needed; at the tiny shape
15.6 MB to 24.7 MB). So **round counts in this repository (including Phases 6-7) are not the online dependency depth**, and the
latency of a real network depends on that depth, not on these counts. Bytes are the robust figure. I recommend that the thesis
reports both columns, as above; the SNN numbers should be re-measured the same way before they are compared on rounds.

### 6.6 The truncation trade-off (docs/threat-model.md, L7)

Everything above uses MP-SPDZ's default probabilistic truncation, which the compiler warns "leaks some information". With
round-to-nearest (`rn`) the whole step costs **311,139,820 bytes and 989 rounds** instead of 125,660,820 and 948 (**measured**,
batch 64): 2.48 times the bytes, 1.04 times the rounds. At 784-16-10, batch 2 it is 41,139,372 against 15,611,872 bytes. Accuracy is the same
for both (94.90 against 94.88 in the plaintext emulation), so the choice is a security-versus-cost decision, not an accuracy one.
The leakage itself was **not analysed here**.

## 7. Comparison with the secure SNN: how to read it

| | Secure ANN (this report) | Secure SNN (README, Phases 6-7) |
|---|---|---|
| Forward pass per image | 352 KB (`fwd1 + relu + fwd2` / 64), 368 KB with argmax | 11.3 MB, 314 rounds (LIF forward, T = 25) |
| Training, per image / sample | 1.96 MB at batch 64, 96.1 MB at batch 1 | 312.5 MB, 5,655 rounds (one STDP image) |
| One epoch of about 5,000 images | 9.79 GB, **measured** (4,992 images) | about 1.6 TB, **estimate** from one image |
| What is trained | the whole network, with labels | the hidden layer only, no labels; the readout comes on top and was not included |
| Plaintext accuracy | 94.88 % (SGD recipe), 92.98 % (Adam recipe) | 81.36 +- 1.24 % (`docs/reports/plaintext.md`) |

Fairness caveats: the ANN has no time dimension (one pass per sample against 25 steps), the SNN number excludes the readout and
is an extrapolation from one image, the ANN gets labels while STDP does not, and the SNN pipeline has not been optimised. These are
facts about the current implementations under this protocol, not a verdict on spiking networks. The batch size matters: at batch 1
the ANN is only 3.3 times cheaper per sample.

## 8. Security statement

Protocol: MP-SPDZ `replicated-ring-party.x`, 3 parties, honest majority, **semi-honest**, at most one corrupted party; it remains a
**candidate** pending supervisor approval (`docs/supervisor-questions.md`).

| Value | Status |
|---|---|
| images, labels, weights, biases, pre-activations, ReLU bits, activations, logits, gradients, updated weights | secret-shared |
| shapes, batch size, learning rate, number of steps, loss type, fixed-point format, the program itself | public |
| `run` and the one-operation modes | open the constant 0 only |
| `infer` | opens the predicted class of every sample to all parties |
| `full` (validation only) | opens every logit, the last-step pre-activations and the whole final model; never a result of "secure training" |
| trained model | stays shared in `run`; the policy for opening it is undecided (docs/threat-model.md, L8) |

Not claimed: security against a malicious party or against two colluding parties; protection of the opened predictions; detection of
an out-of-range value (the 64-bit ring wraps silently: the runner checks the initial weights and inputs against the 2^15 limit, and the
emulation can count gradients too large for the 47-bit truncation, but the secure program has no such check); anything about timing or
network metadata. The probabilistic truncation leak (L7) applies to every number in this report.

## 9. Open problems

1. **The weight update dominates**: 74 % of a step is the truncation of 79,510 gradients. Ideas for Stage 5, **none measured here**:
   a smaller truncation width than 47 bits, deferring or merging truncations, a protocol with cheaper truncation. Switching on
   `program.use_trunc_pr` is not a fix for the leak (docs/threat-model.md, note on L7).
2. **The 20-epoch secure training is one seed** (batch order of seed 0; run twice, 94.61 % and 94.65 %). First run: 94.61 % on shares against 94.63 % for the emulation and
   float64 on the same batches. It needs the `epochs` task, which shares each image once (`train` shares a copy per epoch and runs
   out of memory):
   `python src/mpc_ann.py epochs --hidden 100 --batch 64 --lr 0.25 --epochs 20 --out results/experiments/secure_ann/train_20epoch_784-100-10_b64.json`
3. **Round counts** are not online depth (section 6.5); the time on a network is not estimated (that is the job of the time model).
4. **Accuracy study limits**: three seeds, one split, learning-rate grid with the best value at the edge for three variants, batch
   fixed at 64, `lr / B` restricted to powers of two.
5. **No range checks inside the secure program** (section 8).
6. `loss_softmax` compiles and runs but its numerical result was not compared with plaintext; only its cost is reported.
7. Whole batches only: 4,992 of the 5,000 training images per epoch.
8. In the complete test suite, run after my own tests passed, the failures were in `tests/test_mpc_train.py` and `tests/test_mpc_readout.py`
   (other workers' files, still changing); `tests.test_mpc_ann` and every older test module pass (59 tests).

## 10. Decisions needed from the maintainer or supervisor

1. **Truncation** (L7): default probabilistic (1x) or round-to-nearest (2.48x bytes for the ANN, 1.9x for the SNN image). Same decision for both models, or the comparison is unfair.
2. **Which plaintext ANN is "the baseline"**: Adam + cross-entropy (92.98 %) or the like-for-like SGD + squared error (94.88 %). I suggest reporting both and comparing the secure ANN with the second.
3. **Batch size for the headline comparison** (1.96 MB per sample at 64, 96.1 MB at 1), and whether the SNN should be compared at its own natural batch of 1.
4. **Who receives the predictions** of `infer` and whether the trained model may ever be opened (L8).
