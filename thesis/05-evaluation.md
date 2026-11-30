# Evaluation

**Status of this chapter: filled for every measurement that exists; `TODO` marks what does not exist yet.** Every number is traceable to
a report under `docs/reports/` or to a result file under `results/experiments/`; the source is named under each table. Tags as in
`thesis/README.md`: **[measured]**, **[derived]** (arithmetic on measured numbers), **[estimate]** (extrapolation), **[open question]**,
**[TODO]**. Provisional table labels (T2, T3, ...) are listed in `figures.md`. What is still missing: the final four-model comparison
(T14, worker G), the time model (T18), real network emulation, energy, and whatever the optimisation report does not yet state as
measured (T16).

**Two conventions apply to every secure table.**

1. *Bytes* are MP-SPDZ's "Global data sent", the sum over the three parties ($1\ \text{MB} = 10^6$ bytes). *Rounds* are the rounds MP-SPDZ
   prints, which include the rounds of generating preprocessing in batches of 10,000 (Chapter 4, "Round-count convention"). Every
   rounds column below is named **default** (MP-SPDZ's batch) or **big** (`-b 1000000`). Only the secure ANN and the secure readout were
   measured in both conventions; **the rounds of Phases 6 and 7 and of the chain are default-batch rounds**, and rounds of the SNN
   must not be compared with the big-batch rounds of the ANN.
2. *Cost* of an operation is cost(mode) minus cost(`base`); a *validation run* opens values to compare with plaintext and is never
   counted in a cost; a *cost run* opens one aggregate or a constant (Chapter 4).

## Experimental setup

| Item | Value | Source |
|---|---|---|
| Machine | one Linux machine under WSL2; 7.7 GB RAM, 20 cores shared with other jobs; exact CPU model **TODO** | `docs/PLAN.md` |
| Plaintext runs | CPU, 3 PyTorch threads for the multi-seed study (results are deterministic for a machine and thread count, not bit-identical across thread counts), Python 3.12, PyTorch (versions in `requirements-freeze.txt`) | `docs/reports/plaintext.md` |
| MPC framework | MP-SPDZ, commit `878813125a89f7414c2a23ec844a8c184e2784e9` (`v0.4.4-23-g87881312`) | `git submodule status` |
| MPC setting (candidate) | `replicated-ring-party.x`, 3 parties on `localhost`, 64-bit ring, fixed point with 16 fractional bits, semi-honest, honest majority, default probabilistic truncation unless a table says otherwise | README, Chapter 3 |
| Compile flags | `-M -R 64` (Chapter 4 explains `-M`) | Chapter 4 |
| What counts as cost | rounds and bytes, all parties summed; time on one machine is not a network time | Chapter 3 |
| Data | MNIST; 5,000 training, 1,000 validation, 10,000 test images; $T = 25$ | `configs/experiment_config.yaml` |
| Seeds | plaintext: seeds 0 to 4; secure runs: one data set and one start state per experiment (stated per table) | `docs/reports/plaintext.md` |
| Concurrency | the secure measurements were made while other jobs used the machine; this affects wall-clock seconds, not rounds and bytes | `docs/reports/secure_chain.md` |

## Plaintext results

### Multiple seeds

T2: Plaintext accuracy and macro-F1 on the full 10,000-image test set, seeds 0 to 4, default hyperparameters (untuned): mean $\pm$ sample
standard deviation ($n - 1$) and range. Source: `docs/reports/plaintext.md`, section 1 (`results/experiments/plaintext/multiseed.json`).
**[measured]**

| Model | Learning | Accuracy, mean $\pm$ std (%) | Accuracy range (%) | Macro-F1, mean $\pm$ std (%) | Macro-F1 range (%) |
|---|---|---:|---|---:|---|
| ANN 784-100-10 (ReLU) | backpropagation (Adam, cross-entropy), supervised | 93.11 $\pm$ 0.38 | 92.51 to 93.41 | 93.03 $\pm$ 0.40 | 92.40 to 93.33 |
| SNN: STDP hidden layer + linear readout | local STDP (unsupervised, 1 epoch) + supervised readout | 81.36 $\pm$ 1.24 | 80.22 to 83.40 | 80.98 $\pm$ 1.26 | 79.90 to 83.06 |
| Control: untrained random hidden layer + same readout | readout only | 54.81 $\pm$ 1.00 | 53.26 to 55.68 | 53.74 $\pm$ 1.22 | 51.76 to 54.76 |

Paired differences on the same seed (points): SNN minus control $= 26.55 \pm 1.10$ (min 25.22, max 27.72); ANN minus SNN $= 11.76 \pm 1.56$
(min 9.11, max 13.15) **[measured]**. With only five seeds the standard deviation is itself uncertain (the report estimates its relative error as
about one third), so the range is the more honest summary; no significance test was run. The seed fixes the data split, the ANN
initialisation and batch order, the hidden-layer initialisation and the STDP order together, so the reported spread is the total
variation, not the effect of one source.

T2b: The same results per seed (percent). Source: same. **[measured]**

| Seed | ANN acc | ANN F1 | SNN acc | SNN F1 | Control acc | Control F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92.96 | 92.88 | 80.90 | 80.60 | 55.68 | 54.73 |
| 1 | 92.51 | 92.40 | 83.40 | 83.06 | 55.68 | 54.76 |
| 2 | 93.41 | 93.33 | 81.54 | 81.17 | 54.84 | 53.82 |
| 3 | 93.37 | 93.29 | 80.22 | 79.90 | 54.57 | 53.65 |
| 4 | 93.31 | 93.25 | 80.72 | 80.19 | 53.26 | 51.76 |

The `seed: 0` row reproduces the single-seed row of the dashboard and of the earlier README (ANN 92.96, SNN 80.90, control 55.68). Most SNN
errors are between visually similar digits; the per-class recall averaged over seeds ranges for the SNN from 99.1 % (digit 1) to 67.8 %
(digit 9), against 98.2 % to 90.0 % for the ANN **[measured]** (`docs/reports/plaintext.md`, section 1).

*Evaluation noise from the spike encoder.* The dashboard always encodes the test set with the same seeds. Re-encoding it with three other
seeds and reusing the trained model changes the SNN accuracy by a within-seed standard deviation of 0.08 points (control: 0.28), for
comparison with a binomial sampling error of 0.40 points on 10,000 test images at 80 % **[measured]**.

*Two plaintext ANN numbers.* The Adam-trained ANN reaches 93.11 % over five seeds here, whereas `docs/reports/secure_ann.md` quotes 92.98 %
(92.92, 92.83, 93.20) for the same recipe over three seeds. For seed 0 the two differ by 0.04 points, which is the size of the documented
dependence on the number of PyTorch threads (92.94, 92.92 and 92.96 % with one, two and three threads); for seeds 1 and 2 they differ by 0.32 and
0.21 points, which is larger and was not explained **[open question]**. Both numbers are quoted with their source and never mixed.

T3: Per-image activity of the SNN pipeline. Sources: README (plaintext operation counts) and `docs/reports/plaintext.md`, section 1 (activity
over seeds). These are *plaintext* counts and not an MPC cost. **[measured]**

| Quantity | Value |
|---|---:|
| Input spikes per test image ($T = 25$, 784 pixels, 19,600 possible) | 2,597.4 (the same for every seed: the feature encodings do not depend on the seed) |
| Hidden spikes per test image (winner-take-all, trained layer) | 4.01 $\pm$ 0.03 over seeds |
| Hidden neurons that fire at least once on the test set | 99.6 $\pm$ 0.5 of 100 |
| Winning steps per training image, averaged over the STDP epoch | 8.03 (8.01 to 8.05 over seeds) |
| Hidden spikes per test image of the untrained control layer | 13.54 $\pm$ 0.06 |
| Dense synaptic additions (every weight, every step) | 1,960,000 |
| Event-driven synaptic additions (only where an input spiked) | 259,740 |
| ANN multiplications (for comparison) | 79,400 |

Derived: the input spike density is $2{,}597 / 19{,}600 \approx 13\ \%$, and the event-driven count is about 13 % of the dense count
**[derived]**. The winner counts depend strongly on the state of the layer: about 8.0 winning steps per training image on average during the
STDP epoch, about 4.0 hidden spikes per test image with the trained layer, and 17.5 of 25 steps per image in the first 100 images from the
untrained start state used by the chain (T12) **[measured]**.

### The control puzzle

The control gave exactly 55.68 % on seeds 0 and 1. `docs/reports/plaintext.md`, section 2, tested four explanations. **[measured]**

| Explanation | Result |
|---|---|
| Same hidden layer for both seeds (pipeline bug) | rejected: weight correlation 0.008, maximum difference 0.208; 0.02 % of the test images have the same 100-dimensional feature vector |
| Same predictions | rejected: 42.5 % of the test images get the same class; 1,862 images are correct for seed 0 only and 1,862 for seed 1 only; the confusion matrices and macro-F1 (54.726 against 54.756) differ |
| Accuracy does not depend on the seed | rejected: seeds 2, 3, 4 give 5,484, 5,457, 5,326 correct images; over seeds 0 to 24 the control ranges from 47.91 % to 56.26 % (std 1.96 points) |
| Coincidence of two integers | what remains: 1 of 300 seed pairs ties among seeds 0 to 24 (0.43 expected by chance, a normal approximation) |

The tie is a coincidence and not a property of the setup. The consequence for the thesis is that 55.68 % overstates the control by about
1.9 points (25-seed mean 53.80 %), and single-seed accuracies that look identical say nothing.

### STDP sensitivity

T5: Sensitivity study of the STDP hyperparameters: seed 0, one setting changed at a time, 11 extra runs. Source: `docs/reports/plaintext.md`,
section 3 (`results/experiments/plaintext/sensitivity.json`). **[measured]** The defaults in `configs/experiment_config.yaml` were not changed.

| Setting | Val. acc. (%) | Test acc. (%) | Test vs default (points) | Test macro-F1 (%) | Hidden spikes per image | Neurons fired | Mean $\theta$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| default (lr 0.02, $\theta_+$ 0.5, 1 epoch, threshold 15) | 79.5 | 80.90 | +0.00 | 80.60 | 3.99 | 99 | 201.1 |
| lr = 0.005 | 78.0 | 81.12 | +0.22 | 80.69 | 4.37 | 100 | 195.9 |
| lr = 0.01 | 82.7 | 82.09 | +1.19 | 81.52 | 4.24 | 100 | 199.3 |
| lr = 0.04 | 77.5 | 80.96 | +0.06 | 80.55 | 3.64 | 100 | 206.2 |
| $\theta_+$ = 0.1 | 78.1 | 80.06 | -0.84 | 79.55 | 9.66 | 98 | 79.4 |
| $\theta_+$ = 0.25 | 79.5 | 80.23 | -0.67 | 79.58 | 6.00 | 100 | 138.5 |
| $\theta_+$ = 1.0 | 80.1 | 81.23 | +0.33 | 81.00 | 2.46 | 100 | 278.6 |
| $\theta_+$ = 2.0 | 71.4 | 73.04 | -7.86 | 74.14 | 1.32 | 100 | 367.1 |
| 2 epochs | 82.0 | 83.11 | +2.21 | 82.87 | 2.43 | 100 | 280.2 |
| 3 epochs | 77.3 | 80.03 | -0.87 | 80.50 | 1.69 | 100 | 332.4 |
| threshold = 10 | 81.0 | 81.92 | +1.02 | 81.29 | 3.99 | 100 | 205.9 |
| threshold = 25 | 80.0 | 81.05 | +0.15 | 80.55 | 4.02 | 100 | 190.0 |

Reading: the seed-to-seed standard deviation of the SNN is 1.24 points, so 9 of the 11 changes are within one standard deviation of the default.
Better by more than one standard deviation: 2 epochs (+2.21), but 3 epochs is below the default, so there is no clear trend. Worse by more than one:
$\theta_+ = 2.0$ (-7.86). The hidden activity falls monotonically as $\theta_+$ grows (9.66, 6.00, 3.99, 2.46, 1.32 spikes per image). The study
is one seed and one setting at a time; it is a screening, not a tuning, and it justifies no change of the defaults. A finding for the cost
analysis: the secure cost of an STDP image does not depend on the input, so the secure cost grows linearly with the number of epochs, and the
2-epoch setting would double it (T12) **[derived]**. For context, the accuracy of the published network of similar structure has to be taken
from Diehl and Cook [@diehl2015] and compared with care, because this network differs in several ways (Chapter 2) **[verify]**.

### Fixed-point effect

T6: Test accuracy of the plaintext forward passes after quantisation to 16 fractional bits (rounding to nearest), full test set, five seeds.
Source: `docs/reports/plaintext.md`, section 4 (`results/experiments/plaintext/fixedpoint.json`). **[measured]** The weights are trained in float;
only the forward pass is fixed point. For the SNN, (i) uses the float readout on the fixed-point features, (ii) retrains the readout on
them, (iii) also quantises the readout.

| Model | Float accuracy, seeds 0 to 4 (%) | Fixed point, 16 bits | Difference |
|---|---|---|---:|
| ANN | 92.96, 92.51, 93.41, 93.37, 93.31 | identical on every seed (also with floor rounding) | +0.00 on every seed |
| SNN (STDP + readout), variants (i), (ii), (iii) | 80.90, 83.40, 81.54, 80.22, 80.72 | identical on every seed, all three variants (also with floor rounding) | +0.00 on every seed |

The test set has 10,000 images, so 0.01 points is one image: the largest difference over seeds, rounding modes and readout variants is zero
images. At least 99.97 % of the test images have exactly the same 100 hidden spike counts as in float (at most 3 images per seed differ). The
largest membrane value seen is 313.8, far below the $2^{15}$ limit of the secure format; for the ANN the largest absolute logit difference to
float is between 0.00036 and 0.00062 and the largest value is 36.8 **[measured]**.

T6b: Negative control of the emulation: seed 0, rounding to nearest, fewer fractional bits (test accuracy in %). Source: same. **[measured]**

| Fractional bits | SNN (variant i) | ANN |
|---:|---:|---:|
| 16 | 80.90 | 92.96 |
| 12 | 80.90 | 92.96 |
| 10 | 80.90 | 92.96 |
| 8 | 80.89 | 92.93 |
| 6 | 80.83 | 92.91 |
| 4 | 80.41 | 92.83 |

This only shows that the emulation reacts to precision; it is not a recommendation to use fewer bits. **What the study does not show:** the weights
were trained in float, so it says nothing about STDP *training* in fixed point (the chain, T12, covers that for 100 images); MP-SPDZ's probabilistic
truncation is not emulated, only the two deterministic roundings that bracket it; the ANN is the inference pass only; nothing in it was run under
MPC. For the ANN trained in fixed point see T7e, for the readout T13a.

## Secure building blocks (Phase 5)

T19: Cost of one addition, one multiplication and one comparison of two secret 64-bit values in MP-SPDZ (all parties, minus the `base`
program). **[TODO]** The measurement is produced by `mpc_real.run_all` (dashboard Phase 5, "Run in real MP-SPDZ"); no recorded run exists in a
report or result file, and no MP-SPDZ job was run for this chapter.

| Operation | Rounds | Data sent (all 3 parties) | Expected from the protocol description |
|---|---:|---:|---|
| Addition | TODO | TODO | local: 0 rounds, 0 bytes |
| Multiplication | TODO | TODO | one round (Chapter 2) |
| Comparison $a < b$ | TODO | TODO | many rounds (bit-level protocol; Chapter 4 explains how MP-SPDZ does it) |

T19b: Unit costs of the building blocks, read from the larger measured programs (so with the fixed-point format of those programs). All
**[derived]** from the measured rows named in the last column.

| Unit | Cost | Derivation | Source |
|---|---:|---|---|
| Matrix-product output, secret times secret (one reshare) | 24 bytes | 3 parties $\times$ 8 bytes; `bwd2` row: $1{,}010 \times 24 = 24{,}240$; `bwd1`: $78{,}500 \times 24 = 1{,}884{,}000$ | `docs/reports/secure_ann.md`, 6.1 |
| Secret multiplication in the SNN (scatter, one per weight) | about 24 bytes | $1{,}881{,}602 / 78{,}400 = 24.0$ | `results/mpc/secure_stdp.json` |
| Comparison (threshold test of the SNN) | 2,136 bytes | $213{,}602 / 100$ | same |
| Comparison (ANN ReLU) | about 2.16 KB | report's derivation | `docs/reports/secure_ann.md`, 6.1 |
| One truncation, default probabilistic, `sfix` products (SNN trace, ANN update) | 1,176 bytes in both programs | SNN trace $921{,}982 / 784$; ANN update $93{,}546{,}020 / 79{,}510 = 1{,}176.5$ | `results/mpc/secure_stdp.json`; `secure_ann.md` |
| One truncation in the readout | about 1.57 KB | $1{,}586{,}016 / 1{,}010$ (an upper bound: includes the exact product) | `docs/reports/secure_readout.md`, 5.2 |

The two programs with 1,176 bytes per truncation use the standard `sfix` truncation; the readout truncates a 62-bit quantity
(`TRUNC_K = 62` in `secure_readout.mpc`), and the larger unit cost is consistent with a cost that grows with the bit length, which was
**not** isolated by an experiment **[hypothesis]**. The unit costs make clear where the bytes go: a truncation costs about 49 times a
matrix-product output and a comparison about 89 times **[derived: 1,176 / 24 and 2,136 / 24]**.

## Secure ANN

The secure ANN (Chapter 4) is the 784-100-10 ReLU network with SGD and squared error on the linear outputs, batch 64 unless stated, learning
rate $\text{lr}/B = 2^{-8}$ in the cost runs. Source for the whole section: `docs/reports/secure_ann.md`; result files in
`results/experiments/secure_ann/`.

T7: Cost of one training step by operation, batch 64, default round convention. **[measured]** (`full_784-100-10_b64.json`)

| Operation | Rounds | Bytes (all parties) | Share of the bytes of the step **[derived]** |
|---|---:|---:|---:|
| Layer 1 $z_1 = X W_1$ (product and truncation) | 64 | 7,782,920 | 6.2 % |
| ReLU (comparison and bit times value) | 50 | 13,973,020 | 11.1 % |
| Layer 2 $z_2 = h W_2$ | 10 | 768,000 | 0.6 % |
| Output error $d_2 = z_2 - y$ | 0 | 0 | 0 |
| $dW_2 = h^{\top} d_2$ (product) | 1 | 24,240 | 0.02 % |
| Hidden error $d_1$ (product, truncation, bit times value) | 65 | 7,938,050 | 6.3 % |
| $dW_1 = X^{\top} d_1$ (product) | 1 | 1,884,000 | 1.5 % |
| **Weight update (79,510 truncations)** | 761 | **93,546,020** | **74.3 %** |
| Sum of the parts | 952 | 125,916,250 | |
| **Whole step (`run` mode)** | **948** (28 big) | **125,660,820** | 100 % |

The parts add up to the whole within 0.2 % of the bytes. The forward pass alone (layer 1, ReLU, layer 2) is 124 rounds and 22,523,940 bytes.
Counting shapes, a step has 92,950 truncations and 6,400 comparisons, so the truncations are about 87 % of the bytes **[derived, from the unit
costs]**.

T7b: Cost per step and per sample against the batch size (`lr / B = 1/256`). **[measured]** (`sweep_batch_784-100-10.json`)

| Batch | Rounds per step, default | Rounds per step, big | Bytes per step (default) | Bytes per sample (default) **[derived]** |
|---:|---:|---:|---:|---:|
| 1 | 782 | 26 | 96,088,276 | 96.1 MB |
| 4 | 790 | 26 | 97,508,016 | 24.4 MB |
| 16 | 820 | 28 | 102,945,376 | 6.43 MB |
| 64 | 948 | 28 | 125,660,820 | 1.96 MB |
| 128 | 1,116 | 30 | 155,626,740 | 1.22 MB |

The update (79,510 truncations, 93.5 MB) is paid once per step whatever the batch, so the batch size is the main lever on the cost per
sample. The cost is identical for different inputs and weights: the real-shape step costs 125,660,820 bytes both with uniform random pixels
and random weights (sweep) and with MNIST pixels and the PyTorch initialisation (validation run), and a unit test (all-zero against random
pixels, different weights) passes **[measured]**.

T7c: Epoch, inference and truncation variant. **[measured]** unless marked.

| Item | Rounds | Bytes (all parties) | Source |
|---|---:|---:|---|
| One epoch on shares, 78 steps, 4,992 images, batch 64, default | 73,854 | 9,790,719,200 (9.79 GB) | `train_1epoch_784-100-10_b64.json` |
| The same epoch, big preprocessing batch | 2,132 | 9,790,989,200 | same file (not in the report text) |
| 78 steps by multiplication ($78 \times 125{,}660{,}820$) | 73,944 | 9,801,544,000 | **[derived]**, 0.11 % from the measurement |
| 5,000 images by extrapolation (78.125 steps) | 74,062 | 9,817,251,562 | **[estimate]** |
| 20 epochs | about 1.5 million | about 196 GB | **[estimate]** ($20 \times$ the measured epoch); not run |
| Inference, batch 64, default (includes the argmax: 1,250,310 bytes, 36 rounds) | 156 | 23,560,720 (368 KB per sample) | `full_784-100-10_b64.json` |
| Inference, batch 64, big | 46 | 23,523,820 | same file |
| Inference of the 10,000 test images | | about 3.7 GB | **[estimate]** ($10{,}000/64 \times 23.56$ MB) |
| One step with round-to-nearest truncation (`rn`), default | 989 | 311,139,820 | same; 2.48 times the bytes and 1.04 times the rounds of the default |

One epoch took about 30 s of compute for the three parties on this machine (one machine, other jobs running; not a network time). The secure
inference opens only the predicted class of each sample.

T7d: Loss choice: accuracy and cost. Accuracy: `experiments/secure_ann/study.py`, project split (5,000 / 1,000 / 10,000), batch 64, 20 epochs,
same initialisation and batch order for every variant, 3 seeds (initialisation and shuffling), learning rate chosen from $\{1/2, \dots, 1/64\}$ on
validation accuracy; **[measured]** by the integer emulation of the secure program (`accuracy.json`).

| Variant | lr | Test accuracy, mean $\pm$ std (3 seeds, %) | Notes |
|---|---:|---:|---|
| float SGD, softmax + cross-entropy | 1/2 | 94.54 $\pm$ 0.16 | best lr is at the edge of the grid |
| float SGD, squared error, linear outputs | 1/4 | 94.84 $\pm$ 0.18 | |
| float SGD, ReLU-normalised softmax | 1/2 | 86.84 $\pm$ 4.63 | unstable, one seed at 81.5 |
| **fixed point, squared error, probabilistic truncation (the secure program)** | 1/4 | **94.88 $\pm$ 0.22** | no overflow in any step |
| fixed point, squared error, round-to-nearest truncation | 1/4 | 94.90 $\pm$ 0.17 | |
| fixed point, squared error, floor truncation | 1/4 | 94.83 $\pm$ 0.19 | worse at small learning rates (validation 83.8 % at lr 1/64 against 89.6 %) |
| fixed point, ReLU-normalised softmax, probabilistic truncation | 1/4 | 88.74 $\pm$ 0.21 | the secure program would wrap around in 827 to 913 of 1,560 steps |
| fixed point, softmax + cross-entropy (float from fixed-point logits) | 1/2 | 94.55 $\pm$ 0.08 | |
| reference: Adam + cross-entropy, float (`src/ann_model.py`, 20 epochs, lr $10^{-3}$) | | 92.98 (92.92, 92.83, 93.20) | the repository's baseline recipe (see "Two plaintext ANN numbers" above) |

Squared error is not worse than softmax with cross-entropy here (94.84 against 94.54, standard deviation about 0.2 over three seeds; the
cross-entropy rows are not tuned symmetrically because their best learning rate is the largest in the grid). The 16-bit fixed-point
arithmetic costs no accuracy that this study can see (94.88 against 94.84), and the three truncation rules end within 0.07 points of each
other at the best learning rate. The SGD recipe beats the repository's Adam recipe by about 1.9 points at 20 epochs; this is a
hypothesis-level observation (the Adam recipe was not tuned), but it means that "the plaintext ANN" of a comparison must be named.

Cost of the alternatives to squared error, batch 64, per step, default rounds. **[measured]** (`full_784-100-10_b64.json`)

| Output-layer gradient | Rounds | Bytes | Remark |
|---|---:|---:|---|
| squared error (used) | 0 | 0 | local subtraction |
| ReLU-normalised softmax | 188 | 3,568,130 | +2.8 % of a step; unusable in accuracy (above) |
| softmax (`Compiler.ml.softmax`) | 6,728 | 27,732,520 | +22 % bytes, about 7 times the rounds of a whole step; **cost only**, its numerical accuracy under the secure fixed point was not validated |

T7e: Secure step against plaintext (same weights, same batch; 1 LSB $= 2^{-16} = 1.53 \cdot 10^{-5}$). **[measured]**

| Run | Logits vs float, max (mean) | Weights vs float, max (mean) | Predictions equal | File |
|---|---|---|---:|---|
| 784-16-10, batch 2, 3 steps | 8.0e-05 (1.2e-05) | W1 3.2e-05, W2 2.4e-05 | 6 of 6 | `small_784-16-10_b2.json` |
| 784-100-10, batch 64, 2 steps | 1.2e-04 (1.3e-05) | W1 4.2e-04 (4.7e-06), W2 2.5e-05 | 128 of 128 | `full_784-100-10_b64.json` |
| 784-100-10, batch 64, 78 steps (one epoch) | not recorded | W1 4.0e-03 (1.8e-04), W2 9.2e-03 (6.5e-04) | accuracy 88.91 % secure, 88.87 % emulation, 88.75 % float | `train_1epoch_784-100-10_b64.json` |

The worst weight of the 2-step run differs from float by 28 LSB. The report traces this to ReLU sign flips: when the truncation noise gives a
hidden value within a few LSB of zero the opposite sign, one sample's gradient contribution changes. Runs of the emulation with at least one
flip have a largest W1 error of 14.0 to 27.5 LSB, runs without a flip 1.8 to 2.0 LSB (`relu_flips.json`, 20 noise seeds). It is a property of
fixed point with ReLU and not a bug. Accuracy of the secure epoch (10,000 test images, opened weights, validation run): secure 88.91 %,
emulation 88.87 %, float 88.75 %; an untrained network scores 8.13 %. **Only one epoch was trained on shares; the 20-epoch accuracy
of 94.88 % comes from the emulation** (T7d), which agrees with the secure run within 0.1 points after one epoch. A 5-epoch secure run was started
and lost when the machine's `/tmp` was cleared.

## Secure SNN

### Forward pass of the hidden layer (Phase 6)

T8: Secure LIF forward pass for one image: agreement with the plaintext layer. Source: README, section "Secure LIF forward pass (Phase 6)".
**[measured]**

| Check | Result |
|---|---|
| Spikes that differ from the plaintext layer | 0 of 2,500 spike cells (25 time steps × 100 neurons), on the two images tried (images 0 and 3, with 167 and 546 spikes) |
| Largest membrane error | about 0.003 (the fixed-point step is 0.000015; the error accumulates through the leak) |

T9: Secure LIF forward pass: cost of one time step on all 100 neurons, and of the whole pass (default rounds). Same source. **[measured]**

| Operation | Rounds | Data sent (all 3 parties) |
|---|---:|---:|
| Synaptic current $W \cdot s$ (fixed-point matrices) | 4 | 120 KB |
| Leak $\beta \cdot u$ | 3 | 116 KB |
| Threshold $u \ge \vartheta$ | 9 | 214 KB |
| Reset $u - \vartheta \cdot \text{spike}$ | 0 | 0 (threshold 50 is a whole number) |
| **Whole forward pass, 25 time steps** | **314** | **11.3 MB** (plus 0.8 MB once to share the inputs) |

Notes: the bytes of the parts add up to the whole ($25 \times 450\ \text{KB} \approx 11.3$ MB **[derived]**); the rounds do not (16 per step $\times$ 25
= 400 against 314 measured **[derived from measured]**; Chapter 4). Two images with 167 and 546 spikes sent exactly the same number of bytes.
A fractional public threshold (1.5) makes the reset cost communication (3 rounds and about 82 KB per time step in a quick check) **[measured]**.
This is the forward pass of a *different* layer variant (fixed threshold, subtract-reset, no winner-take-all) from the one that STDP trains.

### One STDP training image (Phase 7)

T10: Secure STDP image: agreement with the plaintext trainer, images 0, 1, 2 of the test set, from the same trained start state. Source: README,
section "Secure STDP image (Phase 7)". **[measured]**

| Check | Result |
|---|---|
| Time steps with a different winner than plaintext | 0 of 25 on each of the three images (with 3, 4 and 2 winning steps) |
| Largest weight error after the image | at most 0.00007 (the fixed-point step is 0.000015) |
| Threshold ($\theta$) error | 0 |

T11: Secure STDP image: cost by operation, default rounds. Source: the dashboard's last saved record of the image-0 run
(`results/mpc/secure_stdp.json`, read only; its grouped sums are the rows of the README), whole image from README and chain report.
**[measured]** unless marked. The record is dashboard state and can be overwritten when Phase 7 is run again **[open question: re-record with a script]**.

| Part | Per | Rounds | Bytes (all parties) | Bytes per image | Share of the image **[derived]** |
|---|---|---:|---:|---:|---:|
| Rescale to $w_{\text{norm}}$ | image | 2,362 | 96,318,932 | 96,318,932 | 30.8 % |
| Keep weights in $[0, w_{\max}]$ (winner's column) | step | 28 | 3,389,952 | 84,748,800 | 27.1 % |
| Write the column back (scatter) | step | 1 | 1,881,602 | 47,040,050 | 15.1 % |
| STDP change $\text{lr}(x - x_t)(w_{\max} - w)$ | step | 19 | 1,862,782 | 46,569,550 | 14.9 % |
| Input trace | step | 9 | 921,982 | 23,049,550 | 7.4 % |
| Winner-take-all | step | 74 | 448,102 | 11,202,550 | 3.6 % |
| Threshold test (secret $\vartheta$) | step | 9 | 213,602 | 5,340,050 | 1.7 % |
| Leak $\beta u$ | step | 3 | 116,064 | 2,901,600 | 0.9 % |
| Gather the winner's column | step | 1 | 18,816 | 470,400 | 0.15 % |
| Synaptic current (integer times raw weights) | step | 1 | 2,400 | 60,000 | 0.02 % |
| Reset of the membranes | step | 1 | 2,400 | 60,000 | 0.02 % |
| $\theta$ update | step | 0 | 0 | 0 | 0 % (local; a unit test checks this) |
| Sum of the rows | | 6,012 **[derived]** | | 317,761,482 | 101.7 % |
| **Whole image (`run` minus `base`)** | | **5,655** | | **312,480,032 (312.5 MB)** | 100 % |

"Writing the winner's column back and its change" of the README (94 MB) is the sum of the scatter and the STDP-change rows ($46.6 + 47.0 =
93.6$ MB **[derived]**). The rows over-count the whole image by 5.3 MB (1.7 %) in bytes and by 357 rounds (6,012 against 5,655): the isolated
one-step programs include some overhead, and independent operations share rounds in the whole program (Chapter 4) **[derived]**. The five
grouped rows of the README (rescaling, clamp, write-back, trace, winner-take-all) account for 309 MB; the remaining operations of the table add
8.8 MB, so the rows must not be read as a partition of 312.5 MB.

**Where the image's bytes go [derived].** The five operations that run in every time step and are needed *because the winner is secret*
(clamp, scatter, STDP change, trace, winner-take-all) cost $8{,}504{,}420$ bytes per step, which is $25 \times 8.50 = 212.6$ MB per image, 68 % of
the image; the rescaling adds 31 %. The rescaling has 78,400 products that each need a truncation, which would be about $78{,}400 \times 1{,}176 =
92.2$ MB at the unit cost of T19b, nearly all of its 96.3 MB; so the divisions themselves (one per neuron) may be a small part of it
**[hypothesis: not separated by an experiment]**.

**Cost does not depend on the input.** All three images gave the same 5,655 rounds and 312,480,032 bytes although their numbers of winning
steps differ (3, 4 and 2), and the unit tests obtain identical costs for all-zero, all-one and random spikes **[measured]**.

T11b: Alternatives measured inside the secure STDP image (per image unless marked). Source: README and `results/mpc/secure_stdp.json`.
**[measured]**

| Choice | Variant used | Alternative | Cost of variant used | Cost of alternative |
|---|---|---|---|---|
| Synaptic current | integer spikes times raw fixed-point weights | fixed-point matrices (Phase 6 style) | 2.4 KB per time step (4 rounds in the alternative) | 120 KB per time step |
| Clamp to $[0, w_{\max}]$ | winner's column only (784 values) | every weight (78,400 values) | 3.4 MB per time step | 339 MB per time step (1,016 rounds against 28 per step in `naive_clamp` of the same record) |
| Truncation | MP-SPDZ default (probabilistic, warned to leak some information) | `sfix.round_nearest = True` | 5,655 rounds, 312.5 MB | 14,562 rounds, 596 MB (about 1.9 times the data, 2.6 times the rounds) |

These are choices inside the prototype, measured against a naive alternative. They are not the Stage 5 optimisation (T16).

### Chain of images

T12: Secure STDP on a chain of $N$ real MNIST training images in one MP-SPDZ run, $W$ and $\theta$ staying secret-shared between images; start
state an *untrained* layer ($\text{seed}: 0$, $\theta = 0$); default truncation; validation against the plaintext chain (`plain_chain`, float32, equal to
`STDPTrainer` image by image). Source: `docs/reports/secure_chain.md`, sections 4 and 7 (`results/experiments/secure_chain/chain_N*.json`).
**[measured]** 1 LSB $= 1.53 \cdot 10^{-5}$. Where a repeated validation run exists its value is in brackets.

| Images $N$ | Steps | Steps with a winner (plain / secure) | Winner mismatches | Final $\theta$ error | $W$ max error | $W$ mean error | Rounds (default) | Bytes (all parties) |
|---:|---:|---|---:|---:|---|---|---:|---:|
| 1 | 25 | 19 / 19 | 0 | 0 | 1.28e-4 | 4.5e-6 | 5,655 | 312,480,176 |
| 2 | 50 | 44 / 44 | 0 | 0 | 1.69e-4 | 5.3e-6 | 11,308 | 624,718,376 |
| 5 | 125 | 95 / 95 | 0 | 0 | 1.68e-4 (5.04e-4) | 6.7e-6 (6.8e-6) | 28,269 | 1,561,677,980 |
| 20 | 500 | 369 / 369 | 0 | 0 | 5.46e-4 (4.69e-4) | 1.24e-5 (1.29e-5) | 113,070 | 6,245,975,980 |
| 100 | 2,500 | 1,754 / 1,754 | 0 | 0 | 8.78e-4 (8.25e-4) | 2.44e-5 (2.41e-5) | 565,342 | 31,228,892,000 |

Cost-only runs add $N = 3$ (16,961 rounds, 936,957,580 bytes), $N = 4$ (22,614; 1,249,194,780) and $N = 10$ (56,536; 3,123,113,980). The winner of
every step and $\theta$ after every image (not only the last) agree in all runs, so no winner flipped, and the "free" and the "forced"
comparison give the same error. The truncation is random: the maximum error varied by up to a factor of three between runs at small $N$ (N = 5),
the mean error by under 5 %, so single maxima must not be quoted without the repeat. The secure column sums differ from the plaintext 78.4 by
$7 \cdot 10^{-4}$ on average and $2.5 \cdot 10^{-3}$ at most at $N = 100$ (relative $10^{-5}$ and $3 \cdot 10^{-5}$) **[measured]**.

**Cost is linear and independent of the data.** Bytes per image are 312.48 MB at $N = 1$ and 312.29 MB at $N = 100$ (within 0.06 % for
$N = 1 \dots 100$); from $N = 20$ and $N = 100$: bytes $= 312{,}286{,}450 \cdot N + 0.25$ MB and rounds $= 5{,}653.4 \cdot N + 2$. $N = 1$ equals the
separate Phase 7 program (5,655 rounds, 312,480,032 bytes) within 144 bytes. Two runs of the same $N$ gave identical bytes to the last
digit ($N = 5$: 1,561,677,980 twice; $N = 20$: 6,245,975,980 twice), and a unit test gives identical rounds and bytes for spike probabilities
0.05 and 0.95. Chaining adds nothing and saves nothing **[measured]**. One effect is not explained: on the tiny test model ($T = 8$, 16 inputs,
6 neurons) the bytes per image are not flat (1.55 MB at $N = 1$ and 2, 1.62 MB at $N = 3$, 1.58 MB at $N = 6$); on the real model they are, and the unit
test therefore allows 8 % **[open question]**.

**Extrapolation to one epoch of 5,000 images [estimate]** (linear model verified for $N \le 100$ only): $5{,}000 \times 312.29$ MB $= 1.56$ TB (about
0.52 TB per party) and $5{,}000 \times 5{,}653.4 = 28.3$ million rounds (default). With round-to-nearest truncation: about 2.98 TB and 72.8 million
rounds. The local wall-clock time of the run was about 2.0 s per image ($N = 100$: 201.1 s) on this machine with other jobs running; this is not
a network time.

T12b: Where does the weight error come from? `experiments/secure_chain/constants.py` runs the plaintext chain with only the *stored* 16-bit
constants (learning rate $0.02 \to 0.0200043$, trace decay $0.8 \to 0.8000031$, $\beta\ 0.9 \to 0.8999939$, $w_{\text{norm}}\ 78.4 \to 78.39999$; the others
exact) and the secure run's winners. Source: `docs/reports/secure_chain.md`, section 5. **[measured]**

| $N$ | Secure vs exact plaintext (max / mean) | Quantised-constant plaintext vs exact plaintext (max / mean) | Secure vs quantised-constant plaintext (max / mean) |
|---:|---|---|---|
| 20 | 4.69e-4 / 1.29e-5 | 4.89e-4 / 6.7e-7 | 2.52e-4 / 1.26e-5 |
| 100 | 8.25e-4 / 2.41e-5 | 6.60e-4 / 1.8e-6 | 5.32e-4 / 2.33e-5 |

The **maximum** weight error is mostly the representation of the constants: the plaintext with only the stored constants differs by $6.6 \cdot
10^{-4}$ at $N = 100$, 80 % of $8.25 \cdot 10^{-4}$ **[derived]**. The bias has the same sign at every update, so it is largest in the columns that win most (the worst column won
120 of 1,754 winning steps; Spearman correlation between wins and column error 0.38 at $N = 100$). The **mean** error is mostly noise of the secure
arithmetic: $2.3 \cdot 10^{-5}$ of $2.4 \cdot 10^{-5}$. Validating against a plaintext model that uses exactly 0.02 therefore mixes two effects; the
secure/plaintext comparison for long chains is only clean against the stored constants (a decision for the maintainer).

T12c: Could a winner flip? For every step the plaintext chain records the *decision gap* (distance of the best neuron to the threshold or to
the runner-up, whichever is smaller); an error smaller than the gap cannot change the decision. Source: `docs/reports/secure_chain.md`, section 6
(`gap_analysis_N100.json`). **[measured]** for the gaps, **[estimate]** for the risk.

| Quantity ($N = 100$, 2,500 steps) | Value |
|---|---:|
| Smallest gap | $4.3 \cdot 10^{-4}$ |
| 1 % of steps below | 0.12 |
| 10 % of steps below | 1.44 |
| Median gap | 7.97 |
| Steps with gap below $10^{-3}$ / below $10^{-4}$ | 2 / none |
| Membrane error implied by the final weight error (median / 99th percentile / maximum) **[estimate]** | $2.3 \cdot 10^{-3}$ / $5.6 \cdot 10^{-3}$ / $6.4 \cdot 10^{-3}$ |
| Steps whose gap is below twice that error **[estimate]** | 3 of 2,500 (5 with the maximum) |
| Winner flips measured | 0 |

For a whole epoch (125,000 steps) the same fraction of steps at risk would be on the order of 100, so a flip somewhere is likely **[estimate]**. After a
flip the secure and plaintext models follow different, equally valid STDP trajectories, and equality of $W$ with the plaintext run cannot be the
success criterion for a full epoch. The meaningful check is the accuracy of a readout trained on the secure model, which has **not been measured**
(it needs the model to be released to the evaluator).

T12d: Default truncation against round-to-nearest (`rn`) on the chain. Source: `docs/reports/secure_chain.md`, section 8. **[measured]** except the
last row.

| | Default | Round to nearest | Factor |
|---|---|---|---|
| $N = 20$: rounds | 113,070 | 291,210 | 2.58 times |
| $N = 20$: bytes | 6,245,975,980 | 11,925,635,980 | 1.91 times |
| $N = 5$: rounds / bytes | 28,269 / 1,561,677,980 | 72,804 / 2,981,587,980 | 2.58 / 1.91 times |
| Per image ($N = 20$ and $N = 5$) | 5,653.4 rounds, 312.29 MB | 14,560.4 rounds, 596.27 MB | |
| $N = 20$: $W$ mean error | 1.24e-5 / 1.29e-5 | 4.3e-6 | about 3 times lower |
| $N = 20$: column-sum error (mean / max) | 6.9e-4 / 2.2e-3 | 1.1e-4 / 1.0e-3 | 6 times lower mean |
| $N = 20$: $W$ max error | 5.5e-4 / 4.7e-4 | 5.3e-4 | unchanged (the constants dominate it) |
| Winner mismatches | 0 | 0 | |
| One epoch of 5,000 images **[estimate]** | 1.56 TB, 28.3 M rounds | 2.98 TB, 72.8 M rounds | |

`rn` buys a smaller mean error and removes the documented truncation leakage in exchange for about twice the data and 2.6 times the rounds. The
accuracy of a readout trained on either model was not measured.

### Secure readout

The readout (Chapter 4) is trained on hidden spike counts of the *dashboard's* STDP layer (`results/stdp/model.pt`, read only; the dashboard's
encoding seeds), 5,000 training images (100 steps of batch 50 per epoch), 1,000 validation images (learning-rate choice only), 10,000 test images.
The saved layer's plaintext readout accuracy (83.40 %) equals the seed-1 value of T2b, so the feature set is probably the layer of seed 1, the
best of the five seeds **[hypothesis: not checked]**; the features are *not* those of the layer trained by the secure chain. Source for the
section: `docs/reports/secure_readout.md`; result files in `results/experiments/secure_readout/`.

T13a: Error-function study: test accuracy with the secure arithmetic emulated (raw integers, 16 fractional bits, stochastic rounding for the
probabilistic truncation), mean $\pm$ std over 5 data orders of one STDP layer (the spread does not include the test-set sampling error of about
0.4 points nor the variation over layers). **[measured]** (`plaintext_study.json`)

| Algorithm | lr | Test acc., 1 epoch | Test acc., 5 epochs | Macro-F1, 5 epochs | Float, 5 epochs | Largest weight difference emulated vs float |
|---|---:|---:|---:|---:|---:|---:|
| exact softmax | 0.03 | 0.8250 $\pm$ 0.0001 | 0.8286 $\pm$ 0.0001 | 0.8254 | 0.8286 | 3.5e-4 |
| polynomial softmax | 0.03 | 0.8250 $\pm$ 0.0001 | 0.8287 $\pm$ 0.0000 | 0.8254 | 0.8287 | 3.1e-4 |
| clipped line (`hardsig`) | 0.01 | 0.8279 $\pm$ 0.0002 | 0.8300 $\pm$ 0.0002 | 0.8267 | 0.8299 | 2.4e-4 |
| **squared error (`mse`)** | 0.01 | 0.8280 $\pm$ 0.0002 | **0.8299 $\pm$ 0.0001** | 0.8266 | 0.8300 | 2.4e-4 |
| perceptron | 1.0 | 0.7665 $\pm$ 0.0156 | 0.7457 $\pm$ 0.0346 | 0.7443 | 0.7614 | 0.44 |
| reference: `LinearReadout` (Adam, lr 0.05, 300 full-batch steps) | | | 0.8318 (macro-F1 0.8286) | | | |

Findings: 16-bit quantisation does not change accuracy for the four gradient-like rules (at most 0.0001 between emulated and float); the perceptron is
chaotic and clearly worse (74.6 % against about 83 %). Exact softmax, polynomial softmax, clipped line and squared error are indistinguishable:
the spread of 0.14 points is smaller than the 0.4-point test-set standard error (squared error and exact softmax predict differently on about
29 of 10,000 images). The rounding rule of the truncation and the `fold` variant make no difference at the tuned learning rates, but matter at very
small ones (lr $10^{-4}$: 0.8189 stochastic, 0.8089 nearest, against 0.8238 in float, one data order). SGD needs about 25,000 sample-gradients (5 epochs)
for 82.99 %, against 1.5 million for the Adam reference, which is 0.2 points better. The dashboard's own `metrics.json` says 0.834; the 0.2-point
difference to the re-fit (0.8318) was not investigated.

T13: Cost of the secure readout, batch 50, $100 \to 10$, default / big rounds. `cost(operation) = cost(mode) - cost(base)`, with `base` $= 11$ rounds and
60,504 bytes in both conventions. **[measured]** (`secure.json`)

| Algorithm | Error stage rounds (default / big) | Error stage MB | **Full step rounds (default / big)** | **Full step MB (default / big)** |
|---|---|---:|---|---|
| squared error | 0 / 0 | 0 | **26 / 14** | **1.598 / 1.589** |
| perceptron | 39 / 37 | 0.984 | 63 / 49 | 2.578 / 2.572 |
| clipped line | 16 / 10 | 2.148 | 40 / 22 | 3.744 / 3.737 |
| polynomial softmax | 123 / 85 | 6.616 / 6.599 | 149 / 97 | 8.364 / 8.186 |
| exact softmax | 224 / 96 | 17.960 / 17.771 | 248 / 108 | 19.467 / 19.358 |

For squared error: forward scores 10 rounds and 12.0 KB; gradient and weight update 16 / 4 rounds (default / big) and 1.586 / 1.577 MB (the 1,010
truncations are essentially all of it, about 1.57 KB each); prediction of a batch of 50 (scores and argmax) 49 / 47 rounds and 0.996 MB. For exact
softmax, the exponential of 500 values costs 144 / 30 rounds and 15.28 / 15.10 MB (30 KB each), the maximum 36 / 34 rounds and 0.97 MB, and the
50 divisions 40 / 34 rounds and 1.11 MB (22 KB each): the exponential, not the division, makes exact softmax expensive in bytes, whereas under the big
batch the maximum and the division dominate the rounds. The step cost of squared error changes by 3.7 % between $B = 10$ and $B = 250$ (1.588 to 1.646 MB),
that of exact softmax grows from 5.331 MB to 90.630 MB **[measured]**.

T13b: Cost per epoch (100 steps, measured as `run` minus `base` of a 100-step program) and accuracy. **[measured]**

| Algorithm | lr | Rounds per epoch (default / big) | MB per epoch (default / big) | Test acc., 5 epochs (emulated) | Relative to squared error: rounds (default / big) | Relative bytes |
|---|---:|---|---|---:|---|---:|
| squared error | 0.01 | 2,468 / 1,214 | 158.9 / 158.8 | 0.8299 | 1 | 1 |
| perceptron | 1.0 | 6,254 / 4,716 | 257.1 / 257.0 | 0.7457 | 2.5 / 3.9 | 1.6 |
| clipped line | 0.01 | 3,904 / 2,020 | 373.6 / 373.6 | 0.8300 | 1.6 / 1.7 | 2.4 |
| polynomial softmax | 0.03 | 14,752 / 9,554 | 818.6 / 833.3 | 0.8287 | 6.0 / 7.9 | 5.2 |
| exact softmax | 0.03 | 24,710 / 10,742 | 1,935.9 / 1,938.5 | 0.8286 | 10.0 / 8.8 | 12.2 |

Sharing the training data of one epoch (5,000 $\times$ 100 integer counts and the labels) costs another 559 rounds and 4.46 MB (the `base` run). **Training
the readout for 5 epochs on shares with squared error** (500 steps, measured): 12,334 rounds (default) / 6,064 (big) and 794.0 / 798.2 MB, test accuracy
0.8298 (secure) $=$ 0.8298 (emulated) $=$ 0.8298 (float). The epoch costs of the table agree with 100 times the step costs of T13 within 2.2 % in bytes.
An Adam epoch would cost at least $100 \times 75.2$ MB $= 7.5$ GB and 56,600 (default) / 12,200 (big) rounds for the secure square root and division alone
(mode `adamcore`, 1,010 parameters, moment updates not counted) **[estimate, lower bound]**.

T13c: Does the secure program follow the emulation? **[measured]** (`secure.json`; 1 LSB $= 1.5 \cdot 10^{-5}$)

| Check | Result |
|---|---|
| tiny shape (8 × 3, batch 2, 3 steps), 5 algorithms, default truncation | largest weight difference to the emulation 2 LSB (3 for polynomial softmax, 8 for squared error with `fold`) |
| the same with round-to-nearest | 0 LSB for four algorithms, 1 LSB for exact softmax |
| error matrix at 100 × 10, batch 50 | squared error, clipped line, perceptron: 0 LSB to the emulation; exact softmax 2 / 8 / 5 LSB, polynomial softmax 3 / 4 / 2 LSB (scores up to 0.84 / 16.8 / 84); at most 8e-5 from float |
| training, squared error, 1 epoch (100 steps) | 14 LSB to the emulation, 1.4e-4 to float; test accuracy 0.8277 secure = 0.8277 emulated = 0.8276 float |
| training, exact softmax, 1 epoch | 11 LSB, 1.7e-4; test accuracy 0.8248 in all three |
| training, squared error, 5 epochs (500 steps) | 22 LSB, 1.8e-4; test accuracy 0.8298 secure = emulated = float |

T13d: Truncation variants of one readout step (batch 50; default / big rounds, default bytes). **[measured]** (`secure.json`, sections `flags`, `flags_big`)

| Algorithm | default | `rn` (round to nearest) | `tp` (`use_trunc_pr`) | `fold` | `tp` + `fold` |
|---|---|---|---|---|---|
| squared error | 26 / 14 r, 1.598 MB | 38 / 26 r, 4.313 MB (2.7 times the bytes) | 13 / 13 r, 0.0686 MB (23 times fewer bytes) | 20 / 14 r, 0.810 MB (2 times fewer) | 13 / 13 r, 0.0522 MB |
| exact softmax | 248 / 108 r, 19.467 MB | 423 / 283 r, 48.340 MB (2.5 times) | 130 / 124 r, 3.236 MB (6 times fewer) | 242 / 108 r, 18.731 MB | 130 / 124 r, 3.219 MB |

`tp` is also a probabilistic truncation: it is cheaper and **not shown to be safer** (`docs/threat-model.md`, note on L7). Under the big batch it saves
bytes, not rounds (14 to 13). The correctness of `tp`, `fold` and `rn` was checked on the tiny shape only (2, up to 8, and 0 to 1 LSB to the emulation);
accuracy with `tp` and `fold` at $100 \times 10$ was not run under MPC (`fold` was run in the emulation: no accuracy change at the tuned learning rates).
With `tp` the readout step is nearly free in bytes (69 KB).

**Limits that belong with the tables.** No loss value and no probabilities are available with squared error; the error is unbounded and a learning rate above
the stable range would diverge and wrap around silently (on this data the largest eigenvalue of the feature covariance is 1.23, so lr 0.01 is far inside the
stable range; the bound from public facts only guarantees stability below lr 0.0032, where the accuracy is 0.8284 emulated). Accuracy was studied at batch
50 only. The finding that the approximations are equivalent was measured on one feature set; the untrained control layer (about 55.7 % in plaintext) was not tested.

## Comparison of the four models

**[TODO]** The final comparison needs the report of worker G (`experiments/report.py`) and the optimisation results. Nothing in T14 is filled in.

T14: Comparison of plaintext ANN, plaintext SNN, secure ANN and secure SNN. **[TODO]**

| Quantity | Plaintext ANN | Plaintext SNN | Secure ANN | Secure SNN |
|---|---|---|---|---|
| Test accuracy (mean ± std over seeds) | TODO | TODO | TODO | TODO |
| Macro-F1 | TODO | TODO | TODO | TODO |
| Rounds per training sample | n/a | n/a | TODO | TODO |
| Bytes per training sample (all parties) | n/a | n/a | TODO | TODO |
| Rounds per epoch | n/a | n/a | TODO | TODO |
| Bytes per epoch | n/a | n/a | TODO | TODO |
| Secure operation counts (multiplications, comparisons, truncations, divisions) | TODO | TODO | TODO | TODO |
| Time per epoch, as a labelled model | TODO | TODO | TODO **[estimate]** | TODO **[estimate]** |
| Protected values and released outputs | n/a | n/a | TODO | TODO |
| Leakage from data-dependent execution | n/a | n/a | TODO | TODO |

### Provisional per-image comparison (not the final table)

T14a: Cost per training image (SNN) or per training sample (ANN) from the measurements above, all parties summed. It is a *reading aid*, built from
numbers that exist, with the caveats listed under it; it is not T14.

| Model and unit | Rounds, default | Rounds, big | Bytes | Status |
|---|---:|---:|---:|---|
| Secure ANN, one step of batch 1 (one sample) | 782 | 26 | 96,088,276 (96.1 MB) | **[measured]** |
| Secure ANN, one step of batch 64 (per sample, bytes) | 948 per step | 28 per step | 125,660,820 per step; 1,963,450 per sample (1.96 MB) | **[measured]**, per sample **[derived]** |
| Secure SNN, one STDP image (hidden layer only, no readout; Phase 7) | 5,655 | not measured | 312,480,032 (312.5 MB) | **[measured]** |
| Secure SNN, one image in the chain, average over $N = 100$ | 5,653.4 | not measured | 312,286,450 (312.3 MB) | **[measured]** |
| Secure readout, one epoch of 5,000 samples (squared error), per sample | 2,468 per epoch | 1,214 per epoch | 31.8 KB per sample per epoch [derived: 158,937,900 / 5,000] | **[measured]** epoch |
| Secure ANN, one epoch (4,992 samples) | 73,854 | 2,132 | 9,790,719,200 (9.79 GB) | **[measured]** |
| Secure SNN, one STDP epoch of 5,000 images | 28.3 million | not measured | 1.56 TB | **[estimate]** (linear in $N$, measured to $N = 100$) |
| Secure SNN, readout trained 5 epochs | 12,334 | 6,064 | 794.0 MB (798.2 MB big) | **[measured]** |

Ratios **[derived]**: the secure SNN image costs $312.48 / 1.963 = 159.2$ times the bytes of a secure ANN sample at batch 64, and $312.48 / 96.09 = 3.25$
times those of a sample at batch 1. One STDP epoch against one ANN epoch is $1.56\ \text{TB} / 9.79\ \text{GB} \approx 159$ times (the epoch ratio equals the
per-sample ratio at batch 64 because both costs are linear). To reach the ANN's cost at batch 1 the SNN image would have to lose 69 % of its bytes, and 99.4 % to
reach the ANN at batch 64, without the same optimisation helping the ANN **[derived]**. The readout's 794 MB for five epochs is 0.05 % of the STDP epoch
**[derived: 794 MB / 1.56 TB]** and does not change the picture.

**Accuracy next to the cost** (T2 and T7d; different recipes, so read the names): plaintext ANN (Adam) 93.11 $\pm$ 0.38 %; the like-for-like SGD with squared error, which
the secure ANN implements, 94.88 $\pm$ 0.22 % after 20 epochs (emulated) and 88.91 % after the one epoch trained on shares; plaintext SNN 81.36 $\pm$ 1.24 %. **There is no
accuracy of a securely trained SNN**: the chain's model was never given to the readout (above), and the secure readout was trained on the features of a plaintext-trained layer
(83 % there).

**Caveats that must accompany T14a.**

- The SNN figure covers the unsupervised hidden layer only. The readout's training is measured separately (it is cheap), but the cost of *computing* its features, a secure forward
  pass of the trained layer with winner-take-all and learned thresholds for each training image, was not measured. Phase 6 measures a different forward pass (11.3 MB per image).
  Adding the per-step rows of T11 that such a pass would use (current, leak, threshold, winner-take-all, reset, 25 steps) gives 19.6 MB per image
  **[derived from isolated rows; the combined program was not run]**, about 6 % of the image.
- The ANN has no time dimension (one pass per sample against 25 time steps); it receives labels, whereas STDP does not; and the ANN trains the whole network while STDP trains the hidden layer only.
- The SNN number is a single image from a given state, extended linearly; the ANN epoch is measured. The SNN processes images one after another by construction
  (image $k+1$ starts from the weights written by image $k$), so its weight update cannot be amortised over a batch the way the ANN's weight update
  (74 % of a step at batch 64) is; a batched STDP variant would be a different learning rule **[open question]**.
- Neither implementation was optimised for cost (T16), the batch size of the ANN changes its per-sample cost by a factor of 49 (T7b), and the SNN rounds are default-batch rounds only.
- The start states differ: the chain starts from an untrained layer, Phase 7 from a trained one. The per-image cost is the same in both (5,653.4 and 5,655 rounds), because the program is
  oblivious.

## Optimisation

### Design choices measured inside the prototype

See T11b (current, clamp, truncation of the SNN image) and T7c, T13d, T12d for the truncation variants of the other programs. Collected in one place:

T15: Truncation variants, whole programs. Sources: README and the reports named in T7c, T12d, T13d. **[measured]**

| Program | Default (probabilistic) | `round_nearest` | Factor (bytes / rounds) |
|---|---|---|---|
| One secure STDP image | 5,655 rounds, 312.5 MB | 14,562 rounds, 596.5 MB | 1.91 / 2.58 |
| Chain, $N = 20$ | 113,070 rounds, 6.25 GB | 291,210 rounds, 11.93 GB | 1.91 / 2.58 |
| Secure ANN, one step, batch 64 | 948 rounds, 125.7 MB | 989 rounds, 311.1 MB | 2.48 / 1.04 |
| Secure readout, one step (squared error) | 26 rounds, 1.598 MB | 38 rounds, 4.313 MB | 2.70 / 1.46 |

The "cheaper" variant `tp` (`program.use_trunc_pr = True`) was measured only in the readout (T13d) and is *also* probabilistic. Its effect on the SNN and the ANN is the
subject of the optimisation report.

### Stage 5 optimisation

T16: Baseline against optimised variant. **[TODO]** When this chapter was written, `docs/reports/optimisation.md` was a running log (worker F) that stated
no measured result yet, so no row is filled in. The table is to be filled from that report only for what it states as measured; the first candidates there are the largest parts
of T11 and T7 (the rescaling, the clamp, the write-back, the trace; the truncation of the ANN's weight update) and MP-SPDZ's cheaper truncation, which is also probabilistic.

| Optimisation | Applies to | Baseline rounds / bytes | Optimised rounds / bytes | Accuracy effect | Leakage effect |
|---|---|---|---|---|---|
| TODO | SNN | TODO | TODO | TODO | TODO |
| TODO | ANN | TODO | TODO | TODO | TODO |

## Leakage

T17: What each secure program opens, and what is known about its leakage. The complete inventory is `docs/threat-model.md`, section 4. The protocol is the candidate (3 parties, honest majority,
semi-honest); **nothing here is a statement about a malicious adversary or two colluding parties**.

| Item | What is revealed, and to whom | Evidence and state |
|---|---|---|
| Time window $T$, shapes (784, 100, 10), batch size, hyperparameters, program, number of images or steps, order of samples in a batch | public by design | **[measured]** by the code: loop bounds are public; the sample order of the readout batches is chosen by the harness |
| Rounds and bytes of a run depend on the input? | no, for the totals tried | Phase 6: two images (167 and 546 spikes), identical bytes. Phase 7: three images, identical 5,655 rounds and 312,480,032 bytes. Chain: two identical runs per $N$, spike probability 0.05 and 0.95 give identical cost in a test. ANN: identical 125,660,820 bytes for random and MNIST pixels and different weights. Readout: tested for the clipped line on a tiny shape only; **not tested for exact softmax and the perceptron**. Totals only; per-round message sizes and timing were not recorded **[measured]** |
| Spike trains and pixels of the data owner | known to party 0 in plaintext; the rate coding is done outside MPC; secret-shared from the input on | by design **[open question]**: whether the encoding should be under MPC (D3) |
| Weights, thresholds, membranes, winners, traces, activations, gradients | secret-shared; opened only in validation runs | by the code of the `run` modes (read from the code, not a measurement) |
| Validation runs | open every spike, membrane, winner and weight (Phases 6 and 7); winners, $\theta$ per image and final $W$ (chain); logits and final weights (ANN); final readout weights, error matrix, predicted classes | validation only; the data is the public MNIST test set; never part of a cost figure |
| Cost runs: released aggregates | SNN Phase 7 and chain: the number of steps that had a winner; Phase 6: the total spike count; readout: the sum of all weights (a function of the model); ANN: the constant 0 | a data-dependent number is released in the SNN and readout cost runs **[open question]**: replace by a constant (not tested whether the cost changes) |
| Secure ANN inference | the predicted class of each sample, opened to all parties | the output of inference **[open question: to whom]** |
| The trained model after a cost run | stays secret-shared; who receives it is undecided; evaluating its accuracy needs a release | **[open question]** (L8) |
| Probabilistic truncation | MP-SPDZ's compiler warns that it "leaks some information" (ePrint 2024/1127); every number above uses it unless marked | **[open question]** (D2); not analysed here. The exact variant costs T15; `tp` is also probabilistic |
| Range violations | a value outside $\pm 2^{15}$ wraps around silently in the secure programs | the runners check the inputs and initial weights; no check inside MPC |
| Labels | the readout and the ANN take one-hot labels from party 0; who owns the labels in a deployment is open | **[open question]** |
| Timing and memory side channels | not analysed | out of scope so far |

## Time model

**[TODO]** Wall-clock time of the local runs is not a network time. An analytical time per epoch,
$\text{time} \approx \text{rounds} \times \text{RTT} + \text{bytes} / \text{bandwidth} + \text{local compute}$, must be labelled as a model and must state the assumed round-trip
time and bandwidth. The rounds columns above are not online depth (default batch), so a model needs to say which convention it uses. Real network emulation is undecided (D5); no
network emulation was run. Energy was not measured and nothing about energy is claimed.

T18: Modelled time per epoch under assumed networks. **[TODO]**

| Assumed network | RTT | Bandwidth | Secure ANN | Secure SNN |
|---|---:|---:|---:|---:|
| LAN (assumption to be stated) | TODO | TODO | TODO **[estimate]** | TODO **[estimate]** |
| WAN (assumption to be stated) | TODO | TODO | TODO **[estimate]** | TODO **[estimate]** |
