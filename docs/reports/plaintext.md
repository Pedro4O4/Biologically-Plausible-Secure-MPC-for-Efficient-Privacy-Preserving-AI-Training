# Plaintext results, hardened (worker A)

Status: measured on this machine, not committed. Everything below was produced by `experiments/plaintext/run_all.py`;
tables are generated from `results/experiments/plaintext/*.json`. Labels: **measured** = a number in a table here, **hypothesis** = an explanation
that was not tested.

## Headline

**Plaintext accuracy, 5 seed(s) (0, 1, 2, 3, 4), full 10,000-image test set, percent (mean +- sample std, min - max)**

| model | accuracy | range | macro-F1 | range |
|---|---:|---:|---:|---:|
| ANN 784-100-10 | 93.11 +- 0.38 | 92.51 - 93.41 | 93.03 +- 0.40 | 92.40 - 93.33 |
| SNN: STDP + readout | 81.36 +- 1.24 | 80.22 - 83.40 | 80.98 +- 1.26 | 79.90 - 83.06 |
| Control: random hidden layer + readout | 54.81 +- 1.00 | 53.26 - 55.68 | 53.74 +- 1.22 | 51.76 - 54.76 |

- SNN hidden activity: 4.01 +- 0.03 hidden spikes per test image, 99.6 of 100 neurons fired at least once (min 99).
- STDP adds 26.6 +- 1.1 points over the control on every seed (min 25.2, max 27.7); the ANN is 11.8 points above the SNN on average.
- Seed-to-seed variation of the SNN is real: 80.22 - 83.40 percent, std 1.24 points. A single-seed SNN number must be read with about +-1.2 points of uncertainty, and with only 5 seeds the std itself is uncertain (hypothesis: its own relative error is of the order of one third at n = 5, the usual large-sample approximation).
- Control puzzle (section 2): **coincidence, not a bug and not a property of the setup.** Seeds 0 and 1 both classify exactly 5568 of 10,000 test images correctly, but with different random hidden layers (weights different), different features (0.02 percent of the test images have the same feature vector), different predictions (only 42.5 percent of the test images get the same predicted class), a different confusion matrix and a different macro-F1. Over seeds 0-24 (300 pairs) exactly 1 pair ties (about 0.43 expected by chance, normal approximation), and it is this one. For this one pre-chosen pair the chance of a tie is about 1 in 693 (normal approximation), so it is a lucky event, but every structural cause that was tested is ruled out (section 2).
- STDP sensitivity (section 3, seed 0 only, 11 extra runs, one setting changed at a time): default 80.90 percent test (79.5 validation). Clearly worse than the seed noise (1.2 points std): learning.theta_plus = 2.0 (-7.9). Better by more than one std: learning.epochs = 2 (+2.2); but the neighbouring setting learning.epochs = 3 is below the default, so this is not a clear trend. No change of the defaults is justified by this study; candidates worth confirming on more seeds are listed in section 3.

**Fixed point, 16 fractional bits (rounding to nearest), test accuracy difference versus float, points**

| seed | ANN float acc (%) | ANN diff | SNN float acc (%) | SNN diff (i) float readout | SNN diff (ii) retrained readout | SNN diff (iii) fixed readout |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92.96 | +0.00 | 80.90 | +0.00 | +0.00 | +0.00 |
| 1 | 92.51 | +0.00 | 83.40 | +0.00 | +0.00 | +0.00 |
| 2 | 93.41 | +0.00 | 81.54 | +0.00 | +0.00 | +0.00 |
| 3 | 93.37 | +0.00 | 80.22 | +0.00 | +0.00 | +0.00 |
| 4 | 93.31 | +0.00 | 80.72 | +0.00 | +0.00 | +0.00 |

Mean difference: ANN +0.000, SNN (i) +0.000, (ii) +0.000, (iii) +0.000 points. Section 4 has the floor-rounding variant and the diagnostics.

## 1. Multi-seed results (seeds 0, 1, 2, 3, 4)

Every number is measured on the full official 10,000-image MNIST test set. Per seed: split, ANN init and batch order,
hidden-layer init, STDP image order and STDP encoding all follow the seed, exactly as in the dashboard. The SNN is 1 STDP epoch
over 5,000 training images plus the supervised readout (300 full-batch Adam steps) on hidden spike counts / T; the control has the
same readout on an UNTRAINED random hidden layer of the same seed. Std is the sample standard deviation (n-1).

**Per seed (percent)**

| seed | ANN acc | ANN F1 | SNN acc | SNN F1 | control acc | control F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 92.96 | 92.88 | 80.90 | 80.60 | 55.68 | 54.73 |
| 1 | 92.51 | 92.40 | 83.40 | 83.06 | 55.68 | 54.76 |
| 2 | 93.41 | 93.33 | 81.54 | 81.17 | 54.84 | 53.82 |
| 3 | 93.37 | 93.29 | 80.22 | 79.90 | 54.57 | 53.65 |
| 4 | 93.31 | 93.25 | 80.72 | 80.19 | 53.26 | 51.76 |

**Mean +- std and min-max over 5 seed(s) (percent)**

| model | accuracy mean +- std | accuracy min - max | macro-F1 mean +- std | macro-F1 min - max |
|---|---:|---:|---:|---:|
| ANN 784-100-10 (backprop) | 93.11 +- 0.38 | 92.51 - 93.41 | 93.03 +- 0.40 | 92.40 - 93.33 |
| SNN (STDP + readout) | 81.36 +- 1.24 | 80.22 - 83.40 | 80.98 +- 1.26 | 79.90 - 83.06 |
| Control (random hidden layer + readout) | 54.81 +- 1.00 | 53.26 - 55.68 | 53.74 +- 1.22 | 51.76 - 54.76 |

Paired differences, same seed (points): SNN minus control = 26.55 +- 1.10 (min 25.22, max 27.72); ANN minus SNN = 11.76 +- 1.56 (min 9.11, max 13.15).

**SNN activity on the test set (per image; T = 25, 100 hidden neurons)**

| seed | SNN hidden spikes | SNN neurons that fired (of 100) | mean theta after STDP | STDP winning steps / training image | STDP seconds | control hidden spikes | control neurons that fired |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.99 | 99 | 201.1 | 8.05 | 14.6 | 13.46 | 100 |
| 1 | 4.02 | 100 | 200.6 | 8.02 | 12.7 | 13.53 | 99 |
| 2 | 4.02 | 100 | 200.2 | 8.01 | 16.0 | 13.52 | 99 |
| 3 | 3.98 | 100 | 201.0 | 8.04 | 14.7 | 13.57 | 100 |
| 4 | 4.04 | 99 | 200.6 | 8.02 | 13.9 | 13.62 | 98 |
| mean +- std | 4.01 +- 0.03 | 99.6 +- 0.5 | 200.7 +- 0.4 | 8.03 |  | 13.54 +- 0.06 | 99.2 +- 0.8 |

Input spikes per test image are the same for every seed (2597.4) because the feature encodings do not depend on the seed (see caveats).

**Per-class recall, mean (min - max over seeds), percent**

| digit | ANN | SNN | control |
|---|---:|---:|---:|
| 0 | 96.8 (95.5 - 97.8) | 94.9 (92.3 - 96.0) | 64.2 (59.4 - 68.8) |
| 1 | 98.2 (97.9 - 98.8) | 99.1 (98.8 - 99.5) | 85.7 (83.0 - 89.7) |
| 2 | 90.4 (88.8 - 91.6) | 83.0 (77.9 - 87.4) | 45.1 (36.6 - 51.6) |
| 3 | 92.0 (89.4 - 94.3) | 81.2 (75.4 - 85.2) | 51.9 (42.3 - 59.7) |
| 4 | 93.7 (91.9 - 96.2) | 70.2 (61.5 - 82.1) | 52.2 (46.6 - 57.3) |
| 5 | 90.1 (87.8 - 92.5) | 71.0 (63.3 - 78.1) | 37.7 (28.0 - 46.9) |
| 6 | 95.0 (94.5 - 95.5) | 90.2 (83.1 - 94.3) | 61.8 (56.6 - 68.3) |
| 7 | 92.9 (91.1 - 94.4) | 82.1 (79.1 - 84.2) | 63.8 (57.8 - 68.4) |
| 8 | 90.0 (85.7 - 92.3) | 70.8 (62.5 - 76.6) | 36.3 (31.7 - 47.0) |
| 9 | 91.3 (86.2 - 93.7) | 67.8 (57.8 - 80.4) | 43.5 (36.3 - 54.0) |

**Evaluation noise from the spike encoder.** The dashboard always encodes the test set with the same seeds. Re-encoding the test set with 3 other encoding seeds and reusing the trained layer and readout changes the SNN accuracy by a within-seed std of 0.08 points (control: 0.28), averaged over seeds. For comparison the binomial sampling error of a 10,000-image test set at 80 percent is 0.40 points.

| seed | SNN (dashboard encoding) | SNN, 3 other test encodings | control (dashboard encoding) | control, 3 other test encodings |
|---|---:|---:|---:|---:|
| 0 | 80.90 | 80.75, 80.82, 80.76 | 55.68 | 55.26, 55.11, 55.40 |
| 1 | 83.40 | 83.25, 83.41, 83.22 | 55.68 | 56.03, 55.85, 55.71 |
| 2 | 81.54 | 81.58, 81.44, 81.49 | 54.84 | 54.95, 54.33, 54.12 |
| 3 | 80.22 | 80.14, 80.00, 80.11 | 54.57 | 54.91, 55.04, 55.29 |
| 4 | 80.72 | 80.94, 80.87, 80.94 | 53.26 | 52.63, 52.71, 52.91 |

**Check against the dashboard's saved files (read only).**
`results/readout/metrics.json` (written by an earlier dashboard run; its ANN file says seed 1): SNN 83.40 / F1 83.06, control 55.68, 4.022 hidden spikes, 100 neurons fired. This script, seed 1: SNN 83.40 / F1 83.06, control 55.68, 4.022 hidden spikes, 100 neurons fired.
The README's seed-0 row (ANN 92.96, SNN 80.90 / F1 80.6, control 55.68) versus this script, seed 0: ANN 92.96, SNN 80.90 / F1 80.6, control 55.68.


## 2. The control accuracy puzzle: 55.68 percent on seed 0 and on seed 1

**Control (untrained hidden layer + readout), dashboard procedure, one row per seed**

| seed | correct test images (of 10,000) | accuracy | macro-F1 (%) | val acc (%) | train acc (%) |
|---|---:|---:|---:|---:|---:|
| 0 | 5568 | 0.5568000078 | 54.726 | 54.5 | 58.90 |
| 1 | 5568 | 0.5568000078 | 54.756 | 52.4 | 58.22 |
| 2 | 5484 | 0.5483999848 | 53.818 | 57.4 | 56.84 |
| 3 | 5457 | 0.5457000136 | 53.651 | 52.2 | 58.46 |
| 4 | 5326 | 0.5325999856 | 51.763 | 52.8 | 54.68 |

Re-running seed 0 gives the identical predictions: True.

**What differs between seed 0 and seed 1 although both have the same accuracy**

| quantity | seed 0 vs seed 1 |
|---|---:|
| hidden-layer weights identical | False |
| max abs difference of the two weight matrices | 0.2081 |
| correlation of the two weight matrices | 0.0084 |
| test images with an identical 100-dim feature vector | 0.02 % |
| test images with the same predicted class | 42.52 % |
| correct in both / only seed 0 / only seed 1 / wrong in both | 3706 / 1862 / 1862 / 2570 |
| confusion matrices identical | False |
| macro-F1 (%) | 54.726 vs 54.756 |
| training images shared by the two splits (of 5,000) | 412 |

Per-class recall (percent) of the two control runs:

| digit | seed 0 | seed 1 |
|---|---:|---:|
| 0 | 59.4 | 68.8 |
| 1 | 86.9 | 83.0 |
| 2 | 48.4 | 40.0 |
| 3 | 52.5 | 53.6 |
| 4 | 57.3 | 53.7 |
| 5 | 46.9 | 32.8 |
| 6 | 57.1 | 68.3 |
| 7 | 66.7 | 63.0 |
| 8 | 34.0 | 34.0 |
| 9 | 42.1 | 54.0 |

**Which seed matters, the hidden layer or the training split?** Correct test images (of 10,000), readout trained on the split of the column seed:

|  | split seed 0 | split seed 1 | split seed 2 |
|---|---:|---:|---:|
| hidden layer seed 0 | 5568 | 5560 | 5527 |
| hidden layer seed 1 | 5620 | 5568 | 5617 |
| hidden layer seed 2 | 5406 | 5388 | 5484 |

**Is such a tie rare?** Control accuracy for the 25 seeds 0-24: min 47.91, mean 53.80, max 56.26; std of the number of correct images 195.5. Pairs of seeds with exactly the same number of correct images: 1 of 300 (seeds 0 and 1 (both 5568)). Under a normal approximation the chance that two given seeds tie is 0.14 percent and the expected number of tied pairs among 300 is 0.43 (an approximation, not a measurement).


### What this means

The dashboard procedure was reproduced exactly (control accuracy 55.68 percent for seed 0 and 55.68 percent for seed 1, as in the README and the dashboard's saved files). Four explanations were tested:

1. **Pipeline bug (both seeds use the same hidden layer): rejected.** The two weight matrices are different (correlation 0.008, max difference 0.208); only 0.0 percent of the test images have the same 100-dimensional feature vector under the two layers.
2. **Same predictions: rejected.** Only 42.5 percent of the test images get the same predicted class. 1862 images are correct only for seed 0 and 1862 only for seed 1 (equal numbers by construction, because the totals are equal); the confusion matrices and macro-F1 differ.
3. **Accuracy does not depend on the seed (a property of the setup): rejected.** Seeds 2, 3, 4 give 5484, 5457, 5326 correct images; over 25 seeds the control ranges from 47.91 to 56.26 percent (std 196 images). The grid above shows that changing only the hidden-layer seed or only the training split changes the count as well.
4. **Coincidence of two integers: this is what remains.** Accuracy on 10,000 test images is an integer count, and over 25 seeds it has a standard deviation of 196 images (range 4791 - 5626). Two given seeds therefore hit the same integer with a probability of about 0.14 percent (roughly 1 in 693; normal approximation, so an approximation). That is small, so the tie IS a lucky event for the one pair that was compared; but it is not evidence of a mechanism: among all 300 pairs of the 25 seeds exactly 1 pair ties (expected 0.43; probability of at least one tied pair about 35 percent). If some hidden mechanism produced equal accuracies, many pairs would tie. Evaluation noise alone (re-encoding the test set with other spike seeds, same model) moves the control by a std of 0.28 points (section 1), i.e. about 28 images, so even for one fixed hidden layer the exact integer is not stable.

Conclusion: a **coincidence** (the same count of correct images from two different models), not a bug in the pipeline and not a property of the setup. Seeds 0 and 1 are the 4th and 5th best of the 25 seeds (control mean over 25 seeds 53.80 percent, std 1.96 points), so quoting 55.68 percent as 'the control accuracy' overstates the control by about 1.9 points, and the 5-seed control std (1.00) is about half the 25-seed std. Practical consequences: two single-seed accuracies that look identical say nothing; compare means over many seeds; and the 5-seed std of the SNN is probably an underestimate too (hypothesis, by analogy; not measured for the SNN with more than 5 seeds).

## 3. STDP sensitivity (seed 0, one setting changed at a time)

11 extra STDP + readout runs (the default row is the seed-0 SNN of section 1, not an extra run). Everything else is at the official default. The defaults in `configs/experiment_config.yaml` are NOT changed. Single seed: seed-to-seed std of the SNN is about the size of many of the differences below, so this is a screening, not a tuning result. Validation accuracy (1,000 images) is shown so that a setting is not picked by its test accuracy; its binomial standard error is about 1.3 points (test set: 0.39).

| setting | val acc (%) | test acc (%) | test vs default (points) | test macro-F1 (%) | hidden spikes / image | neurons fired | mean theta | STDP s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default (lr 0.02, theta_plus 0.5, epochs 1, threshold 15) | 79.5 | 80.90 | +0.00 | 80.60 | 3.99 | 99 | 201.1 | 15 |
| learning.lr = 0.005 | 78.0 | 81.12 | +0.22 | 80.69 | 4.37 | 100 | 195.9 | 15 |
| learning.lr = 0.01 | 82.7 | 82.09 | +1.19 | 81.52 | 4.24 | 100 | 199.3 | 17 |
| learning.lr = 0.04 | 77.5 | 80.96 | +0.06 | 80.55 | 3.64 | 100 | 206.2 | 27 |
| learning.theta_plus = 0.1 | 78.1 | 80.06 | -0.84 | 79.55 | 9.66 | 98 | 79.4 | 28 |
| learning.theta_plus = 0.25 | 79.5 | 80.23 | -0.67 | 79.58 | 6.00 | 100 | 138.5 | 30 |
| learning.theta_plus = 1.0 | 80.1 | 81.23 | +0.33 | 81.00 | 2.46 | 100 | 278.6 | 20 |
| learning.theta_plus = 2.0 | 71.4 | 73.04 | -7.86 | 74.14 | 1.32 | 100 | 367.1 | 25 |
| learning.epochs = 2 | 82.0 | 83.11 | +2.21 | 82.87 | 2.43 | 100 | 280.2 | 51 |
| learning.epochs = 3 | 77.3 | 80.03 | -0.87 | 80.50 | 1.69 | 100 | 332.4 | 63 |
| learning.threshold = 10 | 81.0 | 81.92 | +1.02 | 81.29 | 3.99 | 100 | 205.9 | 25 |
| learning.threshold = 25 | 80.0 | 81.05 | +0.15 | 80.55 | 4.02 | 100 | 190.0 | 33 |


### What this means

Reference scale: the SNN seed-to-seed std is 1.24 points, so a one-seed difference smaller than about that cannot be told from noise. Of the 11 changed settings, 9 are within one std of the default on test accuracy. Better by more than one std: learning.epochs = 2 (+2.21). Worse by more than one std: learning.theta_plus = 2.0 (-7.86).

- **theta_plus** controls the hidden activity: spikes per test image fall monotonically as it grows (0.1: 9.66, 0.25: 6.00, 0.5: 3.99, 1.0: 2.46, 2.0: 1.32), test accuracy is roughly flat up to 1.0 (80.1, 80.2, 80.9, 81.2) and drops at 2.0 (73.0).
- **epochs** is not monotonic (1 epoch 80.90, 2 epochs 83.11, 3 epochs 80.03), so the gain of 2 epochs may be partly luck of this one seed (hypothesis).
- Settings that beat the default on BOTH validation and test accuracy: learning.lr = 0.01 (+1.19), learning.theta_plus = 1.0 (+0.33), learning.epochs = 2 (+2.21), learning.threshold = 10 (+1.02), learning.threshold = 25 (+0.15). The validation set has 1,000 images (standard error about 1.3 points), so this overlap is weak evidence.
- Cost note (from the README's secure measurements, not re-measured here): the secure cost of an STDP image does not depend on the input, so the secure cost of training grows linearly with the number of epochs; doubling the epochs doubles it.

**Recommendation (evidence, not a decision).** Keep the official defaults. If anything is worth testing further, confirm `learning.epochs = 2` and `learning.lr = 0.01` on seeds 1-4 (8 more runs, about 5 minutes) before considering a change, and do not raise `theta_plus` to 2.0 or beyond. Whether a better plaintext setting is also cheap under MPC is a separate question.

## 4. Fixed-point study (16 fractional bits, full 10,000-image test set)

Plaintext emulation of the arithmetic of the secure programs on integers (`experiments/plaintext/fixedpoint.py`): constants (weights, theta, beta, threshold, pixels, biases) are rounded to the nearest multiple of 2^-16; after every product of two fixed-point numbers (membrane times beta; the two ANN matrix products) the result is rounded to 2^-16, either to nearest (main result) or by flooring (second table); `spike @ W` is an exact integer sum because spikes are 0/1. The weights are trained in FLOAT (the secure STDP training is not emulated), only the forward pass is fixed point. The same spike trains as in the float evaluation are used, so a difference is caused by the arithmetic only. MP-SPDZ's default truncation is probabilistic and is not emulated; nearest and floor bracket it (hypothesis: its effect lies between them).

**SNN. Test accuracy (percent) per seed. (i) float readout on fixed-point features, (ii) readout retrained on fixed-point features, (iii) as (i) with the readout also fixed point. Rounding: nearest**

| seed | float | (i) | (ii) | (iii) | diff (i) | diff (ii) | diff (iii) | images with identical hidden counts (%) | max abs membrane |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 80.90 | 80.90 | 80.90 | 80.90 | +0.00 | +0.00 | +0.00 | 99.98 | 310.5 |
| 1 | 83.40 | 83.40 | 83.40 | 83.40 | +0.00 | +0.00 | +0.00 | 99.99 | 313.8 |
| 2 | 81.54 | 81.54 | 81.54 | 81.54 | +0.00 | +0.00 | +0.00 | 99.97 | 310.8 |
| 3 | 80.22 | 80.22 | 80.22 | 80.22 | +0.00 | +0.00 | +0.00 | 99.99 | 312.5 |
| 4 | 80.72 | 80.72 | 80.72 | 80.72 | +0.00 | +0.00 | +0.00 | 99.97 | 311.1 |
| mean +- std |  |  |  |  | +0.00 +- 0.00 | +0.00 +- 0.00 | +0.00 +- 0.00 |  |  |

Differences are fixed-point minus float, in percentage points. 'Max abs membrane' is the largest membrane value reached, to be compared with the limit 32768 of the secure `sfix` (16, 31) format.

**SNN, rounding by flooring (truncation towards minus infinity), same columns**

| seed | float | (i) | (ii) | (iii) | images with identical hidden counts (%) |
|---|---:|---:|---:|---:|---:|
| 0 | 80.90 | 80.90 | 80.90 | 80.90 | 99.98 |
| 1 | 83.40 | 83.40 | 83.40 | 83.40 | 99.99 |
| 2 | 81.54 | 81.54 | 81.54 | 81.54 | 99.97 |
| 3 | 80.22 | 80.22 | 80.22 | 80.22 | 99.99 |
| 4 | 80.72 | 80.72 | 80.72 | 80.72 | 99.98 |

**ANN, test accuracy (percent)**

| seed | float | fixed (nearest) | diff | fixed (floor) | diff | same prediction as float (%) | max abs logit diff | max abs value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 92.96 | 92.96 | +0.00 | 92.96 | +0.00 | 100.00 | 0.00044 | 32.2 |
| 1 | 92.51 | 92.51 | +0.00 | 92.51 | +0.00 | 100.00 | 0.00045 | 36.8 |
| 2 | 93.41 | 93.41 | +0.00 | 93.41 | +0.00 | 100.00 | 0.00049 | 30.1 |
| 3 | 93.37 | 93.37 | +0.00 | 93.37 | +0.00 | 100.00 | 0.00036 | 32.5 |
| 4 | 93.31 | 93.31 | +0.00 | 93.31 | +0.00 | 100.00 | 0.00062 | 34.7 |
| mean +- std |  |  | +0.00 +- 0.00 |  | +0.00 +- 0.00 |  |  |  |

Quantisation of the constants (seed 0): largest weight rounding error 7.63e-06 (bound 2^-17 = 7.63e-06); beta 0.9 becomes 0.8999938965 (raw 58982); the threshold 15 is exact; theta is a multiple of theta_plus = 0.5 and therefore exact: True.

**Negative control for the emulation (seed 0, rounding to nearest, fewer fractional bits; SNN = variant (i))**

| fractional bits | SNN test acc (%) | ANN test acc (%) |
|---|---:|---:|
| 16 | 80.90 | 92.96 |
| 12 | 80.90 | 92.96 |
| 10 | 80.90 | 92.96 |
| 8 | 80.89 | 92.93 |
| 6 | 80.83 | 92.91 |
| 4 | 80.41 | 92.83 |

Float references (seed 0): SNN 80.90, ANN 92.96. This table only shows that the emulation is not a no-op (accuracy moves when precision is reduced); it is not a recommendation to use fewer bits.

Consistency check: the float accuracies recomputed in this script equal those recorded by `run_multiseed.py` for all seeds: True.


### What this means

With 16 fractional bits the emulated forward passes reproduce the float accuracy: the largest difference over seeds, rounding modes and readout variants is 0.00 points for the SNN and 0.00 points for the ANN (the test set has 10,000 images, so 0.01 points is one image). At least 99.97 percent of the test images (nearest rounding; 3 images at most per seed) and 99.97 percent (floor; 3 images at most) have exactly the same 100 hidden spike counts as in float; the few that differ presumably come from near-ties in the winner-take-all or the threshold test (hypothesis: not examined image by image), and none of them changed a prediction enough to change the accuracy. The largest membrane value seen is 314, far below the sfix limit of 32768 (it is large because the learned thresholds, theta about 200, are far above the base threshold 15). The negative control shows that the emulation does react to precision: accuracy only moves when the number of fractional bits is cut to a handful.

What this does not show: (a) the weights were trained in float, so it says nothing about STDP training in fixed point (the secure STDP chain is a separate worker); (b) MP-SPDZ's probabilistic truncation is not emulated, only its two deterministic bracketing modes; (c) the ANN here is the inference forward pass only, not training, and its secure implementation may order the roundings differently (one rounding per matrix product is assumed); (d) nothing was run under MPC.

## Caveats and open issues

1. **Seeds control more than one thing at once.** In the dashboard procedure the same seed fixes the training split, the ANN init and batch order, the hidden-layer init and the STDP order. The reported std is therefore the total variation, not the effect of one source. The control grid in section 2 separates the two sources only for the control.
2. **The feature encodings do not depend on the seed** (dashboard behaviour, kept on purpose to match it): train / validation / test spike trains for the readout use fixed seeds 1,000,000 / 2,000,000 / 3,000,000 + image position. Hence the test input spikes are identical for all seeds (2,597.4 per image). The extra test-encoding rows in section 1 quantify this evaluation noise separately.
3. **Five seeds** give a rough std only; the range is the more honest summary of the SNN. No significance test was run.
4. **Sensitivity study is one seed and one-at-a-time.** Interactions between settings were not examined, and the settings were not confirmed on other seeds (outside the 12-run budget). A recommendation would need seeds 1-4 for the one or two candidates.
5. **Hyper-parameters of the official config were never tuned on this data** (README), and the readout (300 Adam steps, lr 0.05) was not tuned either; both are fixed here.
6. **Fixed point** covers the forward pass of float-trained models. `sfix` truncation in MP-SPDZ is probabilistic by default; this report brackets it with nearest and floor.
7. **Thread dependence:** see the reproducibility note below; differences of a few images, far below the seed variation.
8. Not done: surrogate-gradient SNN, other datasets, hidden size or T sweeps, any MPC run.

## How to run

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
