# Final check of the thesis numbers

**FULL RUN**.  Summary written 2026-12-15 19:24.

Candidate protocol throughout: MP-SPDZ `replicated-ring-party.x`, 3 parties, honest majority, **semi-honest**, 64-bit ring, fixed point with 16 fractional bits, MP-SPDZ's default probabilistic truncation. All parties are processes on ONE machine: bytes and rounds are protocol quantities, **seconds are one-machine times, not network times**. Bytes are all three parties together (MP-SPDZ's "Global data sent").

## Stages

| stage | result | time |
|---|---|---|
| plaintext | ok | 89.4 s |
| ops | ok | 6.0 s |
| ablation | ok | 167.2 s |
| ann | ok | 667 s (11 min) |
| ann_infer | ok | 21.8 s |
| snn | ok | 6,241 s (104 min) |

## 1. The four systems (new measurements)

| System | Test accuracy | Training time | Training communication | Inference time (test set) | Inference communication |
|---|---|---|---|---|---|
| Plaintext ANN | 93.11 ± 0.38 %  (5 seeds) | 1.9 s | 0 | 0.0 s | 0 |
| Plaintext SNN | 81.36 ± 1.24 %  (5 seeds) | 12.0 s | 0 | 1.8 s | 0 |
| Secure ANN, 1 epoch | 88.80 %  (3 runs, 88.72 % to 88.87 %) | 28.9 s | 9.79 GB, 73,855 rounds | (see 20 epochs) | (see 20 epochs) |
| Secure ANN, 20 epochs | 94.65 % (model opened, evaluated in plaintext) | 556.4 s | 195.81 GB, 1,477,043 rounds | 16.0 s for 10,000 images; accuracy 94.65 % | 3.68 GB = 368 KB per image |
| Secure SNN | 81.29 % (secure inference, 1 run) | 3,841 s (64 min) | 719.3 GB, 25,180,695 rounds | 2,318 s (39 min) for 10,000 images | 143.8 GB = 14.38 MB per image |

How to read it: plaintext = no communication. Secure ANN accuracy is that of the model trained on shares and then opened (the same way for the earlier numbers); the secure ANN inference row is a separate run that classifies the test set on shares with that model. The secure SNN accuracy is the secure inference of the whole pipeline (the model is never opened between STDP and the predictions; only the predicted classes are). Secure SNN training = STDP chain + hidden counts of the training images + readout training. The plaintext ANN is trained with Adam and softmax, the secure ANN with SGD and squared error; the plaintext SNN fits its readout with Adam, the secure SNN with squared-error SGD.

### Ratios

| quantity | value |
|---|---|
| Secure SNN training bytes / secure ANN 1 epoch | 73.5 x |
| Secure SNN training bytes / secure ANN 20 epochs | 3.67 x |
| Secure SNN training time / secure ANN 1 epoch | 133.0 x |
| Secure SNN training time / secure ANN 20 epochs | 6.90 x |
| Secure SNN inference bytes per image / secure ANN | 39.1 x |
| Accuracy: secure ANN 20 epochs minus secure SNN | 13.36 points |
| Accuracy: secure ANN 1 epoch minus secure SNN | 7.51 points |
| Plaintext: SNN training time / ANN training time | 6.2 x |
| Plaintext: SNN inference time / ANN inference time | 193 x |
| Secure ANN 20 epochs / plaintext ANN, training time | 288 x |
| Secure SNN / plaintext SNN, training time | 319 x |

## 2. Ablation of the STDP optimisations (one secure STDP image, bytes, default batch)

Baseline 312.5 MB → best exact variant 129.4 MB = 2.41x less.

| variant | MB per image | vs baseline | rounds | winner mismatches |
|---|---|---|---|---|
| base | 312.5 | 1.00x | 5,655 | 0 |
| tl | 266.2 | 0.85x | 5,229 | 0 |
| ck | 289.7 | 0.93x | 5,591 | 0 |
| wp | 267.9 | 0.86x | 5,706 | 0 |
| nt | 242.6 | 0.78x | 3,526 | 0 |
| tl+wp+nt | 151.9 | 0.49x | 3,153 | 0 |
| ck+wp+nt | 175.4 | 0.56x | 3,515 | 0 |
| tl+ck+nt | 174.0 | 0.56x | 3,040 | 0 |
| tl+ck+wp | 199.1 | 0.64x | 5,218 | 0 |
| tl+ck+wp+nt | 129.4 | 0.41x | 3,091 | 0 |
| tl+ck+wp+nt+tp | 81.3 | 0.26x | 2,746 | 0 |
| tl+ck+wp+nt+rn | 213.5 | 0.68x | 3,693 | 0 |

## 3. Every earlier number next to the new one

### Plaintext

| quantity | earlier | now | verdict |
|---|---|---|---|
| plaintext ANN: test accuracy, mean of 5 seeds | 93.11 % | 93.11 % | same |
| plaintext ANN: test accuracy, std over seeds | 0.38 % | 0.38 % | same |
| plaintext ANN: macro-F1, mean | 93.03 % | 93.03 % | same |
| plaintext ANN: seeds whose accuracy differs by more than 0.05 points | 0 | 0 | same |
| plaintext SNN: test accuracy, mean of 5 seeds | 81.36 % | 81.36 % | same |
| plaintext SNN: test accuracy, std over seeds | 1.24 % | 1.24 % | same |
| plaintext SNN: macro-F1, mean | 80.98 % | 80.98 % | same |
| plaintext SNN: seeds whose accuracy differs by more than 0.05 points | 0 | 0 | same |
| ANN training time (20 epochs), mean | 5.7 s | 1.9 s | x0.34  (machine state differs?) |
| SNN STDP time (5,000 images), mean | 32.3 s | 10.6 s | x0.33  (machine state differs?) |

### Basic operations (two secret 64-bit numbers)

| quantity | earlier | now | verdict |
|---|---|---|---|
| add: bytes (default preprocessing batch) | 0 | 0 | same |
| add: rounds (default preprocessing batch) | 0 | 0 | same |
| mul: bytes (default preprocessing batch) | 24 | 24 | same |
| mul: rounds (default preprocessing batch) | 1 | 1 | same |
| cmp: bytes (default preprocessing batch) | 4,416 | 4,416 | same |
| cmp: rounds (default preprocessing batch) | 10 | 10 | same |
| add: bytes (big preprocessing batch) | 0 | 0 | same |
| add: rounds (big preprocessing batch) | 0 | 0 | same |
| mul: bytes (big preprocessing batch) | 24 | 24 | same |
| mul: rounds (big preprocessing batch) | 1 | 1 | same |
| cmp: bytes (big preprocessing batch) | 4,416 | 4,416 | same |
| cmp: rounds (big preprocessing batch) | 10 | 10 | same |

### Optimisation ablation (one secure STDP image)

| quantity | earlier | now | verdict |
|---|---|---|---|
| base: bytes | 312.5 MB | 312.5 MB | same |
| tl: bytes | 266.2 MB | 266.2 MB | same |
| ck: bytes | 289.7 MB | 289.7 MB | same |
| wp: bytes | 267.9 MB | 267.9 MB | same |
| nt: bytes | 242.6 MB | 242.6 MB | same |
| tl+wp+nt: bytes | 151.9 MB | 151.9 MB | same |
| ck+wp+nt: bytes | 175.4 MB | 175.4 MB | same |
| tl+ck+nt: bytes | 174.0 MB | 174.0 MB | same |
| tl+ck+wp: bytes | 199.1 MB | 199.1 MB | same |
| tl+ck+wp+nt: bytes | 129.4 MB | 129.4 MB | same |
| tl+ck+wp+nt+tp: bytes | 81.3 MB | 81.3 MB | same |
| tl+ck+wp+nt+rn: bytes | 213.5 MB | 213.5 MB | same |

### Secure ANN, 1 epoch (784-100-10, batch 64, 4,992 samples)

| quantity | earlier | now | verdict |
|---|---|---|---|
| run 1: test accuracy of the trained model | 88.84 % | 88.87 % | same |
| run 1: bytes | 9,792,634,200 | 9,792,634,200 | same |
| run 1: rounds | 73,855 | 73,855 | same |
| run 1: run time | 30.1 s | 28.6 s | x0.95 |
| run 2: test accuracy of the trained model | 88.84 % | 88.72 % | close |
| run 2: bytes | 9,792,634,200 | 9,792,634,200 | same |
| run 2: rounds | 73,855 | 73,855 | same |
| run 2: run time | 30.1 s | 29.2 s | x0.97 |
| run 3: test accuracy of the trained model | 88.84 % | 88.82 % | same |
| run 3: bytes | 9,792,634,200 | 9,792,634,200 | same |
| run 3: rounds | 73,855 | 73,855 | same |
| run 3: run time | 30.1 s | 28.8 s | x0.96 |

### Secure ANN, 20 epochs (99,840 samples)

| quantity | earlier | now | verdict |
|---|---|---|---|
| test accuracy of the trained model | 94.61 % | 94.65 % | same |
| test accuracy, fixed-point emulation of the same training | 94.63 % | 94.63 % | same |
| test accuracy, float training | 94.63 % | 94.63 % | same |
| bytes | 195,811,409,000 | 195,811,409,000 | same |
| rounds | 1,477,043 | 1,477,043 | same |
| run time | 575.6 s | 556.4 s | x0.97 |

### Secure ANN inference

| quantity | earlier | now | verdict |
|---|---|---|---|
| bytes per image (earlier: untrained model, batch 64; now: trained model, batch 500) | 368 KB | 368 KB | same |
| accuracy of the secure inference, 10,000 test images (earlier: trained model opened and run in plaintext emulation) | 94.61 % | 94.65 % | same |
| predictions that differ from the plaintext fixed-point emulation | - | 0 | no earlier value |

### Secure SNN: STDP training on shares

| quantity | earlier | now | verdict |
|---|---|---|---|
| bytes (the chain) | 645,889,000,000 | 645,889,000,000 | same |
| rounds (the chain) | 15,446,120 | 15,446,120 | same |
| bytes per image | 129,177,800 | 129,177,800 | same |
| chain time (one machine) | 2,561 s (43 min) | 2,681 s (45 min) | x1.05 |
| peak memory per party (MB) | 212 | 212 | info |
| winning steps, plaintext chain | 40,227 | 40,227 | same |
| winning steps, secure chain | 40,218 | 40,237 | info |
| steps where the plaintext rule, on the secure history, picks another neuron (near ties) | 4 | 5 | info |
| smallest decision gap (plaintext) | 0.00032 | 0.00032 | info |
| steps where a free-running plaintext chain picks another neuron (after the first split) | 2,729 | 3,240 | info |
| largest column-sum error after training | 0.00350 | 0.00274 | info |

### Secure SNN: features, readout, test (on shares)

| quantity | earlier | now | verdict |
|---|---|---|---|
| accuracy of the secure SNN, 10,000 test images | 81.72 % | 81.29 % | DIFFERENT |
| macro-F1 | 81.38 % | 80.89 % | DIFFERENT |
| plaintext, same model and readout arithmetic: accuracy | 81.73 % | 81.29 % | DIFFERENT |
| plaintext STDP on the same 5,000 images, same readout arithmetic: accuracy | 80.00 % | 80.00 % | same |
| predictions that differ from the plaintext computation with the same model | 1 | 0 | info |
| hidden spikes per test image | 4.0249 | 4.0178 | info |
| hidden counts of the 5,000 training images: bytes | 71,798,900,000 | 71,798,900,000 | same |
| hidden counts of the 5,000 training images: rounds | 9,624,181 | 9,624,181 | same |
| readout training (500 steps): bytes | 794,368,000 | 794,368,000 | same |
| readout training (500 steps): rounds | 12,384 | 12,384 | same |
| counts and predictions of the 10,000 test images: bytes | 143,799,000,000 | 143,799,000,000 | same |
| counts and predictions of the 10,000 test images: rounds | 19,249,881 | 19,249,881 | same |
| time: hidden counts of the training images (sum of the 10 blocks) | 1,256 s (21 min) | 1,157 s (19 min) | x0.92 |
| time: readout training | 2.8 s | 3.0 s | x1.07 |
| time: test predictions (sum of the 20 blocks) | 2,980 s (50 min) | 2,318 s (39 min) | x0.78 |

**Tally:** DIFFERENT: 3, close: 1, info: 8, no earlier value: 1, same: 58, time: 10

## Problems

none

**DIFFERENT rows:** accuracy of the secure SNN, 10,000 test images (earlier 81.72 %, now 81.29 %); macro-F1 (earlier 81.38 %, now 80.89 %); plaintext, same model and readout arithmetic: accuracy (earlier 81.73 %, now 81.29 %)
