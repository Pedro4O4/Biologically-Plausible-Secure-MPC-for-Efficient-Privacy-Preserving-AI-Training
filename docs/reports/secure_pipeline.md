# Secure SNN, end to end on 5,000 / 10,000 images

STDP training of the hidden layer, hidden features, readout training and test predictions of the spiking network, all computed on
secret shares. Run on 2026-12-08/09, seed 0, one laptop.

Candidate protocol throughout: MP-SPDZ `replicated-ring-party.x`, 3 parties, honest majority, **semi-honest**, 64-bit ring, fixed point
with 16 fractional bits, MP-SPDZ's default probabilistic truncation. Nothing here is a statement about a stronger adversary. All parties
are processes on one machine: **bytes are meaningful, wall-clock time is not a network time.** Bytes are MP-SPDZ's "Global data sent"
(all three parties summed), GB = 10^9 bytes. Round counts use MP-SPDZ's default preprocessing batch, which inflates them.

## 1. Result

The secure SNN reaches **81.72 %** accuracy (macro-F1 81.38 %) on the 10,000 MNIST test images. The model was never opened between
the STDP training and the predictions. Training it took about **719 GB** of communication. The secure ANN needs 9.79 GB for one
epoch (88.91 %) and 195.8 GB for 20 epochs (94.61 %), both trained on shares. For this protocol and this model, **the secure SNN is
less accurate and more expensive to train than the secure ANN: about 73 times the data of the one-epoch ANN (7 points less
accurate), and about 3.7 times the data of the 20-epoch ANN (13 points less accurate)**.

**Re-run of 2026-12-15** ([final_check.md](final_check.md)): every byte and round count of the pipeline reproduced exactly. The accuracy was
**81.29 %** (macro-F1 80.89 %; 0 of 10,000 predictions differ from plaintext with the same model), so the two secure runs give 81.29 % and
81.72 %. The same re-run gave 88.80 % for the 1-epoch ANN (mean of 3 runs, 88.72 to 88.87 %) and 94.65 % for the 20-epoch ANN. The tables
below describe the first run.

## 2. Pipeline

| Step | Program | What stays secret | What is opened by the pipeline |
|---|---|---|---|
| STDP training, 5,000 images, 10 blocks of 500 | `mpc/secure_e2e.mpc` (variant `tl+ck+wp+nt`) | spikes, W, theta, membranes, winners | nothing needed (see 4) |
| Hidden spike counts of the 5,000 training images | `mpc/secure_pipeline_blocks.mpc` `fblock` | spikes, W, theta, counts | nothing |
| Readout training: squared error, B = 50, lr 0.01, 5 epochs (500 SGD steps) | `train` | counts, labels, readout weights | nothing |
| Counts, scores and argmax of the 10,000 test images | `pblock` | spikes, W, theta, readout, counts, scores | the predicted class of each image |

Between blocks and between steps, values are kept as each party's own shares in MP-SPDZ persistence files.
Roles: party 0 holds the data (spike trains, labels), party 1 the initial model, party 2 has no input. The data owner turns images into
spike trains before sharing them (rate encoding in plaintext at the data owner).

The readout batches are consecutive (`step s` uses training images `(s mod 100)*50 ...`) and repeat in every epoch; the training split
is already in random order. This differs from the shuffled order of `docs/reports/secure_readout.md`.

## 3. Accuracy (10,000 test images, same images and encoding seeds)

| Model | Accuracy | macro-F1 |
|---|---:|---:|
| **Secure pipeline** | **81.72 %** | **81.38 %** |
| Plaintext, same STDP model (opened), same readout arithmetic emulated | 81.73 % | |
| Plaintext STDP on the same 5,000 images, same readout arithmetic emulated | 80.00 % | 79.67 % |
| Plaintext SNN with the Adam readout, 5 seeds (`docs/reports/plaintext.md`) | 81.36 +- 1.24 % | 80.98 % |

The secure result lies inside the seed-to-seed range of the plaintext SNN. Only one seed of the secure pipeline was run, so no
spread can be given for it.

## 4. Checks against plaintext

* **Predictions:** 1 of 10,000 differs from the plaintext computation with the same model.
* **Hidden counts:** 0 differences in the first block of training images and in the first block of test images (the only blocks opened
  for this check).
* **Readout weights:** at most 18 LSB (about 0.0003) from the emulation of the same integer arithmetic (probabilistic truncation).
* **STDP chain:** 100 images gave 0 winner differences (`docs/reports/secure_chain.md`). Over 5,000 images (125,000 steps) there are
  **4 steps** where the plaintext rule, following the secure history, would pick another neuron (smallest decision gap 0.0003, a
  near tie). After the first of them the two trajectories separate: a free-running plaintext chain differs from the secure winners in
  2,729 steps (430 images), the final W differs by 0.02 on average and 0.81 at most, theta by at most 22. Column sums stay at
  `w_norm` (error at most 0.0035). The secure model is a valid STDP model, but **it is not bit-identical to the plaintext one at full
  scale.**

**Opened only for these checks, and not used by the pipeline:** the final W and theta after STDP, the winner of every STDP step
(audit), the counts of the two checked blocks, and the readout weights. A deployment would open none of them.

## 5. Cost

| Stage | Bytes (GB) | Rounds (default batch) | Per image |
|---|---:|---:|---:|
| STDP training, 5,000 images | 645.89 | 15,446,120 | 129.2 MB |
| Sharing the STDP inputs and persistence I/O | 0.79 | 98,010 | |
| Hidden counts, 5,000 training images (with sharing the spikes) | 71.80 | 9,624,181 | 14.4 MB |
| Readout training, 500 steps | 0.79 | 12,384 | |
| **Training in total** | **719.3** | | |
| Test: counts and predictions of 10,000 images | 143.80 | 19,249,881 | 14.4 MB |

Peak memory per party: 212 MB in the STDP chain (block of 500), about 170 MB in the feature blocks. One-machine times (not network
times): STDP chain about 43 minutes, feature blocks about 2 minutes per 500 images.

The STDP cost does not depend on the images: all 10 blocks sent the same 64,588,900,000 bytes.

## 6. Comparison with the secure ANN

| | Secure ANN, 1 epoch | Secure ANN, 20 epochs | Secure SNN (this report) |
|---|---:|---:|---:|
| Training | 4,992 images per epoch | 4,992 images per epoch | STDP 1 epoch on 5,000 images + readout 5 epochs |
| Training bytes | 9.79 GB | 195.8 GB | about 719 GB (about 73x / 3.7x) |
| Test accuracy | 88.91 % | 94.61 % | 81.72 % |
| Inference per image | 0.37 MB (batch 64) | 0.37 MB (batch 64) | 14.4 MB (about 39x) |

The one-epoch column matches the number of passes over the data that STDP makes; the 20-epoch column is the accuracy the ANN
actually reaches. Quote both. The ANN numbers are in `docs/reports/secure_ann.md`; the accuracies in this table are from the first runs (see the re-run note in section 1).

Read with these limits: the two use different learning rules and recipes (ANN: SGD with squared error); rounds are not compared
because the preprocessing batch inflates them; the SNN inference is not batched (see 8).

## 7. An implementation problem and its fix

The first version of the readout program stored the public batch order as a table of 25,000 indices, one instruction each. The
MP-SPDZ compiler's dependency analysis then needed more than 1.4 GB after 11 seconds and kept growing, which froze the WSL virtual
machine. With the batches computed (`b*B + k`) the same program compiles in 1.7 s with 35 MB. Small test sizes did not show it.

## 8. Not done, and open

* **One seed only**, run twice (81.72 % and 81.29 %); no spread over seeds.
* **Hypothesis, not tested:** the test and feature images are independent, so running many of them in parallel should share rounds
  (same bytes, far fewer rounds). The STDP chain cannot be parallelised this way, because every image depends on the model left by the
  previous one.
* No network time model yet (rounds x latency + bytes / bandwidth).
* Protocol, truncation variant and who receives the model remain decisions for the supervisor (`docs/supervisor-questions.md`).

## 9. Reproduce

```bash
export MPSPDZ_ROOT=~/spdz-copies/chain      # a private, built MP-SPDZ copy
.venv/bin/python experiments/end_to_end/run.py --n 5000 --block-size 500 --stages plain chain --conventions default
.venv/bin/python experiments/secure_pipeline/run_full.py
```

Raw results (not in git): `results/experiments/end_to_end/N5000_b500/`, `results/experiments/secure_pipeline/full_N5000_test10000.json`.
Tests: `tests/test_mpc_pipeline.py`.
