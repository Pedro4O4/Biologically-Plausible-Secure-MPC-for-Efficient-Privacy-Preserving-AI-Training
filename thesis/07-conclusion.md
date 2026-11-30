# Conclusion

**Status of this chapter: partly written.** The summary of what was done and the limitations can be written from the measurements that exist (Chapter 5). The *final* answer to the research
question and the final contributions table wait for the four-model comparison (T14) and the optimisation results (T16); they are marked **[TODO]**. Every `TODO` is to be replaced by text that
follows from a number in Chapter 5.

## Summary of what was done

The thesis builds, in stages, a plaintext reference and a secure prototype for training a small spiking neural network with STDP, and compares it with a conventional network under the same
candidate MPC configuration (MP-SPDZ, `replicated-ring-party.x`, three parties, honest majority, semi-honest, 64-bit ring, 16 fractional bits). The following is established.

- **Plaintext.** A pipeline on MNIST (rate encoding with a fixed 25 time steps, a 100-neuron LIF layer with winner-take-all and adaptive thresholds, trace-based STDP, a supervised linear readout, and a
  784-100-10 ANN baseline). Over five seeds and without tuning: ANN $93.11 \pm 0.38$ %, SNN $81.36 \pm 1.24$ %, untrained control $54.81 \pm 1.00$ %, so STDP adds $26.6 \pm 1.1$ points over the control
  on every seed. 16-bit fixed point costs no accuracy in the forward pass of either model. A 12-run sensitivity screening justified no change of the defaults **[measured]**.
- **Secure building blocks and layer.** The forward pass of the hidden layer on secret shares agrees with the plaintext layer (0 of 2,500 spike differences) and costs 314 rounds and 11.3 MB per image
  **[measured]**.
- **Secure STDP.** One STDP image, with a secret winner-take-all, agrees with the plaintext trainer on three images and costs 5,655 rounds and 312.5 MB whatever the input. A chain of up to 100 images in
  one run, with $W$ and $\theta$ staying secret-shared between images, agrees with the plaintext chain (0 winner mismatches in 2,500 steps, $\theta$ identical, mean weight error $2.4 \cdot 10^{-5}$) and costs
  312.3 MB and 5,653.4 rounds per image, linear in the number of images **[measured]**; one epoch of 5,000 images would be 1.56 TB **[estimate]**.
- **Secure readout.** The supervised readout is trained on shares from hidden spike counts. Squared error replaces softmax and cross-entropy with no accuracy loss within the noise (82.99 % against 82.86 %
  emulated) and is the cheapest candidate; one epoch costs 158.9 MB and five epochs reach 82.98 % on shares **[measured]**.
- **Secure ANN.** The 784-100-10 network trains on shares (SGD, squared error): one step of batch 64 costs 125.7 MB (74 % is the truncation of the weight update), one epoch 9.79 GB measured, 88.91 % test
  accuracy after that epoch, 94.88 % after 20 epochs in the emulation **[measured]**.
- **Cost and leakage.** The cost of each operation was measured separately with one method (mode minus base); the rounds printed by MP-SPDZ include preprocessing batches (948 against 28 rounds for the
  ANN step); the totals of rounds and bytes did not depend on the input in any test; the truncation variants were measured (about 1.9 to 2.7 times the data for the exact one) **[measured]**.

What does not exist: one secure pipeline from the hidden layer through the readout to an evaluated accuracy (so no accuracy of a securely trained SNN); a secure full epoch of the SNN; the time model; the
final comparison; any statement about energy. **[TODO]**

## Answer to the research question

> Does an SNN trained with a local rule (STDP) reduce MPC cost compared with a conventional ANN after accounting for leakage protection, communication and secure control flow?

**[TODO: final answer]** The answer depends on the final comparison (T14) and on the optimisation results (T16). What the measurements support today, with their limits (Chapter 6):

- For the layers and the protocol measured, the secure cost does not depend on how sparse the input is, for the SNN and for the ANN alike; the plaintext saving of event-driven execution is not available
  to a program that hides the spike pattern **[measured]**.
- Per training image the secure SNN hidden layer (without the readout's feature computation) costs 312.5 MB, against 96.1 MB for a secure ANN sample at batch 1 and 1.96 MB at batch 64, i.e. 3.25 to 159 times
  as many bytes **[measured, derived]**. On this evidence the sparse network is not cheaper under MPC. Neither implementation was optimised for cost, accuracy is not equal, and the SNN number is a
  single-image figure extended linearly.
- Whether the conclusion survives optimisation and a like-for-like final comparison is **[open question]**.

The final text should use one of the four outcomes listed in Chapter 6 and state it without more confidence than the data support:

| Outcome (Chapter 6) | What the conclusion must say |
|---|---|
| SNN not cheaper once the pattern is protected | negative result; with the breakdown of what dominates (T7, T11), and the cost of a leakage-accepting variant if measured **[TODO]** |
| Cheaper only with leakage or loss of accuracy | the saving together with the price |
| Cheaper without extra leakage, at comparable accuracy | the saving with the limits (one protocol, small scale) |
| Inconclusive | what is missing to decide |

## Contributions, as achieved

Status after the measurements of Chapter 5; the final column is updated again when T14 and T16 exist.

| # | Contribution | Status |
|---|---|---|
| C1 | A from-scratch plaintext pipeline on MNIST, every operation explicit | done; five seeds, sensitivity screening, fixed-point study |
| C2 | A local interactive dashboard, used as a teaching and inspection tool | done through Phase 7 (dashboard phases for the secure ANN and the end-to-end comparison belong to worker H) |
| C3 | The LIF forward pass of one image on secret shares, with a measured cost per operation | done (two images checked) |
| C4 | One STDP training image on secret shares with a secret winner-take-all | done (three images checked) |
| C5 | A method to measure the cost of each secure operation separately, and measured design choices | done; extended to the ANN, the readout and the chain; rounds convention documented |
| C6 | A secure conventional NN baseline under the same MPC configuration | done: one epoch trained on shares; 20-epoch accuracy emulated |
| C7 | A chain of secure STDP images with weights that stay shared, and a secure readout | done separately (chain up to 100 images; readout from cached counts); **not connected** |
| C8 | Profiling and at least one optimisation measured against its baseline | **[TODO: optimisation report, worker F]** |
| C9 | A comparison of plaintext ANN, plaintext SNN, secure ANN and secure SNN, including what leaks | **[TODO: worker G]**; a provisional per-image comparison is T14a |

## Limitations

To be finalised from Chapter 6: the candidate protocol pending approval, a single layer at small scale, local execution (no network time), probabilistic truncation and its unresolved leakage, extrapolated epoch
costs, a chain of at most 100 images, only one epoch of the secure ANN on shares, the secure ANN's different training recipe from the plaintext baseline, the SNN figure without the readout's feature
computation, default-batch rounds for the SNN, and no accuracy of a securely trained SNN. The final text must not claim security beyond what the chosen protocol provides.

## Future work

Only items that follow from the results should be listed. The candidates visible today:

- connecting the hidden layer, the readout and the evaluation into one secure pipeline, and measuring the accuracy of a model trained on shares (which needs a release policy);
- the optimisations visible in the cost breakdown (a cheaper truncation, a cheaper normalisation, fewer truncations in the update), with their effect on accuracy and leakage, applied to both models;
- a measurement over a real or emulated network, and an analytical time model, with a stated round convention;
- re-measuring the SNN programs' rounds with the large preprocessing batch;
- a stronger adversary model, and a second MPC protocol;
- Fashion-MNIST or N-MNIST, a surrogate-gradient SNN as a reference;
- a batched or otherwise amortised STDP variant, if its accuracy can be shown;
- energy, if a suitable measurement setup becomes available.
