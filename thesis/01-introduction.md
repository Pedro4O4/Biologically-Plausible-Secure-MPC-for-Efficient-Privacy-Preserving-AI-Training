# Introduction

<!-- Status tags used in this chapter: see thesis/README.md. Numbers come from the root README.md. -->

## Motivation

Training a machine-learning model needs data, and the owner of that data may not be able or willing to hand it over. Secure
multi-party computation (MPC) addresses this situation. In MPC, several parties compute a function of their private inputs and learn
the result, and nothing else beyond what the protocol declares as released. Applied to training, the training data, the model
parameters and the intermediate values can stay secret-shared between the computing parties for the whole run.

The price of this protection is a different cost model. On plaintext data an addition, a multiplication or a comparison is a
processor instruction, and the cost of a training run is counted in arithmetic operations and in time. Under MPC, additions of
secret values can be local, but multiplications need messages between the parties, and comparisons, divisions and
rescalings need many rounds of messages. The cost of a secure computation is therefore counted mainly in **communication rounds** and
**bytes sent**, and the operations that are cheap in plaintext are not the operations that are cheap under MPC. A model that is
efficient in plaintext is not necessarily efficient under MPC.

## The idea behind this thesis

Spiking neural networks (SNNs) are a different kind of network. Their neurons keep a membrane potential over discrete time steps
and communicate with binary events (spikes) instead of real numbers. In the network studied here, an image is turned into a train of
spikes of fixed length, a hidden layer of leaky integrate-and-fire (LIF) neurons reacts to it, and the connection weights are learned
with a **local** rule, spike-timing-dependent plasticity (STDP): a weight changes using only the activity of the two neurons it
connects. There is no global error signal and no backward pass through the layers. In this sense the learning rule is called
*biologically plausible*. The claim is limited to locality and to the unsupervised, event-based character of the rule. It is not a
claim of biological realism, and the supervised readout used for classification is not plausible in this sense.

Two properties make SNNs attractive for MPC at first sight.

1. **Sparsity.** Few neurons spike in a given time step. In the plaintext pipeline of this thesis an image produces about 2,597 input
   spikes out of 19,600 possible (784 pixels over 25 time steps) and only about 4.0 hidden spikes **[measured]** (README, section "SNN activity and
   plaintext operation counts"). In plaintext, an implementation can skip all the silent inputs. The number of synaptic additions
   drops from 1,960,000 (dense) to 259,740 (event-driven) per image **[measured]**.
2. **Locality of the learning rule.** The update of one weight needs the trace of one input and the spike of one output.

It is tempting to conclude that sparse computation is therefore cheaper under MPC. **That conclusion is an assumption, not a
result**, and the thesis exists to test it. Under MPC, the control flow of the program must not depend on secret values. If the program
skips the work for a silent input, then the parties learn which inputs were silent. A neuron that "does nothing" because it did not
spike reveals that it did not spike. To keep the spike pattern secret, the secure program has to do the same work for every
input and select the result obliviously, which can remove exactly the saving that sparsity promised and can add the cost of the
selection itself. Whether the saving survives, and how much leakage one has to accept to keep it, is an empirical question.

## Research question

> Does an SNN trained with a local, biologically plausible rule (STDP) reduce MPC cost compared with a conventional ANN **after**
> accounting for leakage protection, communication and secure control flow?

A negative answer is a valid result of this thesis. If sparsity does not reduce the secure cost once the spike pattern is protected,
that is a finding, and the thesis then reports where the cost goes instead.

The question is split into sub-questions. The last column shows how far the repository can answer each of them today.

| # | Sub-question | Status today |
|---|---|---|
| RQ1 | Can the small SNN learn MNIST with STDP plus a trained readout, and how does it compare with a conventional ANN of the same hidden size in plaintext? | Answered over five seeds, untuned hyperparameters: SNN 81.36 ± 1.24 %, ANN 93.11 ± 0.38 %, untrained control 54.81 ± 1.00 % **[measured]**, Chapter 5. |
| RQ2 | What do the secure operations of an SNN training step cost (rounds, bytes), and which ones dominate? | Answered for one STDP image and for a chain of up to 100 images, one layer, one protocol, plus the secure readout **[measured]**; the epoch is an extrapolation **[estimate]**. |
| RQ3 | Does the secure cost depend on how sparse the input is? | For the measured layers and protocol: no. Cost is identical on the three images tried, in the chain, and for the secure ANN, and in the unit tests (totals only) **[measured]**. |
| RQ4 | How does the total secure cost of the SNN compare with a conventional neural network under the same MPC configuration? | **Partly answered.** Per training image the secure SNN hidden layer costs 3.25 to 159 times the bytes of the secure ANN (batch 1 to 64) **[measured, derived]**; the final comparison and the effect of optimisation are **[TODO]**. |
| RQ5 | What leaks in each design, and what does it cost to remove it? | A leakage inventory exists (`docs/threat-model.md`, summary in Chapter 5, T17); the cost of the exact truncation is measured for all four secure programs (1.9 to 2.7 times the data); whether the truncation leakage matters is **open**. |
| RQ6 | Which optimisations reduce the secure cost, and at what price in accuracy or leakage? | Design choices measured inside the prototype; truncation variants measured; the systematic Stage 5 study is **[TODO]** (Chapter 5, T16). |

## Scope and non-goals

In scope:

- a small feed-forward SNN with one hidden layer of LIF neurons (784 inputs, 100 hidden neurons, 25 fixed time steps), trained with
  trace-based STDP, with a small supervised readout whose training cost must be included;
- MNIST as the dataset, with a documented, reproducible conversion to spikes;
- MP-SPDZ as the MPC framework, with a **candidate** setting of three parties, honest majority and a semi-honest adversary
  (`replicated-ring-party.x`, 64-bit ring, fixed point with 16 fractional bits);
- cost measured as communication rounds and data sent, summed over all parties;
- comparison of four models: a conventional ANN and the SNN, each in plaintext and under MPC.

Out of scope, or not supported by what exists:

- **Energy.** No energy measurement setup exists, so no energy figure is given.
- **Stronger adversaries.** Malicious security is not studied. No claim of security beyond what the chosen protocol provides is made.
- **Real network behaviour.** All three parties run on one machine; rounds and bytes are meaningful, wall-clock time is not.
- **Accuracy tuning.** The STDP hyperparameters have not been tuned. The goal is not the best possible accuracy.
- **Large models and other datasets.** N-MNIST and Fashion-MNIST are optional extensions and are not part of the results so far.

## Contributions

The table lists what the thesis contributes **and what is still missing**. It will be updated as the work advances.

| # | Contribution | Status |
|---|---|---|
| C1 | A from-scratch plaintext pipeline on MNIST: rate encoding, LIF layer, STDP, readout, ANN baseline, in which every operation is explicit so that it can be re-implemented securely | done; five seeds, sensitivity screening, fixed-point study; untuned |
| C2 | A local interactive dashboard that runs the real code phase by phase, used as a teaching and inspection tool | done through Phase 7 |
| C3 | The LIF forward pass of one image on secret shares, validated against the plaintext layer, with a measured cost per operation | done (two images checked) |
| C4 | One whole STDP training image on secret shares, with a secret winner-take-all, validated against the plaintext trainer, with a measured cost per operation | done (three images checked, from a given state) |
| C5 | A method to measure the cost of each secure operation separately, and measured design choices (integer-times-raw products, winner-column clamp, one-truncation update), with a documented round convention | done |
| C6 | A secure conventional NN baseline under the same MPC configuration | done: inference and SGD training on shares, one epoch measured |
| C7 | A chain of secure STDP images with weights that stay secret-shared, and a secure readout | done separately (chain up to 100 images; readout from cached counts); not yet one pipeline |
| C8 | Profiling and at least one optimisation measured against its baseline | partial; **[TODO: Stage 5 report]** |
| C9 | A comparison of plaintext ANN, plaintext SNN, secure ANN and secure SNN, including what leaks | provisional per-image comparison done; the final table is **[TODO]** |

## Structure of the thesis

Chapter 2 explains the background: secret sharing and the replicated three-party protocol, fixed-point arithmetic and truncation,
LIF neurons, STDP, rate coding, and the argument why sparsity may not help under MPC. Chapter 3 states the methodology, which is
the official research design of Topic II together with the concrete choices of this project. Chapter 4 describes the implementation
and the design decisions behind it. Chapter 5 presents the evaluation; its tables contain `TODO` where measurements do not exist yet (the final comparison, the optimisation results, the time model).
Chapter 6 discusses what the results do and do not show, the limits and the threats to validity. Chapter 7 concludes.

## Reading conventions

Statements about results carry a status tag: **[measured]**, **[derived]**, **[estimate]**, **[open question]** or **[TODO]** (their
meaning is in `thesis/README.md`). "Cost" always means communication rounds and bytes sent by all three parties together, unless
another unit is named. "Plaintext" means ordinary computation without MPC; "secure" or "under MPC" means computation on secret shares.
