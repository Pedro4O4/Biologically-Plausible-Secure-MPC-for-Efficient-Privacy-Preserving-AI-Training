# Methodology

This chapter states the research design of Topic II and the concrete choices made in this project. The design follows the official
methodology of the topic (`docs/methodology.md`), which is the source of truth. Where that document does not state something, this
chapter says it is unknown instead of filling the gap.

## Research design

The study is a sequence of **staged experiments**, from plaintext models towards secure computation. The aim of the staging is to
isolate two effects: the effect of secure computation, and the effect of the SNN approach. To make that possible, the following are
kept fixed across comparisons wherever possible:

- the dataset and its train/validation/test split,
- the model scale (here: 784 inputs, 100 hidden units, 10 outputs for both the SNN and the ANN),
- the MPC protocol and the threat model,
- the fixed-point precision,
- the computing environment.

Where a comparison cannot keep one of these fixed (for example, the SNN and the ANN use different non-linearities and different
learning rules by construction), the difference is documented and counted among the threats to validity (Chapter 6).

## Models and learning

### The spiking network

The SNN is a small feed-forward network. An input image is converted to a spike train of **fixed length** by a documented,
reproducible encoding (rate coding, Chapter 2). The hidden layer consists of leaky integrate-and-fire neurons, as defined in the
methodology:

$$u_i[t] = \beta\, u_i[t-1] + \sum_j w_{ij}\, s_j[t], \qquad s_i[t] = 1 \text{ if } u_i[t] \ge \vartheta, \text{ else } 0.$$

The time window is fixed so that the amount of computation is measurable and does not reveal an input-dependent sequence length.
The threshold comparison and the reset may have to be evaluated securely when they depend on private values.

### The learning rule

The primary local-learning method is **trace-based STDP**: unsupervised, local, small and measurable. The classification readout is
evaluated separately, **and its training cost must be included** in the comparison. A surrogate-gradient SNN may be used as a
secondary reference only. STDP must not be silently replaced by backpropagation.

### The conventional baseline

The plaintext baselines are (1) a conventional ANN trained by backpropagation and (2) the SNN with local learning. The ANN has the
same hidden size as the SNN so that the later comparison is fair: 784 inputs, 100 ReLU units, 10 outputs.

## The MPC setting

- **Framework.** MP-SPDZ [@keller2020mpspdz], chosen as the initial candidate because it offers a common interface to several
  protocols and domains.
- **Protocol.** The initial candidate is three-party honest-majority semi-honest MPC. In practice this is the MP-SPDZ program
  `replicated-ring-party.x` over a 64-bit ring with fixed point (16 fractional bits). It is **a candidate, not a final security
  claim**. The final protocol, number of parties and adversary model are fixed only after feasibility tests and with the approval of
  the supervisor. The thesis must never claim stronger security than the protocol provides. **[open question]**
- **What may be private.** The input samples, membrane potentials, spike events, learning updates and, where appropriate, model
  values. **Public** parameters and **released outputs** must be documented explicitly. They are the subject of the leakage
  inventory in Chapter 5, and they are not complete yet.
- **Secure operations of interest.** Fixed-point addition and multiplication, threshold comparison, reset, and the local learning
  update.

## Leakage

Data-dependent sparsity can leak: when spikes occur, where they occur, and how many occur. Sparse does **not** automatically mean
secure or cheaper under MPC. The project therefore has to consider fixed-length execution, oblivious spike handling, leakage from
event patterns, the cost of hiding them, and the resulting overhead. The thesis never assumes that "spiking networks are sparse,
therefore MPC is cheaper"; it investigates whether that is true.

Concretely, for each secure component the analysis answers three questions:

1. What does the program reveal to a party, including through the *shape* of its execution (number of rounds, bytes, the control
   flow)?
2. Which values are opened during the run, and are they needed by a real deployment or only by the validation?
3. What does it cost to remove the leak?

The measurable part of question 1 is whether the cost depends on the input. The implementation measures this directly (Chapter 4,
Chapter 5). A complete leakage inventory (what is public, what is private, what is released, what the adversary model does not cover)
is being prepared separately **[TODO]**.

## Datasets and baselines

- **Primary dataset:** MNIST [@lecun1998], with a fixed, documented, reproducible conversion to spikes. 5,000 training images and 1,000
  validation images are drawn from the 60,000-image training set by a seeded permutation, without overlap. The test set is the full
  official 10,000-image MNIST test set, kept untouched until the evaluation.
- **Optional datasets** (N-MNIST, Fashion-MNIST) are *not* used in the results so far.
- **Plaintext baselines:** (1) conventional ANN with backpropagation, (2) the SNN with local learning (STDP plus readout), and, as a
  control, (3) the same readout on an *untrained* random hidden layer. The control shows what STDP contributes beyond the readout.
- **Secure baselines:** (1) a small conventional neural network under the *same* MPC configuration, (2) the secure SNN prototype.
  Comparisons must be fair and documented.

The comparison therefore involves four models: **plaintext ANN, plaintext SNN, secure ANN, secure SNN**.

## Stages

| Stage | Content | Status |
|---|---|---|
| 1 | Feasibility and plaintext validation: dataset, encoding, SNN, LIF, learning, baselines | done; five seeds, fixed-point study, sensitivity screening, untuned |
| 2 | Secure baseline: small conventional NN under MPC | done: inference and SGD training on shares, one epoch measured |
| 3 | Secure SNN components and microbenchmarks: membrane update, threshold, reset, local learning update | done for one image (Phases 6 and 7) |
| 4 | End-to-end small secure SNN training prototype | partial: a chain of up to 100 STDP images on shares and a readout trained on shares, not yet one pipeline; no accuracy of a securely trained SNN |
| 5 | Profiling and optimisation: find bottlenecks, at least one optimisation measured experimentally | partial: design choices and truncation variants measured; the systematic study is in progress (worker F) |
| 6 | Evaluation and reporting: plaintext ANN, plaintext SNN, secure ANN, secure SNN: performance, communication, security assumptions, leakage | partial: a provisional per-image comparison exists; the final table is **[TODO]** (worker G) |

(Status as of the reports under `docs/reports/` and `docs/PLAN.md`.)

## Metrics

| Group | Metrics | How they are obtained |
|---|---|---|
| Utility | accuracy, precision/recall or F1, loss, convergence, epochs or steps | plaintext runs; for secure runs, comparison against the plaintext reference on the same data |
| Computation | end-to-end training time, time per epoch, secure operation counts, preprocessing time, online time | operation counts from the secure programs; time only as a *labelled model* (see below) |
| Communication | volume (bytes) and number of rounds | read from MP-SPDZ's own report at the end of a run |
| SNN-specific | spike count, firing rate, number of time steps, membrane operation count, threshold operation count | counted in the plaintext pipeline |
| Privacy and security | protocol, number of parties, adversary model, protected values, released outputs, leakage caused by data-dependent execution | leakage inventory (Chapter 5) |
| Energy | only with a suitable measurement setup | **not measured; no energy results are given** |

Accounting rules:

- **Rounds and bytes** are the primary cost measure. Bytes are summed over all three parties. MP-SPDZ prints the number of rounds with a
  tilde ("~"), so rounds are as reported by the framework.
- **Time.** All parties run on one machine. Rounds and bytes do not depend on the machine, but wall-clock time does, and it is not a
  network time. A time per epoch can only be given as an analytical *model* (rounds times round-trip time plus bytes over bandwidth
  plus local computation), clearly labelled as such. Real network emulation would need elevated privileges on this machine and is
  undecided. **[TODO]**
- **Preprocessing against online time.** Whether the chosen protocol separates a preprocessing phase from an online phase is unknown
  to this thesis so far; MP-SPDZ reports the data sent for a run as a whole. **[open question]**
- **Extrapolation.** A cost per epoch obtained by multiplying a per-image cost by the number of images is an **[estimate]** until
  a chain of images has actually been run.

## Experimental protocol

- **Configuration.** All hyperparameters live in one file, `configs/experiment_config.yaml`, which is read by every script; nothing is
  hard-coded in the model files. The values used in this thesis are in the table below.
- **Seeds.** The seed controls the data split, the weight initialisation, the batch order, the STDP image order and the encoding of the STDP
  training images. The spike trains from which the readout's features are computed (training, validation and test) use fixed seeds that do
  not depend on the seed (1,000,000, 2,000,000 and 3,000,000 plus the image position), as in the dashboard. The plaintext results use seeds 0 to 4 (Chapter 5); each secure experiment uses one data set and one start state, stated with its table.
- **Hyperparameters are not tuned.** The values below are defaults chosen at the start. A small sensitivity screening (learning rate, threshold bonus, number of epochs, threshold; 11 extra runs on one seed) was done and
  justified no change; the defaults are kept (Chapter 5).
- **Validation against plaintext.** Every secure computation is checked against its plaintext counterpart on the same inputs, state
  and parameters, with a tolerance that follows from the fixed-point resolution. A spike decision that lies within the rounding
  error of the threshold may legitimately differ.
- **Validation runs and cost runs are separate.** A validation run opens values to compare them with plaintext; a cost run does not
  (Chapter 4).

| Parameter | Value | Meaning |
|---|---|---|
| inputs / hidden / classes | 784 / 100 / 10 | architecture, same hidden size for SNN and ANN |
| $T$ (`simulation.num_steps`) | 25 | fixed time window |
| training / validation / test images | 5,000 / 1,000 / 10,000 | split |
| ANN | Adam, learning rate 0.001, batch 64, 20 epochs | backprop baseline |
| $\beta$ (`neuron.beta`) | 0.9 | leak |
| threshold, forward-pass demonstration | 50.0, subtract-reset | Phase 2 and Phase 6 |
| $w_{\text{norm}}$ | 78.4 | each neuron's incoming weights sum to this at initialisation and after each image |
| STDP base threshold | 15.0 | threshold during learning (with the adaptive $\theta_i$) |
| STDP learning rate $\eta$ | 0.02 | step size |
| trace decay $\lambda$ | 0.8 | trace keeps 80 % per step |
| $x_{\text{target}}$ | 2.0 | trace level where a post-spike changes nothing |
| $w_{\max}$, $\mu$ | 1.0, 1.0 | soft bound |
| $\theta_+$ | 0.5 | threshold bonus per win |
| STDP epochs | 1 | passes over the 5,000 training images |
| readout | full-batch Adam, 300 steps, learning rate 0.05 | on hidden spike counts divided by $T$ |
| fixed point | 16 fractional bits, 64-bit ring | secure runs |

## Expected outcomes

1. A documented plaintext ANN baseline.
2. A reproducible SNN on MNIST.
3. A small secure NN baseline.
4. A secure prototype or microbenchmarks (membrane update, threshold, reset, weight update).
5. A comparative performance report.
6. A bottleneck analysis.
7. At least one measured optimisation.

Optional: N-MNIST, Fashion-MNIST, a surrogate-gradient SNN, a feed-forward reference, an additional MPC protocol, a stronger adversary
model, hardware energy. **A negative result is completely valid.** If biological sparsity does not reduce secure MPC cost after
accounting for leakage protection, communication and secure control flow, that is a valid research result, and a positive conclusion
is never forced.

## Decisions that are not made yet

These decisions belong to the supervisor or to the author and are *not* assumed settled anywhere in this thesis.

| # | Decision | Why it matters | State |
|---|---|---|---|
| D1 | Protocol, number of parties and adversary model | Defines what "secure" means; changes all costs | candidate only, supervisor approval pending |
| D2 | Truncation: MP-SPDZ's default (probabilistic, warned to leak some information) against `round_nearest` | About 1.9 times the data and 2.6 times the rounds for one STDP image **[measured]**; leakage question open | open |
| D3 | Where the rate encoding happens: data owner in plaintext (as now) or under MPC | Decides what the data owner reveals and what is counted | open |
| D4 | Thesis language, template and page limit; license of the repository | Form of the final document | open |
| D5 | Whether real network emulation is allowed on the development machine | Without it, time is only a model | open |
