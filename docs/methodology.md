# Official methodology of Topic II (source of truth)

Condensed from the thesis brief. Official topic: **Topic II**, "Biologically Plausible Secure Multi-Party Computation (MPC)
for Efficient Privacy-Preserving AI Training II". Do not confuse it with Topic I. If something is not stated here, say it is unknown.

## Research design
Staged experiments: start with plaintext models and move towards secure computation. Where possible keep fixed across
comparisons: dataset split, model scale, MPC protocol, threat model, fixed-point precision, computing environment. The goal is to
isolate the effect of secure computation and of the SNN approach.

## Model and learning
- Small feed-forward Spiking Neural Network with Leaky Integrate-and-Fire (LIF) neurons. Inputs become fixed-length spike
  sequences with a documented, reproducible encoding. The time window is fixed, so the amount of computation is measurable and does
  not reveal an input-dependent sequence length.
- LIF: `u_i[t] = beta * u_i[t-1] + sum_j w_ij * s_j[t]`; spike `s_i[t] = 1` if `u_i[t] >= theta`, else 0. Threshold and reset may have to be
  evaluated securely if they depend on private values.
- Primary local-learning method: **trace-based STDP** (unsupervised, local), kept small and measurable. A small classification readout
  is evaluated separately, and **its training cost must be included**. A surrogate-gradient SNN may be a secondary reference only; STDP must
  not be silently replaced by backpropagation.

## MPC design
- Initial framework candidate: **MP-SPDZ** (common interface, several protocols and domains).
- Initial protocol candidate: 3-party honest-majority semi-honest MPC. This is a candidate, not a final security claim. The final protocol,
  number of parties and adversary model are fixed only after feasibility tests and **supervisor approval**. Never claim stronger security
  than the protocol provides.
- Potentially private: input samples, membrane potentials, spike events, learning updates, model values where appropriate. Secure operations
  may include fixed-point addition and multiplication, threshold comparison, reset, local learning update. Public parameters and released
  outputs must be documented explicitly.

## Leakage
Data-dependent sparsity can leak (when, where and how many spikes). Sparse does NOT automatically mean secure or cheaper under MPC. The project must
consider fixed-length execution, oblivious spike handling, leakage from event patterns, the cost of hiding them and the resulting overhead.
Never claim "spiking networks are sparse, therefore MPC is cheaper": the thesis investigates whether that is true. A negative result is valid.

## Datasets and baselines
Primary: MNIST (fixed, documented, reproducible conversion to spikes). Optional: N-MNIST, Fashion-MNIST.
Plaintext baselines: (1) conventional ANN with backpropagation, (2) the SNN with local learning.
Secure baselines: (1) a small conventional neural network under the same MPC configuration, (2) the secure SNN prototype. Comparisons must be fair and documented.

## Stages
1. Feasibility / plaintext validation (dataset, encoding, SNN, LIF, learning, baselines).
2. Secure baseline: small conventional NN under MPC.
3. Secure SNN components / microbenchmarks: membrane update, threshold, reset, local learning update.
4. End-to-end small secure SNN training prototype.
5. Profiling / optimisation: find bottlenecks; at least one optimisation measured experimentally.
6. Evaluation / reporting: plaintext ANN, plaintext SNN, secure ANN, secure SNN: performance, communication, security assumptions, leakage.

## Metrics
- Utility: accuracy, precision/recall or F1, loss, convergence, epochs/steps.
- Computation: end-to-end training time, time per epoch, secure operation counts, preprocessing time, online time.
- Communication: volume and number of rounds.
- SNN-specific: spike count, firing rate, number of timesteps, membrane operation count, threshold operation count.
- Privacy/security: protocol, number of parties, adversary model, protected values, released outputs, leakage caused by data-dependent execution.
- Energy: only with a suitable measurement setup. Never invent energy results.

## Expected outcomes
1. Documented plaintext ANN baseline. 2. Reproducible SNN on MNIST. 3. Small secure NN baseline. 4. Secure prototype or microbenchmarks
(membrane update, threshold, reset, weight update). 5. Comparative performance report. 6. Bottleneck analysis. 7. At least one measured optimisation.
Optional: N-MNIST, Fashion-MNIST, surrogate-gradient SNN, feed-forward reference, additional MPC protocol, stronger adversary model, hardware energy.
A negative result is completely valid: if biological sparsity does not reduce secure MPC cost after accounting for leakage protection, communication
and secure control flow, that is a valid research result. Never force a positive conclusion.
