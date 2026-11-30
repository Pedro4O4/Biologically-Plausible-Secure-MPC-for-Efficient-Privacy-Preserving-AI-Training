# Abstract {-}

**Draft. This abstract describes the state of the project after the secure ANN, the chain of STDP images and the secure readout were measured. It must be rewritten once the final comparison and the optimisation results exist.**

Spiking neural networks (SNNs) are sparse: few neurons spike per time step. This suggests that they could be cheaper than
conventional networks under secure multi-party computation (MPC). The suggestion is an assumption, because under MPC the control
flow must not depend on secret values, and hiding which neurons spike can remove the saving that sparsity promises. This thesis
asks whether an SNN trained with a local, biologically plausible learning rule (trace-based spike-timing-dependent plasticity,
STDP) reduces MPC cost compared with a conventional network, after accounting for leakage protection, communication and secure
control flow. A negative result is a valid outcome.

The work proceeds in stages. A plaintext pipeline on MNIST (rate-coded input of fixed length, a hidden layer of 100 leaky
integrate-and-fire neurons with winner-take-all, STDP, a supervised readout, and a conventional 784-100-10 network) reaches, over
five seeds and without tuning, 81.36 $\pm$ 1.24 % (SNN) and 93.11 $\pm$ 0.38 % (ANN) test accuracy; 16-bit fixed point costs no
accuracy in the forward pass. The hidden layer, one STDP training image with a winner-take-all whose winner stays secret, a chain of up
to 100 such images with the weights staying secret-shared, a supervised readout and a 784-100-10 ANN are then executed by three parties on secret shares in
MP-SPDZ (candidate setting: replicated sharing over a 64-bit ring, honest majority, semi-honest adversary, fixed point with 16
fractional bits) and checked against the plaintext computation. The cost of every operation is measured in communication rounds
and bytes, the rounds being reported with their preprocessing convention. One secure STDP image costs 312.5 MB across all
parties, and this cost is identical for every input tried: the sparsity that makes the plaintext rule cheap gives no saving when the
spike pattern is protected. A secure ANN training step costs 125.7 MB at batch 64 (1.96 MB per sample; 96.1 MB per sample at batch 1) and one epoch
9.79 GB, so on the evidence so far the secure SNN is not cheaper than the secure ANN: per training image it needs 3 to 160 times the data, and
the supervised readout (squared error instead of softmax, 159 MB per epoch) does not change this.

**TODO (to be written after the evaluation):** the final four-model comparison in accuracy, rounds, bytes and leakage, the measured
optimisations, the time model, and the answer to the research question. The protocol, number of parties and adversary model are a candidate pending
supervisor approval, and the effect of MP-SPDZ's probabilistic truncation, which its compiler warns leaks some information, is an
open question. No securely trained SNN has been evaluated end to end.

**Keywords:** secure multi-party computation, spiking neural networks, spike-timing-dependent plasticity, privacy-preserving machine
learning, MP-SPDZ, replicated secret sharing, data-dependent leakage.
