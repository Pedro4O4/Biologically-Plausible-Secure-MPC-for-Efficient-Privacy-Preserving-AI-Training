# Background

This chapter introduces the concepts the later chapters rely on. It is written for a reader who knows machine learning but not
cryptography. The repository contains a step-by-step simulation of the protocol (`src/mpc_sim.py`, dashboard Phase 5) whose
explanations this chapter follows; that simulation is a teaching model in which one process plays all three parties, and it is not
a secure implementation.

## Secure multi-party computation

In MPC, $n$ parties hold private inputs $x_1, \dots, x_n$ and want to compute $f(x_1, \dots, x_n)$ without revealing the inputs to
each other. What the parties may learn is the output of $f$, plus anything the protocol explicitly releases. Two things must be
fixed before a security statement means anything:

- **The adversary's behaviour.** A *semi-honest* (passive) adversary follows the protocol but tries to learn from everything it sees.
  A *malicious* (active) adversary may deviate. Semi-honest protocols are cheaper and give no protection against a party that
  cheats.
- **How many parties the adversary controls.** In an *honest-majority* setting fewer than half of the parties are corrupted. With
  three parties this means at most one.

The setting used as a **candidate** in this thesis is three parties, honest majority, semi-honest, as provided by the MP-SPDZ
program `replicated-ring-party.x` [@keller2020mpspdz]. It is a candidate and not a final choice: the protocol, number of parties and
adversary model are fixed only after feasibility tests and with the approval of the supervisor **[open question]**. Nothing in this
thesis claims more security than this setting provides. In particular, a semi-honest protocol says nothing about a party that
deviates from the protocol, and an honest-majority protocol says nothing about two colluding parties.

MP-SPDZ's documentation notes that the honest-majority protocols require encrypted channels, because the messages seen by the
honest majority would suffice to reconstruct every secret. The three local parties of this project therefore also communicate over
TLS, even though they run on one machine (`mpc_real.ensure_ssl` creates self-signed certificates).

## Secret sharing and the replicated three-party protocol

**Additive sharing in a ring.** All values live in the ring $\mathbb{Z}_{2^k}$ with $k = 64$, which is ordinary 64-bit integer
arithmetic with wrap-around. A secret $x$ is split into three shares $x_0, x_1, x_2$ with

$$x_0 + x_1 + x_2 = x \pmod{2^k},$$

where two of the shares are drawn uniformly at random and the third makes the sum correct. Any two of the three shares are
therefore jointly uniform and independent of $x$. (Shamir's polynomial secret sharing [@shamir1979] is the classical
alternative; this project does not use it.)

**Replication.** In *replicated* secret sharing, party $i$ holds two of the three shares, $(x_i, x_{i+1})$, with indices modulo 3.
Every share is held by two parties. One corrupted party therefore sees two random-looking shares and learns nothing about $x$. Two
parties together hold all three shares and can reconstruct $x$. That is exactly why the setting protects against one corrupted party
and not against two.

**Addition is local.** If $x$ and $y$ are shared, every party adds the shares it holds, $x_i + y_i$ and $x_{i+1} + y_{i+1}$. The
result is a valid sharing of $x + y$. Subtraction, adding a *public* constant and multiplying by a public *integer* constant are local too: no
message is sent. (Multiplying by a public constant that is not an integer is not local in fixed point, see below.)

**Multiplication needs one round.** The product $xy$ has nine cross terms $x_i y_j$, and no party holds all the shares needed for
them. Party $i$ can compute

$$z_i = x_i y_i + x_i y_{i+1} + x_{i+1} y_i$$

from what it holds, and the three terms $z_0 + z_1 + z_2$ cover all nine cross terms exactly once, so they add up to $xy$. The $z_i$
are not safe to send, because they are not uniformly random. Each party adds a mask $\alpha_i = r_i - r_{i+1}$, where the $r_i$ are
pseudorandom values derived from keys that the parties set up in advance, so that $\alpha_0 + \alpha_1 + \alpha_2 = 0$. The masked
values $c_i = z_i + \alpha_i$ still add up to $xy$ and now look uniform. Finally, each party sends $c_i$ to its neighbour, so that
party $i$ ends up holding $(c_i, c_{i+1})$ as the sharing format requires. This is one round with three messages of $k$ bits each
(the dashboard simulation implements exactly this, `cost_mul` in `src/mpc_sim.py`). MP-SPDZ's documentation states that its
replicated sharing uses the optimised approach of Araki et al. [@araki2016]. That the textbook structure above agrees with the
MP-SPDZ implementation in every detail has not been checked **[verify]**.

**Dot products cost one message per output.** Because the local terms $z_i$ of many products can be summed before the mask is added
and the message is sent, a dot product of any length costs the same communication as a single multiplication. This is consistent with
a measured value of this project: the synaptic current $W \cdot s$ for 100 neurons costs 2.4 KB per time step when the spikes are
integers (Phase 7), and $100 \text{ outputs} \times 8 \text{ bytes} \times 3 \text{ parties} = 2{,}400$ bytes **[derived]**. The
consequence for this thesis is that the *dense* matrix products, the part of the network that has 1,960,000 synaptic operations per
image in plaintext, are not what makes the secure computation expensive.

**Opening a value (reveal).** To reveal a shared value, every party sends the share its neighbour is missing. A revealed value is
public to all parties. Which values may be revealed is a security decision. In this project, runs that *validate* the secure
computation reveal many values on purpose; runs that *measure cost* do not (Chapter 4).

**Comparison is not local.** The result of $a < b$ depends on the sign of $a - b$, which depends on every bit of the difference,
and bits cannot be handled by ring additions and multiplications alone. A comparison is carried out on bit-shared values with
a circuit that needs one round per layer of AND gates, so it takes many rounds (the dashboard simulation implements a textbook
variant in which the number of rounds grows with the logarithm of the bit length; MP-SPDZ itself does not use that circuit for a ring, see
Chapter 4). In the measured MP-SPDZ implementation, the
threshold test of 100 neurons in one time step takes 9 rounds **[measured]** (Phase 6, README), whereas a multiplication of two
secrets takes one round in the protocol described above.
The result of a comparison is a *secret bit* that can be used in further computation without being revealed, for example "did this
neuron spike?".

**There are no secret branches.** A program cannot execute `if secret_bit:`, because the parties would have to know which branch to
follow. Control flow that depends on a secret value is replaced by arithmetic selection. To compute $\max(a, b)$ without revealing
which one is larger, compute the secret bit $c = [a > b]$ and the result $b + c\,(a - b)$, which costs one comparison and one
multiplication. This is how every data-dependent decision of the secure SNN is written (maximum of the membrane margins, clamping,
the winner's column). The secure program always executes both "branches", for every input.

**Division** is more expensive still: MP-SPDZ implements it by an iterative approximation, so it needs many rounds. The secure STDP
image contains 100 divisions (one per hidden neuron) in its final weight rescaling. That step has the largest number of rounds of
any part of the image, 2,362 of 5,655 **[measured]** (README, Phase 7). How much of it is due to the divisions and how much to the
78,400 fixed-point products that follow them has not been separated **[open question]**; the unit costs of Chapter 5 (T19b) suggest that the
products' truncations are most of it **[hypothesis]**.

## Fixed-point numbers and truncation

Neural networks use real numbers; MPC over a ring works on integers. The standard answer is **fixed-point** representation: a real
number $x$ is stored as the integer $\lfloor x \cdot 2^f \rceil$ with $f$ fractional bits. This project uses $f = 16$ with MP-SPDZ's
`sfix.set_precision(16, 31)`. The consequences are:

- **Resolution.** The smallest step is $2^{-16} \approx 0.000015$ **[derived]**.
- **Range.** Values must stay below $2^{15} = 32768$ in magnitude. The secure programs contain no overflow check; values outside the
  range are not handled correctly. The Python wrappers refuse to start a secure run when the plaintext reference already exceeds the range
  (`mpc_lif.py`, `mpc_stdp.py`).
- **Addition is exact**, because it is integer addition.
- **Multiplication needs rescaling.** The product of two numbers with $f$ fractional bits has $2f$ fractional bits and must be shifted
  right by $f$ bits to return to the format. This shift is called **truncation**.

Truncation is the subtle part. Shifting each share separately does not give a sharing of the shifted value, because the carries
between the shares are lost. Truncation therefore needs either extra communication (an exact variant) or a *probabilistic* protocol
that is cheaper but is only correct up to one unit in the last place. MP-SPDZ's documentation states that fixed-point
multiplication and division use probabilistic truncation by default, so that results are "random within a small range around the
deterministic result", and that setting `sfix.round_nearest = True` switches to deterministic rounding, which is more expensive. In the
pinned version, the compiler source annotates the default ring truncation with a reference to Catrina and de Hoogh [verify]. A
still cheaper probabilistic truncation for replicated sharing, attributed in the source to "DEK20" and in the MP-SPDZ README to
Dalskov et al. [verify], is activated by `program.use_trunc_pr = True`; this project does **not** activate it. When the default
truncation is used in a ring, the compiler prints this warning:

> Probabilistic truncation leaks some information, see https://eprint.iacr.org/2024/1127 for discussion. Use 'sfix.round_nearest =
> True' to deactivate this for fixed-point operations.

(Warning text from `MP-SPDZ/Compiler/program.py` at the commit pinned in this repository; the paper is cited as
[@eprint2024_1127].) What exactly leaks, and whether it matters for the threat model of this thesis, is **an open question** that needs the supervisor and the
security analysis. This thesis reports both variants as a cost trade-off and does not decide between them: with the default, one
secure STDP image costs 5,655 rounds and 312.5 MB; with `sfix.round_nearest = True` it costs 14,562 rounds and 596 MB, which is about
1.9 times the data and 2.6 times the rounds **[measured]** (README, Phase 7).

Two practical facts follow from the cost of truncation.

1. A multiplication by a **public constant** that is not an integer still needs a truncation. Multiplying the membrane potential by
   the leak factor $\beta = 0.9$ was estimated as free in the dashboard's Phase 5 preview and was measured at 3 rounds and 116 KB
   per time step in Phase 6 **[measured]**.
2. A product of an **integer** and a fixed-point *raw* value needs no truncation. Spikes are 0 or 1, so the synaptic current can be
   computed as an integer matrix times the raw fixed-point weights. Chapter 4 uses this in the secure STDP image.

## Leaky integrate-and-fire neurons

A LIF neuron keeps a membrane potential $u$ that decays over time, accumulates the weighted input spikes, and emits a spike when it
reaches a threshold. In discrete time, as in the methodology of Topic II:

$$u_i[t] = \beta\, u_i[t-1] + \sum_j w_{ij}\, s_j[t], \qquad s_i[t] = \begin{cases} 1 & u_i[t] \ge \vartheta_i \\ 0 & \text{otherwise.}\end{cases}$$

Here $\beta \in (0,1)$ is the leak factor (0.9 in this project: the membrane keeps 90 % of its value per step), $w_{ij}$ is the weight
between input $j$ and neuron $i$, $s_j[t] \in \{0,1\}$ are the input spikes and $\vartheta_i$ is the threshold. After a spike the
membrane is reset. Two common choices are *subtract-reset* ($u_i \leftarrow u_i - \vartheta_i$) and *reset to zero*. This project
uses subtract-reset for the forward-pass demonstration (Phase 2 and Phase 6) and reset to zero together with winner-take-all for
learning (Phase 3 and Phase 7).

In this project the hidden layer additionally has:

- an **adaptive threshold** $\vartheta_i = \vartheta_0 + \theta_i$, where $\theta_i$ grows by a fixed bonus $\theta_+$ each time neuron $i$
  wins, which discourages one neuron from winning everything; and
- **winner-take-all (WTA)**: in each time step at most one neuron may spike, namely the one whose membrane is furthest above its
  threshold, and every membrane is reset to zero after a spike. This is a simple form of lateral inhibition.

The hard threshold makes the network non-differentiable. Networks trained with backpropagation therefore need *surrogate gradients*;
a surrogate-gradient SNN is only an optional secondary reference in this thesis. The threshold is also a comparison, which is the
expensive kind of operation under MPC (previous section).

## Spike-timing-dependent plasticity

STDP is a family of learning rules observed in biological synapses: a synapse strengthens when the presynaptic spike precedes the
postsynaptic spike and weakens in the opposite order (original neuroscience references: Markram et al. 1997; Bi and Poo 1998
**[verify]**). A convenient implementation uses **traces**. Every input $j$ keeps a trace $x_j$ that is increased by one when the input
spikes and decays by a factor $\lambda$ in every step:

$$x_j[t] = \lambda\, x_j[t-1] + s_j[t].$$

When hidden neuron $i$ spikes, each of its incoming weights $w_{ij}$ changes according to the trace of its input $j$:

$$\Delta w_{ij} = \eta\, \bigl(x_j - x_{\text{target}}\bigr)\,\bigl(w_{\max} - w_{ij}\bigr)^{\mu}.$$

An input that fired recently ($x_j > x_{\text{target}}$) pulls its weight up, a silent input ($x_j < x_{\text{target}}$) pulls it down, and the
factor $(w_{\max} - w)^{\mu}$ is a soft upper bound. This has the form of the rule used by Diehl and Cook [@diehl2015]; that
correspondence, including the exact role of $x_{\text{target}}$ and $\mu$, must be checked against the paper before the thesis
relies on it **[verify]**. The rule is **local**: it needs only the trace of the input and the
spike of the output, no label and no gradient. In this project:

- Only the winning neuron learns in a time step, so each time step changes one column of the weight matrix at most.
- After every image, each neuron's incoming weights are rescaled so that they sum to a fixed value $w_{\text{norm}}$.
- The weights are clamped to $[0, w_{\max}]$ after the update.

The network is trained without labels. To classify, a **readout** is trained afterwards on the hidden spike counts. It is the only
part that uses labels and it is not local, so its training cost must be counted in the comparison (methodology).

Diehl and Cook [@diehl2015] use a more detailed neuron and synapse model (as far as the author knows, conductance-based synapses and an
explicit inhibitory layer) and assign class labels to neurons after training instead of training a supervised readout **[verify]**. The
network in this repository is a heavily simplified relative of that design, and no claim of reproducing their results is made.

## Rate coding

An image has to become a spike train. In **rate coding**, a pixel with intensity $p \in [0,1]$ spikes in each time step with
probability $p$, independently over pixels and time steps. A bright pixel spikes often, a dark pixel rarely. The number of time
steps $T$ is **fixed** (25), whatever the image. A variable $T$ would reveal something about the input and would make the cost
data-dependent. A fixed $T$ makes the amount of computation measurable and independent of the data.

Rate coding introduces randomness into the pipeline, so results depend on the seed of the encoder. Under MPC, the question is where
the encoding happens. In the current prototype the data owner encodes the image in plaintext and then shares the spikes. Encoding
under MPC would need secret random numbers and secret comparisons; whether this should be part of the secure computation is an
**open question** (decision list at the end of Chapter 3).

## Why sparsity may not help under MPC

The case for SNNs under MPC rests on plaintext intuition: if few neurons spike, few operations are needed. Four observations show
why this intuition does not transfer directly.

1. **Skipping work reveals data.** An event-driven implementation visits only the spikes that occurred. Under MPC the set of visited
   indices would be known to the parties, and that set *is* the spike pattern. To keep the pattern secret, the secure program must
   process every possible spike location in every time step and apply the effect through multiplication by a secret bit. The secure
   cost then corresponds to the dense plaintext count, not to the event-driven one.
2. **Dense linear algebra is cheap under replicated sharing.** The dot product costs one message per output, regardless of length
   (section on secret sharing). So the dense synaptic sum that an event-driven plaintext implementation avoids is not where the
   secure cost lies.
3. **Costs concentrate on the non-linear operations.** In the measurements of this project, the rounds and bytes go to comparisons
   (threshold, maximum, clamping), division (rescaling) and truncation, not to the dense products. The SNN needs the threshold test in every time step for every neuron, and, with a
   secret winner, a maximum over the hidden layer and selection of one column of weights.
4. **A secret selection touches everything.** To update only the winner's weights without revealing the winner, the program has to
   write every weight, with the update multiplied by 0 for all non-winners. A plaintext implementation has about four winning
   steps per image **[measured]** and updates one column in each; the secure implementation writes the whole matrix.

None of this *proves* that an SNN is more expensive than an ANN under MPC. An ANN also needs non-linear operations (the ReLU
comparisons, a loss function and its derivative) and, in training, a dense backward pass. The honest statement is a hypothesis: the
cost of the secure SNN is dominated by control flow and normalisation that sparsity does not remove, and whether the total is below
that of a secure ANN of the same size can only be decided by measuring both under the same configuration. Chapter 5 measures both. On
that evidence, per training image, the secure SNN hidden layer is dearer than the secure ANN (3.25 to 159 times the bytes, depending on the ANN's
batch size), which fits the hypothesis; the final comparison and the effect of optimisation are still **open** (Chapter 6).

There are also ways to recover some of the saving, each with a price that must be analysed and measured: reveal the spike pattern
(accepting that leakage), reveal an upper bound on the number of spikes and process only that many candidates, or restructure the
network so that the data-dependent part is small. None of these is implemented or evaluated in this thesis so far **[open
question]**.

## Related work (plan)

**[TODO]** No systematic literature search has been done, and this section must not be read as a survey. The following strands
should be covered once it has:

1. *Secure neural-network training and inference under MPC* with fixed-point arithmetic and truncation. Candidates to look up and
   read: SecureML (Mohassel and Zhang), ABY3 (Mohassel and Rindal), SecureNN (Wagh et al.), CrypTen (Knott et al.), and the
   truncation papers cited by MP-SPDZ **[verify]**.
2. *Privacy-preserving or encrypted spiking neural networks* (secure inference or training of SNNs with MPC, homomorphic encryption
   or differential privacy). This strand has not been reviewed yet, and no paper is named here until it has been read **[verify]**.
3. *STDP learning of MNIST in spiking networks*, starting with Diehl and Cook [@diehl2015].
4. *Leakage from data-dependent execution in MPC* (oblivious algorithms, access-pattern leakage), to position the argument of the
   previous section **[verify]**.

References the author is certain about are in `references.md`; the rest is listed there with what to search for.
