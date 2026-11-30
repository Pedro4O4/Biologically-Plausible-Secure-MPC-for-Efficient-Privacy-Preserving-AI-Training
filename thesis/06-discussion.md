# Discussion

**Status of this chapter: written for the evidence that exists; the final claims wait for the final comparison.** The argument below is the one the
measurements of Chapter 5 support, and no more. Two things are still missing and can change its strength: the optimisation results (T16, worker F) and the
four-model comparison (T14, worker G). Tags as in `thesis/README.md`; every number is in Chapter 5 with its source.

## The sparsity question

**What the measurements show.** Under the candidate protocol (three parties, honest majority, semi-honest, 64-bit ring, 16 fractional bits, default
probabilistic truncation), the cost of every secure program of this thesis does not depend on its input. One secure STDP image costs 5,655 rounds
and 312,480,032 bytes for three images with different numbers of winning steps, a chain of up to 100 images costs 312.3 MB per image whatever the
spikes (also for spike probabilities 0.05 and 0.95), and the secure ANN step costs the same 125,660,820 bytes for random and for MNIST pixels
**[measured]**. The plaintext pipeline has about 13 % input density and about 4.0 hidden spikes per test image, and an event-driven plaintext
implementation would do about 13 % of the dense synaptic additions **[measured, derived]**. The secure SNN gets none of that saving: it must not
branch on the spikes, so the winner is a secret one-hot vector and every weight is written in every time step.

**The per-image comparison.** On the evidence so far the secure SNN is **not cheaper** than the secure ANN of the same hidden size under the same
configuration; it is dearer. One STDP image (hidden layer only, no readout) costs 312.5 MB. The secure ANN costs 1.96 MB per sample at batch 64 and
96.1 MB per sample at batch 1 (T14a). The ratio is $312.48 / 1.963 = 159$ at batch 64 and $312.48 / 96.09 = 3.25$ at batch 1; for an epoch of about
5,000 images it is $1.56\ \text{TB} / 9.79\ \text{GB} \approx 159$, where the ANN epoch is measured and the SNN epoch is an extrapolation **[derived,
estimate]**. In the default round convention the SNN image needs 5,655 rounds against 782 for an ANN step of one sample, 7.2 times as many; the
SNN has no big-batch measurement, so rounds cannot be compared in that column **[derived]**. For the conclusion to flip, an optimisation of
the SNN would have to remove 69 % of its bytes to match the ANN at batch 1, or 99.4 % to match it at batch 64, without the same optimisation also helping
the ANN **[derived]**.

**Why: the cost structure, as far as it is measured.**

1. *Obliviousness removes the plaintext saving, and the ANN has none to lose.* A program that hides which neuron spiked must do the same work for
   every input. The plaintext ANN does the same dense work for every input too, so obliviousness costs it nothing. The SNN's advantage in plaintext is
   exactly the data-dependent part.
2. *Dense products are not where the bytes go.* A secret-times-secret matrix product costs one reshare per output (24 bytes), a truncation about
   1,176 bytes and a comparison about 2,136 bytes (T19b) **[derived]**. Both programs are therefore dominated by truncations and comparisons, not by the
   multiplications whose count separates the plaintext models (1,960,000 additions against 79,400 multiplications). In the ANN step 74.3 % of the bytes are the
   79,510 truncations of the weight update, and about 87 % of the bytes are truncations by the unit-cost estimate **[measured, derived]**.
3. *The secret winner makes the update machinery run everywhere.* In plaintext, STDP updates one column in each of about 8.0 winning steps per training
   image on average (about 4.0 spikes per test image with the trained layer). The secure program does the clamp, the STDP change, the write-back of the
   winner's column, the input trace and the winner-take-all in all 25 steps, and the write-back touches all 100 columns. These five parts cost 8.50 MB per
   step, 212.6 MB per image (68 % of the image); the rescaling adds 96.3 MB (31 %) **[derived from T11]**. The rescaling is a feature of the learning rule
   (weights are re-normalised after every image) rather than of the winner's secrecy.
4. *The SNN cannot amortise its update over a batch.* The ANN pays its 93.5 MB weight update once per step, so the cost per sample falls from 96.1 MB (batch 1)
   to 1.96 MB (batch 64) to 1.22 MB (batch 128) **[measured]**. STDP, as implemented, updates the weights after every image and the next image starts from
   them, so the chain is sequential by construction and its per-image cost is flat in $N$ (T12). A mini-batch STDP would be a different learning rule, which
   this thesis does not study **[open question]**.
5. *Time steps.* The SNN runs 25 time steps per image where the ANN runs one pass. The per-step parts of item 3 therefore appear 25 times. Reducing $T$ is an
   algorithmic change with an accuracy cost that was not studied.

**What the measurements do not show.**

- They do not show that spiking networks are inherently more expensive under MPC. They show it for this learning rule, this layer, this protocol and these implementations,
  none of which was optimised for cost beyond the choices in T11b and T13d.
- They do not include the cost of computing the features that the readout needs (a secure forward pass of the trained layer; Phase 6 measures a different layer variant).
  A derived upper estimate from the per-step rows is 19.6 MB per image, about 6 % of the image **[derived; the combined program was not run]**.
- They do not include a securely trained SNN's accuracy. The chain's model was never given to the readout, so the claim "the secure SNN reaches the plaintext accuracy"
  is untested; what is shown is that the winners agree with the plaintext chain in 2,500 steps and the weight error is small.
- The ANN's secure cost is measured with SGD and squared error, which is not the plaintext ANN's recipe (Adam and cross-entropy); both recipes' accuracies are reported.

**The leakage-accepting alternative.** If the spike pattern were released, the secure program could use the sparsity. This thesis does not implement such a variant;
if time permits, its cost can be measured as a lower bound, clearly labelled as a variant that leaks. Otherwise it is named as future work **[open question]**.

## Reading the measured cost structure

These observations are about these implementations, not general laws.

- **Plaintext estimates mislead.** The Phase 5 estimates of the secure forward pass were wrong in at least one place: the leak multiplication by a public constant was estimated
  as free and costs as much as the matrix product, because each fixed-point product needs a truncation **[measured]**. Every cost in the thesis is measured, and estimates are labelled.
- **Choice of representation matters more than the algorithm.** Treating spikes as integers and weights as raw fixed-point integers changed the cost of the synaptic current by a
  factor of 50 (2.4 KB against 120 KB per time step), and clamping only the winner's column changed the clamp by a factor of about 100 (3.4 MB against 339 MB per step)
  **[derived]**. The same pattern appears elsewhere: folding $\text{lr}/B$ into the single truncation of the ANN's update (one truncation per weight, not two); making the
  readout's learning-rate constant an integer over $2^{24}$; truncating the 500 errors instead of the 1,010 weight changes (`fold`, half the bytes of a readout step);
  and the choice of the error function, whose cost differs by a factor of 12 in bytes per epoch between squared error and exact softmax at the same accuracy within the
  noise (T13b). Conclusions about SNN against ANN are sensitive to how carefully each side is written, which is a threat to fairness (below).
- **A secret winner touches everything** (item 3 above). The write-back, the gather and the clamp exist only because the winner has to stay secret.
- **Rescaling is the biggest single item of an STDP image** (2,362 of 5,655 rounds and 96.3 of 312.5 MB). It is a design choice of the learning rule. If its 78,400 products each
  cost one truncation at the unit cost of T19b ($78{,}400 \times 1{,}176$ bytes $= 92.2$ MB), the truncations would be nearly all of it and the 100 divisions a small part
  **[hypothesis: not separated by an experiment]**. Whether it can be made cheaper, for example by rescaling less often or by another normalisation, is an algorithmic question
  whose effect on accuracy would have to be measured **[open question]**.
- **Truncation is a trade-off between speed and secrecy, and the numbers are consistent across programs.** The exact variant costs 1.91 times the data and 2.58 times the rounds
  for the SNN image and the chain, 2.48 times the bytes and 1.04 times the rounds for the ANN step, and 2.70 times the bytes for a readout step. The cheaper default is warned to
  leak some information (Chapter 2); `use_trunc_pr` is cheaper again (23 times fewer bytes in a readout step) and also probabilistic, so it does not resolve the question. Which variant
  is acceptable depends on the threat model and needs the supervisor **[open question]**. The thesis reports both and does not decide.
- **The leakage-relevant fact about cost is cheap to state and hard to prove.** Totals of rounds and bytes did not depend on the input in every test. Per-round message sizes and
  timing were not recorded, so this is a statement about totals.
- **Rounds are not online depth.** The ANN step is 948 rounds by default and 28 with `-b 1000000`; the epoch is 73,854 and 2,132 **[measured]**. A network latency model must use
  a stated convention, and the SNN rounds (default only) cannot yet be compared with the ANN's big-batch rounds.

## Limits

- **One layer, one protocol.** The hidden layer has 100 neurons and one layer of STDP; the secure results are for replicated sharing, three parties, semi-honest, 64-bit ring. A different
  protocol (malicious security, four parties, a different ring or a field) may change the cost structure.
- **A chain of at most 100 images; no full secure epoch of the SNN, no securely trained SNN accuracy.** The cost of an epoch is an **[estimate]** (1.56 TB for 5,000 images, assuming linear
  scaling, measured for $N \le 100$). The secure ANN was trained for one epoch only (9.79 GB, 88.91 % test accuracy); its 20-epoch accuracy comes from an emulation validated against that
  one epoch.
- **Parts are not connected.** The readout is trained on shares from cached counts of a plaintext-trained layer; the hidden layer, the readout and the evaluation do not run as one secure
  pipeline.
- **Local execution.** All three parties run on one machine, with other jobs running at times. Rounds and bytes are meaningful, wall-clock time is not, and no network effect has been measured.
- **Small scale.** 784 inputs, 100 hidden neurons, 5,000 training images, MNIST only. Conclusions about larger networks are not supported.
- **Fixed-point range.** Values must stay below $2^{15}$ in magnitude. The secure programs do not check this inside MPC; the runners check the inputs and initial weights. A range violation
  gives a wrong result silently.
- **Plaintext side.** Hyperparameters are not tuned (a 12-run screening found no setting worth adopting), the SNN is trained for one epoch, and the seed spread (80.22 to 83.40 %) is
  larger than most one-seed differences.
- **Energy** is not measured, and nothing about energy is claimed.

## Threats to validity

**Internal validity (are the measurements correct?)**

- *Five plaintext seeds, one run per secure experiment.* The plaintext results use seeds 0 to 4 (SNN $81.36 \pm 1.24$ %; the range is the safer summary). The secure experiments use one data
  set and one start state each: the chain uses the first $N$ training images from an untrained layer, the readout one STDP layer (probably the seed-1 layer, the best of the five seeds, a
  hypothesis), the secure ANN cost one shape and one initialisation (three seeds for its accuracy study).
- *Correctness of the secure programs.* Validation is against plaintext replays on a small number of inputs: three images for Phase 7 (0 differing winners in 75 steps), up to 100 images for the
  chain (0 in 2,500 steps), 128 samples for the ANN, one feature set for the readout. A rare divergence could have been missed. Repeated validation runs of the same input differ in the
  *maximum* error by up to a factor of three (the truncation is random), so single maxima are not quoted without the repeat.
- *Representation error of public constants.* The learning rate 0.02 is stored as 0.0200043 in 16 fractional bits, which makes every STDP update about 0.02 % too large. About 80 % of
  the largest weight error at $N = 100$ is this constant, not computation noise; a validation against a plaintext run with exactly 0.02 therefore overstates the secure arithmetic's error
  **[measured]**. The remaining error (mean $2.3 \cdot 10^{-5}$) is noise of the truncation and the division.
- *Winner flips are likely on a full epoch.* The smallest decision gap over 2,500 steps is $4.3 \cdot 10^{-4}$, and an estimate puts about 3 of 2,500 steps at risk with the final weight error; 0 flipped. At 125,000
  steps a flip is likely **[estimate]**, so equality of the weights with the plaintext run is not a valid criterion for a full epoch, and accuracy downstream is, which was not measured.
- *The ANN loss differs from the plaintext baseline.* The secure ANN trains with SGD and squared error, which reaches 94.88 % in the emulation; the repository's Adam recipe reaches 93.11 % over five seeds
  (92.98 % over three seeds in the secure-ANN report; the two disagree by 0.32 and 0.21 points for seeds 1 and 2, unexplained). The secure ANN is therefore not a secure copy of the plaintext
  ANN baseline, and "the plaintext ANN" of any comparison must be named.
- *Only one epoch of the secure ANN was trained on shares.* The 20-epoch figure is the emulation of the secure program; it agrees with the secure run within 0.1 points after one epoch.
- *Isolated operations and rounds.* Per-operation costs are measured on one step with fixed inputs; the bytes of the parts add up to the whole within 0.2 % (ANN) and 1.7 % (SNN image), the rounds do not
  (6,012 against 5,655). The per-operation rows of the SNN image come from the dashboard's last record, not from a dated experiment output.
- *Cost runs open an aggregate.* The SNN and readout cost runs release one data-dependent number (the count of winning steps; the sum of the weights), and the cost of that opening is subtracted
  but the value is released.
- *Rounds convention.* The printed rounds include preprocessing batches. The SNN rounds are default-batch only, the ANN and readout rounds are given in both conventions, and neither is a latency.
  Bytes are the figure that carries the conclusions.

**Construct validity (does "cost" mean what the question needs?)**

- Cost is rounds and bytes summed over three parties. Local computation is not included, and the time on one machine is not a network time. A modelled time must be labelled and is still TODO.
- A *per-image* cost compares unlike units: an STDP image trains the hidden layer without labels; an ANN sample trains the whole network with labels; their accuracies differ (81.36 % against 93.11 %
  or 94.88 %). "Cost per unit of accuracy" is not defined in this thesis, and reaching a common accuracy target is not possible with the SNN as built.
- The SNN number excludes the readout's features (above); the batch size of the ANN (1 or 64) changes its per-sample cost by a factor of 49.
- Energy is not measured.

**External validity (do the findings carry over?)**

- MNIST, a 100-neuron layer, one protocol. That the cost does not depend on the input holds by construction for an oblivious program and will carry over to other data; the *size* of the cost need not.
- Secure ANN training can be organised in several ways (batch size, loss approximation, optimiser, truncation width). Each changes its cost, as T7b, T7d and T13b show.

**Conclusion validity (is the comparison fair?)**

- Both models run under the same ring, fixed point, protocol, truncation setting and roles, measured with the same method (cost = mode minus base). The batch size, loss approximation and optimiser were chosen
  for the ANN and the readout before or independently of the SNN's cost, and the choices are documented. Whether the ANN is implemented as carefully as the SNN is a risk in either direction: the SNN has
  two measured design choices (T11b), the ANN has the one-truncation update and the squared error, and `use_trunc_pr` and `fold` were measured for the readout only.
- The SNN is compared per image at batch 1 and the ANN per sample at two batch sizes; the headline ratio depends on this choice (3.25 against 159).
- Equal accuracy is not reached; a fair statement gives cost and accuracy.

**Security claims**

- The MPC setting is a candidate pending supervisor approval. Nothing in the thesis claims more than semi-honest security against one corrupted party out of three, and only for the values the programs do not
  open. Collusion of two parties, a malicious party, side channels, network metadata and the leakage of probabilistic truncation are outside the claim or open (T17).

## What can and cannot be claimed

*Can be claimed* (each is backed by a measurement or a source in Chapter 5; adapted from `docs/threat-model.md`, section 6):

- Under the semi-honest, honest-majority, three-party model of `replicated-ring-party.x`, the programs compute the plaintext computation on secret shares and agree with it on the inputs tried: the LIF layer (0 of
  2,500 spike differences), one STDP image (0 of 25 winner differences on three images), a chain of up to 100 images (0 of 2,500), the secure ANN's SGD steps (128 of 128 predictions equal) and the readout
  (accuracy equal to the emulation).
- The totals of rounds and bytes of these programs were identical for inputs with different numbers of spikes, winning steps and pixels.
- Plaintext-style sparsity (event-driven updates, update-only-the-winner) cannot be reproduced without revealing which inputs were silent or who won, and the oblivious versions cost the fixed amounts measured.
- On the evidence so far, per training image the secure SNN (hidden layer only) costs 3.25 times (batch 1) to 159 times (batch 64) the bytes of the secure ANN of the same hidden size, with the caveats above.
- Every number uses MP-SPDZ's default probabilistic truncation unless a table says otherwise; the compiler warns that it leaks some information; the exact alternative costs 1.9 to 2.7 times the data in the programs measured.

*Cannot be claimed:*

- That the system is "secure", "private" or "privacy-preserving" without the qualifiers above; that it resists malicious parties, collusion of two parties, side channels or traffic analysis; that nothing is leaked.
- That spikes or winners are secret without the exceptions: validation runs open them, cost runs open aggregates, `infer` opens predictions, and the truncation question is open.
- That the cost is independent of the model or of all inputs (only spikes, pixels, a few images; totals only).
- That the results transfer to a network (one machine), to larger models, or to other protocols.
- That a secure SNN was *trained end to end*: no chain model was ever evaluated, the readout and the hidden layer are not connected, and the largest measured chain is 100 images.
- That the SNN is more expensive than the ANN *in general*, or that an optimised SNN could not be cheaper; or anything about energy.

| Avoid | Use instead |
|---|---|
| "The SNN is sparse, so secure training is cheaper." | "Sparsity does not carry over: the oblivious program does the same work for every input; measured: identical bytes for inputs with different spike and winner counts." |
| "The SNN is more expensive than the ANN under MPC." | "In this implementation, per image, the secure SNN hidden layer costs 3.25 to 159 times the bytes of the secure ANN, depending on the ANN's batch size; neither was optimised for cost." |
| "The computation leaks nothing." | "Totals of rounds and bytes were input-independent in our tests; per-message patterns, timing and the truncation behaviour were not analysed." |
| "Secure training of an SNN." | "A chain of up to 100 STDP images on shares, validated against plaintext, and a readout trained on shares from cached counts; not yet one pipeline, with no securely trained accuracy." |
| "Secure against attackers." | "Passive security against one corrupted party of three, assuming the protocol is followed." |
| "The truncation is fine." | "Probabilistic truncation is MP-SPDZ's default and is flagged by MP-SPDZ as leaking some information; whether it is within the threat model is for the supervisor to decide." |

## What a negative result would mean

The topic states that a negative result is valid. The possible outcomes, and how each would be reported:

1. **The secure SNN costs as much as, or more than, the secure ANN at comparable accuracy, once the spike pattern is protected.** This shows that, for this protocol, sparsity is not a source of savings under MPC when
   the data-dependent control flow has to be hidden. It would be reported as such, with the cost breakdown (T11, T7) and, if measured, the cost of a leakage-accepting variant. It is not a failure of the project.
2. **The secure SNN is cheaper, but only after a change that leaks or that costs accuracy.** Reported with the leakage or the accuracy loss stated next to the saving.
3. **The secure SNN is cheaper with no extra leakage and with comparable accuracy.** Reported with the caveats above and with care about whether the ANN side had the same effort.
4. **The comparison is inconclusive** (for example because the optimisation changes the ranking, or a fair configuration cannot be fixed). Reported as inconclusive, with what would be needed.

**Where the evidence stands.** The measurements point to outcome 1 *for the implementations measured*, and by a margin (3.25 to 159 times in bytes) that the unoptimised state of both sides does not obviously explain
away, since the ANN's biggest item, the weight update, was not optimised either. It is **not established**: the optimisation results (T16) and the final comparison (T14) are missing, accuracy is not comparable
(81.36 % against 93.11 %), and the SNN figure excludes the readout's features. The sentence the thesis can write today is the one in the table above; the final answer to the research question stays **[TODO]** until
T14 and T16 exist.
