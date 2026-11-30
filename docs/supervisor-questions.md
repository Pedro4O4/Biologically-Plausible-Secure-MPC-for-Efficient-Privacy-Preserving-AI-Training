# Decisions that need the supervisor

Status: draft for the supervisor meeting. Numbers are the ones measured in this repository (README, Phases 5-7; one machine, all three parties local; "bytes" = all three
parties summed; one STDP image = 25 timesteps, 784 inputs, 100 neurons). Recommendations are ours, not facts. Context: `docs/threat-model.md`, `docs/methodology.md`, `docs/PLAN.md`.

Until answered, the working assumption is: MP-SPDZ, `replicated-ring-party.x`, 3 parties, honest majority, semi-honest, 64-bit ring, 16 fractional bits. It is a candidate, not a claim.

---

## 1. Protocol and number of parties

| Option | What it is | Cost / risk |
|---|---|---|
| **A. Keep `replicated-ring-party.x` (3 parties, semi-honest)** | What every number so far uses. | Measured: one STDP image 5,655 rounds, 312.5 MB; hidden-layer forward pass 314 rounds, 11.3 MB. Weakest security model of the options. |
| B. A malicious-secure 3-party ring protocol (`malicious-rep-ring-party.x`, `ps-rep-ring-party.x`, `sy-rep-ring-party.x`, `brain-party.x`) | Detects deviating parties. | **Not measured.** MP-SPDZ says weaker security generally allows more efficient protocols, so expect more cost [hypothesis]. Programs would need recompiling and re-validating. |
| C. Two parties, dishonest majority (e.g. `semi2k-party.x`) | Different trust assumption. | Not measured; different cost structure (OT-based) [hypothesis]; would change every comparison. |

**Recommendation:** A for all headline results; one Stage-3 microbenchmark (threshold + winner-take-all) under one option-B protocol as the "additional MPC protocol" extension if time allows.
**Needs from you:** approval of A as the main protocol, and whether B is wanted as an extension.

## 2. Adversary model and who the three parties are

Decision: state the adversary as "semi-honest, at most one of three parties corrupted", and fix the story of the parties. Today P0 = data owner, P1 = model owner, P2 = helper; any two parties together see everything.

- Option A: keep this story and say so (cheapest, honest).
- Option B: three independent servers, the data owner and model owner secret-share their inputs to them (requires a client role; MP-SPDZ supports clients, but we have not built it).
- Risk of A: reviewers may ask why two of the three parties are the data owners. Risk of B: extra engineering, no new cost numbers for the core computation.

**Recommendation:** A, with the collusion limits written out as in `docs/threat-model.md` section 3.2.
**Needs from you:** is "data owner and model owner are two of the three parties" acceptable, and must the thesis discuss a malicious adversary as future work only.

## 3. Truncation: the open security question

MP-SPDZ's compiler warns that its **default probabilistic truncation "leaks some information"** (ePrint 2024/1127) and offers `sfix.round_nearest = True`. All our numbers use the default. We have not read or analysed the paper's result for our setting.

| Option | Cost for one STDP image | Per epoch of 5,000 images |
|---|---|---|
| Default (probabilistic) | 5,655 rounds, 312.5 MB | about 1.6 TB |
| `round_nearest` (exact) | 14,562 rounds, 596 MB (**1.9x data, 2.6x rounds**) | about 3.0 TB |

Caution for Stage 5: MP-SPDZ's other cheap truncation, `program.use_trunc_pr = True` (our first optimisation candidate), is also probabilistic and, in the compiler code we read, does not print the warning. It must not be presented as a way around the leakage question.

**Recommendation:** report both for every headline number and say which one each number uses, until the supervisor decides whether the leakage is inside the threat model. Treat the exact variant as the safer default for any statement about secrecy.
**Needs from you:** is the leakage relevant for the thesis threat model, and which variant is "the" configuration.

## 4. Reveal policy

Three separate questions.

**4a. Validation runs.** They open every spike, membrane value, winner and the whole weight matrix to compare with plaintext. Data = the public MNIST test set.
Keep as is (cheap, essential for correctness), always labelled "validation only", never counted in a cost figure. **Needs from you:** agree.

**4b. Cost runs.** They still open one data-dependent aggregate (number of winning steps in Phase 7, total spike count in Phase 6; a sum in each micro-benchmark).
Option: open a constant instead. Cost: tiny code change, same bytes. **Recommendation:** do it, so no cost run releases anything input-dependent. **Needs from you:** nothing, unless you object.

**4c. The final trained model.**

| Option | Effect | Cost |
|---|---|---|
| Open it to the model owner (or to all) and evaluate accuracy in plaintext | The model becomes a released output; simplest, what a training service would do | none beyond the opening |
| Keep it secret-shared and evaluate **securely** | Strongest | Hidden-layer forward pass alone is 11.3 MB per image: **about 113 GB for the 10,000 test images**, plus a readout not yet measured |
| Evaluate securely on a small test subset only | Compromise | e.g. 100 images about 1.1 GB for the hidden layer |

**Recommendation:** open the model to the model owner for the accuracy evaluation, state it as a release, and measure the secure inference cost on a small subset.
**Needs from you:** which of these is acceptable for the "accuracy of the securely trained model".

## 5. Where the rate encoding happens

| Option | Effect | Cost |
|---|---|---|
| **A. Data owner encodes locally in plaintext (current)** | Encoding is outside MPC and outside every cost figure | 0 MPC cost; assumes the data owner may see its own image (it does) |
| B. Encode under MPC | Needed only if the pixels are not held by a single owner | 19,600 secret comparisons per image plus secret random numbers. **Estimate, not measured:** about 42 MB per image if each comparison costs like the Phase 6 threshold test (about +13% on 312.5 MB); random numbers unmeasured |

**Recommendation:** A as the main design, B reported as an estimate (or one microbenchmark).
**Needs from you:** is a locally encoded input an acceptable model of "private input samples".

## 6. Fairness constraints for ANN versus SNN

The methodology asks for equal dataset split, model scale, protocol, threat model, fixed-point precision and environment. Proposed concrete constraints:
64-bit ring, 16 fractional bits (`sfix` k = 31) for both; same split (5,000 train / 1,000 validation / full 10,000 test); same hidden width (100); same truncation variant (question 3);
same party roles and reveal policy; cost = rounds and all-party bytes, per image, per epoch and to reach a target accuracy; the SNN's cost **includes** the readout's training (required by the methodology).

Open choices:

- **Equal epochs or equal accuracy?** The SNN uses one STDP epoch plus a readout; the ANN used 20 epochs. Plaintext accuracy so far: ANN about 92.5-93.0%, SNN about 80.9-83.4% (two different seeds; single runs; not yet averaged).
  **Recommendation:** report both per-epoch cost and cost to a common accuracy target, and say when a target is not reached.
- **Softmax and cross-entropy** are expensive under MPC. If an approximation is used for the ANN it must be of the same kind as the one used for the SNN readout. **Needs from you:** is an approximated loss acceptable, and how much accuracy loss is tolerated.

## 7. Scope of secure training experiments

One secure STDP image costs about 312.5 MB (all parties). So: 20 images about 6.3 GB, 100 images about 31 GB, **5,000 images about 1.6 TB**. A full secure epoch is not realistic at this cost (Stage 5 optimisation is meant to reduce it; the largest items are rescaling 96 MB, weight write-back 94 MB, clamp 85 MB, input trace 23 MB).

| Option | Effect | Risk |
|---|---|---|
| A. Secure training on a **subset** (tens to a few hundred images), extrapolate cost to a full epoch, label the extrapolation | Feasible now | The securely trained model will be weak; accuracy comparisons must be made on the same subset in plaintext |
| B. Optimise first, then run longer | Better numbers | Time; no guarantee the cost drops enough |

**Recommendation:** A now, B in parallel; always show measured cost per image next to any extrapolation.
**Needs from you:** is a subset-plus-extrapolation design acceptable as the "end-to-end prototype".

## 8. Optional extensions (methodology lists them as optional)

N-MNIST, Fashion-MNIST, a surrogate-gradient SNN reference, an additional MPC protocol, a stronger adversary model, energy.

| Extension | Cost to us | Value |
|---|---|---|
| Additional protocol (question 1, option B) | low once the harness exists: one microbenchmark per protocol | directly answers "does the conclusion depend on the protocol" |
| Fashion-MNIST | plaintext rerun; secure side reuses the code if shapes are equal [hypothesis] | shows the result is not MNIST-specific |
| Surrogate-gradient SNN (plaintext reference) | medium | context only; methodology says it must not replace STDP |
| N-MNIST | needs the dataset and a different input pipeline | low priority |
| Stronger adversary | high (question 1, option B for everything) | only as discussion |
| Energy | no measurement setup | skip; the methodology forbids invented energy results |

**Recommendation:** additional protocol first, Fashion-MNIST second, the rest only if time remains.
**Needs from you:** which of these you expect.

## 9. Thesis format, time reporting, repository

- Language, template (LaTeX or Word), page limit, citation style, and whether code and the dashboard count as deliverables.
- **Time.** All parties ran on one machine, so wall-clock time is not a network time. Plan: report rounds and bytes as the measured results and derive time as an explicitly labelled analytical model
  (rounds x round-trip time + bytes / bandwidth + measured local compute). Real network emulation (`tc netem`) needs `sudo` on the machine; we have not used it. **Needs from you:** is a labelled model acceptable.
- Repository: public GitHub repository, no license chosen yet. Ask whether the university restricts thesis code, and which license (if any).

## 10. Results of Stage 5 that need a decision (added after worker F, 2026-11-30)

Source: [docs/reports/optimisation.md](reports/optimisation.md). All numbers measured on real images, bytes summed over the three parties.

- **The exact optimisations** (the learning rule is unchanged): the best combination (`tl+ck+wp+nt`: trace and learning rate as public constants, 24-bit comparisons in the clamp, one write-back matrix product per image, rescale only the columns that won) costs **129.4 MB per image instead of 312.5 MB (2.41 times less)**, 0 winner mismatches over 2,500 steps. Epoch of 5,000 images: about 0.65 TB instead of about 1.56 TB (estimate).
  It relies on two preconditions the runner checks: every column starts the image summing to `w_norm`, and weights stay below 128/1.05.
- **A rule change that is not free: never rescale the columns (`nn`).** It saves a further 26.6 MB per image and gave **+1.6 points** of plaintext accuracy over 5 seeds (all five paired differences positive), unexplained so far. It changes the learning rule the methodology fixes (trace-based STDP with the normalisation as defined), so it is **not** used in any headline number.
  **Needs from you:** may the thesis report it as a separate, clearly labelled variant ("STDP without the post-image rescaling"), or must the rule stay exactly as defined?
- **The upper clamp cannot be dropped** (47,431 of 31.5 M updates exceed `w_max` in an epoch because the rescaling pushes weights above 1): no saving from removing it.
- **Truncation.** The ranking of the variants is the same under every truncation: default 129.4 MB, round-to-nearest 213.5 MB, `use_trunc_pr` 81.3 MB (per image, best variant). The leakage question of question 3 is unchanged by these optimisations (they open no extra value).
