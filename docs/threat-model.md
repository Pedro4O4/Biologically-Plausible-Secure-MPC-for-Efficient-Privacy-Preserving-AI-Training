# Threat model and leakage inventory

Status: **working draft**. It describes (a) the experimental setting of this repository and (b) the *candidate* protocol
(MP-SPDZ, 3 parties, honest majority, semi-honest). The protocol, number of parties and adversary model are **not** final: they need
supervisor approval (see `docs/supervisor-questions.md`). Nothing here is a security claim about a finished system.

Markers used in every statement that is not obvious:

- **[M]** measured in this repository (source named).
- **[R]** fact from the repository code or from the MP-SPDZ sources/documentation inside `MP-SPDZ/` (source named).
- **[H]** hypothesis: plausible, **not verified**.
- **[O]** open question or decision.

Sources read for this document: `docs/methodology.md`, `docs/PLAN.md`, `README.md`, `mpc/*.mpc`, `src/mpc_sim.py`,
`src/mpc_lif.py`, `src/mpc_stdp.py`, `src/mpc_real.py`, `tests/test_mpc_stdp.py`, and (read-only) `MP-SPDZ/README.md`,
`MP-SPDZ/doc/*.rst`, `MP-SPDZ/Compiler/program.py` (checkout `v0.4.4-23-g87881312`).

---

## 1. Setting and roles

### 1.1 Parties in the secure runs

All secure runs use `replicated-ring-party.x` (script `Scripts/ring.sh`): three computing parties, arithmetic secret sharing modulo 2^64,
fixed point with 16 fractional bits (`sfix.set_precision(16, 31)`). [R: `src/mpc_real.py`, `mpc/secure_*.mpc`, `MP-SPDZ/README.md` honest-majority table]

| Party | Role in our programs | Provides as input | Notes |
|---|---|---|---|
| P0 | **data owner** | the spike trains of the image(s) (T x 784 bits) | Encodes its own pixels into spikes **in plaintext, locally** (rate coding is not under MPC). [R: `src/mpc_stdp.py::write_inputs`, `src/mpc_lif.py::write_inputs`] |
| P1 | **model owner** | the weights W and the adaptive thresholds theta | In the benchmark modes it also provides helper vectors (membrane, trace, one column, one one-hot) taken from the plaintext reference run. |
| P2 | **helper** | nothing (its input file is empty) | Takes full part in every computation. Its role in the security argument is to be a third, non-colluding party. |

**Assumption stated explicitly:** all three parties run MP-SPDZ computing roles, i.e. each of P0, P1, P2 holds shares of every intermediate value.
There is no separate "client" role and no trusted dealer (the `dealer-*` protocols of MP-SPDZ are not used). [R]

### 1.2 What our experimental harness is, and is not

- **Every party is a process on one machine** talking over localhost (`-h localhost`). [R: `src/mpc_real.py` docstring] Rounds and bytes are meaningful;
  wall-clock time and anything about a real network are not. [M: README, "All parties run on one machine"]
- **The Python harness knows everything.** It writes the inputs of P0 and P1 as plaintext text files (`Player-Data/Input-P0-0`, `Input-P1-0`) and computes the plaintext
  reference to compare with. [R: `src/mpc_stdp.py::write_inputs`, `plain_image`] Experiment artefacts (`results/mpc/*.json`) contain plaintext spikes, weights and membranes.
  The runs therefore demonstrate **correctness and cost**, not that a deployment would keep anything secret.
- **Data used so far is the public MNIST test set**, so opening values in validation runs harms nobody here. [R: `src/app_server.py::_encode`, images from the test split]
- The parties talk over TLS even on localhost: the runs fail without `Player-Data/P*.pem` ("Cannot access Player-Data/P0.pem. Have you set up SSL?"). [M: seen when running without
  certificates] The certificates are generated locally by `Scripts/setup-ssl.sh`. MP-SPDZ documents that honest-majority protocols default to encrypted connections. [R: `MP-SPDZ/doc/networking.rst`]
  We did not audit the TLS configuration.
- `src/mpc_sim.py` (Phase 5 teaching simulation) is **one process playing three parties** and is explicitly not a secure implementation. [R: module docstring]

---

## 2. Values: private, public, released

"Private" = secret-shared, no single party can see it. "Public" = known to everyone, including the compiled program. "Released" = opened to the parties (or to one of them) on purpose.
Compile-time arguments (`beta`, thresholds, `lr`, `decay`, `x_target`, `w_max`, `theta_plus`, `w_norm`, `T`, `N`, `H`) are baked into the bytecode, so they are **public**. [R: `mpc/secure_stdp.mpc` header]

### 2.1 Secure inference (implemented for the hidden layer, Phase 6; readout inference not implemented)

| Value | Status | Notes |
|---|---|---|
| image pixels / spike trains | private (P0 knows its own) | rate coding done by P0 before the protocol |
| weights W, readout weights and bias | private (P1 knows its own) | |
| membrane potentials, synaptic currents, hidden spikes, hidden spike counts, scores | private | |
| architecture (784-100-10), T = 25, beta, threshold, ring size, fixed-point format, program text, number of inferences | **public** | threshold is a compile-time constant (50.0) in Phase 6 |
| `full` validation run: every spike, membrane value and current of every step | **released to all** | validation only [R: `mpc/secure_lif.mpc` `full` mode] |
| cost run (`run`): total number of hidden spikes | **released to all** | one aggregate, needed so the compiler keeps the computation [R: `mpc/secure_lif.mpc`] |
| predicted class | [O] undecided: to whom, and scores or only the argmax | not implemented |

### 2.2 Secure STDP training of the hidden layer (implemented for one image, Phase 7)

| Value | Status | Notes |
|---|---|---|
| spike trains | private | as above |
| W, theta (adaptive thresholds) | private | theta is **secret** here (it changes with the winner) |
| membranes, input trace, margins `u - threshold`, the maximum, the winner **one-hot**, "somebody fired", the gathered column, its change, the clamped column, the column sums and rescaling factors | private | no program opens them outside validation |
| shapes, T, hyperparameters (`beta`, `learning.threshold`, `decay`, `lr`, `x_target`, `w_max`, `theta_plus`, `w_norm`, `mu = 1`), the program, the number of images | **public** | |
| `full` validation run: `NWIN`, the winner of every step (T x H one-hot), `THETA`, the full weight matrix | **released to all** | validation only [R: `mpc/secure_stdp.mpc` lines opening `NWIN`, `WIN`, `THETA`, `W`] |
| cost run (`run`): number of timesteps with a winner (`NWIN`) | **released to all** | data-dependent aggregate (0..T) [R: `mpc/secure_stdp.mpc`] |
| micro-benchmark modes: one sum of the operation's result vector | **released to all** | benchmark only |
| final trained model (W, theta) | [O] who receives it, if anyone | policy undecided |
| chain of N images (`mpc/secure_stdp_multi.mpc`, implemented): W and theta between images | private | they stay secret-shared from one image to the next |
| chain `full` validation run: the winner of every step, theta after every image, the final W | **released to all** | validation only [R: `mpc/secure_stdp_multi.mpc` `full` mode] |
| chain cost run (`run`): the number of steps with a winner, summed over all images (`NWIN`) | **released to all** | one data-dependent aggregate (0..N*T) [R: same file] |

### 2.3 Secure readout training (implemented, `mpc/secure_readout.mpc`; report: `docs/reports/secure_readout.md`)

| Value | Status | Notes |
|---|---|---|
| hidden spike counts (integers 0..T, the readout's features) | private (P0 gives them) | in the standalone readout experiments they are read from a cache computed in plaintext; in the end-to-end pipeline they are computed on shares by the secure hidden layer [R: `docs/reports/secure_pipeline.md`] |
| labels (one-hot bits) | private (P0 gives them) | [H] who owns the labels in a deployment is undecided |
| readout weights (100 x 11 with the bias column), scores, the error matrix, gradients | private | the error function is squared error in the chosen variant; softmax, a polynomial softmax, a clipped line and a perceptron rule were also built and measured |
| shapes, batch size, number of steps, learning rate, the error function, the truncation flags (`rn`, `tp`, `fold`) | **public** | compile-time arguments |
| `full` validation run: the final weights | **released to all** | validation only |
| `errcheck`, `predcheck` validation runs: the error matrix of a batch, the predicted class of every sample | **released to all** | validation only |
| cost run (`run`): the sum of all trained weights | **released to all** | one aggregate of the model, needed so the compiler keeps the computation [R: `mpc/secure_readout.mpc` header and `run` mode] |
| benchmark modes (`fwd`, `err`, `grad`, `step`, `predict`, `adamcore`): one sum of the result | **released to all** | benchmark only |
| final readout, predictions | [O] by policy | |

Not secret in this variant: the squared-error error is unbounded, so a too-large learning rate would wrap around silently; the program has no range checks (see the report).

### 2.4 Secure ANN baseline (implemented, `mpc/secure_ann.mpc`; report: `docs/reports/secure_ann.md`)

| Value | Status | Notes |
|---|---|---|
| image pixels, labels (one-hot bits) | private (P0 gives them) | |
| weights and biases (784x100, 100x10), pre-activations, activations, output scores, gradients | private | |
| ReLU sign bits | private | obtained by secret comparisons, as the hidden-neuron threshold test is in the SNN |
| shapes, batch size, learning rate, number of steps, the loss (squared error on the linear outputs), the fixed-point format, `rn` | **public** | compile-time arguments |
| `full` validation run: the logits of every sample, the first batch's pre-activations, the final weights | **released to all** | validation only |
| `infer`: the predicted class of every sample | **released to all** | this is the real output of inference; who should receive it is [O] |
| cost run (`run`) and the benchmark modes: a constant (0) | **released to all** | the cost runs open nothing about the data |
| final model | [O] by policy | |

### 2.5 Harness-only values (not part of any protocol)

Plaintext reference trajectory, input files in `Player-Data/`, `results/mpc/*.json`, dashboard views. All plaintext, all on the experimenter's machine.

---

## 3. Adversary model of the candidate protocol

### 3.1 What `replicated-ring-party.x` is meant to give [R]

- **3 parties, honest majority** (at most one of the three corrupted), **semi-honest / passive** ("even corrupted parties are assumed to follow the protocol", `MP-SPDZ/README.md`).
- The MP-SPDZ table lists `replicated-ring-party.x` as `Malicious = N`, 3 parties, domain mod 2^k. [R: `MP-SPDZ/README.md`, honest-majority table]
- MP-SPDZ states that the replicated sharing it uses is the optimised approach of Araki et al. (ePrint 2016/768, as cited in `MP-SPDZ/README.md`).
- Confidentiality target: a single corrupted party that follows the protocol learns nothing about the other parties' inputs beyond the released outputs.
  The dashboard's Phase 5 (`src/mpc_sim.py`) shows the sharing structure with real numbers: each party holds two of three pieces.

### 3.2 What it does **not** give

| Not covered | Why / consequence |
|---|---|
| **Malicious security** | A party that deviates from the protocol is not detected. It could change a weight update or an output silently. MP-SPDZ offers malicious-secure 3-party ring protocols (`malicious-rep-ring-party.x`, `ps-rep-ring-party.x`, `sy-rep-ring-party.x`, `brain-party.x`) but they are **not used and not measured** here. MP-SPDZ says lower security requirements generally allow more efficient protocols; the size of the gap for our workload is unknown [H]. |
| **Collusion of two parties** | Any two of the three parties together hold all pieces and can reconstruct every value. In our role assignment P0 and P1 are the two input owners, so the data owner and the model owner colluding learn everything. The protection is between each owner and the *other two* parties individually, and relies on P2 not colluding with either. |
| **Input validation** | Nothing checks that P1's weights or P0's spikes are well formed or in range. |
| **Side channels** | MP-SPDZ's documentation makes no constant-time claim (none found when searching the docs) [R]. Timing, memory-access and cache behaviour were not analysed. Wall-clock times were recorded on one machine only. |
| **Network metadata** | TLS protects message contents between parties, not who talks to whom, when, the number of rounds, per-round message sizes or total volume. We only know totals (section 4, L2). |
| **Output privacy** | MPC protects the computation, not what is learned from what is released. A released model or prediction can still leak training data through inference attacks; no differential privacy or similar is used. |
| **Availability / correctness under range violations** | Fixed point needs values inside the range (our plaintext harness checks `< 2^15`, `LIMIT`); a secure run has no such check and a value outside the range gives wrong results silently. MP-SPDZ's probabilistic truncation additionally requires the value to lie in a negligibly small range of the domain, otherwise the result is wrong with non-negligible probability. [R: `src/mpc_stdp.py` `LIMIT`; `MP-SPDZ/doc/runtime-options.rst`, option `-E`] |
| **Randomness quality, implementation bugs** | MP-SPDZ's PRNG and protocol implementations were not audited. |

---

## 4. Leakage inventory

| ID | Item | Who learns what | Evidence | Status |
|---|---|---|---|---|
| L1 | **Fixed T and public shapes** | Everyone sees T = 25, 784 inputs, 100 neurons, 10 classes, the hyperparameters, the code, the number of images processed. | Loop bounds are `@for_range(T/N/H)` over compile-time values; arguments in the bytecode. [R: `mpc/secure_*.mpc`] | by design; must be listed as public |
| L2 | **Rounds and bytes do not depend on the input** | An observer of totals learns nothing about the input beyond public parameters. | Phase 7: images 0, 1, 2 (3, 4 and 2 winning steps) all cost **5,655 rounds and 312,480,032 bytes** [M: README, Phase 7]. Phase 6: images 0 and 3 (167 and 546 hidden spikes) both cost **314 rounds and the same number of bytes (11.3 MB)** [M: README, Phase 6]. `tests/test_mpc_stdp.py::test_cost_does_not_depend_on_the_input`: all-zero, all-one and random spikes give identical rounds and bytes although the number of winning steps differs [M: unit test, tiny network T=8, N=16, H=6]. | **Supported for totals only.** Per-round message sizes and timing were not recorded [H: also constant, because the program is oblivious]. Only the spikes varied; independence from different weights or thetas was not tested [H]. |
| L3 | **What a network observer of message sizes learns** | With L2 holding per round as well: the start and end of a run, the program (hence T, shapes), the number of images. Nothing data-dependent. | follows from L1 + L2 | [H] until per-round sizes are checked; **TLS metadata (timing, volume) is not hidden** |
| L4 | **Validation-run reveals** | `full` modes open to all parties: every hidden spike, every membrane value and current of all T steps (Phase 6), and `NWIN`, the winner of every step, all of theta and **the whole weight matrix** (Phase 7). | `mpc/secure_lif.mpc`, `mpc/secure_stdp.mpc` (`print_*` with `.reveal()`). | validation only; allowed because the data is the public MNIST test set; must never appear in a result presented as "secure training" |
| L5 | **Cost runs open an aggregate** | `run` modes open the total number of winning steps (`NWIN`, Phase 7) or the total spike count (Phase 6); each micro-benchmark opens one sum of its result. | same files. | The README says the cost runs "do not" open the final weights and winners, which is true; but they do open **one data-dependent number**. Negligible for the cost figure (one opened value, like the single value the `base` run opens), but it is a release. [O] replace it by a constant in cost runs |
| L6 | **Number of winning steps and spike counts, when opened** | Hidden spike totals differ strongly between images on the same layer (167 vs 546 for images 0 and 3) [M: README, Phase 6], so a released count is a function of the image. How much it reveals (e.g. about stroke length) was **not measured**. | | [H] it correlates with image content; [O] whether any deployment may release it |
| L7 | **Probabilistic truncation "leaks some information"** | MP-SPDZ's compiler prints: *"Probabilistic truncation leaks some information, see https://eprint.iacr.org/2024/1127 for discussion. Use 'sfix.round_nearest = True' to deactivate this for fixed-point operations."* [R: `MP-SPDZ/Compiler/program.py`, `trunc_pr_warning`] | Every secure number in this repository (Phases 6-7) uses the default. Trade-off [M: README, Phase 7]: with `round_nearest` the whole Phase 7 image costs 14,562 rounds and 596 MB instead of 5,655 rounds and 312.5 MB (**1.9x the data, 2.6x the rounds**). Probabilistic truncation also makes results not bit-reproducible: two runs on the same image gave maximum membrane errors 0.002651 and 0.002636 [M, observed during development, not archived]. | **OPEN [O].** We have **not analysed** what the leakage is, how large it is, or whether it matters for the threat model. We cannot state it as harmless or harmful. |
| L8 | **Reveal of the final model** | Whoever receives the trained W and theta learns the model. | No policy implemented; validation opens W (L4). | [O] model owner only, everyone, or nobody (model stays shared) |
| L9 | **Rate encoding done locally by the data owner** | Nothing leaks, because P0 only feeds its own data into the protocol. The encoder is **outside** the secure computation, so it is also outside the cost figures. | `src/encoding.py`, `write_inputs`. | [O] decision. If the pixels were secret-shared among parties, a secure encoder would need T x 784 = 19,600 secret comparisons per image plus secret random numbers. **Estimate, not measured:** if each costs like the Phase 6 threshold comparison (about 2.1 KB, from 214 KB per 100 comparisons) that is about 42 MB per image, about +13% on 312.5 MB; the random-number generation is unmeasured. |
| L10 | **Harness holds plaintext** | The experimenter sees everything; inputs sit in plaintext files. | section 1.2 | by construction; must be stated in the thesis |
| L11 | **Timing and other side channels** | Not analysed. | | [H] data-independent instruction sequence implies data-independent timing at the protocol level; microarchitectural effects not claimed |
| L12 | **Correctness without detection** | A wrong result (range violation, deviating party) is not noticed. | section 3.2 | not a confidentiality leak; limits what "secure" can be claimed |

Notes on L7: in the MP-SPDZ source the warning is printed by the ring and field probabilistic-truncation routines (`TruncPrRing`, `TruncPrField` in `Compiler/floatingpoint.py`). The cheaper
protocol-level truncation switched on by `program.use_trunc_pr = True` (the README's first Stage-5 optimisation candidate) is **also a probabilistic truncation**: the source labels it with
a reference ("DEK20", section 3.2.2) and, in the code we read (`Compiler/non_linear.py::trunc_pr`), that path does **not** print the warning. [R] So enabling it would make the compile warning disappear
**without** having resolved the question. Whether ePrint 2024/1127 also applies to that variant is unknown [H, paper not read]. Any optimisation that changes the truncation must be reported together with this caveat.

Notes on L2: "bytes" are MP-SPDZ's *global data sent*, summed over the three parties, and include whatever preprocessing the protocol does (MP-SPDZ prints "benchmarks are including preprocessing").
Preprocessing and online phases were **not separated** (a required metric in `docs/methodology.md`) [O].

---

## 5. Data-dependent control flow

The programs contain **no** `if_then`, `while_loop`, `do_while`, `break_point` or similar runtime branching, and no secret-dependent loop bound; the only runtime loops are `@for_range` over the
public values T, N, H, `len(res)`. Python-level `if` and `while` appear only over compile-time integers (mode, sizes, levels of the maximum tree and of the prefix computation). [R: grep and reading of `mpc/*.mpc`] No program calls a random-number generator itself. [R: grep]

| Step | Plaintext-style implementation (would leak under MPC) | Our secure program (oblivious) | Evidence |
|---|---|---|---|
| Synaptic current | **Event-driven**: add only the weights of inputs that spiked (about 2,597 input spikes x 100 = 259,740 additions instead of 1,960,000). A secure version that skipped silent inputs would reveal which inputs were silent. [R: README, plaintext operation counts] | Dense product of all T x 784 spikes with all weights; cost fixed: 2.4 KB per timestep. | [M: README, Phase 7] |
| Threshold test | `if u >= thr:` branch per neuron. | Comparison gives a **secret bit**; the bit is used arithmetically (multiplications), never opened. | [R: `mpc/secure_stdp.mpc`] |
| Winner-take-all | `if fired.any(): winner = argmax(...)`. | Maximum by halving, "equals the maximum" comparison, keep the **lowest-index** one (ties as in `argmax`), gate by "somebody fired". Result is a one-hot **secret** vector; a missing winner is the all-zero vector. | [R: `winner_one_hot`, `first_one`] |
| Weight update | Update **only the winner's column** (about 4 neurons per image) and only when somebody spiked. | Gather the winner's column by `W x one-hot`, compute the change, **write back with `change x one-hot` into all 78,400 weights** (a no-op for non-winners). Because the winner must stay secret, every weight is touched every timestep. | [M: README, Phase 7: 3.4 MB per timestep] |
| Clamp to [0, w_max] | Clamp the winner's column. | Clamp the **gathered** column (784 values) obliviously. The naive alternative, clamping every weight, costs 338.8 MB per timestep (100x more), measured but not used. | [M: Phase 7 run] |
| Nobody fired | Nothing happens (early exit / skip). | Same operations run; `one-hot = 0`, so nothing changes. | [M: test with all-zero spikes gives identical rounds and bytes] |
| Reset | `u = 0 if s.any()` | `u - u * any_fired`, a secret-bit multiplication. | [R] |
| Theta update | `theta[j] += theta_plus` | `theta += one-hot * raw(theta_plus)`: secret bit times public **integer**, local. | [M: 0 bytes] |
| Rescaling | `W *= w_norm / W.sum(0).clamp_min(1e-8)` | Division by the secret column sums, no zero guard (the `clamp_min` is not reproduced); a zero column sum would give a wrong result, not a leak. | [R: `normalize`] |

Where the plaintext trainer **is** data-dependent and the secure one is not, that difference is the cost: the README measures that the sparsity of the SNN buys nothing once the winner must stay secret (312.5 MB per image whether 0 or 4 timesteps have a winner).

What was **not** checked: that the compiled bytecode contains no data-dependent instruction pattern beyond what the source suggests (the source argument is by inspection), and whether MP-SPDZ's own comparison, truncation and division routines are data-independent in their message pattern [H].

---

## 6. What the thesis can and cannot claim

### Can claim (each backed by a measurement or a source above)

- "Under the *semi-honest, honest-majority, 3-party* model of `replicated-ring-party.x`, the Phase 6/7 programs compute the plaintext LIF layer and one STDP image on secret shares
  and agree with the plaintext reference on the images tried" (Phase 6: 0/2,500 spike differences on 2 images; Phase 7: 0/25 winner differences on 3 images, largest weight error <= 0.00007).
- "The **total** rounds and bytes of these programs were identical for inputs with different numbers of spikes and winning steps" (L2: three images, three kinds of synthetic input).
- "Plaintext-style sparsity (event-driven updates, update-only-the-winner) cannot be reproduced without revealing which inputs were silent or who won; the oblivious versions cost the fixed amounts measured in the README."
- "Every number uses MP-SPDZ's default probabilistic truncation, which its compiler warns leaks some information; the exact alternative costs 1.9x the data and 2.6x the rounds."

### Cannot claim

- That the system is "secure", "private" or "privacy-preserving" without the qualifiers above; that it resists malicious parties, collusion of two parties, side channels or traffic analysis; that nothing is leaked.
- That "spikes/winners are not leaked" unconditionally: validation runs open them, cost runs open aggregates, and the truncation issue (L7) is unresolved.
- That cost is independent of the **model** or of **all** inputs (only spikes, only a few images, totals only).
- That the results transfer to a network: all parties ran on one machine.
- That training under MPC is done: only single images, from a given state, were run; the cost is about 312.5 MB per image (about 1.6 TB for 5,000 images) [M: README].
- Anything about energy (no measurement setup; `docs/methodology.md` forbids invented energy results).

### Wording to avoid -> use instead

| Avoid | Use |
|---|---|
| "The SNN is sparse, so secure training is cheaper." | "Sparsity does not carry over: the oblivious program does the same work for every input; measured: identical bytes for inputs with different spike and winner counts." |
| "The computation leaks nothing." | "Totals of rounds and bytes were input-independent in our tests; per-message patterns, timing and the truncation behaviour were not analysed." |
| "Secure training of an SNN." | "One secure STDP image on shares, validated against plaintext" (until a chain of images and the readout exist). |
| "Secure against attackers." | "Passive security against one corrupted party of three, assuming the protocol is followed." |
| "Spikes/winners are secret." | "They are secret in the cost runs except for one released aggregate; validation runs open them." |
| "The truncation is fine/safe." | "Probabilistic truncation is MP-SPDZ's default and is flagged by MP-SPDZ as leaking some information; the supervisor must decide whether this is within the threat model." |

---

## 7. Open items

- L5/L8/L9 and the truncation question L7 need a decision: see `docs/supervisor-questions.md`.
- Sections 2.3 and 2.4 must be re-checked against `docs/reports/secure_readout.md` and `docs/reports/secure_ann.md` when those workers report; Section 4 must be re-checked against the chain of images (`docs/reports/secure_chain.md`): the final model never leaves the shares there, and `NWIN`-style aggregates should disappear from cost runs.
- To strengthen L2/L3: record the per-round message sizes of two runs with different inputs and compare them; repeat with different weights and thetas.
- Preprocessing versus online cost is not separated yet.

## References (only items named in the repository or its MP-SPDZ checkout)

- MP-SPDZ, <https://github.com/data61/MP-SPDZ>, checkout `v0.4.4-23-g87881312`. Full paper citation: [verify] (Keller, CCS 2020).
- Araki et al., three-party replicated secret sharing, ePrint 2016/768, as cited by `MP-SPDZ/README.md`.
- ePrint 2024/1127, as named in MP-SPDZ's truncation warning. Title and content **not read** for this document [verify].
- Mohassel and Zhang, ePrint 2017/396 (probabilistic truncation) and Catrina and Saxena (fixed-point arithmetic, FC 2010), as named in `MP-SPDZ/doc/runtime-options.rst` and `troubleshooting.rst`.
