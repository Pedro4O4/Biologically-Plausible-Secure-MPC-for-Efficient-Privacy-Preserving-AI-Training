# Implementation

This chapter describes what has been built and why it was built that way. It covers the plaintext pipeline, the dashboard, the
MPC environment, the secure building blocks, the secure LIF layer, one secure STDP training image, the chain of secure STDP
images, the secure readout, the secure conventional network (ANN), and the method used to measure cost, including the convention
for counting rounds. The last section lists what does **not** exist yet. All file names are relative to the repository root.
Numbers are in Chapter 5; this chapter gives only the numbers that explain a design decision, each with its source.

## Overview

The project is a Python 3.12 code base with PyTorch (CPU) for the plaintext models and MP-SPDZ for the secure computation. The
plaintext pipeline is written explicitly, operation by operation, because each of those operations has to be re-implemented as a
secure operation later. snnTorch appears only in `scripts/snntorch_sanity_check.py`, a small optional cross-check
of a leaky neuron; nothing in the pipeline is built on it.

| Part | Files |
|---|---|
| Configuration (single source of truth) | `configs/experiment_config.yaml`, `src/config_loader.py` |
| Plaintext pipeline | `src/data.py`, `src/encoding.py`, `src/lif_model.py`, `src/stdp.py`, `src/readout.py`, `src/ann_model.py` |
| Secret-sharing simulation and real-MP-SPDZ runner for the building blocks | `src/mpc_sim.py`, `src/mpc_real.py`, `mpc/ops_demo.mpc` |
| Secure LIF layer | `mpc/secure_lif.mpc`, `src/mpc_lif.py` |
| Secure STDP image | `mpc/secure_stdp.mpc`, `src/mpc_stdp.py` |
| Secure STDP on a chain of images | `mpc/secure_stdp_multi.mpc`, `src/mpc_train.py`, `experiments/secure_chain/` |
| Secure readout | `mpc/secure_readout.mpc`, `src/mpc_readout.py`, `experiments/secure_readout/` |
| Secure ANN baseline | `mpc/secure_ann.mpc`, `src/mpc_ann.py`, `experiments/secure_ann/` |
| Plaintext experiments (seeds, sensitivity, fixed point) | `experiments/plaintext/` |
| Reports (every number of Chapter 5 is traced to one) | `docs/reports/plaintext.md`, `secure_ann.md`, `secure_chain.md`, `secure_readout.md` |
| Dashboard | `src/app_server.py`, `src/web/index.html` |
| Tests | `tests/` (101 tests according to the root `README.md`; the ones that need MP-SPDZ are skipped when it is not built) |

## The plaintext pipeline

### Data

`src/data.py` loads MNIST as flat vectors of 784 values in $[0, 1]$. `make_splits` draws, with a seeded permutation of the 60,000
training images, 5,000 training and 1,000 validation images that do not overlap. The test set is the full official 10,000-image test
set. The same split is shared by every model.

### Rate encoding

`rate_encode` (`src/encoding.py`) draws one uniform random number per (time step, pixel) and emits a spike where the number is below
the pixel intensity. The output is a 25 × 784 tensor of zeros and ones. The number of time steps comes from the configuration, never
from the image.

### The LIF layer

`LIFLayer` (`src/lif_model.py`) holds the weight matrix $W$ (784 × 100) and the adaptive thresholds $\theta$ (100). Initial weights are
uniform random values scaled so that each neuron's incoming weights sum to $w_{\text{norm}} = 78.4$, and $\theta$ starts at zero.
One step computes the synaptic current `s_in @ W`, the leak-and-integrate update, the effective threshold `threshold + theta` and the
spikes. With winner-take-all, only the neuron with the largest margin $u - \vartheta$ among those at or above the threshold spikes
(a tie goes to the lowest index), and all membranes are reset to zero when any neuron spikes. Without it, each neuron resets
independently, by subtracting the threshold or by setting the membrane to zero. `run` always executes exactly $T$ steps.

### STDP

`STDPTrainer.train_sample` (`src/stdp.py`) processes one image in this order, for each time step:

1. update the input traces: `trace = decay * trace + s_in`;
2. run one WTA step of the LIF layer with the learning threshold;
3. if a neuron $j$ won: compute `dw = lr * (trace - x_target) * (w_max - W[:, j]) ** mu`, set `W[:, j]` to the clamped result in
   $[0, w_{\max}]$, add $\theta_+$ to $\theta_j$ and reset all membranes to zero.

After the last time step, every column of $W$ is rescaled to sum to $w_{\text{norm}}$ (with a guard `clamp_min(1e-8)` against division
by zero). Only the winner's column is updated in a step; the clamp applies to that column only. The plaintext trainer is the
reference against which the secure program is validated.

### Readout

`LinearReadout` (`src/readout.py`) is a softmax classifier over the 100 hidden spike counts divided by $T$, initialised at zero
(softmax regression is convex) and trained with full-batch Adam [@kingma2015adam]. This is the only component of the SNN pipeline that uses labels.
`classification_metrics` computes accuracy, the confusion matrix, per-class recall and macro precision, recall and F1.

### The ANN baseline

`ANN` (`src/ann_model.py`) is 784 → 100 (ReLU) → 10, trained by Adam [@kingma2015adam] with backpropagation for 20 epochs. The hidden size equals the
SNN's, so that the later comparison is fair. The metrics record the number of parameters and the multiplications and ReLU comparisons
per sample.

### Design decisions of the plaintext pipeline

- **Explicit operations.** No framework hides a step; each one is an operation that the secure version must also perform.
- **One configuration file.** Every script reads `configs/experiment_config.yaml`. Nothing is hard-coded in the model files.
- **Reproducibility.** The split, the weight initialisation and the STDP order are seeded; the encoder is seeded per image. The
  encoding randomness is part of the experiment, so results depend on the seed (Chapter 3).
- **Fixed $T$.** The loop runs exactly $T$ steps, whatever the input.
- **Control.** An untrained hidden layer with the same readout is evaluated in the same way, so that the contribution of STDP can be
  separated from that of the readout.

## The dashboard as a teaching tool

The dashboard (`src/app_server.py` and the static page `src/web/index.html`) is a local web application that runs the *real* project
code, one phase at a time. It uses only the Python standard library and no front-end framework. It is a tool for understanding and
inspection, and it grew with the project. It is not a deliverable security component.

| Tab | Purpose |
|---|---|
| Phase 0, Encoding | inspect an MNIST digit and its spike raster |
| Phase 1, ANN | train the backpropagation baseline and watch accuracy and per-digit recall |
| Phase 2, LIF | watch the hidden layer spike over time; inspect one neuron; preview leak and threshold |
| Phase 3, STDP | train unsupervised and watch the weights of the 100 neurons turn into digit-like features |
| Phase 4, Readout | train the readout; compare ANN, SNN and control; confusion matrix; plaintext operation counts |
| Phase 5, Secret sharing | step through addition, multiplication and comparison under 3-party replicated sharing with real numbers (what each party holds, computes and sends); see what one party can see; run the same operations in real MP-SPDZ and compare rounds and bytes |
| Phase 6, Secure LIF | run the hidden layer on secret shares; plaintext against secure spikes and membrane; cost per operation; the gap to the Phase 5 estimates |
| Phase 7, Secure learning | run one STDP image on secret shares on a copy of the trained layer; plaintext against secure winners and weights; cost of every operation; the measured savings; the truncation trade-off |

Properties that matter for the thesis:

- **Training never starts on its own.** It only starts when a Train button is pressed.
- **The secure phases use the same functions as the tests** (`run_secure_lif`, `run_secure_stdp`), and the dashboard does not change the
  model it is given; the secure STDP image works on a copy of the trained layer.
- **One MPC job at a time.** A lock serialises the MP-SPDZ runs, because every run writes the same input files and uses local ports.
  Independent jobs use a private copy of MP-SPDZ, selected with the environment variable `MPSPDZ_ROOT` (`scripts/spdz_copy.sh` makes
  such a copy).
- **Where the numbers come from.** The dashboard reproduces the `seed: 0` row of the plaintext results (pressing Train in Phases 1, 3
  and 4). The numbers of Chapter 5 do not come from the dashboard: they come from scripts under `experiments/` and from the
  runners `src/mpc_*.py`, which write result files under `results/experiments/<name>/`, and from the reports under `docs/reports/`
  that summarise them. The two exceptions are the per-operation rows of one secure STDP image and the Phase 6 numbers, which come from the
  README and from the dashboard's last saved record (`results/mpc/secure_stdp.json`, read only); they are marked where they occur
  **[open question: re-record them with a script]**.

## The MPC environment

- **Framework.** MP-SPDZ [@keller2020mpspdz] as a git submodule, pinned at commit `878813125a89f7414c2a23ec844a8c184e2784e9` (as reported
  by `git submodule status`).
- **Protocol.** `replicated-ring-party.x`: three parties, replicated sharing over $\mathbb{Z}_{2^{64}}$, semi-honest. The programs are
  compiled with `-R 64`. This is the *candidate* setting of Chapter 3.
- **Fixed point.** `sfix.set_precision(16, 31)`: 16 fractional bits, values below $2^{15}$ in magnitude.
- **Execution.** `Scripts/ring.sh` starts the three parties as processes on `localhost`, with TLS certificates created by
  `Scripts/setup-ssl.sh`. The input files `Player-Data/Input-P<i>-0` hold what party $i$ provides.
- **Roles.** Party 0 is the *data owner* and provides the spike trains. Party 1 is the *model owner* and provides the weights and
  thresholds. Party 2 provides no input and only takes part in the computation. All values are secret-shared among the three
  parties from the moment they are input.
- **Programs live in `mpc/`.** They are compiled from there, so that the submodule stays clean.
- **The `-M` compile flag.** Every secure program of the SNN, the readout and the ANN is compiled with `-M` (`--preserve-mem-order`;
  the compile command is in `src/mpc_stdp.py`, `src/mpc_lif.py`, `src/mpc_train.py`, `src/mpc_ann.py` and `src/mpc_readout.py`; the
  Phase 5 demo programs are compiled without it). MP-SPDZ's compiler help describes the flag as "preserve order of memory
  instructions; possible efficiency loss". The reason, answered from the compiler source (`Compiler/allocator.py`) and the
  author's observation: the programs read and write matrices (weights, thresholds, membranes, traces, working matrices of a training
  step) inside loops and read them back in later iterations. Without `-M` the scheduler orders memory instructions only by the
  dependencies it can derive per address, and it prints the warning *"Order of memory instructions not preserved, errors possible"*
  when it cannot (the source prints it for instructions that are not direct memory accesses and for vectors longer than its
  budget). With `-M` every memory read and write is chained in program order, so the loops cannot be reordered into a wrong
  result. The flag was therefore added so that the secure program computes what the plaintext replay computes, and not to change the
  cost. The author reports that rounds and bytes were the same with and without the flag; that comparison is **not archived in a
  result file**, so no number is given **[reported by the author, not measured by an archived run]**. The Phase 6 wrapper adds a
  marker to the schedule name so that builds made without the flag count as stale (`src/mpc_lif.py`).
- **Preprocessing batch (`-b`).** MP-SPDZ generates its preprocessing in batches of 10,000 by default and counts the rounds of
  that generation in the rounds it prints. Some runs below pass `-b 1000000`. The effect on the printed rounds is large and is
  described under "Measuring cost" (round-count convention).
- **Cost reporting.** At the end of each run MP-SPDZ prints the data sent by party 0, the global data sent by all parties, the number
  of rounds (with a tilde) and the time. `mpc_real.parse_costs` reads these lines.

## Secure building blocks (Phase 5)

`mpc/ops_demo.mpc` contains one tiny program per operation, selected by a compile-time argument: `base`, `add`, `mul`, `cmp`. Party 0
inputs $a$ and party 1 inputs $b$. `base` only shares the inputs and opens one value. The cost of an operation is the cost of its
program minus the cost of `base` (see the section on measuring cost below). The runner is `mpc_real.run_all`, which compiles each mode
once and runs the three parties. These programs are compiled without `-M`.

`src/mpc_sim.py` is the teaching counterpart: a pure-Python simulation of three-party replicated sharing that plays all three parties
and records, for every step, what each party holds, what it computes and what it sends, with real numbers. Its multiplication and
its comparison follow Chapter 2. It is not secure (one process knows everything), and it is not used for any cost result.

Measured costs for these three operations are **[TODO]** (table T19 in Chapter 5): the numbers have to be taken from a recorded run. They
are produced by `mpc_real.run_all` and shown in the dashboard's Phase 5 tab. Unit costs of the same operations, measured inside the
larger programs, are in Chapter 5 (table T19b).

### MP-SPDZ's comparison is not the simulated one

The comparison in `src/mpc_sim.py` is a teaching model. It subtracts the two shared numbers, adds three numbers into two with a
carry-save step, and then computes the carry into the top bit with a Kogge-Stone style carry look-ahead over *secret* bits, so that
the number of rounds grows with the logarithm of the bit length (Chapter 2). **MP-SPDZ does not do this for a ring.** In the pinned
checkout (`v0.4.4-23-g87881312`), the less-than-zero test of a secret ring value goes through `Ring.ltz` to `LtzRing` and
`LtzRingRaw` (`Compiler/comparison.py`), which the source ties to Paragraph III.D.8 of the preprint of Dalskov, Escudero and Keller
(`DEK20-pre` in `Compiler/papers.py`, ePrint 2019/131) **[verify the citation against the paper]**. The code does the following:

1. it takes secret *masking bits* of the ring (`MaskingBitsInRing`: a random value $r'$ together with its bit decomposition, whose
   bits are secret);
2. it opens the difference $a - r'$ (`reveal`), which is uniformly random because $r'$ is uniform and secret, so the opened value
   does not depend on $a$ alone;
3. since the opened value $c'$ is public, its bits are known and the carry computation compares *public* bits with the *secret* bits of
   $r'$; `CarryOutRaw` combines generate and propagate pairs in a tree (`CarryOutAux`), so the depth is again logarithmic, but one
   operand of every addition is public;
4. the sign bit is the exclusive-or of the top bit of $r'$, the top bit of $c'$ and that carry.

The consequences for this thesis are limited to what the source shows. The rounds and bytes of a comparison in MP-SPDZ come from
generating the masking bits (preprocessing), one opening, and a log-depth carry computation with one public operand, and not
from the circuit that the dashboard simulation draws. The dashboard's comparison therefore explains the *idea* (a comparison is not
local and needs bit-level work) and not the cost; every comparison cost in Chapter 5 is measured on MP-SPDZ. The compiler also has an
alternative path (`program.use_split()`, source reference `Keller25`) that is not enabled here. Which preprocessing source supplies
the masking bits (random bits, daBits or edaBits, chosen by compiler options) was not studied; the compiler source has a warning
(`have_a2b`) that mentions edaBits as the default when no conversion option is selected, and whether it applies to these programs
was not checked **[open question]**.

## The secure LIF layer (Phase 6)

**What it computes.** The forward pass of the Phase 2 hidden layer (784 inputs, 100 neurons, $T = 25$, $\beta = 0.9$, threshold 50,
subtract-reset) for one image on secret shares. Party 0 gives the 25 × 784 spike matrix, party 1 gives the weights and a membrane
vector for the single-step benchmarks.

**One time step**, as written in `mpc/secure_lif.mpc`:

1. the synaptic current, `S[t] * W`, a (1 × 784) times (784 × 100) matrix product;
2. leak and integrate, `BETA * u + cur`, a multiplication by the public constant $\beta$;
3. the threshold test `u_new >= THR`, which gives 100 secret bits;
4. the reset, `u_new - sfix(fired) * THR`, a secret bit times a public constant.

All values are `sfix`, so every product is followed by a truncation.

**Modes.** `full` runs the whole forward pass and opens every spike, membrane value and current, **for validation only**. `run` runs
the same forward pass and opens only the total spike count, which gives the real cost. `base`, `current`, `leak`, `thresh` and
`reset` run one time step of one operation on all 100 neurons.

**Check.** `compare` counts the spikes that differ from the plaintext layer and measures the largest membrane error. A spike decision
within the rounding error of the threshold may legitimately differ, and the tests allow for this.

**What the measurements taught** (numbers in Chapter 5):

- Multiplying by the public $\beta$ is not free: with `sfix` it needs a truncation. The Phase 5 estimate of zero cost was wrong.
- A *fractional* public threshold makes the reset cost communication, because a bit times a fractional constant needs a truncation
  (a unit test checks this with a threshold of 1.5). The default threshold is a whole number, so its reset is free.
- The cost does not depend on the input: two images with different numbers of spikes gave the same number of bytes.

## One secure STDP image (Phase 7)

`mpc/secure_stdp.mpc` mirrors `STDPTrainer.train_sample` step by step; `src/mpc_stdp.py` runs it, validates it and measures it. The
model that is passed in is never modified. The secure image starts from a **copy** of the trained layer and makes the winner secret.

### State and roles

Party 0 provides the spike trains $S$ (25 × 784 bits). Party 1 provides $W$ (784 × 100) and the adaptive thresholds $\theta$ (100), and
the helper values for the one-operation benchmarks. Weights and thresholds are stored as **raw fixed-point integers** (value × 2^16)
in `sint` objects and are reinterpreted as `sfix` only where a fixed-point operation needs it (`sfix._new`, no conversion cost). The
traces and the membranes are `sfix` arrays.

### The step, in pseudo-code

```
for t in 1..T:
    x      <- decay * x + s[t]                          # trace (public constant: truncation)
    I      <- s[t] . W                                  # integer times raw fixed point: exact, no truncation
    u      <- beta * u + I                              # leak and integrate
    m      <- u - (threshold + theta)                   # margins; theta is secret
    o, any <- winner_one_hot(m)                         # a secret 0/1 vector with at most one 1, and a secret bit
    c      <- W . o                                     # gather the winner's column (raw integers)
    c'     <- clamp(c + lr*(x - x_target)*(w_max - c), 0, w_max)
    W      <- W + (c' - c) (outer product) o            # scatter: touches every weight
    theta  <- theta + theta_plus * o                    # public integer constant: local
    u      <- u - u * any                               # any spike resets every membrane
rescale each column of W to sum to w_norm               # one secure division per neuron, once per image
```

No value in this loop is opened. The winner exists only as a secret-shared one-hot vector.

### Operations and how each is done on shares

| Operation | Per | How it is done on shares |
|---|---|---|
| Input trace | step | multiplication by a public constant, then truncation |
| Synaptic current | step | spikes are integers: integer times raw fixed-point matrix, no truncation |
| Leak | step | multiplication by a public constant, then truncation |
| Threshold test | step | secure comparison per neuron (the threshold is secret) |
| Winner-take-all | step | maximum by halving, equality with the maximum, first one wins, nobody wins if no neuron fired |
| Gather the winner's column | step | sum over neurons of $W \cdot$ one-hot: secret bit times secret weight |
| STDP change | step | two fixed-point products, each truncated |
| Clamp to $[0, w_{\max}]$ | step | two comparisons per input, on the winner's column only |
| Write the column back | step | outer product (change) times (one-hot): one secret multiplication per weight |
| Winner's $\theta \mathrel{+}= \theta_+$ | step | secret bit times public integer: local |
| Reset of all membranes | step | secret bit times secret membrane |
| Rescale to $w_{\text{norm}}$ | image | one secure division per neuron, then every weight times its factor |

### Design decisions

**1. Raw-integer products to avoid truncation.** A truncation costs communication, and a fixed-point product needs one. Where one
factor is an *integer* (a spike, a one-hot bit, an integer constant), the product of the integer and a raw fixed-point value is already
a raw fixed-point value and needs no truncation. The program uses this in four places: the synaptic current (spikes times raw weights),
the gather and the scatter (one-hot bits times raw weights and raw changes) and the threshold update ($\theta_+$ is converted once to
the raw integer $0.5 \cdot 2^{16} = 32768$ with the default value, and `oh * TPLUS_RAW` is local). For the synaptic current, the program keeps the Phase 6 variant as a measurement
mode (`current_trunc`) to compare. Measured: 2.4 KB per time step instead of 120 KB **[measured]** (README, Phase 7). The weights are
therefore stored as `sint`, not `sfix`.

**2. A secret winner as a one-hot vector.** The winner must not be revealed, so it cannot be an index. The program builds a vector
$o \in \{0,1\}^{100}$ with at most one 1:

- `max_tree` computes the maximum margin by repeated halving: the first half is compared with the second half and the larger kept with
  the selection $b + [a > b]\,(a - b)$. For 100 neurons this takes seven levels of vector comparisons **[derived]**;
- `any_fired` is the secret bit $[m_{\max} \ge 0]$, because the maximum margin is non-negative exactly when some neuron reached its
  threshold;
- the vector of neurons whose margin equals the maximum is computed by comparison;
- `first_one` keeps only the lowest index among ties, using a Kogge-Stone prefix product of $(1 - \text{bit})$; this matches the
  first-maximum convention of `torch.argmax` (an ad-hoc check on the PyTorch version of the environment returned the first of
  equal maxima), and it is needed because two margins can be equal at fixed-point resolution;
- the result is multiplied by `any_fired`, so nobody wins when nobody reached the threshold.

When no neuron fires, the one-hot vector is all zeros and every later multiplication contributes zero. The secure program performs
exactly the same work whether somebody wins or not, so the number of winning steps stays secret.

**3. Winner-column clamp.** The soft bound and clamp apply to the *winner's gathered column* (784 values, two comparisons each) rather
than to the whole 784 × 100 matrix. This mirrors what the plaintext trainer does (it too writes only the winner's column). The
alternative of clamping every weight is kept as a measurement mode (`clamp_all`) and is not used in training. Measured: 3.4 MB per
time step against 339 MB, a factor of about 100 **[measured]** (README, Phase 7), which matches the ratio of the number of values
clamped, 78,400 to 784 **[derived]**. Clamping the whole matrix would also touch weights that the plaintext trainer does not
clamp, so it is a cost comparison only.

**4. Write-back touches every weight.** `scatter` adds the outer product of the change and the one-hot vector to the whole matrix. This
is the unavoidable price of a secret winner: every weight is written, with a zero change for all but one column. It is where the
sparsity of the plaintext trainer gives no saving. (How sparse that trainer is depends on the state of the layer: about 4.0 hidden
spikes per test image with the trained layer, about 8.0 winning steps per training image averaged over the one STDP epoch, and
17.5 of 25 steps per image for the untrained start state of the chain below **[measured]**: `docs/reports/plaintext.md`,
`docs/reports/secure_chain.md`.) This is a design consequence and is stated here so that the cost table in Chapter 5 can be read
correctly.

**5. Reset, trace and threshold update.** `u - u * any` resets every membrane when a spike occurred, as in the plaintext trainer.
The trace update `decay * x + s` uses a public constant and needs a truncation per input.

**6. Rescaling once per image.** At the end of the image each column is divided by its sum and rescaled to $w_{\text{norm}}$. The program
adds the 784 weights of each column locally (additions are free), divides $w_{\text{norm}}$ by that sum securely (one division per neuron) and
multiplies each weight by its factor. **Difference from the plaintext trainer:** the plaintext code guards the division with
`clamp_min(1e-8)`; the secure program has no such guard. A column that sums to zero would break the secure rescaling, and with
$w_{\text{norm}} = 78.4$ and a soft bound this is not expected, but it is not excluded by construction **[open question]**.

**7. Limits of the secure program.** It supports only the soft-bound exponent $\mu = 1$ (the Python wrapper refuses other values) and
the WTA learning variant of the neuron; values must stay below $2^{15}$ in magnitude, which the wrapper checks against the plaintext
reference before starting. The weights, thresholds and one-hot vectors carry no overflow check inside MPC.

**8. Truncation variant.** The program can be compiled with `sfix.round_nearest = True` (the argument `rn`). Chapter 3 lists the choice
between this and the default as an open decision. The thesis reports both and does not choose.

## A chain of secure STDP images (Stage 4)

**What it is.** `mpc/secure_stdp_multi.mpc` is the Phase 7 image wrapped in a loop over $N$ images (`for_range(NI)`); `src/mpc_train.py`
runs it, validates it and measures it through `train_secure_stdp(layer, learn, spike_list, progress, rn, validate, measure_cost)`.
The point of the chain is that **$W$ and $\theta$ are never opened between images**: they are `sint` objects (raw fixed-point
integers) that the loop carries from one image to the next, so the trained model stays secret-shared for the whole run.
Roles are those of Phase 7: party 0 shares the spike trains of *all* $N$ images as one stream of $N \cdot T$ rows, party 1 shares the
initial $W$ and $\theta$, party 2 provides nothing.

**What happens between two images.** The program mirrors `STDPTrainer`, which does nothing between images except: membranes and
input traces restart from zero, $W$ and $\theta$ carry over, and after every image each column of $W$ is rescaled to sum to
$w_{\text{norm}}$ (one secure division per neuron). The plaintext trainer has no decay and no homeostasis between images, so there
was nothing else to replicate (`docs/reports/secure_chain.md`, section 3).

**Public and opened values.** Public: $N$, $T$, the shapes, the hyperparameters and the truncation option. The program has no `if` or
`while` on a secret value, only `for_range` over public bounds. The three modes open different things:

| Mode | Opens | Use |
|---|---|---|
| `full` | the winner of every step, $\theta$ after every image, the final $W$ | validation only |
| `run` | one number: the count of steps that had a winner | cost run |
| `base` | $\theta_0$ (zero at the start) | subtracted from the cost |

The count of winning steps is a data-dependent aggregate that is released in every cost run; it is there so that the run has an
output (the compiler keeps what is used) and it could be replaced by a constant **[open question: not tested whether this changes the
cost]**. At the end of a real training $W$ and $\theta$ would stay shared; handing the model to anyone is a release decision that the
program does not contain.

**Reference and validation.** `plain_chain` runs the plaintext trainer image after image on copies of the layer (a test checks that it
equals `STDPTrainer`) and records, for every step, the *decision gap*: how far the best neuron is from the threshold or from the
runner-up. A fixed-point error smaller than the gap cannot flip the decision. `plain_chain` can also be *forced* to follow the secure
winners, which separates "the arithmetic differs slightly" from "a winner flipped".

**Constants are quantised.** The public constants are compiled into the program as fixed-point numbers with 16 fractional bits. The
learning rate $0.02$ is stored as $0.0200043$ (relative change $+0.021\ \%$), the trace decay $0.8$ as $0.8000031$, $\beta = 0.9$ as
$0.8999939$ and $w_{\text{norm}} = 78.4$ as $78.39999$; the threshold, $x_{\text{target}}$, $w_{\max}$ and $\theta_+$ are exact
**[measured]** (`docs/reports/secure_chain.md`, section 5). A comparison of the secure result with a plaintext run that uses exactly
$0.02$ therefore mixes arithmetic noise with the representation of the constant; Chapter 5 separates the two.

**Start state.** The chain is validated on real MNIST training images from an *untrained* layer (784 inputs, 100 neurons, `seed: 0`,
$\theta = 0$), whereas the Phase 7 numbers start from the trained layer. The two start states have very different activity
(Chapter 5), so their winner counts are not comparable.

## The secure readout (Stage 4)

**What it computes.** `mpc/secure_readout.mpc` trains the supervised readout (100 hidden spike counts to 10 classes) by mini-batch SGD
on secret shares; `src/mpc_readout.py` holds the runner and a plaintext emulation of the same integer arithmetic. Party 0 provides the
hidden spike counts (integers from 0 to $T$) and the labels as secret one-hot bits, party 1 provides the weights and bias, party 2
nothing. In a deployment the counts would be produced by the secure hidden layer and never opened; **this integration was not built**:
the readout program takes the counts as party 0's input **[TODO / open question]**.

**Design choices.**

1. *Parametrisation.* The scores are $z = \text{counts} \cdot W_c + b$, the bias being the weight of a constant feature 1. This is the
   plaintext `LinearReadout` on $\text{counts}/T$ with $W_f = T\, W_c$ and a learning rate $\text{lr} \cdot T^2$ for $W_f$ (a test checks one
   SGD step against `LinearReadout`). Because the features are integers, the forward product and the gradient product are exact
   (integer times raw fixed-point weight) and need no truncation.
2. *Update.* $W \leftarrow W - \text{trunc}\bigl((E \cdot X)\cdot K,\ 24\bigr)$ with the public integer $K = \text{round}(\text{lr}/B \cdot 2^{24})$,
   which gives one probabilistic truncation per weight (1,010 per step) and a learning-rate constant exact to $2^{-24}$ instead of
   $2^{-16}$.
3. *SGD instead of Adam.* The repository's `LinearReadout` is full-batch Adam. Adam needs a secure square root and a division per
   parameter. The mode `adamcore` measures a lower bound for that part alone (75.2 MB per step, Chapter 5), so Adam was not implemented
   and the comparison with the plaintext readout is "same data, same initial weights, a different optimiser" **[measured, lower bound]**.
4. *The error function.* $E$ is what multiplies the features. Five candidates are implemented: exact softmax (stable, maximum,
   MP-SPDZ's `exp2_fx`, one division per sample), a polynomial softmax ($\exp(d) \approx (1 + d/16)^{16}$, four squarings, one division),
   a clipped line (`hardsig`, two comparisons per score), squared error (`mse`, $E = z - y$, no comparison at all) and a perceptron rule
   ($E = \text{onehot}(\arg\max z) - y$). The accuracy of each was measured first, in the integer emulation with the probabilistic
   truncation modelled by stochastic rounding, **before** any of them was paid for in MPC. The decision rule was fixed after the
   plaintext numbers were known and before the cost was measured: *the cheapest algorithm whose emulated test accuracy is within
   one point of the best*. Applied to the measured costs it selects squared error under both round conventions. This is the
   "error-function study" of Chapter 5.
5. *Compile flags.* `rn` (round-to-nearest truncation), `tp` (`program.use_trunc_pr`, MP-SPDZ's cheaper protocol-level probabilistic
   truncation) and `fold` (truncate the 500 error values instead of the 1,010 weight changes) exist as measurement variants. `tp` is
   *also* a probabilistic truncation and is not shown to be safer (`docs/threat-model.md`, note on L7).

**What the choice costs.** Squared error gives no probabilities and no cross-entropy value, so training can only be monitored by
accuracy; the error $z - y$ is unbounded, and a learning rate above the stable range would diverge and wrap around without detection under
MPC (there is no range check inside the secure program; `check_range` guards only the compile-time constants). The bounded alternative
is the clipped line. The finding that the approximations are equivalent was measured on one feature set (one STDP layer).

**Practical safeguard.** MP-SPDZ runs can hang when a party fails at start-up (a port collision with another job). `mpc_readout.run_mpc`
therefore picks a free port range, kills the process group after a timeout and retries; the wrappers `mpc_lif.run_program` and
`mpc_ann.run_program` do not (the ANN wrapper retries three times when the run prints no costs).

## The secure ANN baseline (Stage 2)

**What it computes.** `mpc/secure_ann.mpc` runs the 784-100-10 ReLU network (79,510 parameters) on secret shares: inference and SGD
training steps, with the weights staying secret-shared between steps. The setting is that of the SNN (replicated ring, 64-bit, 16
fractional bits, MP-SPDZ's default probabilistic truncation). Party 0 provides the images (quantised by the data owner in the clear)
and the labels as one-hot bits, party 1 provides the weights (the last row of each matrix is the bias), party 2 provides nothing.

```
z1 = [X 1] W1     h = relu(z1)     z2 = [h 1] W2             (forward)
d2 = z2 - y       dW2 = [h 1]^T d2     d1 = (d2 W2^T) * [z1 > 0]     dW1 = [X 1]^T d1
W <- W - (lr / B) dW
```

| Step | How it is done on shares |
|---|---|
| matrix products | secret times secret integer product of raw fixed-point values (scale $2^{32}$); with replicated sharing the dot product is local, so a product costs one reshare per output (24 bytes: 3 parties times 8 bytes) |
| back to scale $2^{16}$ | one probabilistic truncation per output of a product (`TruncPr`, 47 bits) |
| ReLU | one secure comparison per hidden value, then bit times value (a secret multiplication) |
| output error $d_2 = z_2 - y$ | local subtraction |
| weight update | $\text{lr}/B$ is a power of two, so it is folded into **one** truncation of the gradient (shift $16 + \log_2(B/\text{lr})$): one truncation per weight, not two |
| predicted class | a tree of comparisons over the 10 outputs (first maximum wins on ties) |

**Design choices.**

1. *Squared error on the linear outputs instead of softmax and cross-entropy.* The gradient has the same form (output minus target) but
   needs no exponential and no division. The accuracy effect was measured with the integer emulation (Chapter 5): no loss of accuracy
   against softmax with cross-entropy in this setting. The cost of the alternatives was measured on the secure program as well
   (SecureML's ReLU-normalised softmax and MP-SPDZ's library softmax, cost only; the numerical accuracy of the latter under the secure
   fixed point was not validated), so the choice is justified by accuracy and by rounds first; in bytes the library softmax would add 27.7 MB to a step of 125.7 MB at
   batch 64 (about 22 %), not an order of magnitude **[measured]** (`docs/reports/secure_ann.md`, section 4).
2. *Plain SGD instead of Adam* (Adam needs a square root and a division per weight). **Consequence for fairness:** the secure ANN trains with
   SGD and squared error, whereas the plaintext ANN baseline of `src/ann_model.py` uses Adam and cross-entropy. The like-for-like plaintext
   reference is therefore the emulation of the secure program (SGD, squared error), and Chapter 5 reports both.
3. *`lr / B` must be a power of two*, because otherwise the update would need a second truncation; the runner refuses anything else.
4. *Whole batches only:* an epoch of 5,000 images is 78 steps of 64 images (4,992 images).
5. *No range check inside the secure program.* The runner checks the initial weights and inputs against the $2^{15}$ limit, and the
   emulation can count gradients that exceed the 47-bit truncation, but a value outside the range wraps around silently in the secure run.

**Modes** (cost = mode minus `base`, as in Phases 6 and 7). `full` runs the steps and opens the logits, the first batch's pre-activations
and the final weights (validation only). `run` is the same computation and opens the constant 0, so a cost run releases nothing about
the data. `infer` runs the forward pass and opens the predicted class of each sample (the real output of inference). `base` shares the
inputs. One mode per operation (`fwd1`, `relu`, `fwd2`, `loss`, `bwd2`, `delta1`, `bwd1`, `update`, `argmax`) and two cost-only modes for
the loss alternatives. The one-operation modes need values that the earlier part of a step would have produced (for example the ReLU mask);
party 1 supplies them as extra inputs, taken from the plaintext emulation, and they do not change the cost.

**The emulation.** `FixedMLP` in `src/mpc_ann.py` performs the same arithmetic on plaintext integers, with the truncation noise of the
protocol modelled ("prob": $\lfloor a/2^m \rfloor + 1$ with probability $(a \bmod 2^m)/2^m$; "nearest"; "floor"). A secure epoch is cheap to
run once but too expensive to run for every experiment, so the accuracy over 20 epochs and over three seeds is measured on the emulation,
which is validated against the secure run (Chapter 5). The probabilistic truncation is random, so the secure result and the emulation agree
to within a few fixed-point steps and not exactly.

## Measuring cost

**Method.** The cost of an operation is measured as

$$\text{cost}(\text{operation}) = \text{cost}(\text{mode}) - \text{cost}(\text{base}),$$

where "mode" is a compiled program that runs *one time step of that single operation* (or, for the once-per-image rescaling, one
rescaling) and "base" is a program that shares the same inputs and opens one value. The subtraction removes the cost of secret-sharing
the inputs and opening one result. A mode that is local costs exactly zero. Per-image cost is the per-step cost multiplied by $T$ for
operations that happen in every step, and by one for the rescaling. In both phases the program for the whole image is measured too
(`run`, also minus `base`), and the sum of the parts is compared with it.

**What is read.** MP-SPDZ prints "Data sent = $x$ MB in ~$n$ rounds" for party 0, "Global data sent = $y$ MB" for all parties, and the
time. The thesis uses the **global** data, i.e. all three parties summed, and the number of rounds. All three parties run on one
machine, so rounds and bytes are meaningful, and wall-clock time is not a network time.

**Why per-operation measurement is needed.** The Phase 5 dashboard produces estimates for the secure SNN from simple operation counts.
They turned out to be wrong in at least one place (the leak multiplication was estimated as free and costs as much as the matrix
product), so every cost that appears in the thesis is measured.

**Limits of the method.**

- **Rounds do not add up.** In Phase 6 the per-step rounds of the four parts sum to $4 + 3 + 9 + 0 = 16$, giving 400 over 25 steps,
  while the whole pass measured 314 rounds **[derived from measured]**. Bytes do add up: $25 \times (120 + 116 + 214)\ \text{KB} \approx 11.3$ MB,
  which agrees with the whole pass **[derived]**. A possible explanation is that independent operations (the current and the leak)
  share rounds in the whole program (the sum would then be about $4 + 9 = 13$ per step, close to the 12.6 measured on average),
  but this has not been checked **[open question]**. The per-operation round counts are therefore upper bounds for the whole.
- **Isolated operations are measured on one step with fixed inputs.** The program shape does not depend on the inputs, and the cost
  is independent of them (see below), but the compiler may optimise a whole program differently from a one-step program.
- **The cost of opening is excluded** from every operation by the subtraction, and the cost of sharing the inputs is reported
  separately (0.8 MB once for Phase 6; 16.3 MB at $N = 100$ for the chain; 4.46 MB and 559 rounds for one epoch of readout data).
- **Parts against whole, per program.** For the secure ANN the bytes of the eight parts add up to the whole step within 0.2 %
  (125,916,250 against 125,660,820 bytes); for one STDP image the sum of the twelve per-operation rows is 317.76 MB against 312.48 MB
  for the whole image (1.7 % more), so the isolated one-step programs slightly over-count **[derived from measured]**
  (`docs/reports/secure_ann.md`, section 6.1; `results/mpc/secure_stdp.json`).
- **Extrapolation is labelled.** A cost per epoch obtained as (cost per step) times (number of steps) is an **[estimate]**, unless the
  whole epoch was run (secure ANN, 78 steps; secure readout, 100 steps) or the scaling was verified over a range (chain,
  $N \le 100$).

**Round-count convention.** The number of rounds that MP-SPDZ prints is *not* the online dependency depth of the program. MP-SPDZ
generates its preprocessing (the random bits that truncation and comparison need) in batches of 10,000 values by default, and the rounds of
that generation are included in the printed count. The effect was measured on the same compiled programs, once with the default batch and
once with `-b 1000000` (`BIG_BATCH` in `src/mpc_ann.py`), in each case as cost(mode) minus cost(`base`) with the same `-b`:

| Program | Rounds, default batch | Rounds, `-b 1000000` | Bytes, default batch | Bytes, `-b 1000000` | Source |
|---|---:|---:|---:|---:|---|
| Secure ANN, one training step, batch 64 | 948 | 28 | 125,660,820 | 133,525,820 | `results/experiments/secure_ann/full_784-100-10_b64.json` |
| Secure ANN, one training step, batch 1 | 782 | 26 | 96,088,276 | 99,968,176 | `sweep_batch_784-100-10.json` |
| Secure ANN, one epoch (78 steps) | 73,854 | 2,132 | 9,790,719,200 | 9,790,989,200 | `train_1epoch_784-100-10_b64.json` |
| Secure readout, one step (squared error, batch 50) | 26 | 14 | 1.598 MB | 1.589 MB | `docs/reports/secure_readout.md`, section 5.2 |
| Secure readout, one epoch (100 steps) | 2,468 | 1,214 | 158.9 MB | 158.8 MB | same, section 5.3 |

**[measured]** in all rows. The larger batch lowers the rounds by a factor of 1.9 to 35 **[derived]** and changes the bytes by between
0.003 % and 23 % of the default (the largest increase among the rows of this study is the ANN step at batch 16, 102.9 MB to 126.2 MB,
in `sweep_batch_784-100-10.json`; the epoch rows hardly change), apparently because more preprocessing is generated than is used. The
explanation (preprocessing batches) is the one given in `docs/reports/secure_ann.md`, section 6.5; the measurement shows the effect, and
the mechanism was not verified in the MP-SPDZ source. Consequences, which the thesis follows throughout:

- **Bytes are the robust figure.** Rounds are given with the convention named next to them. Neither convention is a network latency.
- **The rounds of the SNN programs (Phases 6 and 7, the chain) were measured with the default batch only.** They have not been
  re-measured with `-b 1000000`, so a comparison of SNN rounds with ANN rounds is only valid inside the default column, and the 28-round
  ANN step cannot be compared with the 5,655-round SNN image **[TODO: re-measure]**.

## Validation runs and cost runs

The secure program has two kinds of runs, and they are kept apart on purpose.

- **Validation run (`full`).** It computes the whole image and then *opens* the values needed to compare with plaintext: the final
  weights, the thresholds and the winner of every step (Phase 7), or every spike, membrane value and current (Phase 6). Opening
  costs communication and defeats secrecy, and a real deployment would never do it.
- **Cost run (`run` and the single-operation modes).** It computes the same thing and opens only one aggregate (the number of
  winning steps in Phase 7 and in the chain, the total spike count in Phase 6, the sum of all weights in the readout, the constant 0 in
  the secure ANN). No individual spike or winner is opened.

Both modes call the same function (`run_image()` in `mpc/secure_stdp.mpc`, the chain loop of `secure_stdp_multi.mpc`, `train_all` in
`secure_readout.mpc`, `run_steps` in `secure_ann.mpc`), so that the computation that is validated is the same computation that is
measured. They differ only in what is opened afterwards. The aggregate that a cost run opens is itself a released value (the count of
winning steps in the SNN, a function of the model in the readout), and the leakage inventory has to list it **[open question]**
(Chapter 5). The secure ANN is the exception that opens only a constant. A fifth kind of run, `infer` of the ANN, opens the predicted
class of each sample on purpose, because that is the output of inference.

**What a validation run is compared with.** Each secure program has a plaintext counterpart on the *same* inputs, state and constants:
`plain_image` and `plain_chain` for the SNN, the integer emulation `FixedMLP` and a float64 reference for the ANN, the integer emulation of
`mpc_readout.py` and a float reference for the readout. Because the probabilistic truncation is random, a secure result and its emulation
agree to within a few fixed-point steps, never bit for bit, and a repeated validation run of the same input gives a slightly different
maximum error (Chapter 5).

**Tolerance.** The secure result is compared with a plaintext replay of the same image from the same state (`plain_image` in
`src/mpc_stdp.py`; a unit test checks that this replay equals `STDPTrainer` on six seeds). The criterion is: the winner of every step
is equal, the largest weight error stays within a small multiple of the fixed-point resolution ($2^{-16} \approx 0.000015$), and the
threshold error is zero. A spike decision that lies within the rounding error of the threshold could legitimately flip, so the
end-to-end tests assert winner equality only when no step is that close to the threshold.

## Tests

The suite has 101 tests according to the root `README.md` and `docs/reports/secure_chain.md` (`python -m unittest discover -s tests`;
this thesis text did not re-run it). It covers the LIF layer, STDP, the readout, the secret-sharing simulation, the two Phase 6-7 secure
runners, the chain (14 tests in `tests/test_mpc_train.py`), the secure readout (15 in `tests/test_mpc_readout.py`), the secure ANN (13 in
`tests/test_mpc_ann.py`) and the fixed-point quantiser of the plaintext study (`tests/test_plaintext_experiments.py`). The tests that
need MP-SPDZ (`replicated-ring-party.x`) are skipped when it is not built. Notable checks:

- the step-by-step plaintext replay equals `STDPTrainer` (six seeds), and the given model is not modified;
- the secure image follows the plaintext replay on a tiny layer, with a weight error below $10^{-3}$;
- the **cost does not depend on the input**: all-zero spikes, all-one spikes and random spikes give identical rounds and bytes, although
  the number of winning steps differs;
- the local operation (the $\theta$ update) costs zero bytes; exact truncation costs more rounds than the default; the naive clamp costs more
  than the winner-column clamp;
- unsupported settings (a soft-bound exponent other than 1, values outside the fixed-point range) are refused;
- the chain equals the plaintext chain, $\theta$ is carried between images, the cost grows linearly in $N$ (bytes within 5 %, because of an
  unexplained wobble on the tiny test model) and does not depend on the spike probability;
- the ANN step costs the same for all-zero and random pixels and for different weights; the readout's error stage costs the same for
  random and all-zero counts (tested for the clipped line on a tiny shape only);
- one SGD step of the secure readout equals one step of `LinearReadout` in its own units.

## What does not exist yet

| Component | State |
|---|---|
| Secure ANN baseline | exists (`mpc/secure_ann.mpc`); one epoch trained on shares; the 20-epoch accuracy is from the emulation, not from a secure run |
| Secure readout | exists, trained on shares from cached hidden spike counts of the dashboard's layer; **not connected** to the secure hidden layer |
| Chain of secure STDP images with $W$ and $\theta$ staying shared | exists, validated up to $N = 100$; the run of a whole epoch (5,000 images) was not done |
| One secure pipeline: hidden layer, then readout, then evaluation | does not exist; the model trained by the chain was never given to the readout, so **there is no accuracy of a securely trained SNN** |
| Secure inference of the SNN (hidden layer with winner-take-all and learned thresholds, readout) | does not exist; Phase 6 measures a different forward pass (fixed threshold, subtract-reset, no winner-take-all) |
| Rounds of the SNN programs with the large preprocessing batch | not measured **[TODO]** |
| Comparison of the four models (final table) | does not exist **[TODO: worker G]** |
| Systematic profiling and optimisation | **[TODO: worker F]**, see Chapter 5 for what is measured |
| Time model (rounds, bytes and bandwidth to time) | does not exist **[TODO]** |
| Cost run without any released aggregate for the SNN | not done (the chain opens the count of winning steps) |
| Plaintext: seeds 0 to 4, sensitivity study, fixed-point study | done (`docs/reports/plaintext.md`); the fixed-point study covers the forward pass of float-trained models only |

The consequence for what the thesis can claim: it can say what one secure STDP image and a chain of up to 100 images cost under the
candidate setting, which operations dominate, what the secure readout and the secure ANN cost, and how the per-image costs compare. It
cannot yet say what a *measured* secure epoch of the SNN costs (the 1.56 TB is an extrapolation), what accuracy a securely trained SNN
reaches, or what an optimised secure SNN or ANN would cost.
