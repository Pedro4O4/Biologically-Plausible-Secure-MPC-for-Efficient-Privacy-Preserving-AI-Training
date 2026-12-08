# SNN Implementation — Complete NotebookLM Source

**What this document is.** A faithful description of the spiking neural network (SNN) that is actually implemented in this repository (plaintext version), written so that a reader (or NotebookLM) can follow ONE image through the whole system: from pixels, to spikes, to membrane potentials, to the winner neuron, to learning, to the final class.

**Source of truth.** The executable code and the configuration file, inspected on 2026-12-01. Code locations are given as `file → function (lines)`; line numbers are those of the inspected files and may shift if the files are edited.

**Labels used in this document.**
- `[CODE]` a fact read directly from the code or the configuration.
- `[CHECKPOINT]` a number read from the saved model files of the dashboard (`results/stdp/`, `results/readout/`). These files are produced by pressing *Train* in the dashboard, are git-ignored, and are overwritten every time it is pressed, so these numbers change when the model is retrained.
- `[REPORT]` a number from `docs/reports/plaintext.md` (5 seeds, full test set).
- `[TOY]` a small invented-input example for understanding the mathematics. Every toy number was computed with the project's own classes (`LIFLayer`, `STDPTrainer`, `LinearReadout`), not by hand alone.
- `[DERIVED]` simple arithmetic on `[CODE]` values.
- *Not specified in the inspected implementation.* means the code does not say.

**Scope.** Only the plaintext SNN pipeline (encoding, LIF hidden layer with winner-take-all, STDP, readout). The repository also contains secure (MPC) versions of these computations and an ANN baseline; they are mentioned only where they clarify the SNN (section 29 and 30).

---

## 0. Executive Overview

**Task.** Classify handwritten digits (MNIST, 10 classes).

**Input.** A 28 × 28 grayscale image, flattened to 784 values in [0, 1].

**Architecture.**
1. A *rate encoder* turns the 784 pixel intensities into a random binary spike train of shape 25 × 784 (25 timesteps).
2. One *hidden layer* of 100 leaky integrate-and-fire (LIF) neurons receives the spikes through one weight matrix `W` of shape 784 × 100. Each hidden neuron has a learned extra threshold `theta`.
3. The hidden layer uses *winner-take-all* (WTA): at each timestep at most one hidden neuron may spike.
4. A *linear readout* (matrix `R` of shape 100 × 10 plus bias `b`) turns the hidden spike counts into 10 class scores. The class is the `argmax`.

**Learning method.** Two separate stages:
- **Stage A, hidden layer: unsupervised trace-based STDP.** No labels, no backpropagation, no optimizer, no gradients. Only the winning neuron changes its weights, using only its own input traces. One pass (1 epoch) over 5,000 training images.
- **Stage B, readout: supervised.** The hidden layer is frozen. The readout is trained with Adam and cross-entropy on the hidden spike counts.

**Inference.** Encode the test image, run the frozen hidden layer for 25 steps (LIF + WTA, no learning), count the spikes of each hidden neuron, divide by 25, apply the readout, take `argmax`.

**Output.** An integer 0–9. Class scores (logits) exist internally; the dashboard additionally displays a softmax of the scores for illustration.

```text
 MNIST image 28x28
      |  /255, flatten
      v
 784 intensities p_j in [0,1]
      |  rate encoding: spike(t,j) = [ random < p_j ],  T = 25
      v
 spike train s_in  (25 x 784, values 0/1)
      |  I[t] = s_in[t] @ W            W: 784 x 100
      v
 hidden current I[t]  (100)
      |  u[t] = beta*u[t-1] + I[t]
      v
 membrane potential u[t] (100)
      |  fired_i = [ u_i >= 15 + theta_i ]
      v
 candidates
      |  WTA: winner = argmax of (u_i - thr_i) among fired
      v
 at most ONE hidden spike per timestep
      |  reset ALL membranes to 0 if there was a winner
      |
      |  TRAINING ONLY:  trace update, STDP on winner column, theta_winner += 0.5
      |  (after the 25 steps: rescale every column of W to sum 78.4)
      v
 hidden spike counts over 25 steps (100)
      |  / 25
      v
 feature vector f (100)
      |  z = f @ R + b           R: 100 x 10
      v
 10 scores  -->  argmax  -->  predicted digit
```

---

## 1. Model at a Glance

| Component | Actual implementation |
|---|---|
| Input | MNIST digit image (`src/data.py → load_mnist`) |
| Image size | 28 × 28 pixels |
| Number of input values | 784 (`architecture.num_inputs`) |
| Pixel scaling | uint8 / 255.0 → float in [0, 1] |
| Encoding | Rate encoding: spike at step t for pixel j iff `rand(t,j) < p_j` (`src/encoding.py → rate_encode`) |
| Timesteps | T = 25 (`simulation.num_steps`), fixed for every image |
| Hidden neurons | 100 LIF neurons (`architecture.num_hidden`) |
| Weight matrix | `W`, shape 784 × 100, entry `W[j, i]` = weight from pixel j to hidden neuron i |
| Neuron model | Leaky integrate-and-fire, `u[t] = beta*u[t-1] + I[t]`, beta = 0.9 |
| Threshold | `learning.threshold` (15.0) + per-neuron adaptive `theta_i` (starts at 0, grows by 0.5 per win) |
| WTA | Yes. Among neurons with `u >= threshold`, only the one with the largest `u - threshold` spikes |
| Reset | After a winner spike, ALL 100 membrane potentials are set to 0 (not only the winner's) |
| Learning rule | Trace-based STDP on the winner's column, soft upper bound, adaptive threshold, column normalization to sum 78.4 |
| Readout | Linear: `scores = f @ R + b`, R 100 × 10, b 10, trained with Adam + cross-entropy |
| Output classes | 10 (digits 0–9), prediction = `argmax` of scores |

---

## 2. Configuration

File: `configs/experiment_config.yaml`, loaded by `src/config_loader.py → load_config`. `[CODE]`

### 2.1 Parameters that the SNN pipeline actually uses

| Name (YAML key) | Value | Meaning | Used in | Purpose | Changes during training? |
|---|---|---|---|---|---|
| `architecture.num_inputs` | 784 | Pixels of a flattened image | `LIFLayer` | Number of rows of W | No |
| `architecture.num_hidden` | 100 | Hidden LIF neurons | `LIFLayer` | Number of columns of W | No |
| `architecture.num_outputs` | 10 | Classes | `LinearReadout` | Readout size | No |
| `simulation.num_steps` (T) | 25 | Timesteps per image | encoder, LIF loop, feature division | Fixed time window, independent of the image | No |
| `seed` | 0 | Seed for split, W initialization, STDP image order and per-image encoding | `make_splits`, `LIFLayer.reset`, `_stdp_run` | Reproducibility | No |
| `data.num_train` | 5000 | Training images (from MNIST train set) | `make_splits` | STDP and readout training | No |
| `data.num_val` | 1000 | Validation images (disjoint from the training ones) | `make_splits`, readout history | Monitoring the readout | No |
| (test set) | 10,000 | Official MNIST test set | `make_splits` | Final evaluation | No |
| `neuron.beta` | 0.9 | Leak factor: membrane keeps 90 % of its value each step | `LIFLayer.step` | Leaky integration | No |
| `neuron.w_norm` | 78.4 | Target sum of each hidden neuron's 784 incoming weights | `LIFLayer.reset` (init), `STDPTrainer.train_sample` (normalization) | Keeps the total input weight of a neuron constant | No (target is fixed; the weights are rescaled to it) |
| `learning.threshold` | 15.0 | Base firing threshold used in learning AND in inference/feature extraction | `STDPTrainer`, `_features`, `stdp_run` | Firing condition `u >= 15 + theta_i` | No |
| `learning.lr` | 0.02 | STDP step size | `STDPTrainer` | Scales every weight change | No |
| `learning.trace_decay` | 0.8 | Input trace keeps 80 % of its value per step | `STDPTrainer` | Memory of recent input spikes | No |
| `learning.x_target` | 2.0 | Trace level at which a post-spike changes nothing | `STDPTrainer` | Decides potentiation vs depression | No |
| `learning.w_max` | 1.0 | Upper clamp of weights during an STDP update; also the soft-bound reference | `STDPTrainer` | Bounds weight growth | No |
| `learning.mu` | 1.0 | Soft-bound exponent in `(w_max - W)**mu` | `STDPTrainer` | Linear soft bound | No |
| `learning.theta_plus` | 0.5 | Threshold increase of a neuron each time it wins | `STDPTrainer` | Homeostasis, spreads the winners over neurons | No (it is the increment; `theta` itself changes) |
| `learning.epochs` | 1 | Passes over the 5,000 training images | `_stdp_run` | Training length of the hidden layer | No |
| `readout.epochs` | 300 | Full-batch Adam steps (despite the name, steps, not epochs) | `LinearReadout.fit` | Readout training | No |
| `readout.lr` | 0.05 | Adam learning rate | `LinearReadout.fit` | Readout training | No |
| `readout.record_every` | 10 | History logging interval | `LinearReadout.fit` | Convergence curve only | No |

### 2.2 Parameters that exist in the YAML but are NOT used by the SNN pipeline (documented discrepancies)

| Key | Value | What the code does instead |
|---|---|---|
| `neuron.threshold` | 50.0 | Only the Phase-2 dashboard demo (`LIFLayer.run` without WTA, via `lif_run` in `src/app_server.py`) and the secure Phase-6 program use it. STDP training and inference always pass `learning.threshold` (15.0) explicitly. |
| `neuron.reset` | "subtract" | Only applies in `LIFLayer.run` when `wta=False` (Phase-2 demo). In STDP training and inference (WTA on) every membrane is set to 0 after a winner spike. The YAML comment ("After a spike: u = u - threshold") therefore does NOT describe the learning/inference pipeline. |
| `learning.wta` | true | The key is never read. WTA is hard-coded: `STDPTrainer.train_sample` calls `layer.step(..., wta=True)` and `LIFLayer.spike_counts` always applies WTA. |
| `encoding.method` | "rate" | The key is never read. `rate_encode` is the only encoder and is called directly. |
| `ann.*` | (ANN settings) | Belong to the separate ANN baseline (`src/ann_model.py`), not to the SNN. |

### 2.3 Derived facts about the parameters `[DERIVED]`
- Maximum possible trace: with decay 0.8 and a spike at every step, `trace → 1 / (1 − 0.8) = 5`. `x_target = 2` is therefore 40 % of the maximum.
- Initial mean weight: `78.4 / 784 = 0.1`.
- Effective firing threshold of neuron i: `15 + theta_i`; after a neuron has won n times, `theta_i = 0.5 × n`.

---

## 3. Input Pipeline

Code: `src/data.py → load_mnist (lines 10–13)` and `make_splits (16–27)`; MNIST is downloaded once by `scripts/download_mnist.py` into `data/` (the training code reads it with `download=False`). `[CODE]`

```text
28 × 28 image  (uint8, 0..255)
      ↓   ds.data.reshape(len(ds), -1)
784 values per image (uint8)
      ↓   .float() / 255.0
784 normalized values in [0, 1]      (shape (784,) per image; (N, 784) for N images)
```

- There is no mean/std normalization. The only preprocessing is the division by 255.
- A brighter pixel has a larger value `p_j` and therefore a higher spike probability (section 4).
- Pixel order: row-major flattening, pixel j = `28 × row + column`.

**Data split** (`make_splits`): `torch.randperm(60000, generator seeded with cfg["seed"])`; the first 5,000 indices are the training set, the next 1,000 the validation set (disjoint); the test set is the official 10,000-image MNIST test set. The SNN's STDP stage uses only the 5,000 training images and ignores their labels. `[CODE]`

---

## 4. Rate Encoding

Code: `src/encoding.py → rate_encode(image, num_steps)` (lines 9–33). `[CODE]`

**Equation (as implemented).**

```text
R[t, j] ~ Uniform[0, 1)      independent for every timestep t and pixel j
s_in[t, j] = 1   if  R[t, j] < p_j
           = 0   otherwise
```

| Symbol | Meaning | Shape |
|---|---|---|
| `p_j` | Normalized intensity of pixel j | (784,) |
| `R` | Random numbers, `torch.rand(num_steps, *image.shape)` | (25, 784) |
| `s_in` | Binary spike train, float tensor with values 0.0 / 1.0 | (25, 784) |
| t | timestep 0..24 | |

**Consequences `[DERIVED]`.**
- `P(spike at step t) = p_j` for every t. The spike count of pixel j over 25 steps is Binomial(25, p_j), mean `25 × p_j`.
- A black pixel (`p_j = 0`) never spikes. A white pixel (`p_j = 1`) spikes at every step (the random numbers are < 1).
- Intensity is not stored in the size of a spike (spikes are always 1); it is stored in how often the pixel spikes.
- The encoding is random. Reproducibility comes from seeding the global torch generator before encoding (section 19 and 20).
- The time window T = 25 is the same for every image; the amount of computation does not depend on the image content.

**TOY EXAMPLE — simplified for understanding.**

```text
Pixel intensity p = 0.7        P(spike) = 0.7

random draws R[t]:   0.31   0.85   0.12   0.66   0.92
compare R < 0.7:     yes    no     yes    yes    no
spike s[t]:           1      0      1      1      0        -> 3 spikes in 5 steps (expected 3.5)
```

**Actual implementation:** the same comparison for all 784 pixels and all 25 timesteps at once, producing a 25 × 784 matrix. For a typical test image the number of input spikes is around 1,800–2,800 (`[REPORT]`: 2,597 on average per test image; for test image 0 with seed 3,000,000: 1,838 `[CHECKPOINT-time computation]`).

---

## 5. Weight Matrix

**Object.** `LIFLayer.W` (`src/lif_model.py`), a float32 tensor of shape **(784, 100)**. `[CODE]`

```text
                 Hidden neurons
          N1     N2     N3   ...   N100
Pixel 1   W[0,0] W[0,1] W[0,2]      W[0,99]
Pixel 2   W[1,0] ...
Pixel 3
...
Pixel 784 W[783,0] ...             W[783,99]
```

- **Entry `W[j, i]`:** strength of the connection from input pixel j to hidden neuron i. A spike of pixel j adds `W[j, i]` to the input current of neuron i at that timestep.
- **Row j:** all outgoing weights of one pixel (to the 100 neurons).
- **Column i:** all 784 incoming weights of hidden neuron i. After STDP learning, a column viewed as a 28 × 28 image looks like a digit prototype (the dashboard's Phase-3 tab shows exactly this).
- `W` is not trained by gradients (`requires_grad` is False; training runs under `torch.no_grad`). It is modified only by the STDP update and the normalization (sections 16 and 18).
- `W` is the only weight matrix of the hidden layer. The readout has its own, separate matrix `R` (section 23).

**Number of weights:** 784 × 100 = 78,400. `[DERIVED]`

---

## 6. Initial Weights

Code: `src/lif_model.py → LIFLayer.reset(seed)` (lines 33–38). `[CODE]`

```python
g = torch.Generator().manual_seed(seed)
w = torch.rand(n_in, n_hid, generator=g)              # Uniform[0,1), shape (784, 100)
self.W = w * (w_norm / w.sum(0, keepdim=True))        # every column sums to w_norm = 78.4
self.theta = torch.zeros(n_hid)                       # adaptive thresholds start at 0
```

- Random positive weights, then every column is rescaled so that its 784 weights sum to 78.4. For seed 0: mean weight 0.100, minimum 1.4e-6, maximum 0.211. `[CHECKPOINT-time computation]`
- The seed is `cfg["seed"]` (0). The same seed gives the same W.
- `theta` (the adaptive threshold bonus) starts at 0 for all neurons.
- **When:** `LIFLayer.__init__` calls `reset`. In the dashboard training job (`_stdp_run`, `src/app_server.py` line 124) `STDP_LAYER.reset(seed)` is called at the start of every training run.
- **Confirmed by the code: W is initialized once per training run, before the first image, and is then updated across the 5,000 training samples. It is NOT re-initialized for each image.**
- The "untrained control" used in the evaluation is exactly this initial layer (random W, theta = 0).

---

## 7. Weighted Input

Code: `LIFLayer.step`, line 44: `current = s_in @ self.W`. `[CODE]`

**Equation.**

```text
I_i[t] = Σ_j  s_in[t, j] · W[j, i]          i = 1..100,  j = 1..784
```

In matrix form: `I[t] = s_in[t] @ W`, shapes `(784,) @ (784, 100) → (100,)`.

- `s_in[t, j]` is 0 or 1, so `I_i[t]` is simply the sum of the weights `W[j, i]` of those pixels that spiked at timestep t.
- Silent pixels contribute nothing; a spiking pixel contributes its weight to every hidden neuron in proportion to the connection strength.

**TOY EXAMPLE — 3 inputs, 2 hidden neurons.**

```text
W (3 × 2)            neuron A   neuron B
  input 1              0.8        0.1
  input 2              0.5        0.9
  input 3              0.1        0.7

spikes at this step:   s = [1, 1, 0]

I_A = 1·0.8 + 1·0.5 + 0·0.1 = 1.3
I_B = 1·0.1 + 1·0.9 + 0·0.7 = 1.0
```

**Zoom out.**

```text
Toy:     3 inputs × 2 hidden neurons    -> W is 3 × 2,    I has 2 values
Actual:  784 inputs × 100 hidden neurons -> W is 784 × 100, I has 100 values (per timestep)
```

Typical size `[CHECKPOINT-time computation]`: for test image 0 about 70–80 of the 784 pixels spike at a timestep (72, 79 and 71 at the three winner timesteps of section 21).

---

## 8. LIF Neuron

Code: `LIFLayer.step`, lines 44–45: `u = beta * u + current`. `[CODE]`

**Equation.**

```text
u_i[t] = beta · u_i[t-1] + I_i[t]            beta = 0.9
```

| Symbol | Meaning |
|---|---|
| `u_i[t]` | Membrane potential of hidden neuron i at timestep t (the value that is compared with the threshold) |
| `beta` (0.9) | Leak: 90 % of the previous potential is kept; 10 % leaks away each step |
| `u_i[t-1]` | Potential carried over from the previous step. It is the value AFTER the reset of the previous step |
| `I_i[t]` | Input current from section 7 |

- `u` is a vector of 100 values; it starts at all zeros at the beginning of every image (`torch.zeros(n_hid)` in `run`, `spike_counts`, `train_sample`).
- It is a temporary state. It is not stored in the checkpoint.
- With constant input I, u would converge to `I / (1 − 0.9) = 10 × I` `[DERIVED]`; in this implementation u rarely gets there because the winner reset clears it.

**TOY EXAMPLE.**

```text
beta = 0.9,   previous membrane u[t-1] = 10,   input I[t] = 7
u[t] = 0.9 × 10 + 7 = 16
```

**Actual implementation:** the same update for all 100 neurons simultaneously, 25 times per image.

---

## 9. Membrane Potential vs STDP Trace (two different state variables)

| State | Purpose | Depends on | Used for | Size | Exists at |
|---|---|---|---|---|---|
| membrane potential `u` | Neuron dynamics | previous `u` (after reset) + input current `I[t] = s_in[t] @ W` | Deciding whether a hidden neuron fires | one value per HIDDEN neuron, (100,) | training and inference |
| STDP trace `trace` | Learning history of the inputs | previous `trace` + current input spikes: `trace = 0.8·trace + s_in[t]` | Size and sign of the weight change | one value per INPUT pixel, (784,) | training only |

- The membrane lives on the hidden side and is reset whenever a winner spikes. The trace lives on the input side and is never reset by hidden spikes; it is only reset to zero at the start of each image.
- The membrane uses the weights; the trace does not (it depends only on the input spikes).
- They have different decay constants (0.9 vs 0.8) and different roles. They must not be merged.

---

## 10. Threshold and Spike Generation

Code: `LIFLayer.step` lines 46–47: `thr = threshold + self.theta`, `fired = u >= thr`. `[CODE]`

**Threshold formula.**

```text
thr_i = learning.threshold + theta_i  =  15 + theta_i
```

- `theta_i` is the adaptive bonus of neuron i (shape (100,), initially 0, grows by 0.5 each time neuron i wins; section 17).
- In training and inference the base threshold is 15 (`learning.threshold`), not the 50 of `neuron.threshold`.

**Spike condition.**

```text
u_i < thr_i   ->  neuron i does NOT fire
u_i >= thr_i  ->  neuron i is a CANDIDATE to spike
```

- "Candidate" is the right word: because of winner-take-all, a neuron that crossed its threshold does not necessarily emit a spike (section 11).
- The output spike of the layer is binary (0 or 1).

**TOY EXAMPLE.**

```text
u = 16, theta = 0   -> thr = 15       16 >= 15  -> candidate
u = 16, theta = 2   -> thr = 17       16 <  17  -> no spike
```

The second line shows the effect of the adaptive threshold: the same input becomes insufficient after the neuron has won a few times.

---

## 11. Winner-Take-All

Code: `LIFLayer.step` lines 48–53. `[CODE]`

```python
if wta:
    s = torch.zeros_like(u)
    if fired.any():
        winner = torch.where(fired, u - thr, torch.full_like(u, -1e9)).argmax()
        s[winner] = 1.0
```

**Rule.** If at least one neuron has `u_i >= thr_i`, the winner is the neuron with the largest **margin** `u_i - thr_i` among those that crossed their threshold. Only the winner gets output spike 1; all other neurons get 0. If no neuron crossed, nobody spikes. Ties: `torch.argmax` returns one index; the first index in the observed environment (the code does not specify tie handling). `[CODE]`

**Why it exists here.** WTA is a form of lateral inhibition: it prevents several neurons from firing and learning the same input pattern at the same time. Together with the adaptive threshold it spreads the learning over different neurons (docstring of `src/lif_model.py` and `src/stdp.py`).

**TOY EXAMPLE.**

```text
threshold = 15, theta = 0 for all

Neuron A: u = 17      margin = 17 - 15 = 2
Neuron B: u = 20      margin = 20 - 15 = 5   <- largest margin: WINNER
Neuron C: u = 16      margin = 16 - 15 = 1

Output spikes: A = 0, B = 1, C = 0
```

With adaptive thresholds, theta = [0, 6, 0] (neuron B has already won often): `thr = [15, 21, 15]`, B no longer crosses (20 < 21), margins A = 2, C = 1, so **A wins**. (Both toy results were produced with `LIFLayer.step`.)

**What happens to the others.**
- Winner: spike = 1, then reset, and (during training) its column is updated.
- Non-winners that also crossed the threshold: no spike, no learning at this step; their membranes are reset too (section 12).
- Neurons below threshold: nothing.

---

## 12. Reset

Code: in WTA mode, `LIFLayer.run` line 73–74 and `spike_counts` line 102, and `STDPTrainer.train_sample` line 56. `[CODE]`

```text
if there was a winner at this timestep:   u <- 0   for ALL 100 neurons
else:                                      u unchanged, keeps integrating
```

```text
Before firing: u evolves with leak + input
        ↓
threshold crossing by one or more neurons
        ↓
WTA picks the winner (largest margin)
        ↓
winner spikes (1), others 0
        ↓
ALL membranes set to 0   (not only the winner's; not "u - threshold")
        ↓
next timestep starts from u = 0 (if there was a winner) or from the unchanged u (if not)
```

- The recorded membrane value `u` returned by `step` is the value BEFORE the reset (used for thresholding and for the dashboard's membrane plot).
- The Phase-2 demo (`wta=False`) uses a different reset ("subtract" or "zero", per `neuron.reset`) that applies per neuron; that path is not used in STDP training or in the classification pipeline (section 2.2).
- The trace and `theta` are not touched by the reset.

---

## 13. One Complete Timestep

Inference version first (no learning), in the order of `spike_counts` (`lif_model.py` lines 94–102):

```text
Input spikes s_in[t]            (784, 0/1)
        ↓  @ W
Weighted input I[t]             (100)
        ↓  u = 0.9·u + I
LIF update u[t]                 (100)
        ↓  thr = 15 + theta ;  fired = (u >= thr)
Threshold
        ↓  winner = argmax over fired of (u - thr)
WTA
        ↓
Winner spike  s_h[t]            (100, at most one 1)
        ↓  if any spike: u = 0 for all neurons
Reset
        ↓  counts += s_h[t]
Next timestep
```

Training version (`STDPTrainer.train_sample`, `stdp.py` lines 45–56) adds two steps and has this exact order inside one timestep:

```text
1. trace = 0.8·trace + s_in[t]                      (all 784 pixels, BEFORE the LIF step)
2. I = s_in[t] @ W   (with the CURRENT W, before this step's update)
3. u = 0.9·u + I ;  fired = u >= 15 + theta ;  WTA picks winner j (or nobody)
4. if there is a winner j:
       W[:, j] <- clamp( W[:, j] + lr·(trace - x_target)·(w_max - W[:, j]), 0, w_max )
       theta[j] += 0.5
       u <- 0 (all neurons)
5. next timestep (uses the updated W[:, j] and theta[j])
```

**Relationships.** The spikes drive the weighted input; the input drives the membrane; the membrane decides the candidates; WTA reduces the candidates to one winner; the winner is the only neuron that is reset-triggering and learning; its learning uses the input trace, not the membrane; the updated weights change the next timesteps' currents.

**TOY EXAMPLE — 3 inputs, 2 hidden neurons, T = 3 (inference only).** `beta = 0.9`, base threshold 1.0, `theta = [0.2, 0.0]` so `thr = [1.2, 1.0]`.

```text
W = [[0.8, 0.1],
     [0.5, 0.9],
     [0.1, 0.7]]            spikes: t0 = [1,0,0]   t1 = [1,1,0]   t2 = [0,1,1]

t0: I = [0.8, 0.1]            u = [0.8, 0.1]                      nobody >= thr      -> no spike
t1: I = [1.3, 1.0]            u = 0.9*[0.8,0.1] + I = [2.02, 1.09]
                              both >= thr; margins = [0.82, 0.09]  -> winner = neuron 0; u <- [0, 0]
t2: I = [0.6, 1.6]            u = [0.6, 1.6]
                              neuron 0: 0.6 < 1.2 no;  neuron 1: 1.6 >= 1.0 yes -> winner = neuron 1; u <- [0, 0]

spike counts = [1, 1]
```

---

## 14. STDP

Code: `src/stdp.py → STDPTrainer.train_sample` (lines 38–58). `[CODE]`

**Why STDP.** To learn the input→hidden weights `W` without labels and without backpropagation, so that the hidden neurons become detectors of recurring input patterns (digit-like prototypes).

**Facts from the code.**
- **When:** inside the timestep loop, at every timestep in which a winner exists. Not at every timestep (only when some neuron crossed its threshold), and not after the image as a whole (except the normalization).
- **Labels:** never used in this stage. The training loop does not even pass labels (`_stdp_run` uses `X = _splits["train"][0]`).
- **Which neuron:** only the winner `j` of that timestep.
- **Which weights:** only the winner's column `W[:, j]`, i.e. its 784 incoming weights. All other columns are unchanged at that step.
- **Signal:** the weight change depends on the input trace (how recently each pixel spiked) and on the current weight; it uses no error signal and no gradient.
- **Is there an optimizer or backprop?** No.

**Equation.**

```text
W[:, j]  <-  clamp( W[:, j]  +  lr · (trace - x_target) · (w_max - W[:, j])^mu ,  0,  w_max )
theta[j] <-  theta[j] + theta_plus
```

with `lr = 0.02`, `x_target = 2.0`, `w_max = 1.0`, `mu = 1.0` (so the last factor is `(1 − W)`), `theta_plus = 0.5`. All operations are element-wise over the 784 entries of the column.

---

## 15. STDP Trace

Code: `stdp.py` line 47: `trace = self.trace_decay * trace + s_in`. `[CODE]`

```text
trace[t, j] = 0.8 · trace[t-1, j] + s_in[t, j]          trace[-1, j] = 0
```

| Symbol | Meaning |
|---|---|
| `trace[t, j]` | "How recently and how often did input pixel j spike", one number per input pixel, shape (784,) |
| `0.8` | `learning.trace_decay`: the trace keeps 80 % of its value each step |
| `s_in[t, j]` | the input spike of pixel j at timestep t (0 or 1) |

- The trace starts at all zeros at the beginning of each image and is NOT reset by hidden spikes.
- It is updated at every timestep (not only at winner timesteps), before the LIF step of the same timestep, so it already includes the spikes of the current timestep.
- It rises by 1 on a spike and decays geometrically otherwise. Maximum value 5 (spike at every step).
- Steady-state expectation for a pixel with intensity p: about `p / (1 − 0.8) = 5p`; this equals `x_target = 2` at `p = 0.4` `[DERIVED]`. Early in an image the trace has not built up yet (it starts from 0).

**TOY EXAMPLE — one pixel, 3 timesteps.**

```text
spikes:   t1 = 1    t2 = 0    t3 = 1
trace:    t1 = 0.8·0   + 1 = 1.0
          t2 = 0.8·1.0 + 0 = 0.8
          t3 = 0.8·0.8 + 1 = 1.64
```

---

## 16. STDP Weight Update

```text
W[:, j]  <-  clamp( W[:, j] + lr · (trace − x_target) · (w_max − W[:, j]) , 0, w_max )
```

Meaning of the parts, per input pixel k of the winner's column:

| Part | Role |
|---|---|
| `lr` = 0.02 | Overall step size |
| `trace[k] − x_target` | Sign and size of the change. Pixel k fired recently (`trace > 2`) → positive → the weight grows. Pixel k was quiet (`trace < 2`) → negative → the weight shrinks |
| `w_max − W[k, j]` | Soft bound: the closer the weight is to `w_max`, the smaller the change (in either direction). A weight near 1 changes little; a small weight changes by up to about `lr·|trace − x_target|` |
| `clamp(·, 0, w_max)` | After the change, weights are kept in [0, 1] |

**Important implementation details.**
- The weights `W[:, j]` used to compute the update are the current ones (`col = layer.W[:, j]`); the update is written back immediately (`layer.W[:, j] = (col + dw).clamp(0.0, self.w_max)`), so later timesteps in the same image use the updated column.
- The trace at that timestep includes the current spike.
- If no neuron wins at a timestep, nothing is updated.
- Because of the clamp, a weight cannot go below 0; saved checkpoint: 60,808 of the 78,400 weights are exactly 0 after one epoch `[CHECKPOINT]`.

**TOY EXAMPLE.** `lr = 0.02, x_target = 2, w_max = 1`, current weight `W = 0.3`.

```text
OLD WEIGHT  W = 0.3      (w_max - W = 0.7)

trace = 5.0  (pixel spiked at every step):  dW = 0.02 · (5.0 - 2) · 0.7 = +0.0420   ->  NEW W = 0.3420
trace = 1.64 (as in the trace toy):         dW = 0.02 · (1.64 - 2) · 0.7 = -0.00504  ->  NEW W = 0.29496
trace = 0    (pixel was silent):            dW = 0.02 · (0 - 2) · 0.7 = -0.0280     ->  NEW W = 0.2720
```

Pixels that are active in the images that make this neuron win are pushed up; pixels that are silent are pushed down. Over many images the column becomes a template of the digits the neuron wins for.

**Actual implementation:** the same arithmetic on all 784 entries of the winner column at once.

---

## 17. Adaptive Threshold / Homeostasis

Code: `stdp.py` line 55: `layer.theta[j] += self.theta_plus`; used in `LIFLayer.step` line 46: `thr = threshold + self.theta`. `[CODE]`

- **Why:** a neuron that wins repeatedly becomes harder to win again, so other neurons get a chance to win and learn other patterns. Without it a few neurons could dominate.
- **When:** at every timestep in which neuron j is the winner, during training only.
- **Update:** `theta_j ← theta_j + 0.5` (`learning.theta_plus`). There is no decay of `theta` in the implementation.
- **Effect on firing:** the effective threshold of neuron j rises from 15 to `15 + theta_j`.
- **Persistence:** `theta` persists across images and is saved with `W` in the checkpoint; it is frozen during inference but still used in the threshold.

**TOY EXAMPLE.**

```text
theta = 0   -> thr = 15
after 1 win -> theta = 0.5  -> thr = 15.5
after 40 wins -> theta = 20 -> thr = 35
```

**Saved model `[CHECKPOINT]` (dashboard run of 2026-11-30, seed 0, 5,000 images):** `theta` ranges from 163.0 to 247.0, mean 201.1, so the effective thresholds are about 178–262, much larger than the base 15. The mean `theta` grew from 9.3 after the first 100 images to 201.1 at the end (`results/stdp/result.json` history).

---

## 18. Weight Normalization

Code: `stdp.py` line 57: `layer.W *= layer.w_norm / layer.W.sum(0, keepdim=True).clamp_min(1e-8)`. `[CODE]`

**Equation, for every hidden neuron k (every column):**

```text
W[:, k]  <-  W[:, k] × ( w_norm / Σ_j W[j, k] )          w_norm = 78.4
```

**When and where:**
- **After every training image, once, after all 25 timesteps** (not after every timestep and not after every update).
- **Applied to ALL 100 columns**, not only to the winners. Columns that never changed in this image are already at sum 78.4, so for them it is a numerical no-op.
- Not applied during inference.
- `theta` is not normalized.
- `clamp_min(1e-8)` protects against division by zero.

**TOY EXAMPLE.**

```text
W[:, k] = [0.2, 0.5, 0.1]     sum = 0.8       target = 1.2
factor = 1.2 / 0.8 = 1.5
new W[:, k] = [0.3, 0.75, 0.15]               sum = 1.2
```

**Actual implementation:** the same for 784-dimensional columns with target 78.4.

**Consequences `[DERIVED]` and `[CHECKPOINT]`:**
- During an image, after STDP updates, a winner's column sum drifts away from 78.4 (potentiation and depression do not cancel); the end-of-image normalization restores it. Within the image, later timesteps use the un-normalized column.
- Because the clamp to `w_max = 1` is applied BEFORE the normalization, normalization can push a weight above 1: in the saved model the largest weight is 1.0526 and 224 weights are above 1 (all column sums are 78.400).

**TOY EXAMPLE — one complete `train_sample` on a tiny layer (computed with the real `STDPTrainer`).** 2 inputs, 2 hidden neurons, base threshold 0.5, `w_norm = 1`, `W = [[0.6, 0.2],[0.2, 0.6]]`, spikes `t0 = [1,0], t1 = [1,0], t2 = [0,0]`.

```text
t0: trace = [1, 0].  I = W[0,:] = [0.6, 0.2].  u = [0.6, 0.2].  thr = [0.5, 0.5].
    only neuron 0 crosses -> winner 0.
    dW[:,0] = 0.02·(trace - 2)·(1 - W[:,0]) = [0.02·(-1)·0.4, 0.02·(-2)·0.8] = [-0.008, -0.032]
    W[:,0] = [0.592, 0.168].  theta[0] = 0.5.  u <- 0.
t1: trace = [1.8, 0].  I = [0.592, 0.2].  thr = [1.0, 0.5].  nobody crosses.
t2: no input.  u decays.  nobody crosses.
end of image: normalize each column to sum 1:
    column 0: sum 0.76 -> x1.3158 -> [0.7789, 0.2211]
    column 1: [0.2, 0.6], sum 0.8 -> x1.25 -> [0.25, 0.75]
result: spikes = 1,  W = [[0.7789, 0.25],[0.2211, 0.75]],  theta = [0.5, 0]
```

---

## 19. Complete Training Loop

Code: `src/app_server.py → _stdp_run (lines 116–158)`; an equivalent re-implementation without the web server is `experiments/plaintext/pipeline.py → stdp_train`. `[CODE]`

```text
Initialize W (784×100, random, columns sum 78.4) and theta = 0       seed = 0
      ↓
for each of the 5,000 training images, in a shuffled order:          randperm(5000), generator seed 0
      ↓
   Encode:  torch.manual_seed(seed·100003 + k);  spikes = rate_encode(image, 25)     (k = 0,1,2,...)
      ↓
   u = 0 (100),  trace = 0 (784)                                      fresh for every image
      ↓
   for t in 0..24:   trace update → LIF → WTA → [if winner: STDP on its column, theta += 0.5, u = 0]
      ↓
   Normalize every column of W to sum 78.4
      ↓
   W₁, W₂, ... (W and theta carry over to the next image)
      ↓
Final W, final theta   →  saved as {"W": (784,100), "theta": (100,)}  in results/stdp/model.pt
                           plus results/stdp/result.json (samples, seconds, history)
```

| Question | Answer from the code |
|---|---|
| Number of training images | 5,000 (`data.num_train`), taken from the MNIST training set |
| Epochs | 1 (`learning.epochs`); `_stdp_run` loops `for _ in range(learn["epochs"])` over a fresh shuffle each epoch |
| Shuffled? | Yes: `torch.randperm(len(X), generator=order_gen)`, `order_gen` seeded with `cfg["seed"]` |
| Per-image encoding seed | `torch.manual_seed(cfg["seed"] * 100003 + k)` where k counts images processed so far (for seed 0: k itself) |
| When does W change? | At every timestep with a winner (winner column only) and once per image (normalization of all columns) |
| When does theta change? | At every timestep with a winner (winner's entry, +0.5) |
| Per-image state | `u` and `trace` are re-initialized to zeros for every image |
| Persistent state | `W`, `theta` |
| Labels used? | No, never in this stage |
| Readout trained here? | No. It is trained afterwards in a separate stage with `W` frozen (section 23) |
| What is saved | `results/stdp/model.pt` (`W`, `theta`) and `result.json`; the readout is saved separately in `results/readout/model.pt` (`W`, `b`) and `metrics.json`. The code never uses the name "W_final": the saved `W` of the STDP checkpoint is the final hidden weight matrix |

**Observed training progress `[CHECKPOINT]`** (`result.json` history, groups of 100 images): average hidden spikes per training image fell from 18.6 (first 100 images) to 4.2 (last 100); mean `theta` rose from 9.3 to 201.1. `[REPORT]` average over 5 seeds: 8.03 timesteps with a winner per training image.

---

## 20. Training vs Inference

| Component | Training (STDP stage) | Inference (feature extraction + readout) |
|---|---|---|
| Input images | 5,000 training images, shuffled, labels ignored | Training/validation/test images, in order; labels used only for the readout loss and the final metrics |
| Encoding | `rate_encode`, T = 25, seed `cfg.seed·100003 + k` | `rate_encode`, T = 25; seeds 1,000,000 (train), 2,000,000 (val), 3,000,000 (test) for batches of 500 images (`_encode_batch(X[i:i+500], seed + i)`); the dashboard's single-image view uses `index·1000 + resample` |
| `W` | Changes (STDP + normalization) | Fixed (frozen copy of the layer) |
| `theta` | Changes (+0.5 per win) | Fixed, but still part of the threshold |
| LIF update | Yes | Yes, identical equation, beta = 0.9 |
| Threshold | 15 + theta | 15 + theta (same) |
| WTA | Yes | Yes (same rule, batched in `spike_counts`) |
| Reset | All membranes → 0 after a winner | Same |
| Trace | Yes | Not computed |
| STDP update | Yes | No |
| Weight normalization | Once per image | No |
| Readout | Not involved | Training: Adam on features of the 5,000 training images; test: `argmax(f @ R + b)` |
| Output | Number of winning timesteps (progress only); final `W`, `theta` | Spike counts → features → scores → class |

---

## 21. Spike Counts

Code: `LIFLayer.spike_counts` (lines 82–103) and `_features` in `src/app_server.py` (lines 206–217). `[CODE]`

```text
hidden spikes over T = 25 timesteps       (one 0/1 per neuron per step, at most one 1 per step)
        ↓  sum over time
spike count per hidden neuron              count_i ∈ {0, ..., 25}
        ↓  / T
normalized count (feature)                 f_i = count_i / 25
```

- Because of WTA, the total number of hidden spikes of an image is at most 25 (`Σ_i count_i ≤ 25`).
- `spike_counts` processes a batch `(T, B, 784)` and returns `(B, 100)`; it uses the same rule as the single-image WTA `run`. (`tests/test_readout.py` compares the two.)

**TOY EXAMPLE.** Using the T = 3 toy of section 13, counts = [1, 1] → features `f = [1/3, 1/3] = [0.3333, 0.3333]`.

**Real example `[CHECKPOINT]`.** Test image 0 (label 7), encoded with seed 3,000,000: hidden neuron 8 wins at t = 6, 13 and 20; every other neuron has count 0. So `count_8 = 3`, `f_8 = 3 / 25 = 0.12`, all other features 0. (At t = 13 three neurons crossed the threshold and neuron 8 had the largest margin.)

---

## 22. Feature Vector

- **Dimension:** 100, one entry per hidden neuron. `[CODE]`
- **Meaning of entry i:** the fraction of the 25 timesteps in which hidden neuron i was the winner for this image.
- **Typical content:** very sparse. On average about 4.0 hidden spikes per test image and 99.6 of the 100 neurons fire for at least one test image `[REPORT]`; so a typical feature vector has a few non-zero entries (often one neuron with several spikes).
- **What is lost:** the exact timing of the spikes. Only how often each neuron won is kept; the compression from a 25 × 100 spike raster to 100 numbers is intentional.
- **Next:** the features of the 5,000 training images (with labels) train the readout; the features of the 10,000 test images are classified by it.

---

## 23. Readout

Code: `src/readout.py → LinearReadout` (lines 13–43); trained by `_fit_and_test` (`app_server.py` lines 220–229) and `_readout_run` (232–276). `[CODE]`

| Item | Implementation |
|---|---|
| Model | Linear softmax classifier: `scores = X @ W + b` |
| `R` (called `W` inside `LinearReadout`) | shape (100, 10), initialized to zeros, `requires_grad=True` |
| `b` | shape (10,), initialized to zeros |
| Initialization comment | Zero start is fine because softmax regression is convex |
| Input | features `f = counts / 25`, shape (B, 100) |
| Loss | `F.cross_entropy(scores, y)` |
| Optimizer | Adam, `lr = 0.05` (`readout.lr`) |
| Steps | 300 full-batch steps over the 5,000 training features (`readout.epochs`) |
| Logging | train/validation loss and accuracy every 10 steps (validation: 1,000 images) |
| Hidden `W` | Frozen (a copy of the STDP layer); the readout does not change it |
| Labels | Used here (the only place in the SNN pipeline) |
| Saved | `results/readout/model.pt` = `{"W": (100,10), "b": (10,)}`, `metrics.json` |
| Control | The same readout procedure on the UNTRAINED hidden layer (random `W`, theta = 0), to show what STDP contributes |

```text
100 features f
      ↓   × R   (100 × 10)
10 weighted sums
      ↓   + b   (10)
10 scores z
```

**TOY EXAMPLE — 2 features, 3 classes (computed with `LinearReadout`).**

```text
f = [0.3333, 0.3333]
R = [[ 2.0, -1.0, 0.0],
     [-0.5,  1.5, 0.5]]
b = [0.1, 0.0, -0.1]

z_0 = 0.3333·2.0  + 0.3333·(-0.5) + 0.1  = 0.6000
z_1 = 0.3333·(-1.0) + 0.3333·1.5  + 0.0  = 0.1667
z_2 = 0.3333·0.0  + 0.3333·0.5   - 0.1  = 0.0667
```

**Actual implementation:** 100 features, 10 classes, 1,000 weights + 10 biases.

---

## 24. Final Prediction

```text
z = f @ R + b            (10 scores / logits)
prediction = argmax(z)   (integer 0..9)
```

- **Accuracy and macro-F1 use only the `argmax` of the raw scores** (`LinearReadout.predict`, `classification_metrics` in `readout.py`). No probabilities are needed.
- **Softmax** appears in two places: inside `F.cross_entropy` while training the readout, and in `readout_predict` of the dashboard (`app_server.py` line 300), where `torch.softmax(scores)` is displayed as "probs" for one image. That display is a transformation of the same scores; it does not change the prediction. No calibration of these probabilities was measured, so they should not be presented as calibrated probabilities.
- Ties in `argmax`: not specified (torch returns one of the maximal indices).

**TOY EXAMPLE (continuing section 23).**

```text
raw scores   z = [0.6000, 0.1667, 0.0667]     <- what the code ranks
softmax(z)   = [0.4474, 0.2901, 0.2625]       <- display only
prediction   = argmax(z) = class 0
```

**Real example `[CHECKPOINT]`, test image 0 (label 7).** Hidden neuron 8 has `theta = 199.5` (effective threshold 214.5). `R[8, :] = [-9.44, -10.44, -10.20, -10.17, -9.21, -9.92, -10.01, +9.79, -10.22, -6.00]`.

```text
f_8 = 0.12, all other features 0
z_c = 0.12 · R[8, c] + b_c
z   = [-1.66, -0.99, -1.16, -1.17, -1.11, -1.02, -1.37, +1.22, -1.32, -0.89]
softmax display = [0.031, 0.060, 0.051, 0.050, 0.053, 0.058, 0.041, 0.547, 0.043, 0.066]
prediction = 7   (correct)
```

The readout learned, from labeled examples, that neuron 8 (which STDP made respond to 7-like images without labels) should vote for class 7.

---

## 25. One Image — Complete Journey

```text
IMAGE (e.g. a "7")
 ↓
28×28 pixels, uint8
 ↓  reshape + /255
784 values p_j in [0,1]
 ↓  (no other normalization)
rate encoding: for t in 0..24, for each pixel j: spike if rand < p_j
 ↓
25×784 binary spike train
 ↓  at each timestep:
 │   (training only) trace = 0.8·trace + s_in[t]        # 784 input traces
 │   I = s_in[t] @ W                                    # W: 784×100
 │   weighted input I (100)
 │   u = 0.9·u + I                                      # membrane potential (100)
 │   thr = 15 + theta ; fired = (u >= thr)              # threshold
 │   winner = argmax_{fired}(u - thr) ; one spike or none   # WTA
 │   if winner: u = 0 for all neurons                   # reset
 │   (training only, if winner j:)
 │       W[:,j] += 0.02·(trace − 2)·(1 − W[:,j]), clamp [0,1]    # STDP update
 │       theta[j] += 0.5                                          # adaptive threshold
 │   next timestep
 ↓  after the 25 timesteps
 │   (training only) normalize every column of W to sum 78.4
 │   → next training image continues with the updated W and theta
 ↓
 (after all 5,000 training images: FINAL hidden model {W, theta}, frozen)
 ↓
 test image: same encoding + the frozen layer, no trace, no STDP, no normalization
 ↓
hidden spike counts (100) → / 25 → feature vector f (100)
 ↓  f @ R + b
10 scores
 ↓  argmax
PREDICTION (digit 0..9)
```

---

## 26. Tensor / Matrix Dimension Table

| Object | Shape | Meaning |
|---|---|---|
| image (raw) | (28, 28), uint8 | MNIST digit |
| flattened image `p` | (784,) float32 in [0,1] | pixel intensities; batch version (N, 784) |
| random numbers `R` | (25, 784) | uniform draws for encoding |
| spike train `s_in` | (25, 784) float 0/1 (batched: (25, B, 784)) | input spikes |
| `W` | (784, 100) | input→hidden weights, `W[j, i]` pixel j → neuron i |
| input current `I[t]` | (100,) | `s_in[t] @ W` |
| membrane potential `u` | (100,) (batched: (B, 100)) | temporary state, reset to 0 per image |
| `theta` | (100,) | adaptive threshold bonus, persistent |
| effective threshold `thr` | (100,) | `15 + theta` |
| trace | (784,) | STDP input trace, per image, training only |
| hidden spikes per step `s_h[t]` | (100,) | at most one 1 |
| hidden spike train | (25, 100) | all `s_h[t]` stacked (what `run` returns as `spikes`) |
| spike counts | (100,) (batched: (B, 100)) | sum over time |
| feature vector `f` | (100,) | counts / 25 |
| `R` | (100, 10) | readout weights |
| `b` | (10,) | readout bias |
| scores `z` | (10,) | logits |
| prediction | scalar int 0..9 | argmax |

Parameter counts `[DERIVED]`: `W` 78,400; `theta` 100 (a state variable, not a gradient-trained parameter); `R` 1,000; `b` 10. Biases in the hidden layer: none.

---

## 27. What Changes vs What Stays Fixed

| Item | Random? | Temporary / persistent | Learned? | Frozen at inference? | Notes |
|---|---|---|---|---|---|
| Input image | — | per sample | no | — | from the dataset |
| Input spikes | random (seeded) | recomputed for each image (and each resample) | no | — | different seeds in training and in feature extraction |
| Membrane potential `u` | no | temporary, zero at the start of every image, reset after winners | no | — | not saved |
| STDP trace | no | temporary, zero at the start of every image, training only | no | — | not saved |
| `W` initial values | random (seed 0) | initial only | — | — | columns sum to 78.4 |
| `W` | — | persistent across images | yes, by STDP | yes | saved as `W` in `results/stdp/model.pt` |
| `theta` | starts at 0 | persistent across images | yes (+0.5 per win) | yes (still used in the threshold) | saved with `W` |
| Hyperparameters (beta, lr, ...) | no | fixed | no | — | from the YAML |
| Readout `R`, `b` | start at 0 | persistent | yes, by Adam + cross-entropy | yes (after training) | saved in `results/readout/model.pt` |
| Labels | — | — | — | — | used only for the readout loss, validation monitoring and evaluation metrics; never by STDP |

---

## 28. Important Equations

| # | Equation | Variables | Purpose | Where in the pipeline |
|---|---|---|---|---|
| 1 | `p_j = pixel_j / 255` | pixel in 0..255 | normalize intensity | input |
| 2 | `s_in[t,j] = 1[ R[t,j] < p_j ]`, `R ~ U[0,1)` | R random, p intensity | rate encoding | encoder |
| 3 | `I_i[t] = Σ_j s_in[t,j] · W[j,i]` | W weights | weighted input current | every timestep |
| 4 | `u_i[t] = 0.9 · u_i[t-1] + I_i[t]` | beta = 0.9 | leaky integration | every timestep |
| 5 | `thr_i = 15 + theta_i` | theta adaptive | firing threshold | every timestep |
| 6 | `fired_i = 1[ u_i ≥ thr_i ]` | | candidates | every timestep |
| 7 | `winner = argmax_{i: fired_i} (u_i − thr_i)` ; `s_h[winner] = 1` | margin = u − thr | winner-take-all | every timestep |
| 8 | `u ← 0` (all neurons) if a winner exists | | reset | every timestep |
| 9 | `trace[t] = 0.8 · trace[t-1] + s_in[t]` | decay 0.8 | input memory | training |
| 10 | `W[:,j] ← clamp( W[:,j] + 0.02 · (trace − 2) · (1 − W[:,j]), 0, 1 )` | j = winner | STDP | training, at winner timesteps |
| 11 | `theta_j ← theta_j + 0.5` | | homeostasis | training, at winner timesteps |
| 12 | `W[:,k] ← W[:,k] · 78.4 / Σ_j W[j,k]` | all columns k | normalization | training, once per image |
| 13 | `count_i = Σ_t s_h[t,i]` ; `f_i = count_i / 25` | | spike-count feature | after the 25 steps |
| 14 | `z = f @ R + b` | | readout scores | classification |
| 15 | `ŷ = argmax_c z_c` | | prediction | classification |
| 16 | `loss = cross_entropy(z, y)`; Adam, lr 0.05, 300 full-batch steps | | readout training | readout stage only |

---

## 29. Code-to-Concept Mapping

| Concept | File → function (lines) | What it does |
|---|---|---|
| Configuration | `configs/experiment_config.yaml`; `src/config_loader.py → load_config` | all hyperparameters |
| Load MNIST, normalization | `src/data.py → load_mnist` (10–13) | `/255`, flatten |
| Train/val/test split | `src/data.py → make_splits` (16–27) | seeded permutation, 5000/1000/10000 |
| Rate encoding | `src/encoding.py → rate_encode` (9–33) | `rand < intensity` |
| Weight matrix and initialization | `src/lif_model.py → LIFLayer.__init__, reset` (24–38) | `W` (784×100), column sum 78.4, `theta = 0` |
| Weighted input, LIF update, threshold, WTA | `src/lif_model.py → LIFLayer.step` (40–55) | `current = s_in @ W`, `u = beta·u + current`, `thr = threshold + theta`, winner |
| Full single-image run (with reset) | `src/lif_model.py → LIFLayer.run` (57–80) | loop over T; WTA reset (73–74); non-WTA "subtract"/"zero" reset (75–78) |
| Spike counts (batched inference) | `src/lif_model.py → LIFLayer.spike_counts` (82–103) | same WTA rule for a batch, returns counts |
| STDP trace, update, theta, normalization | `src/stdp.py → STDPTrainer.train_sample` (38–58) | trace (47), step (48), column update (52–54), theta (55), reset (56), normalization (57) |
| STDP training loop | `src/app_server.py → _stdp_run` (116–158) | shuffle, encode with seed, train, save `model.pt` |
| Feature extraction | `src/app_server.py → _encode_batch` (198), `_features` (206–217) | encode in chunks of 500, `spike_counts`, `/T` |
| Readout model and training | `src/readout.py → LinearReadout` (13–43) | zeros init, Adam, cross-entropy, `predict` = argmax |
| Fit + test pipeline | `src/app_server.py → _fit_and_test` (220–229), `_readout_run` (232–276) | features of train/val/test, train readout, metrics, control run, save |
| Metrics | `src/readout.py → classification_metrics` (46–54) | accuracy, confusion matrix, per-class recall, macro precision/recall/F1 |
| Single-image prediction in the dashboard | `src/app_server.py → readout_predict` (293–305) | encode, hidden layer, readout, softmax display |
| Saving / loading | `app_server.py` lines 149 (save STDP), 107–109 (load), 269 (save readout), 191–195 (load) | `torch.save` / `torch.load` of `{"W","theta"}` and `{"W","b"}` |
| Equivalent pipeline outside the web server | `experiments/plaintext/pipeline.py` | multi-seed experiments with the same seeds as the dashboard |
| Unit tests | `tests/test_lif.py`, `tests/test_stdp.py`, `tests/test_readout.py` | LIF by hand, WTA, theta growth, normalization, readout |
| Download script | `scripts/download_mnist.py` | one-time dataset download |

(Secure MPC versions of the LIF layer and of one STDP image exist in `mpc/secure_lif.mpc`, `mpc/secure_stdp.mpc` and are validated against these plaintext functions; they are outside the scope of this document.)

---

## 30. Common Misunderstandings (all true for this implementation)

1. **A pixel value is not a weight.** The pixel intensity only sets the spike probability. Weights `W[j, i]` are learned connection strengths.
2. **A spike is binary.** Intensity is represented by how often a pixel spikes, not by spike size.
3. **The membrane potential `u` is not the STDP trace.** `u` is per hidden neuron and drives firing; the trace is per input pixel and drives learning (section 9).
4. **`W` is not re-initialized for every image.** It is initialized once per training run and updated across the 5,000 training images.
5. **WTA and STDP are different mechanisms.** WTA chooses the single spiking neuron at a timestep; STDP is the learning rule that then updates that neuron's weights.
6. **Only the winner learns, and only its column.** Other neurons' weights do not change at that step.
7. **STDP uses no labels and no backpropagation.** The readout is the only supervised part, and it is trained separately after STDP finishes.
8. **The hidden `W` is frozen during readout training and inference.** Nothing in `W` or `theta` changes at test time.
9. **After a winner spike all membranes are reset to 0**, not only the winner's, and the reset is not "subtract the threshold" in the pipeline.
10. **The threshold used in learning and testing is 15 + theta, not 50.** The 50 belongs to the Phase-2 demo.
11. **The prediction does not need softmax.** `argmax` of the raw scores is used for accuracy; softmax is only displayed in the dashboard and used inside the cross-entropy loss.
12. **Normalization happens once per image, over all columns, after the 25 timesteps** (not after each update), and it can push weights slightly above `w_max`.
13. **`learning.wta` and `encoding.method` in the YAML are not read.** WTA and rate encoding are hard-wired in the code.
14. **The saved checkpoint is whatever the last dashboard Train run produced.** Accuracy numbers differ between seeds and between runs (section 31 and `[REPORT]`).

---

## 31. Toy Example vs Real Model

| Concept | Toy example | Actual implementation |
|---|---|---|
| Inputs | 3 (or 2 in the training toy) | 784 pixels |
| Hidden neurons | 2 | 100 |
| Timesteps | 3 | 25 |
| `W` | 3 × 2 (2 × 2) | 784 × 100 |
| Threshold | 1.0 (0.5), `theta = [0.2, 0]` | 15 + `theta_i` |
| beta | 0.9 | 0.9 |
| Normalization target | 1.2 / 1.0 | 78.4 |
| STDP constants | lr 0.02, x_target 2, w_max 1 (same) | lr 0.02, x_target 2, w_max 1 |
| Readout | 2 features → 3 classes | 100 features → 10 classes |
| Spike counts | `[1, 1]` | typically one neuron with a few spikes |

> The toy examples are only for understanding the mathematics. The actual model uses the real dimensions in this table and the configuration of section 2.

**Real-model results for orientation `[REPORT]`** (5 seeds, 10,000 test images): SNN (STDP + readout) 81.36 ± 1.24 % accuracy (range 80.22–83.40); untrained hidden layer + readout 54.81 ± 1.00 %; ANN baseline 93.11 ± 0.38 %. The seed-0 run gives 80.90 %, which matches the currently saved dashboard readout (`metrics.json`: accuracy 0.8090, macro-F1 0.8060, control 0.5568) `[CHECKPOINT]`. An earlier saved model had 83.40 %, i.e. numbers from the dashboard change when it is retrained.

---

## 32. Final Mental Model

**What happens when one image enters my SNN?**

1. The 28 × 28 image becomes 784 intensities in [0, 1].
2. For each of 25 timesteps every pixel flips a biased coin whose probability is its intensity: brighter pixels spike more often. This gives a 25 × 784 binary spike train.
3. At each timestep the spiking pixels add their weights to 100 hidden neurons through the 784 × 100 matrix `W`.
4. Each hidden neuron keeps a leaky membrane potential (`u = 0.9·u + input`). A neuron is a candidate when `u ≥ 15 + theta_i`.
5. Winner-take-all: among the candidates only the neuron with the largest `u − threshold` spikes; then all membranes are reset to zero.
6. During training only, that winner also changes its own column of `W` (toward the pixels that spiked recently, away from the quiet ones, via the trace and the STDP rule) and raises its own threshold by 0.5. After the 25 timesteps every column is rescaled to the same total weight 78.4. The next image starts from the updated `W` and `theta`. After 5,000 images the hidden layer is frozen.
7. At test time the frozen layer produces, for the new image, a few winner spikes over 25 timesteps. The count of winner spikes per neuron divided by 25 is a 100-dimensional feature vector.
8. The separately trained readout multiplies this vector by `R` (100 × 10), adds `b`, and the class with the largest score is the answer, for example "7".

---

## 33. Defense Questions

1. **Why use rate encoding?** It converts the static image into spikes in a simple, reproducible way: spike probability equals pixel intensity, so intensity is carried by spike frequency. The number of timesteps is fixed (25), so the amount of computation does not depend on the image.
2. **Why 25 timesteps?** `simulation.num_steps = 25` is the configured fixed window. The code does not justify the value beyond the configuration file ("Not specified in the inspected implementation" as a derived choice). It is a trade-off between the number of spikes per pixel (at most 25, expected `25·p`) and computation.
3. **Why is `W` 784 × 100?** 784 input pixels (28 × 28) connect to 100 hidden neurons (`architecture.num_hidden`); entry `W[j, i]` is the weight from pixel j to neuron i.
4. **What does one column of `W` represent?** The 784 incoming weights of one hidden neuron; shown as a 28 × 28 image it is the neuron's learned pattern (digit prototype).
5. **Why LIF?** It is the simple spiking neuron model in the project: a leaky integrator with a threshold (`u = beta·u + I`, beta 0.9). It makes the neuron integrate input over time.
6. **What is the difference between `u` and the trace?** `u` is the hidden neuron's membrane potential (100 values, drives firing, reset by winner spikes). The trace is a per-input-pixel memory of recent input spikes (784 values, used only for the STDP update, never reset by hidden spikes).
7. **Why WTA?** At most one hidden neuron spikes and learns per timestep, so different neurons specialize on different patterns instead of all learning the same one (lateral inhibition).
8. **Why reset?** A spike should discharge the neurons: here, after a winner spike, all membranes are set to zero so that the next competition starts fresh.
9. **How does STDP update the weights?** For the winner `j`: `W[:,j] += 0.02·(trace − 2)·(1 − W[:,j])`, clamped to [0, 1]. Pixels with a high trace (recently active) are strengthened, quiet pixels weakened.
10. **Why normalize the weights?** To keep every neuron's total input weight at 78.4 after each image so that no neuron can grow stronger overall than the others and win everything. It is applied once per image to all 100 columns.
11. **Does STDP use labels?** No. Labels are used only by the readout stage and for evaluation.
12. **When is `W` initialized?** Once at the start of a training run (random positive weights, columns summing to 78.4); then it is updated across the 5,000 images. It is not re-initialized per image.
13. **Does `W` change during inference?** No. `W` and `theta` are frozen; there is no trace, no STDP and no normalization at test time.
14. **How are spike counts converted to features?** The number of times each hidden neuron won over the 25 steps is divided by 25, giving a 100-dimensional vector.
15. **Why a separate readout?** STDP is unsupervised, so its hidden neurons have no class labels. A linear classifier trained with labels (Adam, cross-entropy) learns which neurons mean which digit.
16. **How is the final class selected?** `z = f @ R + b`, prediction = `argmax(z)`.
17. **Does the model output probabilities?** The code computes logits and uses `argmax`. A softmax is only shown in the dashboard and used inside the readout training loss; its calibration was not measured.
18. **What does the adaptive threshold do?** Each win raises the winner's effective threshold by 0.5 (no decay), making it harder to win again; after one epoch `theta` is about 163–247 in the saved model.
19. **What is the role of the control experiment?** It runs the same readout on an untrained hidden layer (random `W`, `theta = 0`). The difference to the trained layer (about 26.6 percentage points on average over 5 seeds `[REPORT]`) shows what STDP contributes.
20. **Is anything in the YAML not used?** Yes: `learning.wta` and `encoding.method` are never read; `neuron.threshold` (50) and `neuron.reset` ("subtract") affect only the Phase-2 demo and not the STDP/inference pipeline (section 2.2).

---

## Verification log (performed on 2026-12-01)

- Equations 3–15 were checked against `lif_model.py`, `stdp.py`, `readout.py`, `encoding.py`, `data.py` and `app_server.py` as read in this session.
- Config usage was checked by searching the source for each key (`learning.wta`, `encoding.method` are never accessed; `neuron.threshold` and `neuron.reset` are used only by the non-WTA path).
- All toy numbers (WTA, LIF step, trace, STDP update, normalization, one `train_sample`, readout) were reproduced with `LIFLayer`, `STDPTrainer` and `LinearReadout`.
- `[CHECKPOINT]` numbers come from `results/stdp/model.pt`, `results/stdp/result.json`, `results/readout/model.pt` and `results/readout/metrics.json` as saved on 2026-11-30 22:22–22:23 and from running the frozen layer on test image 0 (seed 3,000,000). The saved model had changed from an earlier session; retraining in the dashboard overwrites it.
- Tie handling in `argmax` and the justification for T = 25 and for the 78.4 normalization target are not specified in the inspected implementation (78.4 = 784 × 0.1 as a derived observation only).
