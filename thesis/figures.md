# Figures and tables to produce (working document, not part of the build)

Labels are provisional. The "Source" column names the file or experiment from which the content has to come. **Status** values:
*in text* (the table exists in a chapter with the data it can have today), *data exists* (the numbers exist in a report or a result file, a script
or a drawing is needed), *needs experiment* (the numbers do not exist), *to draw* (a diagram), *TODO* (waits for another worker).

**Rules for every figure and table**

1. A figure is produced by a script that reads a result file or a report. No number is typed by hand into a figure.
2. Each figure has a source line (script and input file). Estimates and modelled values are labelled as such in the figure.
3. Costs are in rounds and in bytes (MB or GB, all three parties summed). Rounds carry their convention (default preprocessing batch or
   `-b 1000000`). Use a logarithmic axis when values differ by orders of magnitude, and say so.
4. Show variability (seeds) wherever it exists. Do not show a single-seed difference as if it were established.
5. Export vector graphics (PDF or SVG) and a PNG. The Mermaid diagrams in the root `README.md` have to be redrawn; they do not
   convert to LaTeX or Word.
6. Do not edit `results/ann`, `results/stdp`, `results/readout` or `results/mpc` (the dashboard state). Write experiment outputs to
   `results/experiments/<name>/` and reports to `docs/reports/<name>.md`.

Status as of the thesis update that followed the secure ANN, chain and readout reports (the optimisation report is still being written).

## Tables

| ID | Content | Chapter | Source | Status |
|---|---|---|---|---|
| T1 | Hyperparameters and fixed-point setting | 3 | `configs/experiment_config.yaml` | in text |
| T2, T2b | Plaintext accuracy and macro-F1 over seeds 0 to 4 (mean, std, range) and per seed | 5 | `docs/reports/plaintext.md`, `results/experiments/plaintext/multiseed.json` | in text |
| T3 | Per-image activity and plaintext operation counts | 5 | README; `docs/reports/plaintext.md` | in text |
| T4 | (merged into T2) | 5 | | in text |
| T5 | STDP sensitivity study (12 rows) | 5 | `docs/reports/plaintext.md`, `sensitivity.json` | in text |
| T6, T6b | Fixed-point effect (five seeds) and the negative control (fewer bits) | 5 | `docs/reports/plaintext.md`, `fixedpoint.json` | in text |
| T7 | Secure ANN: cost of a training step by operation (batch 64) | 5 | `docs/reports/secure_ann.md`, `full_784-100-10_b64.json` | in text |
| T7b | Secure ANN: cost against batch size, both round conventions | 5 | `sweep_batch_784-100-10.json` | in text |
| T7c | Secure ANN: epoch, inference, round-to-nearest | 5 | `train_1epoch_784-100-10_b64.json` | in text |
| T7d | Loss choice: accuracy study and cost of the alternatives | 5 | `accuracy.json`, `full_784-100-10_b64.json` | in text |
| T7e | Secure ANN step against plaintext, ReLU sign flips | 5 | `small_*.json`, `full_*.json`, `relu_flips.json` | in text |
| T8 | Secure LIF forward pass: agreement with plaintext | 5 | README, Phase 6 | in text |
| T9 | Secure LIF forward pass: cost per time step and whole pass | 5 | same | in text |
| T10 | Secure STDP image: agreement with plaintext trainer | 5 | README, Phase 7 | in text |
| T11 | Secure STDP image: cost by operation | 5 | `results/mpc/secure_stdp.json` (dashboard record, read only), README | in text; **re-record with a script** (dashboard file can be overwritten) |
| T11b | Design choices inside the SNN image (current, clamp, truncation) | 5 | same | in text |
| T12 | Chain of secure STDP images, N = 1 to 100: agreement and cost | 5 | `docs/reports/secure_chain.md`, `chain_N*.json` | in text |
| T12b | Sources of the weight error (constants against noise) | 5 | `constants_N*.json` | in text |
| T12c | Decision gaps and the risk of winner flips | 5 | `gap_analysis_N100.json` | in text |
| T12d | Chain: default truncation against round-to-nearest | 5 | `chain_N*_rn.json` | in text |
| T13a | Secure readout: error-function study (accuracy) | 5 | `docs/reports/secure_readout.md`, `plaintext_study.json` | in text |
| T13, T13b | Secure readout: cost per step and per epoch | 5 | `secure.json` | in text |
| T13c | Secure readout against its emulation | 5 | `secure.json` | in text |
| T13d | Secure readout: truncation variants (`rn`, `tp`, `fold`) | 5 | `secure.json` | in text |
| T14 | Comparison of plaintext ANN, plaintext SNN, secure ANN, secure SNN | 5 | final report script (`experiments/report.py`, worker G) | **TODO** (waits for worker G) |
| T14a | Provisional per-image comparison with caveats (not T14) | 5 | T7, T7b, T7c, T12, T13b | in text |
| T15 | Truncation variants, whole programs (SNN image, chain, ANN, readout) | 5 | the reports above | in text |
| T16 | Stage 5 optimisation: baseline against optimised, with accuracy and leakage effect | 5 | `docs/reports/optimisation.md` (worker F) | **TODO** unless that report states it as measured (see the chapter) |
| T17 | Leakage inventory: what each secure program opens | 5 | `docs/threat-model.md`, reports | in text |
| T18 | Modelled time per epoch under assumed networks | 5 | time-model report (worker J) | **TODO** |
| T19 | Cost of add, multiply, compare (Phase 5) | 4 or 5 | `mpc_real.run_all` | **TODO** (needs a recorded run) |
| T19b | Unit costs (product output, comparison, truncation) derived from larger runs | 5 | T7, T11, T13 | in text |
| T20 | Contributions and their status | 1, 7 | Chapters 1 and 7 | in text (final status **TODO**) |
| T21 | Open decisions D1 to D5 | 3 | Chapter 3 | in text |

## Figures

| ID | Content | Chapter | Source | Status |
|---|---|---|---|---|
| F1 | Plaintext pipeline: image, rate encoding, LIF layer with winner-take-all and STDP, readout, digit | 1, 4 | the Mermaid diagram in the root `README.md`, redrawn | to draw |
| F2 | An MNIST digit and its spike raster (pixels against time steps) | 2, 4 | `src/visualize_encoding.py` (writes to `results/`), or dashboard Phase 0 | data exists; script exists, must be run for the figure |
| F3 | Membrane potential, threshold and spikes of one neuron over the 25 time steps | 2 | dashboard Phase 2; `LIFLayer.run` output on one image | needs a script |
| F4 | The 100 learned weight vectors as 28 × 28 images, before and after STDP | 4, 5 | trained layer (`W`), dashboard Phase 3; `results/experiments/plaintext/models/` | needs a script on a trained layer |
| F5 | Training curves: ANN loss and accuracy per epoch; readout convergence | 5 | `history` fields in the ANN and readout metrics | data exists (single seed); multi-seed in `multiseed.json` |
| F6 | Confusion matrices of ANN and SNN | 5 | metrics (`confusion` field) | data exists |
| F7 | Replicated secret sharing: which party holds which two of the three shares | 2 | `src/mpc_sim.py` explanation | to draw |
| F8 | Multiplication in three steps (local products, zero-sum mask, one message per party) | 2 | `src/mpc_sim.py`, `mul` | to draw |
| F9 | Parties and roles: data owner (party 0), model owner (party 1), compute-only party (party 2); what each provides and what is opened | 3, 4 | Chapter 4, `src/mpc_stdp.py` docstring | to draw |
| F10 | The measurement method: modes `base`, one-operation modes, `run`, `full`; cost = mode − base; validation run against cost run; the two round conventions | 4 | Chapter 4 | to draw |
| F11 | One secure STDP time step as a data-flow diagram (trace, current, leak, margin, winner one-hot, gather, update, clamp, scatter, reset) | 4 | `mpc/secure_stdp.mpc` | to draw |
| F11b | One secure ANN training step as a data-flow diagram (matrix products, ReLU, update with one truncation) | 4 | `mpc/secure_ann.mpc` | to draw |
| F12 | Cost of one secure STDP image by operation: bytes and rounds (bar, log axis) | 5 | T11 | data exists (dashboard record); re-record first |
| F12b | Cost of one secure ANN step by operation (bar) | 5 | T7 | data exists |
| F13 | Phase 6 cost per time step by operation (rounds, bytes) | 5 | T9 (README) | data exists |
| F14 | The central figure: plaintext event-driven operation count against input sparsity, and secure bytes (flat) on the same images, for the SNN and the ANN | 1, 5, 6 | needs the spike count of each image and the cost of a run on N images of different density; today three images (Phase 7), two (Phase 6), a chain test at two spike probabilities and the ANN with random against MNIST pixels | needs experiment (more images) |
| F15 | Design choices on a logarithmic axis: current 2.4 KB against 120 KB; clamp 3.4 MB against 339 MB; readout error functions 159 MB to 1,936 MB per epoch | 5 | T11b, T13b | data exists |
| F16 | Truncation trade-off: bytes and rounds of the SNN image, the ANN step and the readout step with the default, `round_nearest` and (readout) `use_trunc_pr` | 5, 6 | T15, T13d; optimisation report | data exists for the variants listed |
| F17 | Plaintext accuracy over seeds (strip or box plot): ANN, SNN, control | 5 | `multiseed.json` | data exists |
| F18 | STDP sensitivity: accuracy against learning rate, $\theta_+$ and epochs | 5 | `sensitivity.json` | data exists |
| F19 | Fixed-point effect on accuracy (including the negative control with fewer bits) | 5 | `fixedpoint.json` | data exists |
| F20 | Chain cost against number of images N (rounds and bytes), with a linear fit | 5 | `chain_N*.json` | data exists |
| F20b | Chain weight error against N, split into constants and noise | 5 | `constants_N*.json`, `chain_N*.json` | data exists |
| F21 | Cost per epoch of secure ANN and secure SNN (log axis, estimate flagged) | 5, 6 | final report script | **TODO** (worker G) |
| F22 | Accuracy against secure cost for the four models | 5, 6 | final report script | **TODO** (worker G) |
| F23 | Modelled time per epoch against round-trip time and bandwidth | 5 | time-model report | **TODO** (worker J) |
| F24 | Leakage diagram: what each party and an outside observer sees in a cost run and in a validation run | 5, 6 | `docs/threat-model.md` | to draw |
| F25 | Secure ANN step cost against batch size (log axis), both round conventions | 5 | T7b | data exists |
| F26 | Readout: accuracy against cost per epoch for the five error functions | 5 | T13a, T13b | data exists |
