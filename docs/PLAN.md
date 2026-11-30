# Plan to finish the project

Thesis: *Biologically Plausible Secure MPC for Efficient Privacy-Preserving AI Training II* (Topic II).
Working assumption (a candidate, not a final claim): MP-SPDZ, 3 parties, honest majority, semi-honest
(`replicated-ring-party.x`), 64-bit ring, fixed point with 16 fractional bits.

## 1. Where we are (measured facts only; updated 2026-11-30 after Wave 1)

| Stage | Status |
|---|---|
| 1. Plaintext validation | **done**: 5 seeds (ANN 93.11 +- 0.38, SNN 81.36 +- 1.24, control 54.81 +- 1.00), 16-bit fixed point costs no accuracy, STDP defaults kept (`docs/reports/plaintext.md`) |
| 2. Secure baseline (small conventional NN) | **done**: 125.7 MB per step (batch 64), 9.79 GB per epoch measured, 94.88 % after 20 epochs (emulated) (`docs/reports/secure_ann.md`) |
| 3. Secure SNN microbenchmarks | done (Phases 6-7) |
| 4. End-to-end prototype | **partial**: STDP chain of N = 1..100 images on shares, 0 winner mismatches, 312 MB per image (`docs/reports/secure_chain.md`); readout trained on shares separately, squared error chosen, 159 MB per epoch (`docs/reports/secure_readout.md`); not yet one pipeline |
| 5. Profiling and optimisation | two optimisations measured (Phase 7); the truncation variants measured but undecided; nothing systematic |
| 6. Evaluation of 4 models | not started (all four models now exist) |
| Written thesis | skeleton + chapters 1-4 drafted (`thesis/`); results chapters are placeholders |

Biggest numbers today: one secure STDP image = 312.5 MB (all parties), one epoch of 5,000 images about 1.56 TB (estimate); the secure
ANN epoch is 9.79 GB (measured, 4,992 images). Cost does not depend on the input. MP-SPDZ's printed **rounds** are inflated by its
preprocessing batches (secure ANN step: 948 default vs 28 with `-b 1000000`): the Phase 6-7 rounds must be re-measured with the large
batch before any rounds comparison.

## 2. Rules for every parallel worker

1. Read this file first, then only your own section. Do **not** run `git commit` or `git push`: the maintainer integrates and commits.
2. **File ownership.** Create new files. Do not edit these shared files (report what change you need instead):
   `src/app_server.py`, `src/web/index.html`, `README.md`, `src/mpc_real.py`, `src/mpc_lif.py`, `src/mpc_stdp.py`,
   `src/mpc_sim.py`, `mpc/secure_lif.mpc`, `mpc/secure_stdp.mpc`, `configs/experiment_config.yaml`, existing tests.
   You may import from them.
3. **Never overwrite the dashboard state**: `results/ann`, `results/stdp`, `results/readout`, `results/mpc`.
   Write experiment outputs to `results/experiments/<your-name>/` and reports to `docs/reports/<your-name>.md`.
4. **MPC jobs need a private MP-SPDZ copy** (two jobs on one checkout overwrite each other's `Player-Data/Input-P*-0`):
   `export MPSPDZ_ROOT=/tmp/spdz-<your-name>` before any MP-SPDZ call (copies for `ann`, `chain`, `readout` already exist;
   make another with `scripts/spdz_copy.sh <dir>`, it takes ~3 minutes). Compile with `-M -R 64`.
   The `/tmp/spdz-*` copies do **not** survive a reboot or a `/tmp` cleanup (this machine rebooted twice during Wave 1-2): keep them in a durable
   place such as `~/spdz-copies/<name>` and rebuild with `scripts/spdz_copy.sh <dest>` (about 6 minutes; only
   `Programs/Schedules` and `Bytecode` are rebuilt on demand, so a result file is the only durable record of a run).
   Round counts: MP-SPDZ's default preprocessing batch of 10,000 inflates them; worker B passes `-b 1000000`
   (`BIG_BATCH` in `src/mpc_ann.py`). Say which convention a number uses; bytes are the robust figure.
5. **Machine limits**: 7.7 GB RAM and 20 cores shared by all workers. Check `free -m` before a heavy job, run at most one
   heavy job at a time, use `torch.set_num_threads(2)`. Prefer a small size first, then scale.
6. **Honesty**: report only what was measured; label estimates as estimates; report failures and surprises. No invented
   citations, numbers or results. Costs are rounds and bytes (all parties summed): time on one machine is not a network time.
7. Keep `.venv/bin/python -m unittest discover -s tests` green, including your own new tests.
8. Final message: what you built, files, measured numbers, open problems, decisions you need.

## 3. Wave 1 (parallel, starts now)

| Worker | Owns (new files) | Deliverable and acceptance criteria |
|---|---|---|
| **A plaintext** | `experiments/plaintext/`, `results/experiments/plaintext/`, `docs/reports/plaintext.md` | Seeds 0-4 for ANN, STDP+readout SNN and the untrained control (mean, std, range; accuracy, macro-F1); small STDP sensitivity study (lr, theta_plus, epochs; no more than ~12 runs); fixed-point study: the forward pass of both models with 16-bit fractional quantisation on the full test set; explain why the control gave exactly 55.68% on two different seeds. One command reproduces everything. |
| **B secure ANN** | `mpc/secure_ann.mpc`, `src/mpc_ann.py`, `tests/test_mpc_ann.py`, `docs/reports/secure_ann.md` | 784-100-10 ReLU network, same ring and fixed point as the SNN. Inference and one training step (small batch) on shares. Validated against plaintext (same weights, same batch). Cost per operation (rounds, bytes), per sample, per epoch extrapolation, built the same way as Phase 7 (cost = mode minus base). Loss / softmax approximation chosen and justified, with its accuracy effect measured. |
| **C1 secure STDP chain** | `mpc/secure_stdp_multi.mpc`, `src/mpc_train.py`, `tests/test_mpc_train.py`, `docs/reports/secure_chain.md` | Train N images in one run with W and theta staying secret-shared between images (N = 5, 20, 100). Compare final W and theta with the plaintext trainer on the same images. Cost scaling with N. API `train_secure_stdp(layer, learn, spike_list)`. Reveal only at the end (or never, in the cost runs). |
| **C2 secure readout** | `mpc/secure_readout.mpc`, `src/mpc_readout.py`, `tests/test_mpc_readout.py`, `docs/reports/secure_readout.md` | Supervised softmax readout (100 -> 10) trained on shares from hidden spike counts. Compare with the plaintext `LinearReadout` (same data, same steps). Cost per step and per epoch. Approximation of softmax / cross-entropy chosen, justified and measured (accuracy vs cost). |
| **D threat model** | `docs/threat-model.md`, `docs/supervisor-questions.md` | Roles and what each party holds, public vs private values, released outputs, adversary model of the candidate protocol and what it does NOT protect, leakage inventory (fixed T, shapes, spike counts, winner, rounds/bytes independence, truncation leakage, validation reveals), data-dependent execution findings with the measurements we have. A short list of decisions for the supervisor. |
| **E thesis skeleton** | `thesis/` | Chapter files in Markdown (introduction, background, methodology, implementation, evaluation placeholders, discussion, conclusion), figures list, bibliography only with references you are certain exist (mark others `[verify]`). Methodology and implementation chapters written from the repository facts; results chapters contain tables with `TODO` cells, never invented numbers. |

## 4. Wave 2 (after Wave 1 reports; the maintainer launches it)

| Worker | Work |
|---|---|
| **F optimisation (Stage 5)** | Profile the biggest costs (rescaling 96 MB, clamp 85 MB, write-back 94 MB, trace 23 MB, truncation). At least one optimisation, measured against the baseline harness, on the SNN and on the ANN. Include truncation variants (default vs round-to-nearest) as a trade-off, not a decision. |
| **G evaluation (Stage 6)** | `experiments/report.py`: one table and plots comparing plaintext ANN, plaintext SNN, secure ANN, secure SNN (accuracy, F1, rounds, bytes, operation counts, time as a labelled model). |
| **H dashboard** | Phases 8-9 (secure ANN, end-to-end comparison). Only this worker edits `app_server.py` and `index.html`. |
| **I thesis results** | Fill the results and discussion chapters from `docs/reports/*` and the final comparison. |
| **J time model** | Analytical time = rounds x RTT + bytes / bandwidth + local compute, clearly labelled as a model. Real network emulation (`tc netem`) needs `sudo`: ask first. |

## 5. Decision gates (not for the workers to decide)

1. Protocol, number of parties and adversary model: supervisor approval (candidate stays a candidate until then).
2. Truncation: MP-SPDZ's default probabilistic truncation "leaks some information"; `round_nearest` costs about 1.9x data and 2.6x rounds. Open.
3. Where the rate encoding happens (data owner in plaintext, as now, or under MPC).
4. Thesis language, template and page limits; license of the repository.
5. Whether real network emulation (`sudo tc`) is allowed on this machine.

## 6. Definition of done

- Plaintext numbers with variance over seeds, and the fixed-point effect on accuracy.
- Secure ANN and secure SNN (STDP images in a chain, secure readout), validated against plaintext, with measured rounds and bytes.
- At least one optimisation measured against its baseline.
- A comparison of the four models, including what leaks and what is revealed.
- Threat model written, decisions recorded.
- Thesis text complete, every number traceable to a report or a result file.
- Everything reproducible by one documented command, tests green, README current.
