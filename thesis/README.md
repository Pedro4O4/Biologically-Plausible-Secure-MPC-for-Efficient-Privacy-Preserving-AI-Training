# Thesis skeleton

Working title: *Biologically Plausible Secure Multi-Party Computation for Efficient Privacy-Preserving AI Training II*
(Topic II, B.Sc. thesis).

This folder holds the thesis text as Markdown. It is a **draft with real prose where the repository has facts** (Chapters 1 to 6, the
results chapters filled from the reports) and **placeholders where results do not exist yet** (the final four-model comparison, the
optimisation results, the time model, the final answer in Chapter 7). It is written in English and in
pandoc-flavoured Markdown, so that it can later be converted to LaTeX or Word. **Language, university template, page limit and
title page are not decided**; nothing here assumes them.

The methodology in `docs/methodology.md` is the source of truth for the research design. Measured numbers come from the reports in
`docs/reports/` (`plaintext.md`, `secure_ann.md`, `secure_chain.md`, `secure_readout.md`; `optimisation.md` is being written) and
from the result files they name. Only the Phase 6 numbers and the per-operation rows of one secure STDP image still come from the root
`README.md` and from the dashboard's saved record `results/mpc/secure_stdp.json`; they should be re-recorded by a script.

## Status per chapter

| File | Chapter | Status | What is missing |
|---|---|---|---|
| `00-abstract.md` | Abstract | **draft**, updated after the secure ANN, chain and readout; must be rewritten at the end | the final comparison, the optimisation, the answer to the research question |
| `01-introduction.md` | 1 Introduction | **written**; research-question and contribution tables updated | related work (no literature search has been done); the supervisor must confirm the scope |
| `02-background.md` | 2 Background | **written** | section 2.8 (related work) is a plan; several citations are marked `[verify]` |
| `03-methodology.md` | 3 Methodology | **written**; stage table updated | protocol, party count and adversary model are still a candidate (supervisor approval); the open decisions are at the end of the chapter |
| `04-implementation.md` | 4 Implementation | **written** for everything that exists: plaintext pipeline, dashboard, building blocks, secure LIF layer, secure STDP image, chain, readout, secure ANN, cost method, round convention, the `-M` flag, MP-SPDZ's comparison | the reason for `-M` is answered from the compiler source; the author's remark that rounds and bytes were unchanged is not archived in a result file |
| `05-evaluation.md` | 5 Evaluation | **filled** with every measurement that exists (plaintext five seeds, sensitivity, fixed point; secure ANN; Phases 6 and 7; chain; readout; truncation variants; provisional per-image comparison; leakage) | T14 (final comparison, worker G), T16 (optimisation, worker F), T18 (time model), T19 (add, multiply, compare), real network emulation, energy |
| `06-discussion.md` | 6 Discussion | **written** for the evidence that exists: the secure SNN is not cheaper than the secure ANN per image; threats to validity; what can and cannot be claimed | final conclusions depend on T14 and T16 |
| `07-conclusion.md` | 7 Conclusion | **partly written** (summary, limitations, future work); the final answer is `TODO` | the final answer and the final contributions table |
| `references.md` | Bibliography | 14 references that certainly exist (some with details still `[verify]`), plus a `[verify]` list | verify list; page numbers; BibTeX checked |
| `figures.md` | Figures and tables | list with source and status, updated | producing the figures |

"Written" means the prose is complete for the facts that exist today; the author still has to read, correct and approve it.

## Conventions

**Status tags.** Every statement about a result carries one of these tags (bold, in brackets):

| Tag | Meaning |
|---|---|
| **[measured]** | Produced by code in this repository. The source is named (README section, later `docs/reports/...`). |
| **[derived]** | Plain arithmetic on measured numbers or on the configuration. No new run. The calculation is shown or obvious. |
| **[estimate]** | Extrapolation or model. Not measured. |
| **[hypothesis]** | A plausible explanation that was not tested. It never carries a conclusion. |
| **[open question]** | Not decided or not known. Needs a decision, a measurement or a source. |
| **[TODO]** | Placeholder. There is nothing to report yet. |

`TODO` in a table cell means the number does not exist yet. **No number in Chapters 5 to 7 may be filled in unless it is traceable
to a report or a result file.** `[verify]` marks a citation or a claim about the literature that has not been checked against the
source.

**Other conventions.**

- Citations of verified references use pandoc keys, for example `[@keller2020mpspdz]`. Unverified references are written in plain
  text with `[verify]` and are *not* in the BibTeX block (see `references.md`).
- Tables and figures carry provisional labels (T1, F1, ...) that are listed in `figures.md`. The labels become real numbers at build
  time (for example with `pandoc-crossref`, optional).
- Chapter cross references are plain text ("Chapter 4"). They assume the order in the table above.
- Mathematics uses `$...$` (TeX syntax, handled by pandoc for LaTeX, Word and HTML).
- File and program names are in code font. Paths are relative to the repository root.
- Rules from `docs/PLAN.md` that bind this folder: write only in `thesis/`; do not edit other files; no commit or push (the
  maintainer integrates).

## Build hint (untested)

`pandoc` is not installed on the machine where this skeleton was written, so **the pandoc commands below have not been run**. They are
the usual pandoc invocation for this layout. Only step 1 was tested (when there were 7 entries; `references.md` now has 14): it extracts the
BibTeX entries of `references.md`.

```bash
cd thesis

# 1. BibTeX: the fenced ```bibtex block of references.md becomes refs.bib
sed -n '/^```bibtex/,/^```$/p' references.md | sed '1d;$d' > refs.bib

# 2. Word (no template decided)
pandoc 00-abstract.md 01-introduction.md 02-background.md 03-methodology.md \
       04-implementation.md 05-evaluation.md 06-discussion.md 07-conclusion.md \
       --from markdown+tex_math_dollars --number-sections --toc \
       --citeproc --bibliography=refs.bib -o thesis.docx

# 3. LaTeX / PDF (swap in the university template with --template=... once it exists)
pandoc <same inputs> --from markdown+tex_math_dollars --number-sections --toc \
       --citeproc --bibliography=refs.bib --pdf-engine=xelatex -o thesis.pdf
```

Notes for the build:

- Pass the eight chapter files only. `README.md`, `references.md` and `figures.md` are working documents; `--citeproc` generates the
  bibliography itself from the citations that occur in the text.
- `00-abstract.md` uses `# Abstract {-}`, so it is not numbered. Chapters are numbered by `--number-sections`.
- Words that mean TODO are visible in the text on purpose. Before submission, search for `TODO`, `[verify]`, `[open question]` and
  `[estimate]`; none should be left without a decision.
- Mermaid diagrams in the root `README.md` do not convert to LaTeX or Word; figures must be exported as images (see `figures.md`).

## Questions for the author and supervisor

1. Thesis language (English assumed here) and university template.
2. Length limit (pages or words) and whether code listings count towards it.
3. Whether the thesis may describe the interactive dashboard as a contribution or only as a tool (this text treats it as a tool).
4. Supervisor decisions listed at the end of Chapter 3 (protocol, truncation, location of the encoding, real network emulation).
5. The compile flag `-M`: Chapter 4 now explains it from the compiler source (it preserves the order of memory instructions; without it MP-SPDZ
   warns "Order of memory instructions not preserved, errors possible" for programs that read and write matrices in loops). Please confirm
   that this was the reason and that rounds and bytes were the same with and without the flag; that comparison is not archived.
6. Which plaintext ANN is "the baseline" of the final comparison: Adam with cross-entropy (93.11 % over five seeds) or the like-for-like SGD with
   squared error that the secure ANN uses (94.88 % in the emulation); and which batch size (1 or 64) is the headline for the ANN.
