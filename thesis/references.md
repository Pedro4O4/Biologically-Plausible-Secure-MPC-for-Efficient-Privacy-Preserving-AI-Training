# References (working document, not part of the build)

How this file is organised.

- **Part A** lists references that certainly exist and that are cited in the text with pandoc keys (`[@key]`); several have details
  (pages, venue) still marked to be added or `[verify]` in their `note` field. Their BibTeX is in the
  fenced block below; `thesis/README.md` shows how to extract it to `refs.bib`. Where a field comes from a file in this repository
  (for example the MP-SPDZ README), that is said.
- **Part B** lists candidates marked **[verify]**. They are *not* in the BibTeX block, and the text refers to them in plain words with
  `[verify]`. For each, the entry says what to search for. No title, year or page number is given unless the author is sure.
- **Part C** lists software and data that should be cited as resources.

## Part A: verified references

```bibtex
@inproceedings{keller2020mpspdz,
  author    = {Marcel Keller},
  title     = {{MP-SPDZ}: A Versatile Framework for Multi-Party Computation},
  booktitle = {Proceedings of the 2020 ACM SIGSAC Conference on Computer and Communications Security},
  year      = {2020},
  doi       = {10.1145/3372297.3417872},
  note      = {Entry as given in the README of the MP-SPDZ repository; ePrint 2020/521}
}

@inproceedings{araki2016,
  author    = {Toshinori Araki and Jun Furukawa and Yehuda Lindell and Ariel Nof and Kazuma Ohara},
  title     = {High-Throughput Semi-Honest Secure Three-Party Computation with an Honest Majority},
  booktitle = {Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security},
  year      = {2016},
  note      = {IACR ePrint 2016/768, as linked from the MP-SPDZ README. Page numbers to be added when the proceedings entry is checked}
}

@article{diehl2015,
  author  = {Peter U. Diehl and Matthew Cook},
  title   = {Unsupervised learning of digit recognition using spike-timing-dependent plasticity},
  journal = {Frontiers in Computational Neuroscience},
  volume  = {9},
  pages   = {99},
  year    = {2015},
  doi     = {10.3389/fncom.2015.00099}
}

@article{lecun1998,
  author  = {Yann LeCun and L{\'e}on Bottou and Yoshua Bengio and Patrick Haffner},
  title   = {Gradient-based learning applied to document recognition},
  journal = {Proceedings of the IEEE},
  volume  = {86},
  number  = {11},
  pages   = {2278--2324},
  year    = {1998}
}

@misc{eprint2024_1127,
  title        = {IACR Cryptology ePrint Archive, Report 2024/1127 (title and authors to be filled in)},
  howpublished = {\url{https://eprint.iacr.org/2024/1127}},
  year         = {2024},
  note         = {Cited by the MP-SPDZ compiler warning on probabilistic truncation. Title and authors not yet checked [verify]}
}

@inproceedings{kingma2015adam,
  author    = {Diederik P. Kingma and Jimmy Ba},
  title     = {Adam: A Method for Stochastic Optimization},
  booktitle = {3rd International Conference on Learning Representations (ICLR 2015)},
  year      = {2015},
  note      = {arXiv:1412.6980}
}

@article{shamir1979,
  author  = {Adi Shamir},
  title   = {How to Share a Secret},
  journal = {Communications of the ACM},
  volume  = {22},
  number  = {11},
  pages   = {612--613},
  year    = {1979}
}

@inproceedings{mohassel2017secureml,
  author    = {Payman Mohassel and Yupeng Zhang},
  title     = {{SecureML}: A System for Scalable Privacy-Preserving Machine Learning},
  booktitle = {2017 IEEE Symposium on Security and Privacy (SP)},
  year      = {2017},
  note      = {IACR ePrint 2017/396, as linked from the MP-SPDZ documentation (runtime options). Page numbers to be added}
}

@inproceedings{mohassel2018aby3,
  author    = {Payman Mohassel and Peter Rindal},
  title     = {{ABY3}: A Mixed Protocol Framework for Machine Learning},
  booktitle = {Proceedings of the 2018 ACM SIGSAC Conference on Computer and Communications Security},
  year      = {2018},
  note      = {IACR ePrint 2018/403, as linked from the MP-SPDZ documentation and \texttt{Compiler/papers.py}. Page numbers to be added}
}

@inproceedings{catrina2010improved,
  author    = {Octavian Catrina and Sebastiaan de Hoogh},
  title     = {Improved Primitives for Secure Multiparty Integer Computation},
  booktitle = {Security and Cryptography for Networks (SCN 2010)},
  series    = {Lecture Notes in Computer Science},
  volume    = {6280},
  year      = {2010},
  doi       = {10.1007/978-3-642-15317-4_13},
  note      = {DOI as listed in MP-SPDZ \texttt{Compiler/papers.py}; title as in the URLs of the MP-SPDZ documentation. Pages to be added}
}

@inproceedings{catrina2010fixed,
  author    = {Octavian Catrina and Amitabh Saxena},
  title     = {Secure Computation with Fixed-Point Numbers},
  booktitle = {Financial Cryptography and Data Security (FC 2010)},
  series    = {Lecture Notes in Computer Science},
  volume    = {6052},
  year      = {2010},
  note      = {The MP-SPDZ documentation links https://www.ifca.ai/pub/fc10/31_47.pdf under this name. Pages and DOI to be added}
}

@misc{dalskov2019quantized,
  author       = {Anders Dalskov and Daniel Escudero and Marcel Keller},
  title        = {Secure Evaluation of Quantized Neural Networks},
  howpublished = {IACR Cryptology ePrint Archive, Report 2019/131},
  year         = {2019},
  note         = {ePrint number as in MP-SPDZ \texttt{Compiler/papers.py} (label DEK20). Published at PoPETs 2020: venue, volume and pages [verify]}
}

@book{evans2018pragmatic,
  author    = {David Evans and Vladimir Kolesnikov and Mike Rosulek},
  title     = {A Pragmatic Introduction to Secure Multi-Party Computation},
  publisher = {Now Publishers, Foundations and Trends in Privacy and Security},
  year      = {2018}
}

@incollection{lindell2017simulate,
  author    = {Yehuda Lindell},
  title     = {How to Simulate It -- A Tutorial on the Simulation Proof Technique},
  booktitle = {Tutorials on the Foundations of Cryptography},
  publisher = {Springer},
  year      = {2017},
  note      = {Also IACR ePrint 2016/046. Pages to be added}
}
```

| Key | Used for | Basis for certainty |
|---|---|---|
| `keller2020mpspdz` | the MPC framework | the BibTeX entry in `MP-SPDZ/README.md` |
| `araki2016` | the replicated three-party protocol that MP-SPDZ's replicated sharing is based on | authors and title as specified in the task brief; ePrint number as linked in `MP-SPDZ/README.md`; exact proceedings pages not added |
| `diehl2015` | STDP with traces, adaptive threshold and normalisation on MNIST | well-known paper; DOI to be re-checked when formatting |
| `lecun1998` | MNIST | the standard citation of the dataset paper |
| `eprint2024_1127` | the truncation leakage warning | number taken from the MP-SPDZ compiler (`Compiler/program.py`); **title and authors unknown, to be filled in** |
| `kingma2015adam` | optimiser of the ANN baseline and the readout | standard citation |
| `shamir1979` | classical secret sharing (contrast with replicated sharing) | standard citation |
| `mohassel2017secureml` | secure training of neural networks under MPC; probabilistic truncation; the ReLU-normalised softmax approximation that Chapter 5 tests | authors, title and ePrint number 2017/396 as named by the MP-SPDZ documentation |
| `mohassel2018aby3` | three-party mixed-protocol machine learning | authors, title and ePrint number 2018/403 as named by MP-SPDZ's documentation and `papers.py` |
| `catrina2010improved` | secret random bits used to mask a value (truncation, comparison) in MP-SPDZ | title from the MP-SPDZ documentation URLs; DOI from `Compiler/papers.py`; the volume number follows from the DOI prefix and should be re-checked |
| `catrina2010fixed` | fixed-point arithmetic and probabilistic truncation | the MP-SPDZ documentation names this paper (Catrina and Saxena) for the PDF `fc10/31_47.pdf`; **note:** a docstring in `Compiler/types.py` attributes the same PDF to Catrina and de Hoogh, so MP-SPDZ itself is inconsistent; check authorship against the PDF **[verify]** |
| `dalskov2019quantized` | the cheaper protocol-level truncation and the ring comparison that MP-SPDZ cites as DEK20 | ePrint number from `Compiler/papers.py`; PoPETs venue **[verify]** |
| `evans2018pragmatic` | general reference on MPC | well-known monograph |
| `lindell2017simulate` | what a simulation-based security statement means (Chapter 3 limits of claims) | well-known tutorial |

## Part B: candidates to verify

None of these is cited with a pandoc key. Before any of them is used, find the source, read the relevant part and write the BibTeX
entry.

**Neuroscience and spiking networks**

| Candidate | What to look for |
|---|---|
| Markram et al., 1997 | the experiments on spike-timing dependence of synaptic change (cited in Chapter 2 as an original STDP reference) **[verify]** |
| Bi and Poo, 1998 | the experiments on spike timing and synaptic modification in cultured hippocampal neurons **[verify]** |
| Gerstner and Kistler, 2002 | the textbook *Spiking Neuron Models*, for the LIF model and for STDP **[verify]** |
| Morrison, Diesmann and Gerstner, 2008 | the review of phenomenological models of spike-timing-dependent plasticity, for the trace-based formulation **[verify]** |
| Lapicque, 1907 | origin of the integrate-and-fire neuron; a secondary source may be cited instead **[verify]** |
| Maass, 1997 | "third generation of neural network models" for spiking networks **[verify]** |
| Neftci, Mostafa and Zenke, 2019 | surrogate-gradient learning in spiking networks, for the optional secondary reference **[verify]** |

**MPC, secure machine learning and truncation**

| Candidate | What to look for |
|---|---|
| (moved to Part A: Mohassel and Zhang 2017, Mohassel and Rindal 2018, Catrina and de Hoogh 2010, Catrina and Saxena 2010, Dalskov, Escudero and Keller 2019, Evans, Kolesnikov and Rosulek 2018) | the venue, pages and (for DEK20) the PoPETs details still have to be checked **[verify]** |
| Wagh, Gupta and Chandran, 2019 (SecureNN) | three-party secure neural-network training and inference **[verify]** |
| Knott et al., 2021 (CrypTen) | a framework for privacy-preserving machine learning **[verify]** |
| Dalskov et al., ePrint 2020/1330 | four-party protocol cited next to the Dalskov, Escudero and Keller entry in the MP-SPDZ README **[verify]** |
| Dalskov, Escudero and Keller, preprint archive of ePrint 2019/131 | the compiler cites "Paragraph III.D.8" (comparison) and "Paragraph III.D.4" (truncation) of the *preprint* (`DEK20-pre`) and "Section 3.2.2 / 3.2.3" of the final version (`DEK20`); the numbering of the two versions differs and has to be checked against both **[verify]** |
| The work labelled `Keller25` in `Compiler/comparison.py` and `Compiler/papers.py` (ePrint 2025/919) | only if the split-based comparison path (`program.use_split()`) is discussed; title and authors not known to the author **[verify]** |
| Lindell, 2021 | the survey on secure multiparty computation in Communications of the ACM **[verify]** |
| Ito, Saito and Nishizeki | the origin of replicated secret sharing; year and title unknown to the author **[verify]** |
| Goldreich, Micali and Wigderson; Yao | the origins of general MPC; only needed if the introduction gives a history **[verify]** |
| Work on access-pattern leakage and oblivious algorithms | to position the argument that data-dependent control flow leaks; start from the literature on oblivious RAM **[verify]** |

**Privacy-preserving spiking neural networks.** This strand has not been searched. A search is required to say anything about prior work
on spiking networks with MPC, homomorphic encryption or differential privacy. No paper is named here **[verify]**.

**Data and tools**

| Candidate | What to look for |
|---|---|
| Paszke et al., 2019 | the PyTorch paper (NeurIPS) **[verify]** |
| Eshraghian et al. | the snnTorch paper, if snnTorch is cited beyond a footnote **[verify]** |
| Orchard et al., 2015 | N-MNIST, only if the optional dataset is used **[verify]** |
| Xiao, Rasul and Vollgraf, 2017 | Fashion-MNIST, only if the optional dataset is used **[verify]** |

## Part C: resources

- MP-SPDZ source: <https://github.com/data61/MP-SPDZ> (git submodule of this repository, commit `878813125a89f7414c2a23ec844a8c184e2784e9`).
- MNIST: Yann LeCun, Corinna Cortes and Christopher J. C. Burges, "The MNIST database of handwritten digits",
  <http://yann.lecun.com/exdb/mnist/>. The download in `scripts/download_mnist.py` goes through torchvision.
- The warning on probabilistic truncation: MP-SPDZ compiler, `Compiler/program.py` (the text is quoted in Chapter 2).
