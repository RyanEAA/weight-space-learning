# Third-party code

## `hypercl/` — "Continual learning with hypernetworks" (von Oswald et al., ICLR 2020)

Vendored copy of the authors' reference implementation:

- Upstream: https://github.com/chrhenning/hypercl
- Commit: `e32567889f772f8de783a437ff0beb2d426bc7b6` (2022-04-11, "Update README.md";
  the last commit on `master` at the time of vendoring, 2026-11-13)
- Authors: Johannes von Oswald, Christian Henning, Benjamin F. Grewe, João Sacramento
  (ETH Zürich / University of Zürich). Copyright 2019 Christian Henning, Johannes von Oswald
  and co-authors, as stated in the file headers.
- License: Apache License 2.0 (see `hypercl/LICENSE`, kept verbatim).
- Paper: Johannes von Oswald, Christian Henning, Benjamin F. Grewe, João Sacramento.
  *Continual learning with hypernetworks*. International Conference on Learning
  Representations (ICLR), 2020. https://openreview.net/forum?id=SJgwNerKvB ,
  arXiv:1906.00695.

The code was written for Python 3.7 / PyTorch 1.4.0 / NumPy 1.18 (see `hypercl/environment.yml`).
It was cloned with `git clone` and the inner `.git` directory was removed, i.e. these are plain
vendored files, not a submodule. Everything we changed to make the Split-MNIST experiments run on
Python 3.13 / PyTorch 2.15 / NumPy 2.x is listed, with reasons, in `hypercl/CHANGES.md`; the
confirmed command-line flags for Table 1 of the paper (HNET+ENT / HNET+TIR / HNET+R, CL1-CL3) are
documented there as well. No algorithmic behaviour was changed on purpose.

We only use the `mnist/` sub-package (Split MNIST). `cifar/`, `toy_example/` and `docs/` are kept
untouched for completeness.

Run-time artefacts created by the code are *not* part of the vendored source:
`hypercl/datasets/` (MNIST download + pickle cache, ~440 MB) and `hypercl/out/` (run outputs).

Citation (BibTeX):

```bibtex
@inproceedings{oswald2020continual,
  title     = {Continual learning with hypernetworks},
  author    = {von Oswald, Johannes and Henning, Christian and Grewe, Benjamin F. and Sacramento, Jo{\~a}o},
  booktitle = {International Conference on Learning Representations},
  year      = {2020},
  url       = {https://openreview.net/forum?id=SJgwNerKvB}
}
```
