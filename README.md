[![Actions Status](https://github.com/myhsia/mkct4oqs/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/myhsia/mkct4oqs/actions)
[![License](https://img.shields.io/github/license/myhsia/mkct4oqs)](LICENSE)
[![GitHub Last Commit](https://img.shields.io/github/last-commit/myhsia/mkct4oqs)](https://github.com/myhsia/mkct4oqs/commits)
[![GitHub Repo stars](https://img.shields.io/github/stars/myhsia/mkct4oqs)](https://github.com/myhsia/mkct4oqs)

Memory Kernel Coupling Theory for Spin-Boson Dynamics
=====================================================

Supporting source code for *Quantum and Classical Spin-Boson Dynamics with Harmonic
and Anharmonic Baths from Memory Kernel Coupling Theory*. It implements memory kernel
coupling theory (MKCT) for the spin-boson model with quantum or classical baths and
harmonic or quartic-anharmonic potentials: the moments are computed by independent
engines — a symbolic hierarchy of higher-order moments (`moment/symbolic`), a block-sparse
Liouvillian in the truncated bath-string basis (`block_sp`), and the exact quartic bath in the
single-oscillator basis (`yterm`) — and the resulting
generalized quantum master equation yields the populations and the auto- and
cross-correlation functions, benchmarked against hierarchical equations of motion (HEOM)
and fewest-switches surface hopping (FSSH).

Overview
--------

All of the code lives under `source/`, which is the working directory for every driver
(paths such as `./config` and `./output` are relative to it). The four dynamics cases are
`QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM` (classical harmonic), and
`CAH` (classical anharmonic). A larger framework and the earlier papers are documented in
[`AGENTS.md`](./AGENTS.md).

Repository layout
-----------------

```text
.
├── .github/                 # CI: ci.yaml (checks), binaries.yaml (frozen releases)
│   └── actions/mkct-env/    #   and the cached-conda-environment composite action
├── .opencode/               # the physics skill
├── source/                  # all code and drivers (the working directory)
│   ├── build.lua
│   ├── config/              # YAML run configurations (A-base_line … G-linear_quad)
│   ├── environment.yaml     # conda environment (pinned interpreter + requirements.txt)
│   ├── requirements.txt     # Python dependencies (unpinned: always the latest)
│   ├── tools/               # link_heom.sh: link the reference data from dmrg4oqs
│   ├── moments.py           # compute the moments (-method block_sp/symbolic; exact qah)
│   ├── mkct.py              # MKCT driver (matrix, else scalar)
│   ├── reference.py         # reference correlation matrix (HEOM / extended DEOM)
│   ├── pade_scan.py         # Padé-order scan driver against HEOM
│   └── library/             # the libraries (see below)
├── AGENTS.md                # maintainer notes and conventions
├── LICENSE
└── README.md
```

Source code
-----------

The moment codes live in [`source/library/moment`](./source/library/moment), which holds the
modules shared by both engines and one sub-package per engine. The directory structure is as
follows:

```text
library/moment
├── bath_mode.py        # shared: bath modes Q_n/P_n (weight-family tag) and the (an)harmonic bath action
├── bath_polynomial.py  # shared: normal ordering of bath-polynomial terms
├── memory.py           # shared: spectral-density integrals (theta_n, eta_n) and the joblib memory cache
├── symbolic            # the symbolic-hierarchy engine
│   ├── apply_iLv.py         # applying the Liouvillian and the Mori inner products
│   ├── expval_bath_poly.py  # bath expectation values via the generating function
│   ├── poly_moments.py      # the main moment function
│   ├── sb_general_term.py   # the general term (quantum/classical, harmonic/anharmonic)
│   └── writer.py            # moments to .npz (native arrays)
├── block_sp            # the block-sparse Liouvillian engine
│   ├── apply_iLv_blocks.py  # one structured iLv application with I/Hs/V operator labels
│   ├── bath_basis.py        # the truncated bath-string basis (BFS to K_max)
│   ├── block_L.py           # the block-sparse Liouvillian and its CSR assembly
│   ├── block_moments.py     # the moment iteration and scalar/matrix projection
│   └── expval_bath_poly.py  # Gaussian (Wick/hafnian) bath expectation values
└── yterm               # the exact quartic bath: Y_m^{a,b} = sum_j c_j w_j^m q_j^a p_j^b
    ├── algebra.py           # iL_0 and iL_1 in the Y basis, [x, .] collapse, factor commutator
    ├── order.py             # canonical (sorted) strings, normal ordering with the commutators
    ├── table.py             # single-oscillator equilibrium tables and J-integrated kernels
    ├── string.py            # bath strings, their action and the continuum pairing rule
    └── moments.py           # y_moments: the exact (quantum or classical) anharmonic case
```

A Cayley-moment engine and its descendants were tried and rejected; `REJECTED.md` (sections
10-12) records what failed and why, with the measurements, and the code is kept in history at
commit `82df281`.

Two notes on the moment modules:

- `bath_mode.py` (shared) carries an optional **weight-family** tag on `BathMode`, used by the
  quantum anharmonic correction.
- `symbolic/sb_general_term.py` implements the quantum Liouvillian, the derived classical
  (quantum-system + classical-bath) system–bath coupling, and the thermal-variance
  linearisation of the quartic bath term.

The moments are stored under `output/data/<prefix>/` in one native `.npz` archive per
engine and projection (`moments.<method>.mat.npz`, `moments.<method>.scl.npz`, with
`method` = `block_sp`/`symbolic`), with one array per case under its case
name (qhm/qah/chm/cah): the matrix projection is a complex `(n_moments, d, d)` array and the
scalar projection a complex `(n_moments,)` array, replacing the former flat-text `.dat` files.
`moments.py -time` additionally stores `timing_<case>`, the per-order CPU/wall time.

Block-sparse moments
--------------------

The block-sparse engine
([`source/library/moment/block_sp`](./source/library/moment/block_sp)) builds the
Liouvillian in the basis of normally ordered bath strings truncated at total order `K_max`,
assembles it as a scipy CSR matrix, and iterates the state to obtain the moments. It covers
the same four cases (quantum/classical and harmonic/anharmonic) and both projections, with
the projection inferred from the shape of the operator(s), and writes the same
`moments.<method>.{scl,mat}.npz` archive. The bath-string basis is built in parallel
with joblib; the CSR assembly and iteration remain serial, which bounds the speedup.

The block-sparse engine is selected with `python moments.py -method block_sp` (the
default) for a prefix (e.g. `A-base_line`; Ohmic density,
`Nmax_Omega = Pade_m + Pade_n + 2`) and writes
`output/data/<prefix>/moments.<method>.{scl,mat}.npz`.
The difference between the block-sparse archive and the symbolic one per case and order by order
(scale-invariant relative error `||new - ref|| / ||ref||`) is plotted by the shared `talks`
repository (`FIG5@stability.py`) using the same data archives.
The two methods agree to `~1e-7` (harmonic cases) and `~1e-11`–`1e-13`
(anharmonic/classical).

The remaining modules in [`source/library`](./source/library) are:

```text
library
├── moment                # moment engines: shared bath modules + symbolic/, block_sp/, yterm/
├── mkct_pade             # unified MKCT solver (mkct_solver) with pluggable engine (convolution),
│                         #   shared algebra (core), matrix GQME (matrix_gqme),
│                         #   legacy scalar functions (scalar_gqme)
├── extended_deom.py      # extended dissipaton equation of motion (reference for quadratic coupling)
├── mre.py                # shared relative error against HEOM + Padé-scan core (driver: source/pade_scan.py)
├── corrmat.py            # basis correlation matrix -> the five observables
├── qutils.py             # quantum utilities: Pauli/basis/qubit, commutator, spin-boson model, expectation values, FFT
├── fsutils.py            # filesystem/IO: config loading, output writers and loaders
└── paths.py              # runtime resolver and version helpers
```

The running scripts at the top level are:

```text
moments.py         # compute the moments (-method block_sp/symbolic; exact qah)
mkct.py            # MKCT driver: matrix correlations/dynamics, else the scalar autocorrelation
reference.py       # reference correlation matrix (HEOM / extended DEOM)
pade_scan.py       # Padé-order scan against HEOM (writes output/pade_scan.*)
pade_orders.py     # cache selected Padé curves for talks FIG2 (corrmat_pade_orders.npz)
```

The temporary MPS/tDMRG reference is not part of this workspace; it lives in the separate
public repository [dmrg4oqs](https://github.com/myhsia/dmrg4oqs).

Workspaces for the figures in the paper
---------------------------------------

All running demos for the paper are stored in this single workspace, driven by the
[`source/config`](./source/config) list.  Plotting scripts and plotting modules now live only in
the companion `talks` repository; this repository produces the data archives they read:

- `A-base_line`: the reference scenario; its consolidated `compare@A-base_line.pdf` compares the
  methods (HEOM, MKCT and FSSH) across the quantum and
  classical bath families.
- `B-no_bias`: the completely unbiased regime (robustness).
- `C-fast_bath`, `D-slow_bath`: bath timescale (robustness).
- `E-lowT`, `F-highT`: temperature (robustness).
- `G-linear_quad`: linear–quadratic coupling; its population panel skips `13.5 < t < 21.6`
  (the split `xlims_calc`), while its correlation and coherence panels cover the full span).

The paper uses MKCT to post-process the moments computed by the code. A helper repository
written by the authors is available on
[GitHub](https://github.com/ruihao99/mkct_kit).

The reference dynamics (qutip's `HEOMSolver` for linear coupling, the extended DEOM
for quadratic coupling) are implemented and documented in the public companion
repository [`dmrg4oqs`](https://github.com/myhsia/dmrg4oqs); run it
there and link its `corrmat_heom.npz` into `source/output/data/<prefix>/` with
`bash tools/link_heom.sh` after generating the data.  Linear coupling uses the standard
hierarchical equations of motion; polynomial coupling uses the dissipaton
extension, the extended DEOM of Xu *et al.* and Chen *et al.*  The upstream C++
reference implementation of that hierarchy is the GitLab repository
[`moscal2.0`](https://git.lug.ustc.edu.cn/czh123/moscal2.0.git).

The reference solver writes only the basis correlation matrix of the harmonic case
(`output/data/<prefix>/corrmat_heom.npz`): `python reference.py` (all prefixes) or
`-prefix NAME` for one.  The five reported observables are contractions of that matrix, rebuilt by
the plotting scripts in `talks` from `source/library/corrmat.py`; the shared `FIG0@corrmat.py` in `talks`
overlays the matrix on its first page in dashed black.

Surface-hopping reference dynamics
----------------------------------

In addition to the HEOM references, the comparison uses an independent classical-nuclei
reference computed by surface hopping: **FSSH** (fewest-switches) and **MASH**. It is not
implemented in this repository; it lives in the companion public repository
[`sh4oqs`](https://github.com/myhsia/sh4oqs), which runs the four cases (`qhm`, `qah`, `chm`,
`cah`) for the harmonic and anharmonic (quartic/Morse-truncated) bath as well as the linear
(`V = sigma_z`) and quadratic (`V = |1><1|`, `G-linear_quad`) couplings, and is plotted through the shared `talks` figure tools.

Each method writes one basis correlation matrix, `corrmat_<method>[_<label>].npz` (keyed by
case, with `C(0) = I`); the shared `talks` reference figure reads the FSSH/MASH archives from the
combined data tree. The result is a
**cross-check**: with classical nuclei it is reliable mainly for slow baths and high
temperatures, and is expected to deviate for fast/quantum baths.

Padé-order scan
---------------

MKCT is sensitive to the Padé order `(m, n)` of the memory kernel. The driver
[`source/pade_scan.py`](./source/pade_scan.py) (core in
[`source/library/mre.py`](./source/library/mre.py)) scans
every admissible pair (`m, n >= 2`, `m + n <= N - 2`), scores the reconstructed QHM
correlation matrix against HEOM with the global relative Frobenius error
(`E = ||C - C'||_F / ||C'||_F` over all 16 complex elements), and reports the best
pairs per config:

```bash
cd source
python pade_scan.py            # reuse cached results
python pade_scan.py --rescan   # fresh scan
```

Results are cached to `output/pade_scan_results.json` and a markdown summary is written to
`output/pade_scan.md`. The per-config `Pade_m`/`Pade_n` in [`source/config`](./source/config)
were chosen from this scan.

Conventions
-----------

- Configurations in [`source/config`](./source/config) may inherit from a `base` and
  override parameters with relative factors (e.g. `wC: "*3"`). The `scale` entry is a
  **numerical device only**: the physical parameters are the raw YAML values, and the
  reported time axis is the physical time.  Its value is parameter-only,
  `scale = 0.04 / wC` (`0.01` at the base line; scenarios change it by the relative
  `wC` factor), independent of the Padé pair and moment count; `python check_scale.py`
  checks the rule, the full admissible-pair Padé build and scale invariance of the kernel.
- The four dynamics cases are `QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM`
  (classical harmonic) and `CAH` (classical anharmonic).
- Each method stores its basis correlation matrix: surface hopping as
  `corrmat_<method>[_<label>].npz` (one archive per method, keyed by case) and tDMRG as
  `corrmat_dmrg_<case>.npz` plus the grouped `corrmat_dmrg.npz` (full runs), all with
  `C(0) = I`; the five observables are contractions of `C`
  (`library/corrmat.py`). The MKCT results are the
  basis correlation matrix `corrmat_pade.npz` (matrix path) or the scalar autocorrelation
  `corr_pade.npz` (scalar path), one `(t, y)` pair per case with the time axis as `t_<case>`,
  written with `fsutils.save_group`; the reference matrix is `corrmat_heom.npz` (`qhm`, from
  `reference.py`).

Building
--------

Create the environment from [`source/environment.yaml`](./source/environment.yaml) (the
pinned interpreter plus [`source/requirements.txt`](./source/requirements.txt)), then run
the drivers from `source/`:

```bash
conda env create -f source/environment.yaml
conda activate mkct
```

Generate the config list

```bash
cd source/config
for f in *; do [ -f "$f" ] && echo "    \"${f%%.yaml}\","; done
```

Build all the examples

```bash
cd source
lua build.lua --all
```

`build.lua` accepts the following flags:

- `--clean`:   clean the cached and output files.
- `--moments`: compute the moments (`python moments.py`).
- `--mkct`:    compute the basis correlation matrix and its reference (`mkct.py`, `reference.py`).
- `--all`:     run everything (also the default when no flag is given).

The order is `moments -> reference data -> mkct (matrix, scalar)`; plotting is owned by `talks`. The reference
data are linked from the companion repositories before plotting: `tools/link_heom.sh` places the
HEOM/extDEOM matrix of the shared reference in `source/output/data/<prefix>/`, so that the
references are available for the shared plots.

The moment engine is chosen with `-method` (default `block_sp`; the alternatives are
`symbolic`), for a single prefix with `-prefix`. Every engine writes into
`output/data/<prefix>/` (`moments.<method>.{mat,scl}.npz`); the shared `talks` `FIG5@stability.py`
draws the difference between the two archives:

```bash
cd source
python moments.py -prefix A-base_line                  # block-sparse (default)
python moments.py -prefix A-base_line -method symbolic # symbolic
# plotting (including FIG5) lives in the companion talks repository
```

Continuous integration
----------------------

This project uses [GitHub Actions](https://github.com/features/actions) as a hosted
continuous integration service, and the local setup and CI build the same `mkct`
environment from [`source/environment.yaml`](./source/environment.yaml). The `ci` workflow
([`.github/workflows/ci.yaml`](./.github/workflows/ci.yaml)) is path-filtered into parallel
jobs that byte-compile `source/`, run the config-resolution check, and run the kernel
regressions (`check_bary.py`). Heavy data are generated on the HPC cluster (using the frozen binary) and published as
`data-YYYYMMDD` releases with `tools/release-data.sh` when the user asks for a data
release; `tools/fetch-data.sh` retrieves the newest one.  The old data workflow was
retired.

_Current build status:_
![build status](https://github.com/myhsia/mkct4oqs/actions/workflows/ci.yaml/badge.svg?branch=main)

Copyright and License
---------------------

Copyright (C) 2025–2026 by Mingyu Xia.

This work is released under the MIT License; the full text is in [`LICENSE`](./LICENSE).
