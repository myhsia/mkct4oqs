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
Liouvillian in the truncated bath-string basis (`block_sp`), and the Cayley moments of that
Liouvillian (`-method cayley`, with a thermally dressed orthonormal hierarchy for the quantum
harmonic bath, which also provides a bounded 4x4 basis correlation matrix as the
`cayley_dressed` method) — and the resulting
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
├── .github/                 # CI: ci.yaml (checks), data.yaml (heavy data),
│   └── actions/mkct-env/    #   and the cached-conda-environment composite action
├── .opencode/               # the physics skill
├── context/                 # manuscript sources (draft, figures, bibliography)
├── source/                  # all code and drivers (the working directory)
│   ├── build.lua
│   ├── config/              # YAML run configurations (A-base_line … K-linear_quad)
│   ├── environment.yaml     # conda environment (pinned interpreter + requirements.txt)
│   ├── requirements.txt     # Python dependencies (unpinned: always the latest)
│   ├── tools/               # link_heom.sh: link the reference data from dmrg4oqs
│   ├── moments.py           # compute the moments (-method block_sp, symbolic or cayley)
│   ├── check.py             # compare moments.block_sp.* vs moments.symbolic.*
│   ├── mkct.py              # MKCT driver (matrix, else scalar)
│   ├── cayley.py            # Cayley reconstruction from any moment archive
│   ├── check_cayley.py      # Cayley algebra/engine/dressed/chain/MPS regressions
│   ├── dressed.py           # thermally dressed hierarchy degree scan
│   ├── reference.py         # reference correlation matrix (HEOM / extended DEOM)
│   ├── pade_scan.py         # Padé-order scan driver against HEOM
│   ├── FIG0@corrmat.py      # basis correlation matrix C_ij(t) per method
│   ├── FIG1@cpu_time.py     # CPU-time comparison of the two moment engines
│   ├── FIG5@stability.py    # high-order cross-engine moment comparison
│   ├── FIG2@pade_conv.py    # Padé-convergence figure
│   ├── FIG3@reference.py    # consolidated reference-scenario figure
│   ├── FIG4@robustness.py   # per-method figures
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
└── block_sp            # the block-sparse Liouvillian engine
    ├── apply_iLv_blocks.py  # one structured iLv application with I/Hs/V operator labels
    ├── bath_basis.py        # the truncated bath-string basis (BFS to K_max)
    ├── block_L.py           # the block-sparse Liouvillian and its CSR assembly
    ├── block_cayley.py      # the Cayley moments of the same Liouvillian (shifted solves)
    ├── block_moments.py     # the moment iteration and scalar/matrix projection
    └── expval_bath_poly.py  # Gaussian (Wick/hafnian) bath expectation values
```

The Cayley algebra lives in [`source/library/mkct_cayley`](./source/library/mkct_cayley) (the
Pade resolvent of the moment sequence, the shifted inverse moments, the Cayley moments, the
Jacobi/continued-fraction coefficients, the Laguerre and reduced-generator reconstruction, and
the discrete Cayley-MKCT kernel), and the thermally dressed orthonormal hierarchy of the
quantum harmonic bath in
[`source/library/moment/dressed`](./source/library/moment/dressed) (including the full 4x4
basis matrix and its exact-diagonalization reference); the star-to-chain mapping that prepares a
tensor-network truncation lives in
[`source/library/moment/chain.py`](./source/library/moment/chain.py).  The drivers are
`cayley.py` (reconstruction from any moment archive, with the errors against HEOM and the
Pade MKCT), `dressed.py` (the dressed hierarchy degree scan) and `check_cayley.py` (the
closed-form algebra, engine and dressed regressions; also run in CI).

Two notes on the moment modules:

- `bath_mode.py` (shared) carries an optional **weight-family** tag on `BathMode`, used by the
  quantum anharmonic correction.
- `symbolic/sb_general_term.py` implements the quantum Liouvillian, the derived classical
  (quantum-system + classical-bath) system–bath coupling, and the thermal-variance
  linearisation of the quartic bath term.

The moments are stored under `output/data/<prefix>/` in one native `.npz` archive per
engine and projection (`moments.<method>.mat.npz`, `moments.<method>.scl.npz`, with
`method` = `block_sp`/`symbolic`/`cayley`), with one array per case under its case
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
default) for a prefix (e.g. `A-base_line`; Ohmic density, `nohalf = True`,
`Nmax_Omega = Pade_m + Pade_n + 2`) and writes
`output/data/<prefix>/moments.<method>.{scl,mat}.npz`.
[`source/check.py`](./source/check.py) compares the block-sparse archive with the symbolic
one in the same directory, over all four cases and both
projections, using the scale-invariant per-order relative error `||new - ref|| / ||ref||`
(the meaningful metric for matrix moments, whose entries can be dominated by cancellation).
The two methods agree to `~1e-7` (harmonic cases) and `~1e-11`–`1e-13`
(anharmonic/classical).

The remaining modules in [`source/library`](./source/library) are:

```text
library
├── moment                # moment engines: shared bath modules + symbolic/ and block_sp/
├── mkct_cayley           # Cayley algebra: resolvent Pade, shifted inverse moments, Laguerre and
│                         #   reduced-generator reconstruction, discrete kernel
├── mkct_pade             # unified MKCT solver (mkct_solver) with pluggable engine (convolution),
│                         #   shared algebra (core), matrix GQME (matrix_gqme),
│                         #   legacy scalar functions (scalar_gqme)
├── extended_deom.py      # extended dissipaton equation of motion (reference for quadratic coupling)
├── mre.py                # shared relative error against HEOM + Padé-scan core (driver: source/pade_scan.py)
├── corrmat.py            # basis correlation matrix -> the five observables
├── qutils.py             # quantum utilities: Pauli/basis/qubit, commutator, spin-boson model, expectation values, FFT
├── fsutils.py            # filesystem/IO: config loading, output writers and loaders
└── pltools.py            # plotting utilities and xlims parsing
```

The running scripts at the top level are:

```text
moments.py         # compute the moments (-method block_sp, symbolic or cayley)
check.py           # compare moments.block_sp.* vs moments.symbolic.*
mkct.py            # MKCT driver: matrix correlations/dynamics, else the scalar autocorrelation
cayley.py          # Cayley reconstruction from a moment archive (errors vs HEOM and Padé MKCT)
check_cayley.py    # algebra, engine, dressed-hierarchy, chain and MPS regressions
dressed.py         # thermally dressed hierarchy degree scan
reference.py       # reference correlation matrix (HEOM / extended DEOM)
pade_scan.py       # Padé-order scan against HEOM (writes output/pade_scan.*)
FIG0@corrmat.py    # basis correlation matrix C_ij(t) per method, one page per case
FIG1@cpu_time.py   # CPU-time comparison of the two moment engines
FIG5@stability.py  # high-order cross-engine moment comparison (equal -nmax)
FIG4@robustness.py # per-method figures: each method found against the reference
FIG3@reference.py  # consolidated reference-scenario comparison figure
FIG2@pade_conv.py  # Padé-convergence figure for the reference scenario
```

The temporary MPS/tDMRG reference is not part of this workspace; it lives in the separate
public repository [dmrg4oqs](https://github.com/myhsia/dmrg4oqs).

Workspaces for the figures in the paper
---------------------------------------

All running demos for the paper are stored in this single workspace, driven by the
[`source/config`](./source/config) list:

- `A-base_line`: the reference scenario; its consolidated `compare@A-base_line.pdf` compares the
  methods (HEOM, MKCT and FSSH; Cayley joins when its archive exists) across the quantum and
  classical bath families.
- `B-slow_system`, `C-no_bias`, `D-strong_tunneling`: bias and tunnelling regimes (robustness).
- `E-fast_bath`, `F-slow_bath`: bath timescale (robustness).
- `G-lowT`, `H-highT`: temperature (robustness).
- `I-weak_coupling`, `J-strong_coupling`: coupling strength (robustness).
- `K-linear_quad`: linear–quadratic coupling.

The paper uses MKCT to post-process the moments computed by the code. A helper repository
written by the authors is available on
[GitHub](https://github.com/ruihao99/mkct_kit).

The reference dynamics (qutip's `HEOMSolver` for linear coupling, the extended DEOM
for quadratic coupling) are implemented and documented in the public companion
repository [`dmrg4oqs`](https://github.com/myhsia/dmrg4oqs); run it
there and link its `corrmat_heom.npz` into `source/output/data/<prefix>/` with
`bash tools/link_heom.sh` before plotting.  Linear coupling uses the standard
hierarchical equations of motion; polynomial coupling uses the dissipaton
extension, the extended DEOM of Xu *et al.* and Chen *et al.*  The upstream C++
reference implementation of that hierarchy is the GitLab repository
[`moscal2.0`](https://git.lug.ustc.edu.cn/czh123/moscal2.0.git).

The reference solver writes only the basis correlation matrix of the harmonic case
(`output/data/<prefix>/corrmat_heom.npz`): `python reference.py` (all prefixes) or
`-prefix NAME` for one.  The five reported observables are contractions of that matrix, rebuilt by
the plotting scripts from `source/library/corrmat.py`; `FIG0@corrmat.py` overlays the matrix on its
first page in dashed black.

Surface-hopping reference dynamics
----------------------------------

In addition to the HEOM references, the comparison uses an independent classical-nuclei
reference computed by surface hopping: **FSSH** (fewest-switches) and **MASH**. It is not
implemented in this repository; it lives in the companion public repository
[`sh4oqs`](https://github.com/myhsia/sh4oqs), which runs the four cases (`qhm`, `qah`, `chm`,
`cah`) for the harmonic and anharmonic (quartic/Morse-truncated) bath as well as the linear
(`V = sigma_z`) and quadratic (`V = |1><1|`, `K-linear_quad`) couplings, and draws its own
figures.

Each method writes one basis correlation matrix, `corrmat_<method>[_<label>].npz` (keyed by
case, with `C(0) = I`); `FIG3@reference.py` reads the reference scenario's matrix from that
checkout (`-sh DIR`, default `../../sh4oqs/source/output/data`). The result is a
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
  reported time axis is the physical time.
- The four dynamics cases are `QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM`
  (classical harmonic) and `CAH` (classical anharmonic).
- Each method stores its basis correlation matrix: surface hopping as
  `corrmat_<method>[_<label>].npz` (one archive per method, keyed by case) and tDMRG as
  `corrmat_dmrg_<case>.npz` plus the grouped `corrmat_dmrg.npz` (full runs), all with
  `C(0) = I`; the five observables are contractions of `C`
  (`library/corrmat.py`). The MKCT results are the
  basis correlation matrix `corrmat_mkct.npz` (matrix path) or the scalar autocorrelation
  `corr_mkct.npz` (scalar path), one `(t, y)` pair per case with the time axis as `t_<case>`,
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
- `--mkct`:    compute the basis correlation matrix, its reference, and plots (`mkct.py`, `reference.py`, `FIG0@corrmat.py`, `FIG4@robustness.py`, `FIG3@reference.py`).
- `--push`:    copy the generated figures into `../context/figures/`.
- `--all`:     run everything (also the default when no flag is given).

The order is `moments -> reference data -> mkct (matrix, scalar, plot) -> push`. The reference
data are linked from the companion repositories before plotting: `tools/link_heom.sh` places the
HEOM/extDEOM matrix of the shared reference in `source/output/data/<prefix>/`, so that the
references are available when plotting.

The moment engine is chosen with `-method` (default `block_sp`; the alternatives are
`symbolic` and `cayley`), for a single prefix with `-prefix`. Every engine writes into
`output/data/<prefix>/` (`moments.<method>.{mat,scl}.npz`), and `check.py` compares the
block-sparse and symbolic archives:

```bash
cd source
python moments.py -prefix A-base_line                  # block-sparse (default)
python moments.py -prefix A-base_line -method symbolic # symbolic
python check.py --prefix A-base_line                   # block_sp vs symbolic
```

Continuous integration
----------------------

This project uses [GitHub Actions](https://github.com/features/actions) as a hosted
continuous integration service, and the local setup and CI build the same `mkct`
environment from [`source/environment.yaml`](./source/environment.yaml). The `ci` workflow
([`.github/workflows/ci.yaml`](./.github/workflows/ci.yaml)) is path-filtered into parallel
jobs that byte-compile `source/`, run the config-resolution check, and run the Cayley
algebra/engine/dressed-hierarchy/chain/MPS regressions (`check_cayley.py`). The `data` workflow
([`.github/workflows/data.yaml`](./.github/workflows/data.yaml)) generates heavy data
(moments, MKCT) for chosen configs and uploads per-config artifacts.

_Current build status:_
![build status](https://github.com/myhsia/mkct4oqs/actions/workflows/ci.yaml/badge.svg?branch=main)

Copyright and License
---------------------

Copyright (C) 2025–2026 by Mingyu Xia.

This work is released under the MIT License; the full text is in [`LICENSE`](./LICENSE).
