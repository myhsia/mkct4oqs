[![Actions Status](https://github.com/myhsia/mkct4sys-bath/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/myhsia/mkct4sys-bath/actions)
[![License](https://img.shields.io/github/license/myhsia/mkct4sys-bath)](LICENSE)
[![GitHub Last Commit](https://img.shields.io/github/last-commit/myhsia/mkct4sys-bath)](https://github.com/myhsia/mkct4sys-bath/commits)
[![GitHub Repo stars](https://img.shields.io/github/stars/myhsia/mkct4sys-bath)](https://github.com/myhsia/mkct4sys-bath)

Memory Kernel Coupling Theory for Spin-Boson Dynamics
=====================================================

Supporting source code for *Quantum and Classical Spin-Boson Dynamics with Harmonic
and Anharmonic Baths from Memory Kernel Coupling Theory*. It implements memory kernel
coupling theory (MKCT) for the spin-boson model with quantum or classical baths and
harmonic or quartic-anharmonic potentials: the moments are computed by two independent
engines — a symbolic hierarchy of higher-order moments (`symb_moments`) and a block-sparse
Liouvillian in the truncated bath-string basis (`block_sparse`) — and the resulting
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
├── .opencode/               # agent skills and upkeep scripts
├── context/                 # manuscript sources (draft, figures, bibliography)
├── source/                  # all code and drivers (the working directory)
│   ├── build.lua
│   ├── config/              # YAML run configurations (A-base_line … K-linear_quad)
│   ├── environment.yaml     # conda environment (pinned interpreter + requirements.txt)
│   ├── requirements.txt     # Python dependencies (unpinned: always the latest)
│   ├── moments.py           # compute the moments (symbolic engine)
│   ├── run.py               # compute the moments (block-sparse engine)
│   ├── check.py             # compare the block-sparse and symbolic moments (A-base_line)
│   ├── mkct.py              # MKCT driver (matrix, else scalar)
│   ├── heom.py              # numerical reference dynamics (HEOM / extended HEOM)
│   ├── sh.py                # surface-hopping reference dynamics (FSSH)
│   ├── dmrg.py              # temporary MPS/tDMRG reference dynamics
│   ├── FIG1@pade_conv.py    # Padé-convergence figure
│   ├── FIG2@reference.py    # consolidated reference-scenario figure
│   ├── FIG3@robustness.py   # per-method figures
│   └── library/             # the libraries (see below)
├── AGENTS.md                # maintainer notes and conventions
├── LICENSE
├── README.md
└── opencode.json
```

Source code
-----------

The source code for computing the moments is located in
[`source/library/symb_moments`](./source/library/symb_moments). The directory structure
and a short description of the files are as follows:

```text
library/symb_moments
├── apply_iLv.py         # wrappers for applying the Liouvillian operator and evaluating the Mori inner products
├── bath_mode.py         # class for the bath modes Qm (Eq. 21) and Pn (Eq. 22).
├── bath_polynomial.py   # class for the bath polynomial terms in the general term (Eq. 20)
├── expval_bath_poly.py  # symbolic evaluation of the bath polynomial expected value using the generating function (Eq. 32)
├── memory.py            # spectral-density integrals (theta_n, eta_n) and the joblib memory cache
├── poly_moments.py      # the main function for computing the moments
├── sb_general_term.py   # class for the general term (Eq. 20)
└── writer.py            # class for writing moments to .npz (native arrays)
```

Two notes on [`source/library/symb_moments`](./source/library/symb_moments):

- `bath_mode.py` carries an optional **weight-family** tag on `BathMode`, used by the
  quantum anharmonic correction.
- `sb_general_term.py` implements the quantum Liouvillian, the derived classical
  (quantum-system + classical-bath) system–bath coupling, and the thermal-variance
  linearisation of the quartic bath term.

The moments are stored under `output/moments/<prefix>/` as native `.npz` arrays
(`moments_<case>.{mat,scl}.npz`): the matrix projection is a complex `(n_moments, d, d)`
array and the scalar projection a complex `(n_moments,)` array, replacing the former
flat-text `.dat` files.

Block-sparse moments
--------------------

An independent moment engine is in
[`source/library/block_sparse`](./source/library/block_sparse). Instead of expanding the
symbolic hierarchy, it builds the Liouvillian in the basis of normally ordered bath
strings truncated at total order `K_max`, assembles it as a scipy CSR matrix, and iterates
the state to obtain the moments. It covers the same four cases (quantum/classical and
harmonic/anharmonic) and both projections, with the projection inferred from the shape of
the operator(s), and writes the same `moments_<case>.{scl,mat}.npz` schema.

```text
library/block_sparse
├── bath_mode.py          # family-aware bath modes Q_n/P_n and the (an)harmonic bath action
├── bath_polynomial.py    # normal ordering of bath-polynomial terms
├── expval_bath_poly.py   # Gaussian (Wick/hafnian) bath expectation values
├── apply_iLv_blocks.py   # one structured iLv application with I/Hs/V operator labels
├── bath_basis.py         # the truncated bath-string basis (BFS to K_max)
├── block_L.py            # the block-sparse Liouvillian and its CSR assembly
└── block_moments.py      # the moment iteration and scalar/matrix projection
```

The driver [`source/run.py`](./source/run.py) runs the block-sparse engine for the
`A-base_line` scenario (Ohmic density, `nohalf = True`, `Nmax_Omega = Pade_m + Pade_n + 2`)
and writes `output/moments/A-base_line/moments_<case>.{scl,mat}.npz`.
[`source/check.py`](./source/check.py) compares those against the symbolic method's
moments, kept under `output/moments/A_base_line.backup/`, over all four cases and both
projections, using the scale-invariant per-order relative error `||new - ref|| / ||ref||`
(the meaningful metric for matrix moments, whose entries can be dominated by cancellation).
The two methods agree to `~1e-7` (harmonic cases) and `~1e-11`–`1e-13`
(anharmonic/classical).

The remaining modules in [`source/library`](./source/library) are:

```text
library
├── block_sparse          # block-sparse moment engine (bath strings, Liouvillian, projections)
├── mkct_pade             # unified MKCT solver (mkct_solver) with pluggable engine (convolution),
│   │                     #   shared algebra (core), matrix GQME (matrix_gqme),
│   │                     #   legacy scalar functions (scalar_gqme)
│   └── pade_scan.py      # Padé-order scan against HEOM (writes output/pade_scan.*)
├── surface_hopping       # surface-hopping reference dynamics (bath, fssh, validation; mash retained unused)
├── contfrac_mkct_legacy  # legacy continued-fraction MKCT solver (reference only)
├── extended_heom.py      # extended (nonlinear) HEOM / extended DEOM for polynomial coupling
├── qutils.py             # quantum utilities: Pauli/basis/qubit, commutator, spin-boson model, expectation values, FFT
├── fsutils.py            # filesystem/IO: config loading, output writers and loaders
└── pltools.py            # plotting utilities and xlims parsing
```

The running scripts at the top level are:

```text
moments.py         # compute the moments (symbolic engine)
run.py             # compute the moments (block-sparse engine)
check.py           # compare the block-sparse and symbolic moments (A-base_line)
mkct.py            # MKCT driver: matrix correlations/dynamics, else the scalar autocorrelation
heom.py            # numerical reference dynamics (HEOM / extended HEOM)
sh.py              # surface-hopping reference dynamics (FSSH)
FIG3@robustness.py # per-method figures: MKCT against the references (HEOM, FSSH)
FIG2@reference.py  # consolidated reference-scenario comparison figure
FIG1@pade_conv.py  # Padé-convergence figure for the reference scenario
dmrg.py            # temporary MPS/tDMRG reference dynamics (not part of the paper)
```

Workspaces for the figures in the paper
---------------------------------------

All running demos for the paper are stored in this single workspace, driven by the
[`source/config`](./source/config) list:

- `A-base_line`: the reference scenario; its single `compare@A-base_line.pdf` compares the
  methods (HEOM, MKCT, FSSH) for the quantum and classical bath families.
- `B-slow_system`, `C-no_bias`, `D-strong_tunneling`: bias and tunnelling regimes (robustness).
- `E-fast_bath`, `F-slow_bath`: bath timescale (robustness).
- `G-lowT`, `H-highT`: temperature (robustness).
- `I-weak_coupling`, `J-strong_coupling`: coupling strength (robustness).
- `K-linear_quad`: linear–quadratic coupling.

The paper uses MKCT to post-process the moments computed by the code. A helper repository
written by the authors is available on
[GitHub](https://github.com/ruihao99/mkct_kit).

The numerical reference dynamics are computed with qutip's `HEOMSolver` for linear
coupling and with the extended HEOM (extended DEOM) solver in
[`source/library/extended_heom.py`](./source/library/extended_heom.py) for quadratic
coupling; see [`source/heom.py`](./source/heom.py). Earlier results used the DEOM
approach, whose code was developed by our collaborators and is available at the GitLab
repository [`moscal2.0`](https://git.lug.ustc.edu.cn/czh123/moscal2.0.git).

Surface-hopping reference dynamics
----------------------------------

In addition to the HEOM references, the code provides an independent classical-nuclei
reference computed by surface hopping: **FSSH** (fewest-switches surface hopping), in
[`source/library/surface_hopping`](./source/library/surface_hopping). It covers the
harmonic and anharmonic (quartic/Morse-truncated) bath, as well as the linear
(`V = sigma_z`) and quadratic (`V = |1><1|`, `K-linear_quad`) couplings.

Run the four cases (`qhm`, `qah`, `chm`, `cah`) with

```bash
cd source
python sh.py                       # whole RUNLIST
python sh.py A-base_line           # a single config
python sh.py -method fssh -n_traj 20000 -N 200 -dt 0.005
```

The data are written to `output/data/<prefix>/{pop,cohe,cohem,corr,xorr}_<method>_<case>.npz`
(with `<method>` = `fssh`). Note that these are **cross-checks**: with classical nuclei
they are reliable mainly for slow baths and high temperatures, and are expected to deviate
for fast/quantum baths.

Padé-order scan
---------------

MKCT is sensitive to the Padé order `(m, n)` of the memory kernel. The helper
[`source/library/mkct_pade/pade_scan.py`](./source/library/mkct_pade/pade_scan.py) scans
every admissible pair (`m, n >= 2`, `m + n <= N - 2`), scores the reconstructed QHM
observables against HEOM with the relative error
`E = sum_obs ||y - y'||_2 / ||y||_2`, and reports the best pairs per config:

```bash
cd source
python library/mkct_pade/pade_scan.py            # reuse cached results
python library/mkct_pade/pade_scan.py --rescan   # fresh scan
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
- The results are saved with `fsutils.save_time` in the schema
  `output/data/<prefix>/<quantity>_<tag>.npz` (`t`, `y`, `identifier`), with `<tag>` the
  case (`qhm`/`qah`/`chm`/`cah`), `heom`, or `<method>_<case>` for the surface-hopping data.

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
- `--heom`:    compute the numerical reference dynamics (`python heom.py`).
- `--sh`:      compute the surface-hopping reference dynamics (`python sh.py`; long-running).
- `--mkct`:    compute populations, coherence, correlations, and plots (`mkct.py`, `FIG3@robustness.py`, `FIG2@reference.py`).
- `--push`:    copy the generated figures into `../context/figures/`.
- `--all`:     run everything (also the default when no flag is given).

The order is `moments -> heom -> sh -> mkct (matrix, scalar, plot) -> push`, so that the
HEOM and surface-hopping references are available when plotting.

The block-sparse moment engine (an alternative to `moments.py`, run for `A-base_line`) and
its comparison with the symbolic moments are run directly. `check.py` reads the symbolic
moments from `output/moments/A_base_line.backup/`, a local (gitignored) copy produced by
`python moments.py`:

```bash
cd source
python run.py        # block-sparse moments -> output/moments/A-base_line/
python check.py      # compare against output/moments/A_base_line.backup/
```

Continuous integration
----------------------

This project uses [GitHub Actions](https://github.com/features/actions) as a hosted
continuous integration service, and the local setup and CI build the same `mkct`
environment from [`source/environment.yaml`](./source/environment.yaml). The `ci` workflow
([`.github/workflows/ci.yaml`](./.github/workflows/ci.yaml)) is path-filtered into parallel
jobs that byte-compile `source/` and run the config-resolution check along with the
surface-hopping and tDMRG regression suites. The `data` workflow
([`.github/workflows/data.yaml`](./.github/workflows/data.yaml)) generates heavy data
(moments, HEOM, MKCT, FSSH, tDMRG) for chosen configs and uploads per-config artifacts.

_Current build status:_
![build status](https://github.com/myhsia/mkct4sys-bath/actions/workflows/ci.yaml/badge.svg?branch=main)

Copyright and License
---------------------

Copyright (C) 2025–2026 by Mingyu Xia.

This work is released under the MIT License; the full text is in [`LICENSE`](./LICENSE).
