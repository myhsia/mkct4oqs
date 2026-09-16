# Supporting information for "Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings"

Source code implementing the methods for computing higher-order moments as described in the paper "Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings". This code provides a general framework for evaluating time derivatives of quantum correlation functions through exact moment expansions, enabling applications across a wide range of open quantum system models and coupling regimes.

## Directory structure and files
The directory structure is as follows:

```text
.
├── build.lua
├── config
├── environment.yaml
├── heom.py
├── moments.py
├── mkct_matrix.py
├── mkct_scalar.py
├── npzplot.py
├── README.md
├── requirements.txt
└── library
```

### Source code
The source code for computing the moments is located in the `library/symb_moments`. The directory structure and simple description of the files are as follows:

```text
library/symb_moments
├── apply_iLv.py         # wrappers for applying the Liouvillian operator and evaluating the Mori inner products
├── bath_mode.py         # class for the bath modes Qm (Eq. 21) and Pn (Eq. 22).
├── bath_polynomial.py   # class for the bath polynomial terms in the general term (Eq. 20)
├── expval_bath_poly.py  # symbolic evaluation of the bath polynomial expected value using the generating function (Eq. 32)
├── memory.py            # spectral-density integrals (theta_n, eta_n) and the joblib memory cache
├── poly_moments.py      # The main function for computing the moments
├── sb_general_term.py   # class for the general term (Eq. 20)
└── writer.py            # class for writing the output files
```

The remaining modules in `library` are:

```text
library
├── pade_mkct             # scalar MKCT solver and IO helpers (core, solver, runner)
├── mkct_pade_matrix      # matrix MKCT solver (core, mkct_solver, matrix_mori_gqme_solver)
├── extended_heom.py      # extended (nonlinear) HEOM / extended DEOM for polynomial coupling
├── models.py             # spin-boson Hamiltonians (LSBM / QSBM)
├── matools.py            # Pauli/basis/qubit helpers, moments IO, expectation values
├── pltools.py            # plotting utilities
└── sharecfg.py           # YAML config loading/merging and xlims parsing
```

The running scripts at the top level are:

```text
moments.py      # compute the moments
mkct_matrix.py  # matrix MKCT: populations, coherence, auto- and cross-correlation
mkct_scalar.py  # scalar MKCT: memory kernel, autocorrelation, absorption lineshape
heom.py         # numerical reference dynamics (HEOM / extended HEOM)
npzplot.py      # compare the MKCT results against the reference
```

### Workspaces for the figures in the paper

All running demos for the paper are stored in this single workspace, driven by the `config` list:

- `A-base_line`: base linear case. Corresponds to FIG. 1.
- `L-linear_quad`: linear + quadratic coupling. Corresponds to FIG. 2.
- `B-slow_system`, `C-no_bias`, `D-weak_tunneling`, `E-strong_tunneling`: linear parameter regimes. Correspond to FIG. 3.
- `F-fast_bath`, `G-slow_bath`: fast/slow bath. Correspond to FIG. 4.
- `H-lowT`, `I-highT`: low/high temperature. Correspond to FIG. 5.
- `J-weak_coupling`, `K-strong_coupling`: weak/strong coupling. Correspond to FIG. 6.

The paper uses MKCT to post-process the moments computed by the code. A helper repository is written by the authors and is available on [GitHub](https://github.com/ruihao99/mkct_kit).

The numerical reference dynamics are computed with qutip's `HEOMSolver` for linear coupling and with the extended HEOM (extended DEOM) solver in [`library/extended_heom.py`](./library/extended_heom.py) for quadratic coupling; see [`heom.py`](./heom.py). Earlier results used the DEOM approach, whose code was developed by our collaborators and is available at GitLab repository [`moscal2.0`](https://git.lug.ustc.edu.cn/czh123/moscal2.0.git).


## Workflows for building

Generate the config list

```bash
cd /path/to/config
for f in *; do [ -f "$f" ] && echo "    \"${f%%.yaml}\","; done
```

Create env & install requirements

```bash
conda create -n mkct
conda activate mkct
conda install --yes --file /path/to/requirements.txt
```

Install local package with specific path (if necessary)

```bash
conda install conda-build
conda develop /path/to/folder
```

Build all the examples

```bash
texlua build.lua --all   # or `lua build.lua --all` if a standalone interpreter is installed
```

`build.lua` accepts the following flags:

- `--clean`:   clean the cached and output files.
- `--moments`: compute the moments (`python moments.py`).
- `--mkct`:    compute populations, coherence, correlations, and plots (`mkct_matrix.py`, `mkct_scalar.py`, `npzplot.py`).
- `--heom`:    compute the numerical reference dynamics (`python heom.py`).
- `--push`:    copy the generated figures into `../context/figure/`.
- `--all`:     run everything (also the default when no flag is given).
