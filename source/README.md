# Supporting information for "Quantum and Classical Spin-Boson Dynamics with Harmonic and Anharmonic Baths from Memory Kernel Coupling Theory"

Source code implementing memory kernel coupling theory (MKCT) for the spin-boson model with quantum or classical baths and harmonic or quartic-anharmonic potentials. The moments are computed symbolically as a hierarchy of higher-order moments, and the resulting generalized quantum master equation yields the populations and the auto- and cross-correlation functions, benchmarked against hierarchical equations of motion (HEOM) and fewest-switches surface hopping (FSSH).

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
├── FIG1@pade_conv.py
├── FIG2@reference.py
├── FIG3@robustness.py
├── dmrg.py
├── sh.py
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
└── writer.py            # class for writing moments to .npz (native arrays)
```

Two notes on `library/symb_moments`:

- `bath_mode.py` carries an optional **weight-family** tag on `BathMode`, used by the quantum anharmonic correction.
- `sb_general_term.py` implements the quantum Liouvillian, the derived classical (quantum-system + classical-bath)
  system–bath coupling, and the thermal-variance linearisation of the quartic bath term.

The moments are stored under `output/moments/<prefix>/` as native `.npz` arrays
(`moments_<case>.{mat,scl}.npz`): the matrix projection is a complex `(n_moments, d, d)` array and the
scalar projection a complex `(n_moments,)` array, replacing the former flat-text `.dat` files.

The remaining modules in `library` are:

```text
library
├── mkct_pade_matrix      # unified MKCT solver (mkct_solver) with pluggable engine (convolution),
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
moments.py      # compute the moments
mkct_matrix.py  # matrix MKCT: populations, coherence, auto- and cross-correlation
mkct_scalar.py  # scalar MKCT: memory kernel, autocorrelation, absorption lineshape
heom.py         # numerical reference dynamics (HEOM / extended HEOM)
sh.py           # surface-hopping reference dynamics (FSSH)
FIG3@robustness.py # per-method figures: MKCT against the references (HEOM, FSSH)
FIG2@reference.py  # consolidated reference-scenario comparison figure
FIG1@pade_conv.py  # Padé-convergence figure for the reference scenario
dmrg.py         # temporary MPS/tDMRG reference dynamics (not part of the paper)
```

### Workspaces for the figures in the paper

All running demos for the paper are stored in this single workspace, driven by the `config` list:

- `A-base_line`: the reference scenario; its single `compare@A-base_line.pdf` compares the methods
  (HEOM, MKCT, FSSH) for the quantum and classical bath families.
- `B-slow_system`, `C-no_bias`, `D-strong_tunneling`: bias and tunnelling regimes (robustness).
- `E-fast_bath`, `F-slow_bath`: bath timescale (robustness).
- `G-lowT`, `H-highT`: temperature (robustness).
- `I-weak_coupling`, `J-strong_coupling`: coupling strength (robustness).
- `K-linear_quad`: linear--quadratic coupling.

The paper uses MKCT to post-process the moments computed by the code. A helper repository is written by the authors and is available on [GitHub](https://github.com/ruihao99/mkct_kit).

The numerical reference dynamics are computed with qutip's `HEOMSolver` for linear coupling and with the extended HEOM (extended DEOM) solver in [`library/extended_heom.py`](./library/extended_heom.py) for quadratic coupling; see [`heom.py`](./heom.py). Earlier results used the DEOM approach, whose code was developed by our collaborators and is available at GitLab repository [`moscal2.0`](https://git.lug.ustc.edu.cn/czh123/moscal2.0.git).


## Surface-hopping reference dynamics

In addition to the HEOM references, the code provides an independent
classical-nuclei reference computed by surface hopping: **FSSH**
(fewest-switches surface hopping), in
[`library/surface_hopping`](./library/surface_hopping). It covers the
harmonic and anharmonic (quartic/Morse-truncated) bath, as well as the linear
(`V = sigma_z`) and quadratic (`V = |1><1|`, `K-linear_quad`) couplings.

Run the four cases (`qhm`, `qah`, `chm`, `cah`) with

```bash
python sh.py                       # whole RUNLIST
python sh.py A-base_line           # a single config
python sh.py -method fssh -n_traj 20000 -N 200 -dt 0.005
```

The data are written to `output/data/<prefix>/{pop,cohe,cohem,corr,xorr}_<method>_<case>.npz`
(with `<method>` = `fssh`). Note that these are **cross-checks**: with
classical nuclei they are reliable mainly for slow baths and high temperatures,
and are expected to deviate for fast/quantum baths.

## Padé-order scan

MKCT is sensitive to the Padé order `(m, n)` of the memory kernel. The helper
[`library/mkct_pade_matrix/pade_scan.py`](./library/mkct_pade_matrix/pade_scan.py)
scans every admissible pair (`m, n >= 2`, `m + n <= N - 2`), scores the
reconstructed QHM observables against HEOM with the relative error
`E = sum_obs ||y - y'||_2 / ||y||_2`, and reports the best pairs per config:

```bash
python library/mkct_pade_matrix/pade_scan.py            # reuse cached results
python library/mkct_pade_matrix/pade_scan.py --rescan   # fresh scan
```

Results are cached to `output/pade_scan_results.json` and a markdown summary is
written to `output/pade_scan.md`. The per-config `Pade_m`/`Pade_n` in
[`config`](./config) were chosen from this scan.

## Conventions

- Configurations in [`config`](./config) may inherit from a `base` and override
  parameters with relative factors (e.g. `wC: "*3"`). The `scale` entry is a
  **numerical device only**: the physical parameters are the raw YAML values,
  and the reported time axis is the physical time.
- The four dynamics cases are `QHM` (quantum harmonic), `QAH` (quantum
  anharmonic), `CHM` (classical harmonic) and `CAH` (classical anharmonic).
- The results are saved with `fsutils.save_time` in the schema
  `output/data/<prefix>/<quantity>_<tag>.npz` (`t`, `y`, `identifier`), with `<tag>` the case
  (`qhm`/`qah`/`chm`/`cah`), `heom`, or `<method>_<case>` for the surface-hopping data.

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

Build all the examples

```bash
lua build.lua --all
```

`build.lua` accepts the following flags:

- `--clean`:   clean the cached and output files.
- `--moments`: compute the moments (`python moments.py`).
- `--heom`:    compute the numerical reference dynamics (`python heom.py`).
- `--sh`:      compute the surface-hopping reference dynamics (`python sh.py`; long-running).
- `--mkct`:    compute populations, coherence, correlations, and plots (`mkct_matrix.py`, `mkct_scalar.py`, `FIG3@robustness.py`, `FIG2@reference.py`).
- `--push`:    copy the generated figures into `../context/figures/`.
- `--all`:     run everything (also the default when no flag is given).

The order is `moments -> heom -> sh -> mkct (matrix, scalar, plot) -> push`, so
that the HEOM and surface-hopping references are available when plotting.
