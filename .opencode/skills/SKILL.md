---
name: mkct
description: Quantum and classical spin-boson dynamics under harmonic and anharmonic bath
license: MIT
compatibility: opencode
metadata:
  audience: maintainers
  workflow: github
---

## Repository rules

- **Preserve the user's uncommitted changes.** If `git status` shows uncommitted changes you did
  not make, treat them as the user's intentional edits: never discard, revert, overwrite, or "fix"
  them back; build on top of them, and if they cause a problem (e.g., a compile overfull), flag it
  instead of silently undoing.
- **Keep these guides in sync (routine).** At the end of every task, review whether `AGENTS.md`
  and this `SKILL.md` need updating (new/changed files/scripts, commands, conventions,
  figures/plotting, pitfalls) and update them as part of the same task.
- Prefer `gh` (authenticated GitHub CLI) for remote/GitHub operations (`gh repo view`, `gh pr`,
  `gh issue`, `gh release`, `gh run`, `gh api`); use `git` for local add/commit/push.
- Manuscript writing and LaTeX conventions are recorded in `AGENTS.md` (Manuscript -> Writing style):
  impersonal prose, label-strong cross-references, no `\,`/em dashes/code-like strings, and the
  house math-source spacing (spaces around relations/operators, unbraced single-token `\frac`
  and sub/superscripts/`\text`), `\ab` delimiters only for tall content (large operator, or a
  `\hat` on an ascender or raised into an exponent, or `^\dagger`; plain for `\hat` on a
  baseline non-ascender), sized `\ab`/`\ab\big`/`\ab*` accordingly, never bare `\left...\right`,
  `& =` alignment tabs, column-aligned matrices/tables in the source, and
  labelled matrices via `kbordermatrix` (`nicematrix` is incompatible with RevTeX; its source
  layout is exempt from column-alignment and left as is). Display environments: `multline`
  for a single formula split at a binary operator, `align` for multi-relation/labelled-case
  displays, `dcases` for identical-operator case distinctions, and `psmallmatrix` for
  pure-numerical matrices. Reciprocals are written as negative powers (`\omega^{-1}`, not the
  `1/` slash), a literal nested `\frac`-in-`\frac` is avoided, and inline derivatives use `\odv`.
  Wick-contraction diagrams use the `simplewick` package (`\contraction`/`\bcontraction`, with
  explicit rises and pre-args). Single-letter superscript labels that could read as powers are
  parenthesized and upright (`\eta_n^{\text{(q)}}`, `\bm\Omega_n^{\text{(P)}}`); multi-letter
  labels (`^\text{bath}`, `^\text{anh}`) stay unparenthesized.
- Figures are read from `context/figures/` (copies of `source/output/figures/*.pdf`; gitignored).
  For a single-window (2-entry `xlims`) config each per-method PDF (`mkct@`/`fssh@`) is: page 1 the 16:1
  legend bar, page 2 the combined body (population left + autocorrelation/cross-correlation 2×2 grid right,
  no legend; 16:9; `GridPlt.reim4gridplt(..., pop_lines=...)`), page 3 the coherence body (16:9, no legend).
  A cut (two-window) config is analogous: page 1 the bar and pages 2–6 the legend-free bodies
  (population; auto; cross; coherence+; coherence−).
  The reference scenario (`A-base_line`) is instead consolidated by `FIG2@reference.py` into the single
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend, page 2 the classical-bath legend, page 3 the
  quantum-family body (HEOM + MKCT and FSSH for QHM/QAH), page 4 the classical-family body (MKCT and FSSH
  for CHM/CAH), pages 5–6 the two coherence bodies, page 7 the bath kernels (colour = case, linestyle =
  method: MKCT solid, FSSH dashed, HEOM black solid, one legend per family). So the manuscript includes
  the bar once per figure via `\legendbar{X}` (page 1) and `\benchfig{X}`/`\benchrow{group}{X}` read
  page 2; the reference scenario interleaves `\comparepage{n}{X}` as legend (1), quantum body (3),
  classical body (4), legend (2), and the appendix kernel figure reads page 7 of `compare@A-base_line.pdf`
  (the quadratic `K` as a single-column float: `\legendbar` + pages 2–4). A float's `\zlabel` goes after its
  `\caption` (floats/sections use `\zlabel`/`\zref`; `\label`/`\ref`/`\eqref` for equations and other
  sections). Label an equation only when it is actually `\eqref`-referenced; otherwise use an untagged
  display (`equation` environment to `\[…\]`, `align/multline` environment to `align*/multline*` environment, etc.), and downgrade any `\label` whose reference is later removed.
  Floats always use `[htbp]`, never `[tbp]`; full-width floats are a `figure` env inside
  `\onecolumngrid`/`\twocolumngrid`, never `figure*`. A figure may be stubbed with `example-image.pdf`.
- **Push and pull-request status.** After any push, check the run (`gh run list`, `gh run watch <id>`,
  `gh pr checks <n>`) and report it. Dependabot version-update PRs are approved and merged directly
  once the checks pass; every other PR is analyzed and brought to the user for a decision.
- **Local/CI parity.** CI builds the same `mkct` environment from `source/environment.yaml` (same
  interpreter pin, channels, `requirements.txt`) and runs the same commands as locally; when a
  dependency, validation suite, the interpreter pin/channels, or the conda interface changes, update
  both the local setup and `.github/workflows/ci.yaml` in the same change.

## Background

MKCT is a calculation method for open quantum systems. The moments should be calculated first, then the memory kernel is
obtained, and finally the population, auto-correlation function, coherence and cross-correlation function can be computed.

The spin-boson system is a typical system for research. The Hamiltonian contains: the system part, the bath part, and the
interaction part
$$
  \mathcal H = \mathcal H_\text{sys} + \mathcal H_\text{bath} + \mathcal H_\text{sys-bath}
$$
where the three parts are defined as follows.

1. The system part contains the energy bias $\epsilon$ and the tunneling splitting $\Delta$:
$$
  \mathcal H_\text{sys} = \frac{\epsilon}{2}\hat \sigma_z + \frac{\Delta}{2} \hat \sigma_x
$$
and sometimes people omit the constant factor $1/2$ in the above equation.

2. The Harmonic bath part is a collection of harmonic oscillators:
$$
  \mathcal H_\text{bath} = \sum_j \frac{\omega_j}{2} (\hat p_j^2 + \hat q_j^2)
= \sum_j \omega_j \biggl(\hat b_j^\dagger \hat b_j + \frac12\biggr)
$$
3. The interaction part is the coupling between the system and the bath:
$$
  \mathcal H_\text{sys-bath} = \hat V U(\hat q)
= \frac{\hat \sigma_z}{2} \sum_{i=0} \alpha_i \hat q^i
$$
where $\hat q = \sum_j c_j \hat q_j$, and also sometimes people omit the constant factor $1/2$ in the above equation.

Alternatively, the system part and the interaction operator can be expressed in the following braket form, especially for the
quadratic coupling case, the system part and the coupling operators are modified as
$$
  \mathcal H_\text{sys} = \frac\epsilon2 \hat\sigma_z \to
  \mathcal H_\text{sys} = \epsilon |1\rangle\langle 1|;\quad
  \mathcal V = \hat\sigma_z \to
  \mathcal V = |1\rangle\langle 1|
$$
See the published article
[Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings](./bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex)
to learn more.

In the code (`source/library/qutils.py`) `spin_boson(..., nohalf=True)` doubles the system and interaction, so the
implemented Hamiltonians are `H_sys = epsilon*sigma_z + Delta*sigma_x`, `V = sigma_z` (LSBM) and
`H_sys = 2*epsilon|1><1| + Delta*sigma_x`, `V = |1><1|` (QSBM). The spectral density used throughout is the Ohmic
`J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`.

## Former Work

1. <a id="mkct_1"></a>The published article
[Memory Kernel Coupling Theory: Obtain Time Correlation Function from Higher-order Moments](./bibliography/01-scalar_MKCT/drafts/00-mkct_1.tex)
implemented the MKCT method to compute the correlation function from moments.

2. <a id="mkct_2"></a>The published article
[Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings](./bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex)
computed the moments for the spin-boson model under the quantum harmonic case with linear and quadratic couplings and then
calculated the auto-correlation function from the moments via [1](#mkct_1).
This article is originally implemented in [this folder](./bibliography/01-scalar_MKCT/code).

3. <a id="tensor_mkct"></a>The published article
[Generalized quantum master equation from memory kernel coupling theory](./bibliography/03-tensor_MKCT/drafts/05-population.tex)
(*J. Chem. Theory Comput.* **22**, 4288 (2026); key `bi2026gqme`)
is based on [2](#mkct_2), it calculated the moments under the quantum harmonic case in the matrix form by

    - replacing the basis operator to a basis operator list and
    - replacing the Initial system density matrix to a matrix list

then obtained the population, coherence, auto- and cross-correlation function from the moments via [1](#mkct_1).
This article is originally implemented in
[this folder](./bibliography/03-tensor_MKCT/code).

## Current Work

All of the implementation demos and reference materials (the *former work* mentioned before is the *successful* part of them)
from my labmates are stored [here](./bibliography) first, and some of them have been adapted into
[this workspace](./source) and the [library](./source/library).

The running demos (for publication) are stored in [this workspace](./source), driven by the YAML
configurations in [`./source/config`](./source/config):

- `A-base_line` and `B–J`: the linear coupling case, both for the base parameters and for the extreme
  parameter regimes used to test the robustness of MKCT.
- `K-linear_quad`: the combined linear and quadratic coupling case.

The numerical reference dynamics are computed with qutip's `HEOMSolver` for linear coupling and with the
extended HEOM (extended DEOM) solver in [`./source/library/extended_heom.py`](./source/library/extended_heom.py)
for quadratic coupling; see [`./source/heom.py`](./source/heom.py).

**Contribution.** Following the scalar MKCT of [2](#mkct_2) and the tensorial MKCT of [3](#tensor_mkct), the
project extends the framework to anharmonic (`QAH`/`CAH`) and classical (`CHM`) baths, computes populations,
coherences, and auto-/cross-correlations from matrix moments, and benchmarks them against HEOM and the FSSH
surface-hopping reference. It uses the Ohmic density `J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`;
reference parameters (`A-base_line`): `epsilon=Delta=1`, `beta=0.6`, `lambd=0.4`, `wC=4`, `a'=0.4`; the robustness
scenarios are `B`–`J` (bias, tunnelling, bath timescale, temperature, coupling) plus `K` (linear–quadratic).

The main frame of this project is adapted from [2](#mkct_2)'s implementation, with the following modifications.

1. Based on [2](#mkct_2)'s implementation, the current work extends the MKCT method to compute the moments for the spin-boson
model under the **harmonic and anharmonic** bath in the **classical case and quantum case**, and now, there are 4 cases:

    - `QHM`: Quantum Harmonic,
    - `QAH`: Quantum anharmonic,
    - `CHM`: Classical harmonic, and
    - `CAH`: Classical anharmonic.

What I have done is to add a lot of `if quantum` and `if anharmon` in the [library](./source/library), then, in order to run
the 4 cases, I wrote the `cases` matrix like
```python
  (True,  0.0,      ...),
  (True,  anharmon, ...),
  (False, 0.0,      ...),
  (False, anharmon, ...),
```
and also, different from the implementation of [2](#mkct_2), I applied a `RUNLIST` instead of plenty of folders, especially in
the original [folder](./bibliography/01-scalar_MKCT/code/03-parameter_regimes).

Additionally, for convenient, I created the [qutils.py](./source/library/qutils.py) script for quantum utilities
(operators/states and ladder operators, the projection-shape detector, spin-boson models and the
coupling-coefficient parser, the Ohmic coupling and spectral density, Gauss-Legendre bath modes, and
thermal statistics, expectation values, and FFT),
the [fsutils.py](./source/library/fsutils.py) script for filesystem/output IO,
and the [pltools.py](./source/library/pltools.py) script for plotting and xlims parsing quickly.
The sub-libraries import the shared primitives from `qutils` (adding `source/library` to `sys.path`),
so the operators/states and the bath construction live in one place rather than being repeated in the
former `surface_hopping/bath.py` and `dmrg/bath.py` modules; the high-level composition (observable sets,
bath-tilt coefficients, adiabatic-model helpers) stays explicit in the drivers.

2. Next, the implementation of [3](#tensor_mkct) is merged in the [library](./source/library).

    - For the moments calculation, the function `project_to_A` in
    [sb_general_term.py](./source/library/moment/symbolic/sb_general_term.py)
    supports both a mono matrix and a matrix list, with the projection mode
    inferred from the shapes of `A`/`sigma_0` by `detect_projection` (a single
    operator paired with a single density matrix, or an operator list paired
    with the matching density-matrix list; a mono/list mismatch raises).
    - For the population, coherence, auto-correlation function, and cross-correlation function calculation, I directly moved the
    [mkct_kit_matrix](./bibliography/03-tensor_MKCT/code/mkct_kit_matrix) to the [library](./source/library).

After the above modifications, the `cases` matrix is changed to
```python
  (True,  0.0,      A_mono, sigma_0_mono),
  (True,  anharmon, A_mono, sigma_0_mono),
  (False, 0.0,      A_mono, sigma_0_mono),
  (False, anharmon, A_mono, sigma_0_mono),
  (True,  0.0,      A_list, sigma_0_list),
  (True,  anharmon, A_list, sigma_0_list),
  (False, 0.0,      A_list, sigma_0_list),
  (False, anharmon, A_list, sigma_0_list),
```
with the projection mode no longer spelled out: `poly_moments` infers it from
the shapes of `A` and `sigma_0` (via `detect_projection`).

### 3. The classical and anharmonic branches

Building on the four cases above, the moment library now supports:

- **Classical bath** (system + interaction stay quantum): the classical system–bath coupling is derived from the
  canonical detailed-balance condition `L rho_eq = 0`, giving the Poisson term `-V {U, A}` (V on the left) in
  [`sb_general_term.py`](./source/library/moment/symbolic/sb_general_term.py). The classical branch drops the quantum
  commutator cross-terms (`theta`) from the **bath action** and uses `eta^{class} = (2/pi beta) int J(w) w^{n-1}`;
  the interaction still produces `theta_n` through the Poisson bracket `-V {U, A}` (note: the classical moments
  therefore do retain `theta_n`, e.g. the `-2 i theta_1` term in `Omega_3`).
- **Quantum anharmonic bath**: a **weight-family** extension of `BathMode` (see
  [`bath_mode.py`](./source/library/moment/bath_mode.py), [`memory.py`](./source/library/moment/memory.py),
  [`expval_bath_poly.py`](./source/library/moment/symbolic/expval_bath_poly.py)) linearises the quartic residual
  `-a^2 sum_j c_j w_j^{n+1} q_j^3` with the quantum thermal variance: `-(3a^2/2) R_{n+1}`,
  `R_{n+1} = sum_j c_j w_j^{n+1} coth(beta w_j / 2) q_j` (family 1). The classical branch keeps `-3 a^2 / beta Q_n`.
- **Rescaling**: with `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n` and
  `theta_n^s = eta_n^s = s^{n+2}(...)`; the solver recovers physical values via `Omega/s` and `Kt/s^2`.
- **Coupling strength**: a larger `lambd` is a stronger system–bath coupling; `I-weak_coupling` is
  `lambd: "/1.6"` (λ=0.25) and `J-strong_coupling` is `lambd: "*2.5"` (λ=1.0).
- Regression check: `python library/surface_hopping/validation.py` (run from `./source`).

### 4. Surface-hopping reference dynamics

An independent classical-nuclei reference, implemented in
[`./source/library/surface_hopping`](./source/library/surface_hopping) and driven by
[`./source/sh.py`](./source/sh.py):

- Method: **FSSH** (a MASH implementation is retained in `mash.py` but disabled via `METHODS`).
- Covers the harmonic/anharmonic bath and the linear (`V = sigma_z`) and quadratic (`V = |1><1|`) couplings.
- Generates the four cases and writes `output/data/<prefix>/{pop,cohe,cohem,corr,xorr}_<method>_<case>.npz`.
- Selection is by the `METHODS`/`CASES` lists; flags `-method -n_traj -N -wmax_factor -dt -seed`.
- `FIG3@robustness.py` overlays them as figure groups: `mkct@` (MKCT + HEOM) and `fssh@` (FSSH + HEOM); the
  reference scenario is consolidated by `FIG2@reference.py` instead (see the figure layout note above,
  `compare@`).
- Caveat: classical nuclei, so it is a cross-check, reliable mainly for slow baths and high temperature.

### 4b. tDMRG reference dynamics (temporary)

A **temporary** (not in the manuscript) wavefunction reference, implemented in
[`./source/library/dmrg`](./source/library/dmrg) and driven by [`./source/dmrg.py`](./source/dmrg.py),
using the TeNPy MPS backend (`physics-tenpy`):

- Method: **MPS / tDMRG** (two-site TDVP).  The star-shaped Ohmic bath (shared discretization with
  `surface_hopping.bath`) is rotated to a **one-dimensional chain** by a Lanczos tridiagonalisation
  (coupling vector as seed), so the system couples only to the first chain site and the state stays
  low-entanglement; the finite-temperature bath is a **thermofield-double purification**, prepared by
  imaginary-time TDVP of the physical chain from ``sum_n |n>|n>``.
- One shared lattice `[system, (phys_k, aux_k), ...]` with both a real-time and a preparation model;
  harmonic `Om_k n_k`, quartic `(a^2 Om_k/4) q_k^4` (local chain approximation), coupling
  `sigmaz sum_j c_j q_j`.
- The five observables come from just **two** propagations `|phi_b(t)> = U|b>|TFD>` (b = 0, 1), because
  every time-zero system operator is rank one (`sigma_x|0><0| = |1><0|`, `Y|chi><chi| = |Ychi><chi|`,
  with `|chi>`, `|Ychi>` linear in `|0>`, `|1>`); cross terms are `M_ab = <phi_a|sigma_x|phi_b>`.
- Writes `output/data/A-base_line/{pop,cohe,cohem,corr,xorr}_dmrg_<case>.npz` for the four cases; the
  reference scenario is consolidated into `compare@A-base_line.pdf`, so `FIG3@robustness.py` no longer renders a
  `dmrg@` figure for it.
- Caveat: MPS can only represent the **quantum** bath; the classical-bath cases have a coupling
  variance below the quantum zero-point and so are **not** a quantum Gibbs state.  `chm`/`cah` use the
  star geometry with a per-mode **squeezed** thermal state matching the classical variance
  (`<q^2> = 1/(beta w)`) and are approximate.


### 5. Padé-order optimization

MKCT is sensitive to the Padé order `(m, n)` of the memory kernel (`Nmax = m + n + 2` moments required).
[`./source/library/mkct_pade/pade_scan.py`](./source/library/mkct_pade/pade_scan.py) scans every
admissible pair (`m, n >= 2`, `m + n <= N - 2`) and scores QHM against HEOM by
`E = sum_obs ||y - y'||_2 / ||y||_2` (reported as the mean relative error `(E/5)*100 %`), writing
`output/pade_scan.md` and `output/pade_scan_results.json`. Run with the cached JSON or `--rescan`. The
markdown gives the full worst-to-best ranking per config; the JSON keeps every pair, recording
infeasible (singular) ones as `null`. The reference-scenario error matrix is drawn in `fig:pade` by
`FIG1@pade_conv.py`. The five observables are the population, the two coherences, the autocorrelation, and
the cross-correlation, compared as complex series over the full `[0, tf]`.

### 6. Bath kernels

`moments.py` evaluates the bath kernels incidentally; it also dumps the four families
$\theta_n(0,0)$, $\eta_n^\text q(0,0)$, $\eta_n^\text q(0,1)$, $\eta_n^\text c(0,0)$ for
$n = 0,\dots,\texttt{Nmax\_Omega}-1$ to `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`,
`eta_q_01`, `eta_c`; `eta_q_01[0] = NaN`, since it diverges). The generic `GridPlt.semilog_page`
(`pltools.py`) draws a semilog page, with the values (including the $n{=}0$ divergence
arrow) supplied by the caller; `FIG2@reference.py` renders it as page 7 of `compare@A-base_line.pdf`,
which the manuscript includes in the appendix.

### 7. Padé-convergence figure

[`./source/FIG1@pade_conv.py`](./source/FIG1@pade_conv.py) solves the QHM GQME for the reference scenario at
orders chosen from the scan: the explicit `PICKS` list or, when `PICKS` is None, the best-ranked
pair plus two others spanning the bounded error range (so the displayed orders are not hand-picked
and not ordered by moment count), saves
`output/data/<prefix>/{corr,xorr}_pade<m>-<n>.npz` through `save_time`, and writes
`output/figures/pade@<prefix>.pdf` (page 1 the 16:1 legend bar, page 2 the 16:9 body: the
auto-/cross-correlation Re/Im grid on the left, the square reference-scenario error matrix with its
colour bar on the right, HEOM first, best pair starred and selected orders circled) overlaying the
existing HEOM reference. The manuscript's convergence figure includes pages 1–2 of
`pade@A-base_line.pdf`.

### 8. One MKCT solver, pluggable convolution engines

The former `pade_mkct` package is **removed**; the MKCT driver `mkct.py` uses one class,
[`mkct_pade.mkct_solver.MKCT_solver`](./source/library/mkct_pade/mkct_solver.py). It holds the
shared moment algebra (`get_Kn_initial`, `tilde_Omega_from_Omega_recursive`) and delegates the convolution
to an engine chosen from the moment rank: `GQMEConvolution` (matrix `(N, d, d)`, wrapping `MoriGQMESolver`)
or `ScalarConvolution` (scalar `(N,)`, the legacy `autocorr_convolution` plus the symbolic `get_K1s`), both
in `convolution.py`; the raw scalar functions live in `scalar_gqme.py` and the Taylor/Pade algebra in
`core.py`. An explicit `engine=` overrides the automatic choice. The scalar path is a faithful port of the
legacy algorithm, so results are bit-identical (preserving, e.g., the legacy `C(0) ≈ 0.5` of the FFT
inverse rather than the matrix GQME's `C(0) = 1`), and it retains `kernel_order > 1` (via the symbolic
`get_K1s`), which the GQME engine does not support. The matrix path is unchanged.
`moments.py` writes both projections (`moments_<case>.{mat,scl}.npz`).

### 9. Block-sparse moments (second moment engine)

An independent moment engine lives in
[`moment/block_sp`](./source/library/moment/block_sp) and is driven by
[`moments.py -method block_sp`](./source/moments.py). It does not import the symbolic engine; it reproduces the same
moments through a different representation and is validated against the symbolic method by
[`check.py`](./source/check.py).

- **Bath-string basis** (`bath_basis.py`): a key is `(positions, momenta)`, each entry a
  `(power, family)` pair; from the empty string, `BathStringBasis` enumerates the normally
  ordered strings reachable by repeated `iLv` up to total order `K_max` (`closure=True`
  instead iterates to a fixed point, for propagation). Family 1 is the `coth` thermal weight
  of the quantum anharmonic correction. The BFS is parallelized with joblib
  (`njobs`/`innermax`, chunked, order-preserving); the CSR assembly/matvec are serial
  (measured ~1.4x on 8 logical cores).
- **Structured `iLv`** (`apply_iLv_blocks.py`): one application maps `G x poly` to
  `(new_key, A, B) -> c` with the system-operator slots `A, B in {I, Hs, V}` (so
  `op -> A @ op @ B`), without materialising the operators. The quantum `iLSB` is
  `i[V,op]U`; the classical branch is the Poisson `{O,V}U - V O U'(q) sum_k mu_k P`.
- **Bath algebra** (`bath_mode.py`, `bath_polynomial.py`, `expval_bath_poly.py`):
  family-aware modes and the harmonic/anharmonic bath action (`P_n -> -Q_{n+1}` and, for
  `anharmon != 0`, `-(3a^2/2) R_{n+1}` quantum / `-3a^2/beta Q_n` classical); normal ordering
  through commutators; the fast Wick/hafnian expectation values (`eta`, `theta`; no Q-P cross
  terms for the classical bath).
- **Liouvillian** (`block_L.py`): the basis plus the triples assemble
  `L_{alpha,beta} = sum_k c_k kron(B^T, A)`; `to_sparse()` builds the global CSR matrix and
  `matvec`/`vec_to_blocks` give the block-wise form.
- **Moments** (`block_moments.py`): one entry point, `block_moments`, infers the projection
  from `A`/`sigma_0` via `detect_projection`; it iterates `x_{n+1} = L x_n` and projects
  either as a scalar covector `phi . x_n` or onto the operator basis
  (`Omega_n[j,i] = sum_alpha <alpha> Tr(G_alpha^(j) A_i^dagger)`), writing the canonical
  `moments_<case>.{scl,mat}.npz`. `K_max` is the bath-string truncation (`deg*Nmax_Omega` by
  default).
- **Driver and validation**: `moments.py -method block_sp` (the default) uses the Ohmic
  `J`, `nohalf=True`, `Nmax_Omega = Pade_m + Pade_n + 2`; `check.py` compares
  `output/moments/<prefix>` (block) with `output/moments.backup/<prefix>` (symbolic)
  over the four cases and both projections, using `||new-ref||/||ref||` per order. The
  observed agreement is `~1e-7` (harmonic) and `~1e-11`-`1e-13` (anharmonic/classical).

## Conventions

- Run everything from `./source` with the `mkct` conda env active.
- `scale` in a config is a **numerical device only**; physical parameters are the raw YAML values and the
  reported time axis is physical. With `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n`
  and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the solver recovers physical values via `Omega/s` and `Kt/s^2`.
- A larger `lambd` is a stronger system–bath coupling; `I-weak_coupling` is `lambd: "/1.6"` (λ=0.25) and
  `J-strong_coupling` is `lambd: "*2.5"` (λ=1.0).
- Results use `fsutils.save_time`, schema `output/data/<prefix>/<quantity>_<tag>.npz` (`t`, `y`, `identifier`).
- Moments are stored as native `.npz` under `output/moments/<prefix>/` (`moments_<case>.{mat,scl}.npz`,
  written by `moments.py` in both projections): the
  matrix projection is a complex `(n_moments, d, d)` array (no flat-text trick), the scalar projection `(n_moments,)`.
- The block-sparse engine (`moments.py -method block_sp`, `moment/block_sp/`) writes the same schema; its projection is
  inferred by `detect_projection` (single `(d,d)` operator vs `(N,d,d)` list), and the bath
  strings are truncated at `K_max` (default `deg*Nmax_Omega`, exact for the first
  `Nmax_Omega` moments).  The BFS runs in parallel with joblib
  (`-njobs`/`-inner_max_num_threads`); the CSR phases are serial.  `check.py` compares
  `output/moments/<prefix>` (block) with
  `output/moments.backup/<prefix>` (symbolic, a local gitignored artifact) by
  `||new-ref||/||ref||` per order.
- **Coding style** (all Python code in the repository, not just the moment modules): spaces
  around `=` in keyword arguments and decorator parameters (`BathMode(sig = -1, n = ...)`,
  `key = lambda x: (x.n, x.fam)`, `@dataclass(frozen = True, slots = True)`), with consecutive
  keyword-argument lines of a call aligning their `=` to one column; one parameter per
  line in multi-line signatures with `) -> type` on the closing line, and a `# %%` marker at the
  top of a module.  File trees/tables align their inline comments to a common column, and a
  related group of imports aligns the `import` keyword.
- The MKCT driver `mkct.py` resolves the mode per prefix (`resolve_mode`): **matrix** (populations,
  coherence, auto-/cross-correlation) when the matrix moments exist, otherwise **scalar** (autocorrelation
  only) when only the scalar moments exist.  Both paths use the unified
  `mkct_pade/mkct_solver.py`.  A **scalar-only** prefix is drawn by `FIG3@robustness.py` /
  `FIG2@reference.py` as a reduced one-page autocorrelation figure (one full-height Re/Im row), dropping the
  population/coherence/cross pages that lack data.
- `mkct.py` uses a shared `DT = 1e-3` and `TF = 20`: it solves to `tf = TF * xlims[0][1]` and outputs
  `[0, xlims[0][1]]`; both engines truncate the result to `tfout` (the scalar engine runs the convolution to
  `tf` and cuts the output, like the GQME engine whose time-domain march stops at `tfout`).
- The anharmonic quartic coefficient is `a = anharmon * sqrt(7/6)`.
- **`xlims`**: 2 entries `[[0, T], n]` = single-window figure (`n` tick pieces); 4 entries
  `[[t0,t1], n0, [t2,t3], n1]` = cut (two-window). `xlims[0][1]` is the calculation/output time `tfout`
  (`heom.py`/`sh.py`/`mkct.py`), so enlarging a window needs re-running those drivers, shrinking
  only needs the plotting scripts (`FIG3@robustness.py` / `FIG2@reference.py`).

## Workflows and validation

```bash
python moments.py && python heom.py && python sh.py && python mkct.py
python FIG3@robustness.py && python FIG2@reference.py     # per-method + reference-scenario figures
python FIG1@pade_conv.py                                  # Padé-convergence figure (QHM)
python library/mkct_pade/pade_scan.py --rescan     # Padé-order scan
python library/surface_hopping/validation.py              # SH regression suite
python dmrg.py A-base_line                                # temporary tDMRG reference data
python library/dmrg/validation.py                         # tDMRG regression suite
```

Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -method block_sp && python check.py
```

CI (`.github/workflows/ci.yaml`) is path-filtered (`changes` job) into parallel jobs that share one
cached `mkct` conda environment (composite action `.github/actions/mkct-env`, built from
`source/environment.yaml`, interpreter pinned `python=3.15.0`, bumped by Dependabot's conda ecosystem;
`requirements.txt` stays unpinned/latest): `syntax` byte-compiles `source/`, and `config`,
`surface_hopping`, `dmrg` run the `config/*.yaml` resolution and the two suites above. The production
`moments.py` pipeline is too heavy and is not run in CI.

Heavy data is generated by the `data` workflow (`.github/workflows/data.yaml`): a `config × leg`
matrix (`leg` = `mkct`/`heom`/`sh`/`dmrg`, the `mkct` leg computing the moments first), each leg
uploading a `data-<config>-<leg>` artifact. The moments step uses the default `block_sp`
engine. It runs manually (`methods` + `configs`, default all) and
automatically on any `source/config/*.yaml` change, recomputing all methods for **only the changed
configs**. Retrieve with `gh run watch` then `gh run download -D <tmp>` and copy into
`source/output/` (see the global `ci-artifacts` skill).
