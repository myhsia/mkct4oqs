---
name: mkct
description: MKCT moment method for spin-boson dynamics (harmonic and anharmonic baths, linear and quadratic coupling, quantum and classical-bath branches) — use when computing, validating, explaining or plotting MKCT moments, memory kernels and correlation functions
license: MIT
compatibility: opencode
metadata:
  audience: maintainers
  workflow: github
---

## Repository rules

Shared conventions (repo etiquette, Python style, the git/PR workflow, LaTeX writing and source
style, tooling/upkeep, local/CI parity) live in the global `repo-rules` skill.

Project-specific figure layout:
- Figures are read from `context/figures/` (copies of `source/output/figures/*.pdf`; gitignored).
  For a single-window (2-entry `xlims`) config each per-method PDF (`mkct@`/`fssh@`) is: page 1 the 16:1
  legend bar, page 2 the combined body (population left + autocorrelation/cross-correlation 2×2 grid right,
  no legend; 16:9; `GridPlt.reim4gridplt(..., pop_lines=...)`), page 3 the coherence body (16:9, no legend).
  A cut (two-window) config is shorter: page 1 the bar, page 2 the population page (a 1×2 cut, no
  Re/Im row), pages 3–4 the correlation and coherence bodies, both the standard single-window 4-grid
  over `[[0, 24], 4]` (`FIG4@robustness.py::std_xlims`; the population keeps the cut `xlims`).
  The basis correlation matrix of each method is drawn separately by the shared
  `FIG0@corrmat.py` (`corrmat-<method>@<prefix>.pdf`, one page per case: the 4x4 elements
  `C_ij(t)` with real blue and imaginary red, full calculated window `[0, tf]`, common
  y-range -1/0/1 a hair beyond, no legend bar); every method present in the data directory
  is drawn (`mkct` here; `fssh`/`mash` in `sh4oqs`, `dmrg` in `dmrg4oqs`, each repo from its
  own data) and `-ref DIR` points at the shared HEOM/extDEOM reference overlaid on the
  `qhm` page in dashed black.
  The reference scenario (`A-base_line`) is also consolidated by `FIG3@reference.py` into a single
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend, page 2 the classical-bath legend, page 3 the
  quantum-family body (HEOM + the MKCT/Cayley/FSSH archives present for QHM/QAH; the reference data
  hold MKCT and FSSH), page 4 the classical-family body (the same for CHM/CAH), pages 5–6 the two
  coherence bodies, page 7 the bath kernels (colour =
  case, linestyle = method: MKCT solid, Cayley dash-dot, Cayley-dressed dotted, FSSH dashed, HEOM black
  solid, one legend per family). So the manuscript includes
  the bar once per figure via `\legendbar{X}` (page 1) and `\benchfig{X}` reads
  page 2; the reference scenario interleaves `\comparepage{n}{X}` as legend (1), quantum body (3),
  classical body (4), legend (2), and the appendix kernel figure reads page 7 of `compare@A-base_line.pdf`
  (the quadratic `K` as a single-column float: `\legendbar` plus the cut population page and
  the standard 4-grid correlation page, i.e. PDF pages 2–3; its page-4 coherence body is not
  included).
  LaTeX float-placement and cross-reference rules (labels, `\zref`, `[htbp]`) are in the workspace
  `repo-rules` skill.
- The group-meeting deck (`context/mkct4oqs-talk.tex`) and its transcript
  (`context/speech_mkct4oqs-talk.tex`) quote this manuscript. A change the manuscript records is
  mirrored in both in the same task; the rule and the build commands are in `AGENTS.md`, under
  *Manuscript* → *Talk*.

(Push and pull-request status and local/CI parity: see the global `repo-rules` skill.)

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
[Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings](../../../bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex)
to learn more.

In the code (`source/library/qutils.py`) `spin_boson(..., nohalf=True)` doubles the system and interaction, so the
implemented Hamiltonians are `H_sys = epsilon*sigma_z + Delta*sigma_x`, `V = sigma_z` (LSBM) and
`H_sys = 2*epsilon|1><1| + Delta*sigma_x`, `V = |1><1|` (QSBM). The spectral density used throughout is the Ohmic
`J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`.

## Former Work

1. <a id="mkct_1"></a>The published article
[Memory Kernel Coupling Theory: Obtain Time Correlation Function from Higher-order Moments](../../../bibliography/01-scalar_MKCT/drafts/00-mkct_1.tex)
implemented the MKCT method to compute the correlation function from moments.

2. <a id="mkct_2"></a>The published article
[Universal Structure of Computing Moments for Exact Quantum Dynamics: Application to Arbitrary System-Bath Couplings](../../../bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex)
computed the moments for the spin-boson model under the quantum harmonic case with linear and quadratic couplings and then
calculated the auto-correlation function from the moments via [1](#mkct_1).
This article is originally implemented in [this folder](../../../bibliography/01-scalar_MKCT/code).

3. <a id="tensor_mkct"></a>The published article
[Generalized quantum master equation from memory kernel coupling theory](../../../bibliography/03-tensor_MKCT/drafts/05-population.tex)
(*J. Chem. Theory Comput.* **22**, 4288 (2026); key `bi2026gqme`)
is based on [2](#mkct_2), it calculated the moments under the quantum harmonic case in the matrix form by

    - replacing the basis operator to a basis operator list and
    - replacing the Initial system density matrix to a matrix list

then obtained the population, coherence, auto- and cross-correlation function from the moments via [1](#mkct_1).
This article is originally implemented in
[this folder](../../../bibliography/03-tensor_MKCT/code).

## Current Work

All of the implementation demos and reference materials (the *former work* mentioned before is the *successful* part of them)
from my labmates are stored [here](../../../bibliography) first, and some of them have been adapted into
[this workspace](../../source) and the [library](../../source/library).

The running demos (for publication) are stored in [this workspace](../../source), driven by the YAML
configurations in [`./source/config`](../../source/config):

- `A-base_line` and `B–J`: the linear coupling case, both for the base parameters and for the extreme
  parameter regimes used to test the robustness of MKCT.
- `K-linear_quad`: the combined linear and quadratic coupling case.
- `A-base_line_tf6`: an out-of-band window of the reference scenario (`xlims` cut to `[0, 6]`,
  everything else inherited from `A-base_line`), used for the converged MPS/tDMRG comparison.  It
  is in no `RUNLIST` and is selected with `-prefix`.

The numerical references (HEOM for linear coupling, the extended DEOM for
polynomial coupling, and MPS/tDMRG) live in the companion repository
[dmrg4oqs](https://github.com/myhsia/dmrg4oqs) as `source/reference.py`; its `corrmat_heom.npz`
reference data is linked into `source/output/data/<prefix>/` by
`source/tools/link_heom.sh` for the pipeline.  The figure label follows the
config: `HEOM` on the linear panels, `extDEOM` on the `K-linear_quad` panel.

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

What I have done is to add a lot of `if quantum` and `if anharmon` in the [library](../../source/library), then, in order to run
the 4 cases, I wrote the `cases` matrix like
```python
  (True,  0.0,      ...),
  (True,  anharmon, ...),
  (False, 0.0,      ...),
  (False, anharmon, ...),
```
and also, different from the implementation of [2](#mkct_2), I applied a `RUNLIST` instead of plenty of folders, especially in
the original [folder](../../../bibliography/01-scalar_MKCT/code/03-parameter_regimes).

Additionally, for convenient, I created the [qutils.py](../../source/library/qutils.py) script for quantum utilities
(operators/states and ladder operators, the projection-shape detector, spin-boson models and the
coupling-coefficient parser, the Ohmic coupling and spectral density, Gauss-Legendre bath modes, and
thermal statistics, expectation values, and FFT),
the [fsutils.py](../../source/library/fsutils.py) script for filesystem/output IO,
the [corrmat.py](../../source/library/corrmat.py) module for the basis correlation matrix, its
contraction to the five observables, and the archive lookup (`load_corrmat`, plus the
`available_methods` existence scan that `FIG0`/`FIG4` iterate),
and the [pltools.py](../../source/library/pltools.py) script for plotting and xlims parsing quickly.
The sub-libraries import the shared primitives from `qutils` (adding `source/library` to `sys.path`),
so the operators/states and the bath construction live in one place rather than being repeated in the
former `surface_hopping/bath.py` module; the high-level composition (observable sets,
bath-tilt coefficients, adiabatic-model helpers) stays explicit in the drivers.

2. Next, the implementation of [3](#tensor_mkct) is merged in the [library](../../source/library).

    - For the moments calculation, the function `project_to_A` in
    [sb_general_term.py](../../source/library/moment/symbolic/sb_general_term.py)
    supports both a mono matrix and a matrix list, with the projection mode
    inferred from the shapes of `A`/`sigma_0` by `detect_projection` (a single
    operator paired with a single density matrix, or an operator list paired
    with the matching density-matrix list; a mono/list mismatch raises).
    - For the population, coherence, auto-correlation function, and cross-correlation function calculation, I directly moved the
    [mkct_kit_matrix](../../../bibliography/03-tensor_MKCT/code/mkct_kit_matrix) to the [library](../../source/library).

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
  [`sb_general_term.py`](../../source/library/moment/symbolic/sb_general_term.py). The classical branch drops the quantum
  commutator cross-terms (`theta`) from the **bath action** and uses `eta^{class} = (2/pi beta) int J(w) w^{n-1}`;
  the interaction still produces `theta_n` through the Poisson bracket `-V {U, A}` (note: the classical moments
  therefore do retain `theta_n`, e.g. the `-2 i theta_1` term in `Omega_3`).
- **Classical coherence.**  In the unbiased model the parity operator
  `P = sigma_x \otimes Pi`, with `Pi: q_j, p_j -> -q_j, -p_j`, keeps the quantum reduced state
  real, so `Im C_{xx}(t) = 0` identically there.  The classical bath carries no zero-point
  fluctuations and does not enforce that symmetry, but it does **not** simply give a decaying
  imaginary part: its populations do relax (`|Im pop| = 2e-3` over the last two time units of
  `C-no_bias`) while its coherences settle on a finite plateau instead of decaying
  (`|Im cohe+| = 0.13` there, and `0.13` for `A-base_line`, whose populations plateau too at
  `0.15`), against `<= 7e-3` for `QHM`/`QAH`.  Whether that plateau belongs to the classical
  approximation or to the moment-to-kernel reconstruction is open; the moments themselves agree
  with the independent block-sparse engine (`check.py`) and the classical Liouvillian annihilates
  `rho_eq`.  `C-no_bias` is where the two branches differ most plainly, because its populations
  relax while its coherence does not.
- **Quantum anharmonic bath**: a **weight-family** extension of `BathMode` (see
  [`bath_mode.py`](../../source/library/moment/bath_mode.py), [`memory.py`](../../source/library/moment/memory.py),
  [`expval_bath_poly.py`](../../source/library/moment/symbolic/expval_bath_poly.py)) linearises the quartic residual
  `-a^2 sum_j c_j w_j^{n+1} q_j^3` with the quantum thermal variance: `-(3a^2/2) R_{n+1}`,
  `R_{n+1} = sum_j c_j w_j^{n+1} coth(beta w_j / 2) q_j` (family 1). The classical branch keeps `-3 a^2 / beta Q_n`.
- **Rescaling**: with `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n` and
  `theta_n^s = eta_n^s = s^{n+2}(...)`; the solver recovers physical values via `Omega/s` and `Kt/s^2`.
- **Coupling strength**: a larger `lambd` is a stronger system–bath coupling; `I-weak_coupling` is
  `lambd: "/1.6"` (λ=0.25) and `J-strong_coupling` is `lambd: "*2.5"` (λ=1.0).

### 4. Surface-hopping reference (companion repository)

The FSSH reference is implemented and documented in the separate public
[`sh4oqs`](https://github.com/myhsia/sh4oqs) repository, which also draws its own
`corrmat-<method>@`/`<method>@` figures.  `FIG3@reference.py` reads the reference scenario's FSSH
matrix directly from that checkout (`-sh`, default `../../sh4oqs/source/output/data`), so no SH
data are linked here; the reference scenario is consolidated into `compare@A-base_line.pdf`.

### 5. Padé-order optimization

MKCT is sensitive to the Padé order `(m, n)` of the memory kernel (`Nmax = m + n + 2` moments required).
[`./source/pade_scan.py`](../../source/pade_scan.py) is the driver (it owns `RUNLIST`, the solver
settings and the output paths); its core is
[`./source/library/mre.py`](../../source/library/mre.py) (the shared relative-error definition). It
scans every
admissible pair (`m, n >= 2`, `m + n <= N - 2`) and scores the reconstructed QHM correlation
matrix against HEOM with the global relative Frobenius error
`E = ||C - C'||_F / ||C'||_F` over all 16 complex elements, reported in percent (the global
ratio is deliberate: a per-element average is dominated by the matrix elements that decay to
zero), writing
`output/pade_scan.md` and `output/pade_scan_results.json`. Run with the cached JSON or `--rescan`. The
markdown gives the worst-to-best ranking per config above a `1e3 %` error cutoff (the JSON keeps
every pair, recording infeasible (singular) ones as `null`). The reference-scenario error matrix is drawn in `fig:pade` by
`FIG2@pade_conv.py`.

The metric window is strictly the config's `xlims`: `tf = parse_xlims(xlims, reorder = True)[0][1]`
(the displayed maximum; for a cut config the later window's right edge, gap included). MKCT is
truncated with `tfout = tf` and the HEOM reference is interpolated onto that grid, so numerator and
denominator share `[0, tf]`. The reference `corrmat_heom.npz` normally already ends at the config
window; a longer archive is clipped and the metric modules warn. Each JSON row records its window
as `tf`, and the markdown summary carries a `tf` column. The surface-hopping matrices match the current
windows. Data symlinks into those repos dangle after a workspace rename (`FileNotFoundError`);
re-run `source/tools/link_heom.sh`.

### 6. Bath kernels

`moments.py` evaluates the bath kernels incidentally; it also dumps the four families
$\theta_n(0,0)$, $\eta_n^\text q(0,0)$, $\eta_n^\text q(0,1)$, $\eta_n^\text c(0,0)$ for
$n = 0,\dots,\texttt{Nmax\_Omega}-1$ to `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`,
`eta_q_01`, `eta_c`; `eta_q_01[0] = NaN`, since it diverges). The generic `GridPlt.semilog_page`
(`pltools.py`) draws a semilog page, with the values (including the $n{=}0$ divergence
arrow) supplied by the caller; `FIG3@reference.py` renders it as page 7 of `compare@A-base_line.pdf`,
which the manuscript includes in the appendix.

### 7. Padé-convergence figure

[`./source/FIG2@pade_conv.py`](../../source/FIG2@pade_conv.py) solves the QHM GQME for the reference scenario at
orders chosen from the scan: the explicit `PICKS` list or, when `PICKS` is None, the best-ranked
pair plus two others spanning the bounded error range (so the displayed orders are not hand-picked
and not ordered by moment count), saves
`output/data/<prefix>/{corr,xorr}_pade.npz` (one array per displayed order under the key `"m/n"`,
via `save_group`), and writes
`output/figures/pade@<prefix>.pdf` (page 1 the 16:1 legend bar, page 2 the 16:9 body: the
auto-/cross-correlation Re/Im grid on the left, the square reference-scenario error matrix with its
colour bar on the right, HEOM first, best pair starred and selected orders boxed) overlaying the
existing HEOM reference. The manuscript's convergence figure includes pages 1–2 of
`pade@A-base_line.pdf`.

### 8. One MKCT solver, pluggable convolution engines

The MKCT driver `mkct.py` uses one class,
[`mkct_pade.mkct_solver.MKCT_solver`](../../source/library/mkct_pade/mkct_solver.py). It holds the
shared moment algebra (`get_Kn_initial`, `tilde_Omega_from_Omega_recursive`) and delegates the convolution
to an engine chosen from the moment rank: `GQMEConvolution` (matrix `(N, d, d)`, wrapping `MoriGQMESolver`)
or `ScalarConvolution` (scalar `(N,)`, the legacy `autocorr_convolution` plus the symbolic `get_K1s`), both
in `convolution.py`; the raw scalar functions live in `scalar_gqme.py` and the Taylor/Pade algebra in
`core.py`. An explicit `engine=` overrides the automatic choice. The scalar path is a faithful port of the
legacy algorithm, so results are bit-identical (preserving, e.g., the legacy `C(0) ≈ 0.5` of the FFT
inverse rather than the matrix GQME's `C(0) = 1`), and it retains `kernel_order > 1` (via the symbolic
`get_K1s`), which the GQME engine does not support. The matrix path is unchanged.
`moments.py` writes both projections (`moments.<method>.{mat,scl}.npz`, one array per case).

### 9. Block-sparse moments (second moment engine)

An independent moment engine lives in
[`moment/block_sp`](../../source/library/moment/block_sp) and is driven by
[`moments.py -method block_sp`](../../source/moments.py). It does not import the symbolic engine; it reproduces the same
moments through a different representation and is validated against the symbolic method by
[`check.py`](../../source/check.py).

- **Bath-string basis** (`bath_basis.py`): a key is `(positions, momenta)`, each entry a
  `(power, family)` pair; from the empty string, `BathStringBasis` enumerates the normally
  ordered strings reachable by repeated `iLv` up to total order `K_max` (`closure=True`
  instead iterates to a fixed point, for propagation). Family 1 is the `coth` thermal weight
  of the quantum anharmonic correction. Each `iLv` application raises the string
  length by at most `d = len(poly_coeffs) - 1` (the degree of `U(q)`), so `Ω_n` is exact once
  `K_max >= d*n`; the driver's `K_max = d*Nmax_Omega` makes the cap inactive, and a
  smaller `K_max` first truncates order `K_max//d + 1`. The inner engine (BFS included) is
  serial in each case process; the CSR assembly and the matvec are serial too.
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
  `moments.block_sp.{scl,mat}.npz`. `K_max` is the bath-string truncation (`deg*Nmax_Omega` by
  default).
- **Driver and validation**: `moments.py -method block_sp` (the default) uses the Ohmic
  `J`, `nohalf=True`, `Nmax_Omega = Pade_m + Pade_n + 2`; it runs the four scalar then the
  four tensorial cases as `-nproc` processes (default 4, `min(nproc, #cases)` workers per
  group; inner `-njobs` workers, default share the cores over the group's cases
  (`cpu // min(nproc, #cases)`); `-njobs 1` is fastest); `check.py` compares
  `output/data/<prefix>/moments.block_sp.*` with `moments.symbolic.*` (same directory)
  over the four cases and both projections, using `||new-ref||/||ref||` per order. The
  observed agreement is `~1e-7` (harmonic) and `~1e-11`-`1e-13` (anharmonic/classical).
  Both engines accept a `timing` list and append a setup marker (`order = 0`, after the
  one-time construction) and then `(order, cpu, wall)` after each order; `moments.py -time`
  (which forces a serial engine) stores it as `timing_<case>` in the archive, and
  `FIG1@cpu_time.py` uses it for the semilog figure of `A-base_line`, which accumulates
  the per-order costs (setup excluded; the setup is reported separately).

  **Run cluster jobs from node-local scratch.** The drivers keep `joblib.Memory` under
  `./output/cache/<config>/` with one file per kernel and per bath string, so a run on the
  cluster's network home pays ~0.5 s per store: measured on `douwj`, `n = 24` symbolic took 640 s
  from `$HOME` against 184 s from `/tmp`, and the `n = 36` block run dropped from 11.5 h to 28 min.
  A job starts in `cd /tmp/<tag>` and keeps `-outdir` on `$HOME` for the small `.npz` files.

  **Higher orders than the Padé set.**  `-nmax N` overrides the moment order (the `K_max`
  default follows as `d*N`; the bath-kernel archive keeps the Padé order), `-outdir DIR`
  redirects the archives, and `-case NAME[,NAME]` restricts the run — together these let one
  cluster job carry one case with the whole node (`-nproc 1 -njobs 64`).  The two engines'
  costs diverge at high order: the block-sparse iteration is one CSR matvec per order, while
  the symbolic term list grows by a fitted `e^{0.34...0.39 n}` per order (measured from the
  stored `timing_*` of the 25-order run), so the serial symbolic cost dominates and the
  cross-engine comparison can only reach the order the symbolic engine survives.
  `FIG5@stability.py` draws that comparison at equal `-nmax`: per case,
  `err_n = ||Omega_n^bs - Omega_n^sym||_F / ||Omega_n^sym||_F` on a `$\lg$` axis, split by
  the moments' parity (real at even `n`, imaginary at odd `n`) into the `Re` and `Im`
  curves, one 2x2 body after the legend bar.

### 10. Cayley moments and the dressed hierarchy

The third moment engine, `moments.py -method cayley`, builds the same block-sparse Liouvillian as
`block_sp` and replaces the power iteration by one shifted solve per order
(`block_sp/block_cayley.py`),
`(G - gamma) B_{n+1} = (G + gamma) B_n`, so that `mu_n = phi . B_n` are the moments of the Cayley
transform `U_gamma = (G + gamma)(G - gamma)^{-1}` (the `W_tau = -U_gamma` convention gives
`(-1)^n mu_n`).  The projector and the initial state are those of the ordinary engine, `mu_0 = 1`
(the identity for the operator basis), the archive mirrors `moments.cayley.{scl,mat}.npz`, and the
Cayley moments are scale invariant (no `scale` rescaling); `Cayley_depth` truncates the
bath-string basis and `Cayley_orders` the number of moments (the reference scenario uses
16/16, since the ordinary moments are exact only through order `Cayley_depth`).  In the figures
the method is `cayley` (dash-dot in the consolidated comparison), drawn by the existing
`FIG0`/`FIG4`/`FIG3`.  The same Liouvillian is not
orthonormal in the bath-string basis, however, so its truncation is an oblique projection and
the shifted iteration amplifies modes with `Re lambda > 0`; the engine reports the growth factor
`max |(lambda + gamma)/(lambda - gamma)|` and, at the production order, the direct moments are
numerically unusable (measured in `check_cayley.py --engine`).

The algebra of the derivation in `bibliography/08-cayley` lives in `library/mkct_cayley`:
the `[M-1/M]` Pade resolvent (scalar and block matrix), the shifted inverse moments
`R_k = (-1)^{k-1} F^{(k-1)}(gamma)/(k-1)!` and the binomial sum for the Cayley moments, the
Jacobi/continued-fraction coefficients (growth rescaled), the Laguerre and reduced-generator
reconstruction (`G_M = gamma (T_M + I)(T_M - I)^{-1}`), and the discrete Cayley-MKCT kernel
`K_n^{[m+1]} = K_{n+1}^{[m]} - nu_n K_1^{[m]}`, `C_{m+1} = nu_1 C_m + sum_j k_j C_{m-1-j}`.
`cayley.py` applies the reconstruction to any moment archive and scores it against HEOM and the
Pade MKCT; the moment-to-resolvent route is exponentially ill conditioned on the spin-boson
moments and is a diagnostic, not a production solver.

The stable realization is the thermally dressed (Hilbert-Schmidt orthonormal) hierarchy of
`library/moment/dressed`, the doubled-oscillator basis with `nbar(2 beta omega)` of the verified
benchmark.  It provides both the scalar readout and the full 4x4 basis correlation matrix
(`dressed.py -corrmat`, written as the `cayley_dressed` method with the `reference.py`
convention `C[:,j,k] = Tr[phi_j rho_k(t)]`, `rho_k(0) = phi_k^dagger`, `C(0) = I`); the matrix
is validated against exact diagonalization on the two-mode model (2.4e-2, 4.4e-3, 7.9e-4 at
K = 4, 6, 8).  Its generator `G = i[H,.]` is anti-Hermitian, the Cayley shift preserves the
coefficient norm (defect `~1e-15`), and the Cayley moments reproduce the direct propagation of
the same hierarchy; `dressed.py` runs the degree scan against HEOM for a config.  The dressed
engine is exact for the quantum harmonic bath (two-mode benchmark: pure dephasing
`K = 4,6,8 -> 1.6e-2, 2.3e-3, 2.7e-4`, full spin sector `2.5e-3` at `K=6`); the anharmonic and
classical branches are not Gaussian and are not implemented there.  For the production
parameters the **total-degree truncation** is the wall: at `N=12, K=3` the 4x4 matrix is 43 %
off HEOM on the reference scenario and 41 % on the weak-coupling scenario (both 20 % over
`t<=4`), the truncated hierarchy relaxes to a non-thermal stationary state (0.33/0.47 versus the
HEOM 0.25/0.75), and raising `K` is unaffordable (dimension `4*C(2N+K,K)`).  The discrete-bath
dephasing error is secondary (5.9e-2 at `N=12`); it aliases the continuum at long times but is
not the dominant term.  The dressed hierarchy is therefore a validated short-time/few-mode
diagnostic, kept as the standalone `corrmat-cayley_dressed@` page and deliberately absent from
the consolidated comparison.  Two compressed-representation routes were assessed.  The
Hilbert-Schmidt metric in the *collective* continuum basis (`library/moment/metric.py`) has a
correct Gram (Hermitian, positive, verified against Fock traces) but a catastrophically
ill-conditioned one: `cond(S) = 3.3e8, 4.9e12, 7.4e16` at `K = 4, 5, 6`, so orthogonalisation
destroys the skewness and the Cayley norm is not conserved; it is not viable in double
precision beyond `K ~ 5`.  The viable route is a bond-dimension truncation on the star-to-chain
mapping in `library/moment/chain.py` (validated to 1e-15 against the star resolvent and its
moments): for the reference bath (16 nodes) it gives `||c|| = 1.79`, on-site energies in
`[8.0, 41.7]` and hoppings in `[5.3, 12.8]`, the scales that set the bond dimension.  The
MPS/TDVP propagation: the pure-state kernel is implemented and validated (`library/moment/mps.py`
+ `chain_model.py`: MPS canonicalisation/compression and a second-order Strang TEBD on the chain,
matching exact diagonalization to 8.3e-7 and converging in `chi = 16 -> 64`; `check_cayley.py
--mps`).  The finite-temperature layer must use a vectorized density-matrix LPTN with ket/bra
gates (the infinite-temperature thermofield double is maximally entangled, bond dimension
`d^N`), and the Cayley step is the integrator layer after that.

### 11. Continued-fraction route (closed: the moment-only route is measured dead)

The prototype `library/mkct_cdfit/solver.py` expands the kernel's Taylor series into a Thron-type
continued fraction, and it was recorded here as a dead end.  That verdict does not survive
`library/mkct_cdfit/diagnose.py`, which recomputes every number below from the archives: the prototype
answers a different question than the article (*J. Chem. Phys.* **164**, 174118 (2026),
Sec. II D) asks.  Run the diagnostic from `./source`:

```bash
python library/mkct_cdfit/diagnose.py -prefix A-base_line
```

The measurements, on the reference scenario (25 moments, 12 prototype levels):

- **The prototype is not the article's fraction.**  The article's `P_{N-1}/Q_N` reproduces the
  hierarchy resolvent `[(s I - M)^{-1} K(0)]_1` (its identity `det(s I - M) = Q_N` holds to
  `1.1e-13` at `s = 2+i`), while the prototype differs from that resolvent by `1.00` in relative
  terms at `s = 2+i`, `1+5i` and `0.5+12i`.  A rejection measured on the prototype therefore says
  nothing about the article's method.
- **The prototype cannot produce a decaying kernel at all.**  Its diagonals are exactly imaginary
  (`max |Re a_n| = 0`) and its numerators exactly real, so all 12 poles lie on the imaginary axis
  (`max |Re pole| = 3.4e-12`).  That is structural, not a numerical accident: a finite Gauss-type
  fraction carries a frequency at every level and a dephasing rate at none, and the GQME
  reconstruction built on it is about 100 % off HEOM whatever the order.
- **The article's two forms are different rational functions.**  Eqs. (27)-(28) as printed (the
  `Delta_n` recursion, with the moments in the diagonal slots) are numerically sound, but neither
  reading of the diagonal sign reproduces the resolvent of eqs. (15)-(16): `-0.590+0.040i` against
  `-6.892+87.363i` at `s = 2+i`, and the two forms also differ in how many coefficients they match.
  The implementation follows eqs. (15)-(16), which are the verified object.
- **The hierarchy truncation does not converge either.**  Its poles form a ring whose edge follows
  `|Omega_N|^(1/N)` and grows with the depth: `11.3, 17.1, 22.9, 28.8, 34.6` at `N = 9, 13, 17, 21,
  25`, split between the half-planes (`48 / 47` at `N = 25` for the matrix projection).  No
  physical rate is approached, so keeping the stable half (the projection route) cannot converge
  either, and the block eigenproblem is meaningless at the `1e36` scale of `Omega_25`.
- **The order scan chooses between continuations, not between accuracies.**  The kernel's Taylor
  coefficients grow with `|c_n|^(1/n)` approaching `5.2`, a Taylor radius of `0.198` against a
  reporting window of `12`: a 60-fold extrapolation of the same series, by every interpolant.
  `scipy.pade` reports an ill-conditioned denominator system for 8 of the 16 matrix elements at the
  reference order.

### 11a. What the code does now

The construction is a common-denominator rational function of the **time** variable, the single
parameter being the number of moments consumed (`-nmax` on the drivers; the scan sweeps the same
quantity as `N_mom`): `K_1(tau) = P(tau)/q(tau)` with `deg q = L >=
deg P = M`, `L + M = N_mom - 2`, one scalar `q` for the whole 4x4 kernel and `P = q . c` truncated
(the Padé equations, `c_n = K_1^(n)(0)/n!`).  It is never a fraction per element, and the
denominator is the *long* one.  `library/mkct_cdfit/fraction.py` holds the pieces and
`library/mkct_cdfit/PLAN.md` the record; `cdfit.py` drives it, `cdfit_scan.py` measures it and
`check_cdfit.py --unit --engine` regresses it.

The denominator is **not** obtained by inverting the Padé equations: those systems are ill
conditioned (`|q|` reaching `1e15` with near-cancelling pole/zero pairs) and their denominators are
element-specific, so a borrowed or least-squares `q` leaves residues that diverge on the other
elements (measured `1e3`-`1e140 %`).  It comes from a common-denominator **vector fit** of the
elementwise family on the reporting window — one scalar `q`, a free numerator per element, solved
by Sanathanan-Koerner-iterated least squares and then polished against the *shipped* misfit — and
the degree is the smallest one within 20 % of the best shipped misfit over the proper regime.

**It is a rational reconstruction, not a continued fraction.**  The numerators
come from the moments (the Pade equations), the denominator does **not**: it comes
from the vector fit.  The tag `cdfit` is the honest name for it.  The
moment-only route was implemented and measured, and it is dead for this generator:

- the truncated hierarchy carries **right-half-plane** eigenvalues (`max Re
  lambda` `+3.1 -> +10.2` with depth on the reference scenario, `+0.6` on the
  verification model), so its semigroup grows over the window whatever the
  evaluator: `exp(M tau)` through `scipy.linalg.expm` (no residues formed) gives
  `max|K| ~ 1e187` and no usable error on either config;
- keeping the stable half (invariant subspace, orthonormalised, block
  exponentiated) converges on `CF-verification` — `40.8, 14.6, 5.45 %` at depth
  9, 17, 25 — but is twenty times worse than the fitted route, and on
  `A-base_line` the invariance defect grows to `1e-6` and the projected initial
  condition blows up to `1e11`;
- a modelled tail (the moment sequence extended by a fitted growth,
  `r_n = |Omega_n|^(1/n)`) buys only `5.45 -> 4.37 %` on the verification model,
  against a stop condition of `1 %`, and leaves `A-base_line` unrepresentable
  (`max Re lambda +10.3 ... +12.5`);
- and the *class* is **not** what limits it — the earlier record was wrong there and the
  correction is measured.  The archived moments satisfy `Omega_n = i^n R_n` with `R_n` real
  (`max|Im R_n| = 0`), so in the frequency variable `nu_n = (-i)^n Omega_n` the sequence is a
  genuine Stieltjes/Hamburger sequence: its Hankel is Hermitian positive semidefinite
  (`min eig -3e-17` relative, `0/13` negative) and every `beta_n` is real and positive at 60
  digits, in both projections.  The old verdict ("Hankel indefinite `-4.2e-2` / `-2.7e-1`, so no
  terminator exists") applied `numpy.linalg.eigvalsh` to the **unrotated** Hankel, which is
  complex *symmetric* (`||H - H^T|| = 0`) and therefore outside that routine's contract, and read
  the poles in `s` instead of in the frequency, where they are `s = i*node` and sit on the
  imaginary axis by construction.  What limits the route is **conditioning and resolution**: from
  25 moments only ~5-11 quadrature levels survive the moment-to-recurrence map, and a finite Gauss
  rule of a positive measure reproduces `C(t)` at short times but cannot represent the decay —
  measured (`jf_scan.py`, `library/mkct_cdfit/jfraction.py`) `264-505 %` on the scalar
  autocorrelation over the eleven scenarios and `318 %` on `CF-verification`, non-monotone in the
  depth, against the fitted denominator's `0.600 %` on the matrix metric.  A terminator is
  legitimate; it is not the missing ingredient, the node count is.

The numbers, including the rejected variants, are in
`source/library/mkct_cdfit/PLAN.md` ("Rejected: the direct moment-only route").

Measured at 25 moments against the elementwise pairs rebuilt from the same Taylor convention
(`cdfit_scan.py --baseline`): `A-base_line` `0.600 %` against the best pair's `0.634 %` (and the
diagonal's `39 %`), `E-fast_bath` `0.841 %` against `0.741 %`, `CF-verification` `0.256 %` against
the diagonal's `0.598 %` and the best pair's `0.180 %`.  The family says so itself, from the moments
alone: `converged` is false at every depth available, because the reconstructed matrix still moves
about `1e-2` between consecutive depths and the chosen degree still moves (the growth instrument
`|Omega_n|^(1/n)` reports the series as asymptotic on the reference scenario).

Two further measurements decide what such a method can promise, and both are reproachable from the
archives.

**The same machinery converges in the published regime.**  On `config/CF-verification.yaml` (the
article's model: coupling diagonal in the energy basis, `epsilon: 10`, `Delta: 0`, `wC: 1`, `beta: 5`,
`lambd: 1/pi`, 25 symbolic moments, HEOM reference from `reference.py`) the diagonal Padé converges
monotonically, `33.8, 17.7, 10.5, 6.5, 4.1, 2.6, 1.6, 1.1, 0.78, 0.62 %` for `[m/m]` with
`m = 2..11`, best pair `(7, 13)` at `0.18 %`.  The reference scenario gives `101.9 %` at `[6/6]`,
`109 %` at `[8/8]`, `89.0 %` at `[9/9]`: no trend.  The implementation is therefore sound and the
regime is what differs.

**What differs is whether the moment series is asymptotic at the available order.**  The Ohmic
cutoff makes `|Omega_n|^(1/n)` grow like `omega_C * n / e` (factorial moments), so a higher moment
is increasingly dominated by the bath tail; the system's own frequency only wins while it exceeds
the cutoff.  On the reference scenario `|Omega_n|^(1/n)` climbs `2.0, 3.6, 4.1, 5.8, 6.3, 8.4, 8.9,
11.2` and the hierarchy ring edge `34.6` at `N = 25` matches `omega_C * N / e = 36.8`, against a
system transition frequency of `2.8`: the series is asymptotic by `N ~ 25`, and no rational
interpolant of it is systematically convergent.  On the verification case the transition frequency
(`20`) exceeds the cutoff (`1`), `|Omega_n|^(1/n)` sits at `21` from `N = 9` onward, and the
diagonal Padé converges.  A one-parameter method can therefore be monotone only where this ratio
allows it, and it must be able to *say so* from the moments alone; `|Omega_n|^(1/n)` versus `n` is
that instrument.

**The truncated hierarchy cannot be decomposed into modes.**  Keeping the stable half of the ring
and exponentiating needs the residues, and they cancel catastrophically: with the hierarchy
normalised by the similarity `D = diag(lambda^{-i})` (which balances every entry to `O(1)`) the
reconstruction still overflows (`1e19` and worse) because the eigenvector matrix is ill-conditioned
by construction.  The continued fraction must therefore be *evaluated* as a rational function on the
imaginary axis and transformed back, as the article does, never split into a mode sum.  The
projection of Sec. II C is a statement about the exact object, not a numerical procedure on the
truncation.

**The failure on the reference scenario is the approximant, not the arithmetic.**  Repeating the
whole coefficient solve in `mpmath` at 80 digits and evaluating the same `[m/m]` fraction changes
the error only at its ninth or tenth significant digit (`[6/6]`: `1.0184155e7` against `1.0184155e7`;
`[9/9]`: `1.015897646e11` against `1.015897644e11`), while `scipy.pade` does flag a denominator
system with `rcond` down to `7e-20`.  Both statements are true: the linear system is ill-conditioned,
and the ill-conditioning does not matter, because the diagonal family is simply a bad approximant of
this moment sequence.  Precision is therefore not the lever to look for; the construction is.

### 11b. The continued fraction that does exist, and the generator unit

`library/mkct_cdfit/jfraction.py` builds the real J-fraction, in the frequency variable, with three
conventions that must not be guessed:

- **The variable is `z = i s`.** `nu_n = (-i)^n Omega_n` is real and positive-definite; built from
  `Omega_n` in `s` the fraction is a *complex* Jacobi fraction and owes no positivity.
- **The correlation is level 0, the kernel is level 1.** Mori's recursion gives
  `K~(s) = -beta_1 C~_1(s)`, i.e. the kernel's Gauss mass is `-beta_1`, and that is exactly the
  hierarchy's own `K(0) = Omega_2 - Omega_1**2` (checked to `4e-15` on the archives).  The sign is
  the one thing an off-by-one in the level index gets wrong while every curve still looks plausible.
- **The quadrature nodes are the spectrum.** The poles are `s = i*node` with `node` real, so the
  right-half-plane count of the older record was a variable artefact, not a property of the sequence.

**Shift-and-scale is a change of the generator's unit and origin, and nothing more.**  With
`M -> (M - a) / sigma` the moments are `sigma^{-n} sum_k C(n,k) (-a)^{n-k} m_k`, i.e. the Taylor
coefficients of the resolvent at `z = a`: a Möbius (fractional-linear) transform of the spectral
variable.  Measured on the archived sequence, shifting by `a = 2` and `a = 2.8` moves every Gauss node
by exactly `a` and leaves the error identical to six significant digits (`135.265 %` at three levels,
all three shifts) — so it buys **conditioning** (which is why the growth rescaling is needed at all)
and never accuracy.  The one member of the family that changes the *class* is `sigma = i`, the
rotation that makes the generator Hermitian; a real `sigma` or a shift off the spectral axis cannot
do it.  For the Liouvillian (eigenvalues `i omega`) the physical shift to a transition frequency is
`a = i omega_0` — imaginary in the Liouvillian, real in frequency — and the operator that *sifts* to
`omega_0` is the resolvent `(M - a)^{-1}`, not the shifted power: `(M - a)^n` amplifies the band
**edges** (`|lambda - a|` largest) unless `a` is an exact eigenvalue, which is why the two-level
example `(A - 3)^n` works only because `3` is a root.

**The stable way to get the coefficients is on the vectors.**  `lanczos_coefficients` runs the
two-sided recursion `w_n = p_n(M) b`, `u_n = p_n(M^T) ell` (two products per level, no Hankel solve).
On a six-atom measure it reproduces `coefficients`' `alpha` and `beta` to `3e-14` and terminates with
`beta_6 = 1e-28`; on the dressed hierarchy it agrees with the moment route to `1e-15` for the levels
the moments can supply and keeps returning positive `beta` past the point where the moment route
stops.  So the moment-only wall is the moment matrix, not the continued fraction.

**What the fraction cannot do is decay — unless it is terminated.**  A finite Gauss rule of a
positive measure is a sum of undamped oscillators; the physical `C(t)` decays because its measure
is absolutely continuous over an unbounded band, and that decay appears only as the node count
grows.  On the dressed hierarchy with a 4-mode bath the rule matches the direct propagation at
`t = 0.5` to four digits and misses the intermediate-time revival (`0.89` against `0.36` at
`t = 2`), converging only at a node count the available moments cannot supply.

**The terminator supplies the decay, and it is the largest single improvement the route has.**
Extending the ladder past the last measured level by a **constant tail** turns the tail into a
square-root branch point: the truncated fraction then has a cut, not poles, so its density
`rho = -Im F(omega + i eta)/pi` is continuous and `C(t)` decays.  Because the tail reads its
`alpha_L, beta_L` from the last measured coefficients, the depth stays the single knob.  Measured
on the twelve scenarios (relative L2, percent):

| config | no terminator | constant tail |
|---|---:|---:|
| A-base_line | 414.9 | 51.6 |
| B-slow_system | 292.1 | 10.9 |
| C-no_bias | 292.4 | 7.2 |
| E-fast_bath | 456.1 | 77.3 |
| J-strong_coupling | 385.2 | 15.5 |
| CF-verification | 318.5 | 135.0 |

with `int rho = 0.9997` on every scenario and `rho >= 0` on eleven of twelve; `K-linear_quad`
(two usable levels) reports `min rho = -7e-3` and so invalidates its own terminator instead of
pretending.  A quadratic (`beta_n ~ n**2`) tail is worse everywhere (118-247 %).  The closed-form
check is a semicircle: a constant ladder `alpha = 0`, `beta_n = R**2/4` must give
`sqrt(4 beta - omega**2)/(2 pi beta)`, recovered to `6.3e-3` L1.

So the honest summary of the route is: the class was never the obstruction, the moment matrix is
(conditioning), the Gauss rule is (resolution), and the terminator is what buys the decay back —
`400 % -> 7-137 %`, still short of the fitted denominator's `0.600 %`, which remains why `cdfit`
is the production method and the fraction is the low-order/spectral one.  The published `N ~ 8`
claim is a *frequency-domain*, narrow-band statement (`Delta / omega_D = 20`), not a time-domain
one.

**The basis does not change the fraction — the truncation does.**  The chain (Lanczos) representation
of the bath is unitarily equivalent to the star, and measured on a 12-mode Ohmic bath the chain
reproduces the star's correlation moments to `1.7e-15` (`star_to_chain` + `chain_weights`).  So the
dressed/product basis and the chain basis give the *same* `alpha, beta` wherever both apply; what
differs is the knob that truncates them.  The product basis truncates by total degree, which is the
documented degree wall (43 % at the reference coupling); the chain truncates by the mode or bond
count, and its Gram is tridiagonal — which is why the Hilbert-Schmidt metric route died
(`cond(S) 3e8` to `7e16`) while the chain does not.  The measurement that would settle the chain's
advantage is the finite-temperature LPTN/TDVP propagation, which is not built; at the moment the
honest statement is that the chain is the better *architecture* and the same fraction.

**The matrix case needs one more thing.**  Only a diagonal element is an autocorrelation; a cross
element's moment sequence carries no positive measure (measured: `beta_1 < 0`, flagged `-1` by
`jf_from_moments`), and the 4x4 moment matrices are real but not symmetric after the rotation
(`16.6 %` on the reference scenario).  A matrix-valued fraction needs the Hermitian (doubled/Kubo)
basis, which is the dressed or chain representation, not the present moment basis.

### 11c. The prior spread: what the moments do not determine

Every moment-based reconstruction is an extrapolation from the first `N` derivatives at one point,
so every method is a **prior**.  Padé asks for a rational function of a type `(m, n)` that has to be
scanned; the J-fraction asks for a discrete positive measure on the real axis, which cannot decay; the
maximum-entropy prior (`library/mkct_prior/`) asks for the least committal density on a band,
`rho = Z**-1 exp(-sum lam_n (omega/W)**n)`, which is unique, positive, continuous and convex to
solve.

Measured on one object with one metric (`prior_scan.py`: the relative L2 of the scalar
autocorrelation over the window, three configs):

| completion (same moments) | A-base_line | E-fast_bath | CF-verification |
|---|---:|---:|---:|
| diagonal Padé `[L/L]` | 3.9e3 | 2.2e3 | 5.5e3 |
| Jacobi fraction | 415 | 456 | 318 |
| fraction + constant tail | 50.2 | 74.7 | 135 |
| maximum entropy | 45.9 | 76.4 | 42.4 |
| one-knob Padé, *hindsight* best `(L, M)` | 33.2 `(14, 11)` | 66.5 `(15, 10)` | 42.4 `(15, 10)` |

Three statements follow, and they are the point:

- **The priors cluster at `33`-`76 %`.**  Maximum entropy is the best *self-selecting* one (it needs no
  ladder), and it is the only one that is positive by construction; but it does not beat the
  hindsight-selected Padé, and the terminator'd fraction is its equal.
- **The knob does not converge past four constraints.**  The MaxEnt ladder is `93.5, 45.3, 45.2,
  45.4, 45.8, 45.9 %` at `N = 6, 10, 14, 18, 22, 25`: all the information is in the first few
  constraints, and the rest does not refine the curve.  A knob with no trend is a tuning parameter,
  and that is the honest description.
- **The `0.600 %` of the fitted method is not comparable to these numbers**: it is the *matrix*
  Frobenius metric through the GQME march, while the table is the scalar curve.  What the table does
  establish is that no *self-selecting* completion of these moments reaches one percent, which
  explains why the fitted denominator — which places its poles from window samples — was necessary
  and why the Padé needed two knobs and a scan.

An implementation note worth keeping: the maximum-entropy exponent must be written in the **scaled**
power `(omega/W)**n`.  The raw monomial reaches `W**N` and the moment-orthonormal polynomials explode
at the band edge; with either, the Newton diverges near `N ~ 10` (measured residuals `1e1` to `1e4`).
With the scaled power the Gaussian is recovered to `4.7e-14` and the archive solves converge to
`1e-5`.  The band is a domain, not a resolution: widening it from `W = 6` to `W = 20` moves the
density by `3.6e-7` in L1.



## Conventions

- Run everything from `./source` with the `mkct` conda env active.
- `scale` in a config is a **numerical device only**; physical parameters are the raw YAML values and the
  reported time axis is physical. With `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n`
  and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the solver recovers physical values via `Omega/s` and `Kt/s^2`.
- A larger `lambd` is a stronger system–bath coupling; `I-weak_coupling` is `lambd: "/1.6"` (λ=0.25) and
  `J-strong_coupling` is `lambd: "*2.5"` (λ=1.0).
- The populations are written `ρ₀₀(t) = ⟨0|ρ(t)|0⟩ = ⟨|0⟩⟨0|(t)⟩` and
  `ρ₁₁(t) = ⟨1|ρ(t)|1⟩ = ⟨|1⟩⟨1|(t)⟩` in the text and in the figure labels, never `P₀`/`P₁`; the code
  builds them as the `\kbproj0`/`\kbproj1` expectations.
- Results are written through `fsutils`, which creates the directory with `ensure_dir`.  The
  per-case data (surface hopping, DMRG) and the MKCT results use `fsutils.save_group`: one archive
  per method, each case stored as `t_<case>`/`<case>` plus the `identifier`/`component`/`branch`
  labels.  The MKCT archives are `corrmat_mkct.npz` (matrix path, `(nt, 4, 4)` per case with
  `branch = component = ("00", "01", "10", "11")`) or `corr_mkct.npz` (scalar path), holding one
  `(t, y)` pair per case under the case name, the time axis as `t_<case>`.  The reference is
  `corrmat_heom.npz` (`qhm`).  The observables are contractions of the correlation matrix
  (`library/corrmat.py`), not separate archives.  `save_time` remains available for a single
  series (`.npz` with `t`, `y`, `identifier` when `compress = True`, otherwise a `t`/`Re`/`Im`
  text table), and no current driver calls it.
- Moments are stored as native `.npz` under `output/data/<prefix>/`, one archive per
  (`method`, projection): `moments.<method>.{mat,scl}.npz` (written by `moments.py`, with
  `method` = `block_sp`/`symbolic`/`cayley`) with one array per case under the
  case name: the matrix projection is a complex `(n_moments, d, d)` array (no flat-text trick), the
  scalar projection `(n_moments,)`.  `-time` adds `timing_<case>`: `(n_orders+1, 3)` =
  `[order, cpu_s, wall_s]`, order 0 the setup.
- The block-sparse engine (`moments.py -method block_sp`, `moment/block_sp/`) writes the same schema; its projection is
  inferred by `detect_projection` (single `(d,d)` operator vs `(N,d,d)` list), and the bath
  strings are truncated at `K_max` (default `deg*Nmax_Omega`, exact for the first
  `Nmax_Omega` moments).  The four cases of each projection run as `-nproc` processes
  (default 4, `min(nproc, #cases)` workers per group); the inner engine uses the `-njobs`
  joblib workers (default share the cores over the group's cases,
  `cpu // min(nproc, #cases)`; `-njobs 1` avoids the nested-loky overhead), and
  the CSR phases are always serial.  `check.py` compares
  `output/data/<prefix>/moments.block_sp.*` with `moments.symbolic.*` (same directory) by
  `||new-ref||/||ref||` per order.
- **Coding style**: see the global `repo-rules` skill.
- The MKCT driver `mkct.py` resolves the mode per prefix (`resolve_mode`): **matrix** (populations,
  coherence, auto-/cross-correlation) when the matrix moments exist, otherwise **scalar** (autocorrelation
  only) when only the scalar moments exist.  Both paths use the unified
  `mkct_pade/mkct_solver.py`.  A **scalar-only** prefix is drawn by `FIG4@robustness.py` /
  `FIG3@reference.py` as a reduced one-page autocorrelation figure (one full-height Re/Im row), dropping the
  population/coherence/cross pages that lack data.
- `mkct.py` uses a shared `DT = 1e-3` and `TF = 20`: it solves to `tf = TF * xlims[0][1]` and outputs
  `[0, xlims[0][1]]`; both engines truncate the result to `tfout` (the scalar engine runs the convolution to
  `tf` and cuts the output, like the GQME engine whose time-domain march stops at `tfout`).
- The anharmonic quartic coefficient is `a = anharmon * sqrt(7/6)`.
- **`xlims`**: 2 entries `[[0, T], n]` = single-window figure (`n` tick pieces); 4 entries
  `[[t0,t1], n0, [t2,t3], n1]` = cut (two-window). `xlims[0][1]` is the calculation/output time `tfout`
  (`mkct.py`), so enlarging a window needs re-running those drivers, shrinking
  only needs the plotting scripts (`FIG4@robustness.py` / `FIG3@reference.py`).

## Workflows and validation

```bash
python moments.py && python mkct.py
python reference.py                                       # reference C(t) (shared by the four cases)
python FIG0@corrmat.py                                    # MKCT corrmat pages
python FIG4@robustness.py && python FIG3@reference.py     # MKCT + reference figures
python FIG2@pade_conv.py                                  # Padé-convergence figure (QHM)
python pade_scan.py --rescan                              # Padé-order scan
```

Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -prefix A-base_line -method block_sp && python check.py
```

High-order cross-engine check at equal order (here 36; both runs write into a separate
directory so the production archives stay intact, then `FIG5@stability.py`):

```bash
python moments.py -prefix A-base_line -method block_sp  -nmax 36 -outdir output/data/A-base_line_hi
python moments.py -prefix A-base_line -method symbolic -nmax 36 -outdir output/data/A-base_line_hi
python FIG5@stability.py -block "./output/data/A-base_line_hi/moments.block_sp.mat.npz" \
                         -symbolic "./output/data/A-base_line_hi/moments.symbolic.mat.npz"
```

CPU-time comparison of the two engines (`A-base_line`, matrix projection; `-time` stores
the timing in the archives, then writes `output/figures/cpu@A-base_line.pdf`):

```bash
python moments.py -prefix A-base_line -time
python moments.py -prefix A-base_line -method symbolic -time
python FIG1@cpu_time.py
```

The tests and checks that run in CI, and the shared cached environment they use, are recorded in
`AGENTS.md` under "Continuous integration"; that section is the single source of truth.

Heavy data is generated by the `data` workflow (`.github/workflows/data.yaml`): a `config × leg`
matrix (`leg` = `moments`/`mkct`, the `mkct` leg computing the moments first), each leg
uploading a `data-<config>-<leg>` artifact. The moments step uses the default `block_sp`
engine. It runs manually (`methods` + `configs`, default all) and
automatically on any `source/config/*.yaml` change, recomputing all methods for **only the changed
configs**. Retrieve with `gh run watch` then `gh run download -D <tmp>` and copy into
`source/output/` (see the global `ci-artifacts` skill).
