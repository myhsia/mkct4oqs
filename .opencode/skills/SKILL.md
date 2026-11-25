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

### 11. Rejected methods: what died, and the one correction that survived

Every reconstruction tried on this generator is recorded, with its mechanism and its
numbers, in **`REJECTED.md` at the repository root**.  That file is the rule: a
rejected method's code may be deleted, its lesson may not, and nothing authored
outside this repository is deleted on the strength of a failure recorded there.

The five that matter, in one line each:

- **Continued fraction as a solver** -- 415/456/318 %, and 50/75/135 % with the
  constant-tail terminator; 5-11 usable quadrature levels from 25 moments
  (conditioning), and a finite Gauss rule cannot represent the decay (resolution).
- **Maximum entropy** -- 45.9/76.4/42.4 %, with the ladder flat after four
  constraints, i.e. the knob stops being a convergence parameter.
- **ESPRIT, Borel-Pade, Wynn, rational Krylov, AAA on the scalar series** -- 26 to
  1e11 %; all reconstruct `C` from its own moments, and seven such methods plateau at
  **33-93 %** because the moments are local jets and the window is a sixty-fold
  extrapolation.
- **Chebyshev / KPM** -- bounded moments work, but the resolution is
  `sigma_spurious / N`, set by the truncated generator's spectrum (`+/-31`) rather
  than the weight (`+/-7.3`).
- **cdfit without its fit** (poles clustered from the elementwise Pade systems) --
  22.9 % against 0.6 %: deriving the poles instead of fitting them costs a factor of
  57, which is the evidence that the fit is the conditioning, not the method.

**The one correction, kept as a result.**  The sequence *is* Stieltjes in the
frequency variable: `Omega_n = i^n R_n` with `R_n` real, so `nu_n = (-i)^n Omega_n` has
a Hermitian positive semidefinite Hankel (`min eig -3e-17` relative, `0/13` negative)
and every `beta_n` real and positive at 60 digits.  The earlier verdict to the contrary
applied `eigvalsh` to the complex-*symmetric* unrotated Hankel.  `jfraction.py`,
`diagnose.py` finding 7 and `check_cdfit.py --jfraction` exist to keep that correction
reproducible, and they are the only survivors of the continued-fraction family.


### 12. A shared barycentric denominator: parity with the fit, without the order pair

The fitted method's advantage is not magic and not the Pad\'e order pair; it is that a
denominator has to be *placed from dense multi-element data*, and every well-conditioned
way of placing it is a least-squares problem.  What can be removed is the conditioning of
the **model**: `library/mkct_cdfit/baryfit.py` builds the same shared-`q` object with
**vector AAA**,

```
K_e(z) = sum_j w_j f_e(z_j)/(z - z_j) / sum_j w_j/(z - z_j),      z = tau/tau_ref in (0,1)
```

one shared weight vector `w` for every live element (the support points are chosen by the
**stacked** Loewner residual over the whole matrix, so the pole set is chosen for the
matrix), and per-element values at those points.  No monomial basis, no degree-scaled
coefficient (`tau**14` reaches `40**14` on the reference scenario), no SK sweep and no
Levenberg polish.

Measured with the production march and the matrix Frobenius metric:

| config | shared barycentric | fitted (cdfit) | best elementwise pair |
|---|---:|---:|---:|
| A-base_line | 0.634 | 0.600 | 0.634 |
| E-fast_bath | **0.727** | 0.841 | 0.731 |
| CF-verification | 0.338 | 0.256 | 0.180 |

Parity on the first, better on the second, and the closed-form gate recovers a synthetic
three-pole matrix kernel to `3.4e-12` with the degree correctly identified (`--bary`).

Two measured conventions, both counter-intuitive:

- **The sample source must be the elementwise Pad\'e family.**  Feeding the truncated
  *Taylor* series instead fails outright (`max|K| ~ 1e32`, no finite error at any degree) —
  the series is asymptotic.
- **The numerator is the fitted one, not `p = q . c`.**  Converting the barycentric
  denominator to a `tau` polynomial and rebuilding the moment numerators destroys the
  construction (`1e11`-`1e19` %).  With a shared *barycentric* denominator the fitted
  numerator is the object that generalises, so the usual "only the moments may fix the
  numerators" rule does not transfer to this basis.

**The degree ladder has an optimum, and that is the honest shape of the convergence.**
Measured at the full moment set (`bary_scan.py`, `FIG8@bary_conv.py`):

| `L` | 9 | 10 | 11 | 12 | 13 | **14** | 15 | 16 | 18 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-base_line (%) | | | | 7.09 | 2.06 | **0.634** | 1.05 | 1.31 | 5.53 | 13.2 |
| E-fast_bath (%) | | | | 44.6 | 2.04 | **0.727** | 3.01 | 8.53 | 14.3 | 27.4 |

It falls to a minimum and then rises: past the optimum more poles fit the samples and
extrapolate worse, because the moment Hankel's effective rank is only `5`-`9`.  So `L` is
**not** a trajectory count in the FSSH sense — it has an interior optimum, and a degree
rule is unavoidable.  What does grow monotonically is the chosen degree as the data grows
(`L* = 5, 7, 9, 9, 10, 11, 12, 14` for `N_mom = 10 ... 25`) together with a fall of the
error from `24.1` to `0.63 %`, with the intermediate excursions the fitted scan also has.
The default degree is `n_coef - 10`, measured on the ladder's minimum for both production
scenarios.

**One knob, and the control-variable discipline.**  `N` (moments consumed) is the
only free parameter; the denominator degree is a **deterministic function of it**,
`L = N - 11` (clamped), i.e. the numerator degree is held at 9 and every extra moment
goes to the denominator.

Because of that coupling, a ladder drawn with the rule moves **two** quantities at
once and is not a controlled comparison.  The figures therefore come in three, each
with one thing moving; the key is its own page (`GridPlt._legend_bar`) whose **title
is the control**, so no label says "fixed" and no label carries an error:

| figure | varies | title of the key | cache |
|---|---|---|---|
| `corrmat-bary-fixedL@<prefix>.pdf` | `N` = 16, 18, 20, 22, 24 | `L = 13` | `corrmat_bary_fixedL.npz` |
| `corrmat-bary-depth-rule@<prefix>.pdf` | `N` | `L = N - 11` (coupled) | `corrmat_bary_orders.npz` |
| `corrmat-bary-degree@<prefix>.pdf` | `L` = 12, 13, 14, 18, 20 | `N = 25` | `corrmat_bary_degrees.npz` |

Page map for all three: page 1 the 16:1 legend bar (no title, house height), then **one
body page per case** (`qhm`, `qah`, `chm`, `cah`), each with `Re` solid and `Im` at 45 %
opacity.  The cases are physical, not methods; `corrmat_heom.npz` holds `qhm` only, so
the overlay and the error exist on that page alone and the other three are drawn bare.  The bar's entries are only the
moving value and `{\ttfamily HEOM}`; the control is the page tag in typewriter
(`\texttt{L = 13}`, `\texttt{N = 25}`), which is where `Re` used to sit.  The
solid/faded convention therefore lives in the **caption**, not in the figure.

Measured at `L = 13`: `A-base_line` 46.9, 3.64, 4.70, 2.75, 0.740 % and `E-fast_bath`
45.8, 18.4, 8.79, 5.79, 0.923 % for `N = 16 ... 24`.  **The depth ladder is a step,
not a ramp**: at `L = 12` it falls from 46.9 % to 5.56 % between `N = 15` and `N = 16`
and barely moves after, because at `N = L + 3` the elementwise sample source has a
single numerator coefficient.  So a fixed-`L` figure can show at most one knee plus a
cluster, and the error table carries the progression; five *visibly* distinct curves
exist only in the degree ladder.

`L` at `N = 25`: `A-base_line` 7.09, 2.07, **0.615**, 6.15, 13.7 % and `E-fast_bath`
44.6, 2.05, **0.763**, 14.7, 28.4 % for `L = 12, 13, 14, 18, 20` -- a V, so `L` is not
a knob and no figure may claim it converges.

**The other three cases have no reference, and must not be called successful.**  With
`L = 13` and `N` running, the reference-free self-consistency at the deepest depth is
`A-base_line` `qah` 3.3e-2, `chm` 9.0e-3, `cah` 1.1e-1 and `E-fast_bath` `qah` 8.0e-2,
`chm` 1.6e-2, `cah` 3.7e-2 -- one to two orders above the `qhm` reconstruction's own
movement, and the anharmonic moment growth is faster (`|Omega_n|^(1/n)` reaches 16.2 for
`qah` against 10.4 for `qhm` at `n = 25`).  So the honest statement is that the method
*runs and is drawn* on all four cases, that `qhm` is accurate, and that a verdict for
`qah`/`cah` needs an `extDEOM` reference -- a separate computation.

**The artefact.**  `bary.py` writes `corrmat_bary.npz` (same grouped schema, `C(0) = I`
exactly), and `bary` is in `corrmat.METHODS`, so the standard figures pick it up with no
edits: `FIG0@corrmat.py` gives the 4x4 `C_ij(t)` grid against HEOM dashed
(`corrmat-bary@<prefix>.pdf`) and `FIG4@robustness.py` gives populations, coherences and
the `corr`/`xorr` panels (`bary@<prefix>.pdf`).  Read back from the archives at the
production `dt = 1e-3` the errors are 0.615 / 0.763 / 0.368 % (matrix Frobenius) and
0.434 / 2.023 / 1.801 % (scalar curve) against the fitted method's 0.580 / 0.876 / 0.282
and 0.400 / 2.176 / 1.347 -- the same ordering as the probe, shifted slightly by the
smaller time step.  `check_cdfit.py --bary-prefix NAME` verifies the written archive
(existence, `C(0) = I`, both HEOM errors); it needs `output/data`, so it is a local check,
not a CI one.

**What this closes.**  Across the sweep of this session, seven reconstructors of `C` from
its own moments all plateaued at 33-93 %, while the pooled, well-conditioned *fit* reaches
0.4-0.8 %.  The plateau is a property of the data, not of the reconstructors: the moments
of `C` are local jets and the window is a 60-fold extrapolation.  What works is the
structure the group already had — moments, then the kernel, then the GQME — with the
denominator placed from dense pooled samples.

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
