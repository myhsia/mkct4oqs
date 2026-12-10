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
  The one exception is `context/figures/abstract.tex`, the hand-drawn TikZ teaser for the conference
  abstract: no script generates it, it stays local rather than tracked, it is built with
  `latexmk -pdf abstract.tex` from `./context/figures`, and it follows the modular TikZ convention of
  the global `repo-rules` skill (a module per part, both panels fitted, the shorter one also to the taller
  body's far edge, so they share a height and a top edge, placement by anchor, and each bath oscillator drawn as the article's
  quartic potential with its first-order levels, both derived from `\anharmon`; `\nmax` follows from the well's depth `\Etop`). Its middle column is
  the interaction (the two Hamiltonians and the `\hat H_\text{int}` box on one line at one measured
  height, with three springs from the titles' centre dividing the gap into two equal spaces, the
  `J(ω)` inset in the lower one), and its bath panel runs the Hamiltonian, the four cases with each
  statistics' thermal variance, then the ladder.
  For a single-window (2-entry `xlims_calc`) config each per-method PDF (`target-pade@`/`fssh@`) is: page 1 the 16:1
  legend bar, page 2 the combined body (population left + autocorrelation/cross-correlation 2×2 grid right,
  no legend; 16:9; `GridPlt.reim4gridplt(..., pop_lines=..., pop_xlims=...)`), page 3 the coherence body
  (16:9, no legend).  The optional `xlims_plot` block gives the population and the
  correlation/coherence families their own windows, and the combined page then sizes its three columns
  as `[pop span, corr span, corr span]` so one time scale runs across it; without the block both
  families share `xlims_calc` and the columns stay equal.  `A-base_line` sets it — population
  `[0, 32]`, correlation and coherence `[0, 24]`, `xlims_calc` still `[0, 36]` — and every config
  that inherits `A-base_line` carries `xlims_plot: null` to keep its own window (and to keep
  `G-linear_quad`'s cut from being rejected).
  A cut (two-window) config is shorter: page 1 the bar, page 2 the population page (a 1×2 cut, no
  Re/Im row), pages 3–4 the correlation and coherence bodies, both the standard single-window 4-grid
  over the config's full span with its own tick spacing (`FIG4@robustness.py::std_xlims` derives
  it from the cut's windows; the population keeps the cut `xlims_calc`).
  The basis correlation matrix of each method is drawn separately by the shared
  `FIG0@corrmat.py` (`corrmat-<method>@<prefix>.pdf`, one page per case: the 4x4 elements
  `C_ij(t)` with real blue and imaginary red, full calculated window `[0, tf]`, common
  y-range -1/0/1 a hair beyond, no legend bar); every method present in the data directory
  is drawn (`mkct` here; `fssh`/`mash` in `sh4oqs`, `dmrg` in `dmrg4oqs`, each repo from its
  own data) and `-ref DIR` points at the shared HEOM/extDEOM reference overlaid on the
  `qhm` page in dashed black.
  The reference scenario (`A-base_line`) is also consolidated by `FIG3@reference.py` into a single
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend, page 2 the classical-bath legend, page 3 the
  quantum-family body (HEOM + the MKCT/FSSH archives present for QHM/QAH; the reference data
  hold MKCT and FSSH), page 4 the classical-family body (the same for CHM/CAH), pages 5–6 the two
  coherence bodies, page 7 the bath kernels (colour =
  case, linestyle = method: MKCT solid, FSSH dashed, HEOM black solid, one legend per family).
  So the manuscript includes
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

- The submission `context/NCTCC2026Abstract_MingyuXia.docx` is a **build artifact**: git cannot review
  a zip, so the document is tracked as its unpacked tree `context/NCTCC2026/docx/` (the twelve text parts,
  verbatim) and rebuilt by `tools/pack-docx.py`, which pins the entry order, `date_time =
  (2026, 11, 30, 20, 0, 0)`, `external_attr = 0o600 << 16` and `create_system = 3`.  `*.docx` stays
  gitignored.  The one binary, `word/media/compare@AF.png`, is not in the tree — the packer takes it
  from `source/output/figures/compare@AF.png`, so re-rendering the figure legitimately makes
  `--check` fail until the docx is rebuilt.  `--check` compares sha256 and, when every part still
  matches, reports the difference as an encoding change (Python/zlib), which is accepted.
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

In the code (`source/library/qutils.py`) `spin_boson` builds exactly that convention: the
implemented Hamiltonians are `H_sys = (epsilon/2)*sigma_z + Delta*sigma_x`, `V = sigma_z/2` (LSBM) and
`H_sys = epsilon*|1><1| + Delta*sigma_x`, `V = |1><1|` (QSBM, whose `sigma_z` part already carries the `1/2`).
The config's `epsilon` is the gap and `Delta` the off-diagonal element (unbiased splitting `2*Delta`).
The spectral density used throughout is the Ohmic `J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`,
with `lambd` the reorganization energy of this coupling.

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

- `A-base_line` and the robustness cases `B`–`F`: the linear coupling case, both for the base
  parameters and for the extreme parameter regimes used to test the robustness of MKCT.
- `G-linear_quad`: the combined linear and quadratic coupling case; its split `xlims_calc` skips
  `13.5 < t < 21.6` on the population page only.
- `A-base_line_tf6`: an out-of-band window of the reference scenario (`xlims_calc` cut to `[0, 6]`,
  everything else inherited from `A-base_line`), used for the converged MPS/tDMRG comparison.  It
  is in no `RUNLIST` and is selected with `-prefix`.

The numerical references (HEOM for linear coupling, the extended DEOM for
polynomial coupling, and MPS/tDMRG) live in the companion repository
[dmrg4oqs](https://github.com/myhsia/dmrg4oqs) as `source/reference.py`; its `corrmat_heom.npz`
reference data is linked into `source/output/data/<prefix>/` by
`source/tools/link_heom.sh` for the pipeline.  The figure label follows the
config: `HEOM` on the linear panels, `extDEOM` on the `G-linear_quad` panel.

**Contribution.** Following the scalar MKCT of [2](#mkct_2) and the tensorial MKCT of [3](#tensor_mkct), the
project extends the framework to anharmonic (`QAH`/`CAH`) and classical (`CHM`) baths, computes populations,
coherences, and auto-/cross-correlations from matrix moments, and benchmarks them against HEOM and the FSSH
surface-hopping reference. It uses the Ohmic density `J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`;
reference parameters (`A-base_line`): `epsilon=2`, `Delta=1`, `beta=0.5`, `lambd=0.5`, `wC=4`, `a'=0.4`; the robustness
scenarios are `B`–`F` (no bias, bath timescale, temperature) plus `G` (linear–quadratic).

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
  `B-no_bias`) while its coherences settle on a finite plateau instead of decaying
  (`|Im cohe+| = 0.13` there, and `0.13` for `A-base_line`, whose populations plateau too at
  `0.15`), against `<= 7e-3` for `QHM`/`QAH`.  Whether that plateau belongs to the classical
  approximation or to the moment-to-kernel reconstruction is open; the moments themselves agree
  with the independent block-sparse engine (`FIG5@stability.py`) and the classical Liouvillian annihilates
  `rho_eq`.  `B-no_bias` is where the two branches differ most plainly, because its populations
  relax while its coherence does not.
- **Quantum anharmonic bath**: a **Gaussian (Hartree) closure**, *not* Wick's theorem.  The quartic
  residual `-a^2 sum_j c_j w_j^{n+1} q_j^3` is linearised as `q_j^3 -> 3<q_j^2> q_j`, which makes the
  bath quadratic with `kappa_j = 1 + 3a^2<q_j^2>`, so the action is the derivation `i[H_eff, .]`:
  `Q_n -> +P_{n+1}` and `P_n -> -Q_{n+1} - (3a^2/2) R_{n+1}` with
  `R_{n+1} = sum_j c_j w_j^{n+1} coth(beta w_j / 2) q_j`.  The classical branch keeps
  `-3 a^2 / beta Q_n`.  The **weight family counts the anharmonic vertices** and must be carried
  (`fam -> fam+1` on the quantum branch): see [`bath_mode.py`](../../source/library/moment/bath_mode.py),
  [`memory.py`](../../source/library/moment/memory.py),
  [`expval_bath_poly.py`](../../source/library/moment/symbolic/expval_bath_poly.py), and
  `check_anharm.py` for the exact Gaussian identity the manuscript mistook for Wick's theorem
  (`<q^6> = 15s^3`, the closure keeps `9s^3`).
- **Exact quartic single modes** (`anharm_kernels.py`): the foundation of the residual hierarchy.
  A bath factor is `sum_j c_j w_j^n f(q_j,p_j)` for a monomial `f`, factors pair by mode index, and
  the pair kernel is `(2/pi) int J(w) w^n <f g>_(beta*w)` with the single-mode average taken in the
  *quartic* equilibrium — exact in `a`.  Quantum: one eigendecomposition per `a^2`, because
  `H/w = (N+1/2) + (a^2/4)q^4` makes the average a function of `beta*w` alone; a Fock schedule
  enlarges the basis in the infrared and the deep infrared is classical.  Classical: the momentum
  part is closed-form, the coordinate part one adaptive quadrature.  **`a = 0` is closed form**
  (normal-order `f g`, then the Wick sum for `<q^A p^B>`, including `<q p> = i/2` and
  `<q^2 p^2> = s^2 - 1/2`): a truncated Fock trace cannot hold the thermal population at small
  `beta*w`, and the classical limit gets the commutator part qualitatively wrong.  Measured
  `a=0.432`, `beta w=2.4`:
  `<q^2> = 0.507513` and `<p^2> = 0.645709` — unequal, which no frequency renormalisation can give.
  At `a = 0` the kernel *is* the harmonic `eta` / `i theta/2` (`check_anharm.py --kernels`).
  Consumed by `anharm_mode.py` below.
- **Monomial factors** (`anharm_mode.py`): a factor is `sum_j c_j w_j^n q_j^a p_j^b`, a term is an
  *ordered product* of factors, and the bath Liouvillian is the Leibniz sum over them with
  `H_j/w_j = (p^2+q^2)/2 + (a^2/4)q^4` — one application raises `n` by one, so no effective
  frequency appears.  Quantum = commutator (normal order by `[p,q] = -i`); classical = Poisson
  bracket with a commutative product.  The thermal average is the sum over perfect matchings of the
  ordered tuple, each pair contributing the kernel in the order it appears — `<Q Q P P>` and
  `<Q P Q P>` differ by `theta^2/2`, so the order must be carried.  An unmatched factor is a `c^1`
  sum and vanishes in the continuum: that is the hierarchy's only approximation.
  `check_anharm.py --algebra` certifies it against an exact Fock commutator (6.9e-15) and a sympy
  Poisson bracket (exact); `anharm_moments` iterates it (a plain on-the-fly dict, no CSR) and at
  `a = 0` reproduces the stored harmonic archive to **2.2e-16** over `Omega_1`-`Omega_6`.  The
  classical interaction is `i[V,.]U - V{.,U}`: the second term contracts `U'(q)` with one existing
  factor and leaves a **frozen** one, which is already index-contracted and averages alone (the
  `theta_{n_k}` of the harmonic generator).  Both branches reproduce their harmonic archive at
  `a = 0` -- `qhm` 1.4e-15, `chm` 1.9e-16 over `Omega_1`-`Omega_6`.
  `discrete_moments` is the **exact reference** (explicit mode indices, same-mode commutators
  expanded, no pairing assumed); `--convergence` compares them at M = 8, 16, 32: at `a = 0` they
  agree to `1.7e-6` and at `a` the difference is `3.5e-4 / 5.8e-4 / 3.9e-4` for `Omega_2/3/4`,
  falling from `4.2e-3 / 6.9e-3 / 4.7e-3` at M=8.  Pitfall: `iLB_monomial` takes `a^2`, and passing
  `a` makes the quartic term 9x too strong — it appears as a 25 % `Omega_4` difference that never
  converges, i.e. as a false veto of the route.
  **`kernel_a2`** separates the Liouvillian's coefficient from the reference state's, and `--split`
  attributes the Hartree error: the exact Liouvillian in a *Gaussian* state reproduces the archive to
  `2.2e-16` over `Omega_1`-`Omega_4`, so at those orders the closure is the right dynamics in the
  wrong state.  Against the harmonic point the residual alone moves `Omega_4/5/6` by `3.9/5.4/22.9 %`
  and the state alone by `4.9/6.0/20.2 %`; they cancel to `1.1/0.7/1.4 %`, which is why the closure
  looked right — and `a = 0.8` has no reason to preserve that cancellation.  Measured, the
  cancellation *does* hold at `a = 0.8` (net `2.2 %` at `Omega_4`, `5.4 %` at `Omega_6`), so it is not
  a lucky coincidence at the reference parameters.  But it is not a vindication: the closure's error
  `|B-D|` is the state correction alone — `5.0 %` at `Omega_4` and `21.3 %` at `Omega_6` for the
  reference `a`, `15.7 %` / `77.3 %` at `a = 0.8`, i.e. **4.5x to 15.6x the effect it reports**.
  Wired into `moments.py` through the `anharmonic` config key / `-anharmonic` flag (default
  `residual`, both projections and both statistics); `hartree` reproduces the old archives bit for
  bit (measured 0.00e+00 at every order), so the flag is a true switch.  Cost of the residual path,
  one case single-threaded: `nmax` 6/8/10 in 2.2/6.1/11.8 s — **and that is where it stops**.  Its
  basis grows **x2.36 per moment order** (655 keys at N = 8, 20 211 at 12, 623 489 at 16) against
  the harmonic engine's 1.21, so N = 25 would be ~3x10^9 keys and no node holds it; two 12 h cluster
  jobs produced nothing before this was understood.  The escapes, all measured and all failing: a
  per-factor degree cap is worth 1.2x; canonicalising the factor order buys 43x but changes the
  moments by 1.2-26x from `Omega_3` on, because the order inside a pair carries the same-index
  commutator; the sparse assembly (`anharm_moments_sparse`, both projections, 1e-16 against the
  reference) is 1.4x serial and 2x on eight cores.  **The exact hierarchy is therefore a low-order
  tool validated at N <= 8, not a regenerator for a 25-moment archive.**
- **Rescaling**: with `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n` and
  `theta_n^s = eta_n^s = s^{n+2}(...)`; the solver recovers physical values via `Omega/s` and `Kt/s^2`.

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

The metric window is strictly the config's `xlims_calc`: `tf = parse_xlims(xlims_calc, reorder = True)[0][1]`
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
and not ordered by moment count), keeps the solved curves in memory only, and writes
`output/figures/pade@<prefix>.pdf` (page 1 the 16:1 legend bar, page 2 the 16:9 body: the
auto-/cross-correlation Re/Im grid on the left, the square reference-scenario error matrix with its
colour bar on the right, HEOM first, best pair starred and selected orders boxed) overlaying the
existing HEOM reference. The manuscript's convergence figure includes pages 1–2 of
`pade@A-base_line.pdf`.  Nothing is archived for this figure: the curves are solved here and the
per-order arrays are **not** written, because every figure and comparison in the repository
rebuilds its curves from a `corrmat_*` archive (`library/corrmat.py`).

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
[`FIG5@stability.py`](../../source/FIG5@stability.py), which draws the per-order difference.

- **Bath-string basis** (`bath_basis.py`): a key is `(positions, momenta)`, each entry a
  `(power, family)` pair; from the empty string, `BathStringBasis` enumerates the normally
  ordered strings reachable by repeated `iLv` up to total order `K_max` (`closure=True`
  instead iterates to a fixed point, for propagation). Family `f` is the thermal weight
  `coth(beta*w/2)^f` of the Gaussian closure, its index counting the anharmonic vertices; the
  reachable family is about `n/2`, inside the bound `fa+fb < n+1` that keeps every kernel finite.
  Each `iLv` application raises the string
  length by at most `d = len(poly_coeffs) - 1` (the degree of `U(q)`), so `Ω_n` is exact once
  `K_max >= d*n`; the driver's `K_max = d*Nmax_Omega` makes the cap inactive, and a
  smaller `K_max` first truncates order `K_max//d + 1`. The inner engine (BFS included) is
  serial in each case process; the CSR assembly and the matvec are serial too.
- **Structured `iLv`** (`apply_iLv_blocks.py`): one application maps `G x poly` to
  `(new_key, A, B) -> c` with the system-operator slots `A, B in {I, Hs, V}` (so
  `op -> A @ op @ B`), without materialising the operators. The quantum `iLSB` is
  `i[V,op]U`; the classical branch is the Poisson `{O,V}U - V O U'(q) sum_k mu_k P`.
- **Bath algebra** (`bath_mode.py`, `bath_polynomial.py`, `expval_bath_poly.py`):
  family-aware modes and the harmonic/anharmonic bath action (`Q_n -> +P_{n+1}`, and for
  `anharmon != 0`, `P_n -> -Q_{n+1} - (3a^2/2) R_{n+1}` quantum with the family raised /
  `-3a^2/beta Q_n` classical with it kept); normal ordering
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
  `J`, `Nmax_Omega = Pade_m + Pade_n + 2`; it runs the four scalar then the
  four tensorial cases as `-nproc` processes (default 4, `min(nproc, #cases)` workers per
  group; inner `-njobs` workers, default share the cores over the group's cases
  (`cpu // min(nproc, #cases)`); `-njobs 1` is fastest); `FIG5@stability.py` compares
  `output/data/<prefix>/moments.block_sp.*` with `moments.symbolic.*` (same directory),
  one panel per case, using `||new-ref||/||ref||` per order (matrix projection). The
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

### 10. Cayley moments: tried, measured, rejected

A third engine (the moments of the Cayley transform `U_gamma = (G + gamma)(G - gamma)^{-1}`,
built from the Padé resolvent or by one shifted solve per order) and three descendants -- the
thermally dressed hierarchy, the Hilbert-Schmidt metric, the star-to-chain MPS -- were
implemented, validated on small systems and abandoned.  `REJECTED.md` sections 10-12 hold the
mechanisms and the numbers; the code is in history at commit `82df281`.

The two mechanisms, because they recur whenever a resolvent is evaluated at a finite shift:
the moment-to-resolvent conversion is exponentially ill conditioned (Hankel condition `~1e19`,
`~1e59` for the operator basis), and the oblique truncation of the bath-string basis leaves
poles with `Re lambda > 0`, so `|(lambda + gamma)/(lambda - gamma)| > 1` and the moment
sequence grows geometrically.  The Gaussian dressing fixes the second (exact skewness, norm
conserved to `1e-15`) but not the accuracy: the total-degree cutoff relaxes to a non-thermal
stationary state (0.33/0.47 against HEOM's 0.25/0.75), 43 % off at the reference coupling.

Cayley remains the right scheme for **imaginary time**, where the propagator is not unitary.

### 11. Rejected methods: what died, and the one correction that survived

Every reconstruction tried on this generator is recorded, with its mechanism and its
numbers, in **`REJECTED.md` at the repository root**.  That file is the rule: a
rejected method's code may be deleted, its lesson may not, and nothing authored
outside this repository is deleted on the strength of a failure recorded there.

The ten that matter, in one line each:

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
  `sigma_spurious / N`.  Re-measured on the production data (`REJECTED.md` section 16):
  `sigma_all = 30.67` against a weighted support of `rms 0.75` (`q95 0.87`), i.e.
  `sigma/support = 14-41`, so the `T = 32` window needs `N = pi sigma T = 3084`
  moments, and `K_max = d N` then asks for a string basis `~1e4` times the present
  block count.
- **Closing the kernel reconstruction** -- the two readings of "physical tail" both
  fail (`REJECTED.md` section 15): a constant (Mori) tail on the kernel's Jacobi
  ladder is exact as algebra (`int rho = 1`, `rho >= 0`, 23 coefficients to `5e-12`)
  but gives **22.41 %** against `bary`'s **1.36 %**, because the density's *edge* --
  not its bulk -- decides the long-time kernel and the moments do not fix it; and
  `K_{N+1} = -kappa K_N` cannot stabilise the chain (`kappa` 0 -> 200 moves
  `max Re lambda` from +8.106 to +7.914 and leaves 48/49 poles in the right half
  plane).
- **the fitted denominator without its fit** (poles clustered from the elementwise Pade
  systems) --
  22.9 % against 0.6 %: deriving the poles instead of fitting them costs a factor of
  57, which is the evidence that the fit is the conditioning, not the method.
- **the single-ratio reconstruction** (`Omega_{n+1} = -Omega_n R`, `K_{n+1} = -K_n R`,
  one shared `R`) -- the notes' own hypothesis, tested and false (`REJECTED.md`
  section 17): fitted on the early moments and extrapolated, it misses by `7-90 %`;
  `R` carries only an imaginary pair and two zero eigenvalues, the kernel
  coefficients do not share it (residual `38-197`), and `c_0 exp(-R tau)` is undamped,
  so the march diverges.  Fitting on *all* transitions and predicting one step ahead
  looks like `1e-3` -- an interpolation artefact worth remembering.
- **the unit-circle (Cayley) functional** -- closed on two grounds (`REJECTED.md`
  section 18): section 10's recorded `max|mu| = 4.6e14` (weight-carrying `Re lambda > 0`,
  so the moments are not bounded), and the route is not even *settable up* on the
  current operator -- ARPACK `which="LR"` does not converge (3/6, 301 iterations) and
  `splu(L + gamma I)` did not finish in 1500 s at `37184 x 37184` with a `1e24` dynamic
  range.  That last fact blocks any resolvent-based construction, including section
  12a's `(D - gamma S)` solve.
- **raising the moment budget** -- not a lever (`REJECTED.md` section 19): `bary` gives
  `1.3567 / 1.0966 / 1.5821 / 1.1629 %` at `N = 25 / 36 / 42 / 46`, so it **wanders**
  inside a 1.1-1.6 % band, the optimum tracks `L ~ 0.55 N`, and the closure *diverges*
  at 22 levels where it gave 19.31 % at 17.  The engine caps it anyway: the string basis
  grows `x1.21` per order and `-nmax 64` OOM-killed at 156 GiB.
- **multi-shift functionals** (`REJECTED.md` section 20) -- the closest thing to a real
  gain, and still not one: combining moments at several shifts lifts the stacked
  block-Hankel from rank 5 to 8 and the condition from `1.1e20` to `1.1e16` in both
  channels, but a *single* shift changes neither (section 7's lemma), the shifts describe
  the same resolvent, and the reconstruction family they enable is section 4's
  multi-point/Krylov route, whose measured failure is *resolution*, which conditioning
  does not touch.  Operator-pair functionals are exhausted too: four elementary matrices
  span the `2x2` space, so the 4x4 moment matrix already covers every pair.

**The kernel's own series is a positive measure (new).**  `mu_n = i^n n! c_n/c_0` from
`kernel_series` has rotation defect `0.00e+00` and `beta_n > 0` for **12/12** Jacobi
levels at `N = 25` -- a better-conditioned object than the correlation's ladder.  That
is what made section 15's spectral closure exact as algebra; its failure is in the
information, not the construction.


**The one correction, kept as a result.**  The sequence *is* Stieltjes in the
frequency variable: `Omega_n = i^n R_n` with `R_n` real, so `nu_n = (-i)^n Omega_n` has
a Hermitian positive semidefinite Hankel (`min eig -3e-17` relative, `0/13` negative)
and every `beta_n` real and positive at 60 digits.  The earlier verdict to the contrary
applied `eigvalsh` to the complex-*symmetric* unrotated Hankel.  `jfraction.py`,
`jfraction.py` and `check_bary.py --jfraction` exist to keep that correction reproducible,
and they are the only survivors of the continued-fraction family.


### 12. A shared barycentric denominator: parity with the fit, without the order pair

The fitted method's advantage is not magic and not the Pad\'e order pair; it is that a
denominator has to be *placed from dense multi-element data*, and every well-conditioned
way of placing it is a least-squares problem.  What can be removed is the conditioning of
the **model**: `library/mkct_rational/baryfit.py` builds the same shared-`q` object with
**vector AAA**,

```
K_e(z) = sum_j w_j f_e(z_j)/(z - z_j) / sum_j w_j/(z - z_j),      z = tau/tau_ref in (0,1)
```

one shared weight vector `w` for every live element (the support points are chosen by the
**stacked** Loewner residual over the whole matrix, so the pole set is chosen for the
matrix), and per-element values at those points.  No monomial basis, no degree-scaled
coefficient (`tau**14` reaches `40**14` on the reference scenario), no SK sweep and no
Levenberg polish.

**Convention migration (2026-11-28).**  The `A-base_line` numbers in this section are
remeasured under `H_sys = (epsilon/2) sigma_z + Delta sigma_x` with `V = sigma_z/2`,
`epsilon = 2`, `Delta = 1`, `lambd = 0.5` (the reorganization energy of this coupling); the
`C-fast_bath` numbers are remeasured; the `CF-verification` numbers are the pre-migration
measurements until that scenario is regenerated (see `AGENTS.md`, *Convention migration*).

Measured with the production march and the matrix Frobenius metric:

| config | shared barycentric | retired fitted denominator |
|---|---:|---:|
| A-base_line | 0.951 | 0.600 |
| C-fast_bath | 1.317 | 0.841 |
| CF-verification | 0.338 | 0.256 |

The fitted column is the **retired** method, kept here because it was more accurate on two
of three configs; it was removed at the user's call for one method instead of two, and
`REJECTED.md` section 9 records it with its defects.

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
Measured at the full moment set (`bary_scan.py`, `FIG6@bary_conv.py`):

| `L` | 9 | 10 | 11 | 12 | 13 | **14** | 15 | 16 | 18 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-base_line (%) | 9.2e36 | 2.9e11 | 4.5e6 | 8.285 | 5.462 | **0.953** | 1.654 | 4.361 | 5.829 | 16.365 |
| C-fast_bath (%) | | | | | | 1.292 | | | | |

It falls to a minimum and then rises: past the optimum more poles fit the samples and
extrapolate worse, because the moment Hankel's effective rank is only `5`-`9`.  So `L` is
**not** a trajectory count in the FSSH sense — it has an interior optimum, and a degree
rule is unavoidable.  What does grow monotonically is the chosen degree as the data grows
(`L* = 5, 7, 9, 9, 10, 11, 12, 14` for `N_mom = 10 ... 25`) together with a fall of the
error from `2.3e24 %` at `N = 10` to `0.953 %` at `N = 25`, with the intermediate excursions the fitted scan also has.
The default degree is `n_coef - 10` (`L = N - 11`), at the remeasured A-base_line minimum
(14) and at the C-fast_bath one.

**The rule is calibrated at `N = 25` and must not be extrapolated (measured 2026-12-01).**
With the moment budget raised (current convention: the first 25 moments of each regenerated
archive reproduce the production archive), the best degree and its error are

| `N` | levels | best `L` | error |
|---:|---:|---:|---:|
| 25 | 12 | 14 | 1.3567 % |
| 36 | 17 | 20 | **1.0966 %** |
| 42 | 21 | 22 | 1.5821 % |
| 46 | 22 | 25 | 1.1629 % |

so the budget is **not monotone**: 25 -> 36 gains 19 %, 36 -> 42 loses 44 %, and the error
wanders inside a 1.1-1.6 % band.  The rule
`L = N - 11` is wrong at the higher budgets (`L = 25` at N=36 gives 7.186 %) and the optimum
tracks `L ~ 0.55 N` instead, keeping the V shape at every N.  Extending the budget therefore
needs its own degree scan, and buys nothing net (`REJECTED.md` section 19).

**One knob, and the control-variable discipline.**  `N` (moments consumed) is the
only free parameter; the denominator degree is a **deterministic function of it**,
`L = N - 11` (clamped), i.e. the numerator degree is held at 9 and every extra moment
goes to the denominator.

Because of that coupling, a ladder drawn with the rule moves **two** quantities at
once and is not a controlled comparison.  That is why the ladders are reported as
**text**, not as three different figures: `output/bary_scan.md` (generated from
`bary_scan.json`) lists, per config, the degree ladder at the fixed moment set with its
interior optimum starred, then the depth ladder with the degree the rule picked at each
depth, then the best `(L, N, E)` and the error of the written archive.  One figure
survives, the convergence page `bary@<prefix>.pdf`: page 1 the 16:1 legend bar, page 2
the 4x4 grid at three depths beside the error curve, drawn by
`library/corrmat_page.py::convergence` -- the same layout as the Pade page.  It reads
`corrmat_bary_orders.npz`, the only ladder cache kept.

Page map of the convergence page: page 1 the 16:1 legend bar, page 2 the 16:9 body with
the four-by-four grid of the quantum-harmonic case on the left and the error curve on the
right.  Each depth is one colour, `Re` solid and `Im` at 45 % opacity, with the reference
dashed black; the solid/faded convention therefore lives in the **caption**, not in the
figure.  The other three cases have no reference and are not drawn here.

Measured at `L = 13`: `A-base_line` 49.04, 5.436, 3.778, 2.179, 2.544 % and `C-fast_bath`
132.9, 18.5, 6.34, 1.99, 1.68 % for `N = 16 ... 24`.  **The depth ladder is a step,
not a ramp**: within a few moments of `N = L + 3` the error collapses and barely moves
after, because at `N = L + 3` the elementwise sample source has a
single numerator coefficient.  So a fixed-`L` figure can show at most one knee plus a
cluster, and the error table carries the progression; five *visibly* distinct curves
exist only in the degree ladder.

`L` at `N = 25`: `A-base_line` 8.292, 5.466, **0.951**, 5.599, 16.51 % and `C-fast_bath`
14.40, 1.581, **1.292**, 21.08, 40.78 % for `L = 12, 13, 14, 18, 20` -- a V, so `L` is not
a knob and no figure may claim it converges.

**The other three cases have no reference, and must not be called successful.**  With
`L = 13` and `N` running, the reference-free self-consistency at the deepest depth is
`A-base_line` `qah` 1.1e-2, `chm` 2.2e-2, `cah` 4.0e-2 and `C-fast_bath` `qah` 1.7e-2,
`chm` 1.3e-2, `cah` 3.3e-2 -- one to two orders above the `qhm` reconstruction's own
movement, and the anharmonic moment growth is faster (`|Omega_n|^(1/n)` reaches 16.2 for
`qah` against 10.4 for `qhm` at `n = 25`).  So the honest statement is that the method
*runs and is drawn* on all four cases, that `qhm` is accurate, and that a verdict for
`qah`/`cah` needs an `extDEOM` reference -- a separate computation.

**The artefact.**  `bary.py` writes `corrmat_bary.npz` (same grouped schema, `C(0) = I`
exactly), and `bary` is in `corrmat.METHODS`, so the standard figures pick it up with no
edits: `FIG0@corrmat.py` gives the 4x4 `C_ij(t)` grid against HEOM dashed
(`corrmat-bary@<prefix>.pdf`) and `FIG4@robustness.py` gives populations, coherences and
the `corr`/`xorr` panels (`target-bary@<prefix>.pdf`).  Read back from the archives at the
production `dt = 1e-3` the errors are 0.951 / 1.317 / 0.368 % (matrix Frobenius) and
2.251 / 2.023 / 1.801 % (scalar curve) against the fitted method's 0.580 / 0.876 / 0.282
and 0.400 / 2.176 / 1.347 -- the same ordering as the probe, shifted slightly by the
smaller time step.  `check_bary.py --bary-prefix NAME` verifies the written archive
(existence, `C(0) = I`, both HEOM errors); it needs `output/data`, so it is a local check,
not a CI one.

**What this closes.**  Across the sweep of this session, seven reconstructors of `C` from
its own moments all plateaued at 33-93 %, while the pooled, well-conditioned *fit* reaches
0.4-0.8 %.  The plateau is a property of the data, not of the reconstructors: the moments
of `C` are local jets and the window is a 60-fold extrapolation.  What works is the
structure the group already had — moments, then the kernel, then the GQME — with the
denominator placed from dense pooled samples.

**The ~1 % is the moment-to-kernel map, not the model.**  The bath kernels are analytic
(`theta_n` by mpmath quadrature over the continuous `J`), the block-sparse string cap is
inactive for `n <= Nmax_Omega` (`K_max = d N`), and the two moment engines agree to
`<= 1.2e-7` per order -- two orders below the reconstruction error.  So no residual at the
one-percent level can be attributed to the bath model or to the moment truncation, and the
remaining error is the information the moment sequence carries about the kernel (sections
15-18).  Raising the budget confirms it: `25 -> 36` moments buys `1.3567 -> 1.0966 %`.

## Conventions

- Run everything from `./source` with the `mkct` conda env active.
- **A discrete bath must carry a band that grows with the moment order.**  The production
  kernels are *continuous* (`theta_n = (2/pi) int J w^n dw` by mpmath quadrature), so any
  mode-based representation (Gauss-Legendre modes, star-to-chain, an orthonormal basis) is a
  discretisation of them and has to state its band.  A Gauss-Legendre rule reproduces `theta_n`
  only when `w_max` covers the integrand's peak at `w ~ (n+1) w_C`: measured on the reference
  bath (`lambd = 0.5`, `w_C = 4`), `w_max = 8 w_C` gives a relative error of exactly **1.000** at
  `n = 25` for every mode count from 16 to 256 -- more modes never repair a short cutoff -- while
  `w_max = 60 w_C` with 32 modes gives **6.4e-7**.  `E_r` and `sqrt(theta_1/theta_0)` reach
  0.5000 / 2.8284 in both cases, so the low orders cannot certify the discretisation: check the
  *highest* order the moment budget will consume.
- **The block-sparse budget is memory-bound, not time-bound.**  The string basis grows `x1.21`
  per order (9 296 strings at `K_max = 25`, 99 133 at 36, 313 065 at 42); peak RSS is
  **34.8 GiB at `K_max = 46`, which took 17.5 min** on 64 cores, and `-nmax 64` was
  OOM-killed at 156 GiB (level 62, `6.6e6` strings).  A 160 GiB node tops out near `N = 53`.
  Size on strings, not on `N^2`, and raise the budget in steps of four; the run dies inside
  the basis construction, so a short wall time buys no diagnosis.  What the larger budgets
  bought is in `REJECTED.md` section 19: nothing.
- `scale` in a config is a **numerical device only**; physical parameters are the raw YAML values and the
  reported time axis is physical. With `scale = s`, the stored moments/kernels carry `Omega_n^s = s^n Omega_n`
  and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the solver recovers physical values via `Omega/s` and `Kt/s^2`.
- The populations are written `ρ₀₀(t) = ⟨0|ρ(t)|0⟩ = ⟨|0⟩⟨0|(t)⟩` and
  `ρ₁₁(t) = ⟨1|ρ(t)|1⟩ = ⟨|1⟩⟨1|(t)⟩` in the text and in the figure labels, never `P₀`/`P₁`; the code
  builds them as the `\kbproj0`/`\kbproj1` expectations.
- Results are written through `fsutils`, which creates the directory with `ensure_dir`.  The
  per-case data (surface hopping, DMRG) and the MKCT results use `fsutils.save_group`: one archive
  per method, each case stored as `t_<case>`/`<case>` plus the `identifier`/`component`/`branch`
  labels.  The MKCT archives are `corrmat_pade.npz` (matrix path, `(nt, 4, 4)` per case with
  `branch = component = ("00", "01", "10", "11")`) or `corr_pade.npz` (scalar path), holding one
  `(t, y)` pair per case under the case name, the time axis as `t_<case>`.  The reference is
  `corrmat_heom.npz` (`qhm`).  The observables are contractions of the correlation matrix
  (`library/corrmat.py`), not separate archives.  `save_time` remains available for a single
  series (`.npz` with `t`, `y`, `identifier` when `compress = True`, otherwise a `t`/`Re`/`Im`
  text table), and no current driver calls it.
- Moments are stored as native `.npz` under `output/data/<prefix>/`, one archive per
  (`method`, projection): `moments.<method>.{mat,scl}.npz` (written by `moments.py`, with
  `method` = `block_sp`/`symbolic`) with one array per case under the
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
  the CSR phases are always serial.  `FIG5@stability.py` compares
  `output/data/<prefix>/moments.block_sp.*` with `moments.symbolic.*` (same directory) by
  `||new-ref||/||ref||` per order.
- **Coding style**: see the global `repo-rules` skill.
- The MKCT driver `mkct.py` resolves the mode per prefix (`resolve_mode`): **matrix** (populations,
  coherence, auto-/cross-correlation) when the matrix moments exist, otherwise **scalar** (autocorrelation
  only) when only the scalar moments exist.  Both paths use the unified
  `mkct_pade/mkct_solver.py`.  A **scalar-only** prefix is drawn by `FIG4@robustness.py` /
  `FIG3@reference.py` as a reduced one-page autocorrelation figure (one full-height Re/Im row), dropping the
  population/coherence/cross pages that lack data.
- `mkct.py` uses a shared `DT = 1e-3` and `TF = 20`: it solves to `tf = TF * xlims_calc[0][1]` and outputs
  `[0, xlims_calc[0][1]]`; both engines truncate the result to `tfout` (the scalar engine runs the convolution to
  `tf` and cuts the output, like the GQME engine whose time-domain march stops at `tfout`).
- The anharmonic quartic coefficient is `a = anharmon * sqrt(7/6)`.
- **`xlims_calc`**: 2 entries `[[0, T], n]` = single-window figure (`n` tick pieces); 4 entries
  `[[t0,t1], n0, [t2,t3], n1]` = cut (two-window). `xlims_calc[0][1]` is the calculation/output time `tfout`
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
python moments.py -prefix A-base_line -method block_sp
python FIG5@stability.py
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

The label names the machine that *recorded* the benchmark (`timing_host`) and its usable core
count.  `/proc/cpuinfo` gives the SKU, which carries its own count (`AMD EPYC 7502 32-Core
Processor`), so the figure strips that count before display: a 32-core node running an 8-core
Slurm job reads `AMD EPYC 7502, 8 cores`, never `32-Core ... , 8 cores`.

The tests and checks that run in CI, and the shared cached environment they use, are recorded in
`AGENTS.md` under "Continuous integration"; that section is the single source of truth.

Heavy data is generated by the `data` workflow (`.github/workflows/data.yaml`): a `config × leg`
matrix (`leg` = `moments`/`mkct`, the `mkct` leg computing the moments first), each leg
uploading a `data-<config>-<leg>` artifact. The moments step uses the default `block_sp`
engine. It runs manually (`methods` + `configs`, default all) and
automatically on any `source/config/*.yaml` change, recomputing all methods for **only the changed
configs**. Retrieve with `gh run watch` then `gh run download -D <tmp>` and copy into
`source/output/` (see the global `ci-artifacts` skill).
