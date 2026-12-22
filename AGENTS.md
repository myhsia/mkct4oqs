# Guard Rules

The following directories, files, and patterns MUST NOT be read or accessed under any circumstances:

- `.git/` (use the git CLI — `status`, `log`, `show`, `diff` — and never open a file under it directly)
- `**/__pycache__/`

Any tool that reads files (`read`, `glob`, `grep`, `shell` with file-reading commands) must respect these restrictions.

Scientific background, MKCT theory, and the former/current work are described in
[`.opencode/skills/SKILL.md`](./.opencode/skills/SKILL.md); load the `mkct` skill for the physics.

## Shared rules

Repository etiquette (preserve uncommitted changes and staging, commit by pathspec, keep the guides
in sync), Python coding style, the git/PR workflow, LaTeX writing and source conventions,
tooling/upkeep, and local/CI parity live in the global `repo-rules` skill
(`~/.config/opencode/skills/repo-rules/SKILL.md`).

## Environment

1. A conda virtual environment `mkct` has been created from `./source/environment.yaml` (the pinned
   interpreter `python=3.15` plus the packages in `./source/requirements.txt`, which stay unpinned).
2. All project commands assume the working directory is `./source` and the `mkct` env is active
   (the drivers use paths relative to `./source`, e.g. `./config`, `./output`).

## Project layout

All plotting scripts (`FIG*.py`) and plotting-only modules (`pltools.py`, `corrmat_page.py`,
`pdfpage.py`) now live in the companion `talks` repository; this repository is compute-only and
writes data under `source/output/data/` (never figures).  The shared plotting tools read the data
archives through `talks/plot/`, with the five corrmat groups `pade`, `bary`, `dmrg`, `fssh`,
`mash` plus the `heom` reference.

`REJECTED.md` at the root is the record of every rejected method -- what was tried,
the mechanism of failure, the measured numbers -- and it is the only thing a removed method may not
take with it.  The user-facing README is at the repository root (`README.md`; the code underneath is
described there with root-relative links, and the drivers run from `./source`). Running
scripts in `./source`:

- `moments.py` — compute the moments in both projections
  (`moments.<method>.{mat,scl}.npz`, one array per case under its case name) with either
  engine, selected by `-method`: `block_sp` (default; the block-sparse Liouvillian in the
  truncated bath-string basis) or `symbolic` (the symbolic hierarchy).  The archive holds six
  cases: the four physical ones `qhm`, `qah`, `chm`, `cah` plus the two starred
  `qah*`, `cah*`.  The unstarred anharmonic cases of a linear-coupling config are evaluated by
  the exact quartic bath engine (`library/moment/yterm`, see *The exact quartic bath*); the
  starred ones are the historical Gaussian decoupling kept for the record (the exact-vs-starred
  comparison pages appended to the corrmat/target/compare PDFs, never in the manuscript).  A
  `-case` value may name any of the six (`-case 'qah*,cah*'` quotes the star).  All engines
  write into `output/data/<name>/`.  `-prefix` takes the configs to run — names, `.yaml` paths or
  glob patterns such as `'config/*.yaml'`, expanded by the driver — and `-config-dir DIR` says
  where bare names live (`./config` by default).  Two diagnostic overrides serve a high-order
  run: `-nmax N` replaces the Padé-derived moment order (the `K_max` default follows as `d*N`,
  and the bath-kernel archive keeps the Padé order) and `-outdir DIR` redirects the archives
  (the run directory itself for one config, the root for several).  A config sets
  `Nmax_Omega` explicitly: the archived moment count is the largest either reconstruction
  consumes (`A 24`, `B 24`, `C 25`, `D 23`, `E 25`, `F 25`, `G 21`).  The Padé pair `(m, n)`
  only reads its first `m + n + 2 <= Nmax_Omega` moments; the barycentric driver consumes
  the whole archive unless the optional `Bary_nmax` caps it (`C-fast_bath`: archive 25,
  `Bary_nmax: 16`), and `Bary_degree` pins the denominator degree where the `N - 11` rule
  is not the optimum (`A 14`, `B 14`, `C 9`, `D 13`, `E 14`, `F 15`, `G 11`).
  The four scalar cases then the four tensorial cases run as
  `-nproc` independent processes (default 4; `min(nproc, #cases)` workers per group), each
  using `-njobs` inner joblib workers (default `-1`: share the cores over the cases in
  each group, `cpu // min(nproc, #cases)`; pass `-njobs 1` for the fastest multi-case run,
  as nested joblib adds overhead).  `-version` prints the build identity (git sha, interpreter,
  loaded dependency versions) identifies a binary; the frozen artifacts are verified by
  `tools/verify_binary.py`, which drives them through their normal flags.  Each worker returns its moments and the driver writes the
  two archives once, after both groups, so no two processes write the same file.  The per-order
  timing is stored as `timing_<case>` `(n_orders+1, 3)` = `[order, cpu_s, wall_s]` (order 0 the
  setup) on **every run**, serial or forked, for **every case in every archive** (matrix and
  scalar): `cpu_s` is the aggregate CPU of the case's own process (`process_time`) plus the CPU
  returned by each inner joblib worker task (`library/moment/cpu_agg.py`), so a parallel run is
  directly comparable to a serial one.  Every archive also records **which machine** measured it
  and **when its run began**, as `timing_host` (`paths.cpu_model()`, verbatim, e.g.
  `AMD EPYC 7502 32-Core Processor, 8 cores`) and `timing_start` (ISO 8601 with the time zone);
  the start and not the end, because the four cases run in parallel and stop minutes to hours
  apart -- across midnight for a long config -- while they all begin together.
  `fsutils.save_moments` enforces this contract (every serialized case needs a complete timing
  array 0..N, plus host and start; a missing/invalid one raises instead of inheriting an older
  file's timing), and `source/tools/session_check.py` / `check_scale.py` audit it on the local
  archives.  For the `cpu@A_base_line.pdf` benchmark the reference scenario is regenerated with
  `-nproc 4 -njobs 1 -inner_max_num_threads 1` (single-threaded per case, no worker overhead);
  other configs may use full cluster parallelism because their recorded CPU is the aggregate.
  `-time` still *forces* the serial engine for a one-case run where the default `-njobs -1`
  would fork.  It also
  writes the four bath-kernel families to
  `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`, `eta_q_01`, `eta_c`).
- `bary.py` — the **shared barycentric kernel driver**: a front end to `mkct.py` (`-method bary`,
  same run list, case styles and archive writing), writing `output/data/<prefix>/corrmat_bary.npz`
  in the grouped schema so `FIG0`/`FIG4`/`FIG3` pick it up once `bary` is in `corrmat.METHODS`.
  `-depths N1 N2 ...` caches the matrix at those depths as `corrmat_bary_orders.npz`
  (one `(t, C)` under `<case>:N<depth>`, the `corr_<method>_orders.npz` convention) for `FIG6`,
  without touching the production archive.  The degree ladder is not cached as a matrix at all:
  its numbers are in `bary_scan.{json,md}`, and the figure it once fed was retired.  `-degree L`
  pins the denominator instead of the rule `L = N - 11`, which is how a degree scan's best value
  reaches the production archive; a config may also carry `Bary_degree` (all shipped configs do:
  `A 14`, `B 14`, `C 9`, `D 13`, `E 14`, `F 15`, `G 11`) so `bary.py` picks it without a flag.
  `-nmax` is the depth knob and the optional config key `Bary_nmax` supplies its default when
  the flag is absent (`C-fast_bath` consumes 16 of its 25 archived moments); `-moments` selects
  the moment archive (`block_sp` or `symbolic`; `bary.py` filters the run list through
  `mkct.cases_present`, so an archive holding only `qhm` works).  Measured read back from the
  archives at the production `dt = 1e-3`, QHM vs HEOM matrix Frobenius: the shipped selections
  are `A 1.045 %`, `B 0.577 %`, `C 0.810 %`, `D 1.032 %`, `E 0.919 %`, `F 0.360 %`,
  `G 1.074 %`, with `C(0) = I` exactly.  The fitted denominator these were once compared with
  was retired; its numbers and defects are in `REJECTED.md`.
- `bary_scan.py` — the scan of the shared barycentric denominator: the **degree ladder**
  (`L` over the admissible range at the full moment set) and the **depth ladder** (`N_mom` with the
  degree rule applied), both through the production march and the matrix Frobenius metric, plus the
  scalar autocorrelation at three orders.  Writes `output/bary_scan.json`.  Its `RUNLIST` is
  the reference scenario alone (`A-base_line`): `C-fast_bath` was removed from the scan on
  2026-12-18, and its `corrmat_bary_orders.npz` and `bary@C-fast_bath.pdf` with it.  Measured on the reference scenario (regenerated scan of 2026-12-23 on the N = 24 archive):
  the ladder has an optimum (`A-base_line` 1.049 % at `L = 14`, scan at
  `dt = 1e-2`; the regenerated production archive at `dt = 1e-3` with N = 24 and `L = 14`
  measures 1.045 %), and past it the
  error rises — more poles fit the samples and extrapolate worse.  The depth ladder falls from
  `1281 %` at `N = 20` (degree rule `L = 9`) to `2.371 %` at `N = 24` (`L = 13`), while the
  pinned degree `L = 14` gives the production 1.045 %.
- `check_bary.py` — the surviving method's regressions and the class correction: `--bary` (a
  synthetic common-denominator matrix kernel with three poles and a quadratic numerator: every live
  element is found, one shared denominator reproduces the whole matrix, the recovered degree matches
  the pole count, and a degree one short does not), `--jfraction` (the class correction: the rotation,
  the guarded Hankel, `beta > 0`, and the synthetic three-atom Gauss rule) and `--bary-prefix NAME`
  (the written `corrmat_bary.npz`: existence, `C(0) = I`, both HEOM errors; local, since it needs
  `output/data`).
- `check_anharm.py` — the anharmonic weight family's regressions: `--wick` (the Gaussian identity the
  manuscript used to call Wick's theorem, evaluated with the engine that produces the averages: the
  exact decomposition is `q^3 = 3<q^2>q + :q^3:`, the closure keeps `9s^3` of `<q^6> = 15s^3`, and
  it is exact only for a linear partner — which is why the fourth moment alone cannot expose it),
  `--lb` (the action is the derivation `i[H_eff,.]` of the quadratic closure and must carry the
  weight family: the coordinate branch preserves it, the quantum anharmonic branch raises it, the
  classical branch keeps it, and the Leibniz rule holds on a two-mode product) and `--moments NAME`
  (replays the pre-2026-12-08 action in memory and asserts `Omega_1`-`Omega_4` are untouched while
  `Omega_5` on move, that the classical case is untouched at every order, that every kernel the
  hierarchy asks for is inside its infrared bound `fa+fb < n+1`, and that `Omega_1`-`Omega_4` still
  match the stored archive).
- `check_y.py` — the **exact quartic bath** engine's regressions (`library/moment/yterm`):
  `--algebra` (`iL_0`/`iL_1` of one `Y` against the explicit Fock commutator, every monomial with
  `a+b <= 6`), `--merge` (the normal ordering against the explicit matrix product), `--table` (the
  single-oscillator equilibrium table at `a = 0` against the analytic hafnian, and its Fock
  convergence), `--kernels` (the `J`-integrated kernels at `a = 0` against the analytic
  `eta`/`theta`, and the rule's convergence in nodes and band), `--moment` (the single-oscillator
  moment sequence against a *windowed* energy-basis reference, four `(w, beta, a)` points),
  `--canonical` (the sorted expansion against the explicit operators in the interior of a
  truncated space, one and two modes), `--matching` (the grouped matching sum against explicit
  enumeration), `--discrete` (the whole engine at `a > 0` against an exact two-mode quartic bath,
  all mode assignments), `--scale` (one config at two `scale` values: `Omega_n / s^n` must
  agree), `--count` (the coupling-count table, the reachable `Y`-term count and the
  canonical string growth) and `--archive NAME` (end to end: the engine at `a = 0` against the
  stored `qhm` moments of a config, both projections; local, since it needs `output/data`).
  Measured: 29/29 checks, `1e-13`-`1e-16` where the algebra or a kernel is compared, `2.8e-14`/`6.9e-14`
  on the archive gate and `3.4e-6`/`1.8e-6` on the discrete `a > 0` gate (the truncated reference's
  own error: `7.9e-5` at 12 levels, `3.4e-6` at 16).
- `mkct.py` — MKCT driver: for each prefix it runs the **matrix** path (populations, coherence,
  auto-/cross-correlation) when the matrix moments (`moments.<method>.mat.npz`, case-keyed) exist,
  otherwise the **scalar** path (autocorrelation only) when only the scalar moments
  (`moments.<method>.scl.npz`) exist; `-method {block_sp,symbolic,y,bary}` selects the engine
  (default `block_sp`), and the mode is resolved per prefix by `resolve_mode`.  `-method bary` keeps
  the default engine's moments (`-moments` chooses between `block_sp`, `symbolic` and `y`) and replaces
  the Pade kernel by the shared barycentric fraction, writing `corrmat_bary.npz`; `bary.py` is its
  front end.  Both paths solve
  via the unified `mkct_pade/mkct_solver.py`.  Only the correlation matrix is written, as
  `corrmat_pade.npz` (one `(t, C)` pair per case under the case name, the time axis as
  `t_<case>`, `C` the `(nt, 4, 4)` basis matrix with `branch = component =
  ("00", "01", "10", "11")` for its two axes), via `fsutils.save_group`.  The scalar path
  writes its single autocorrelation in `corr_pade.npz`.  The populations, coherences and
  auto-/cross-correlations are contractions of `C` and are rebuilt on the fly by the
  plotting and comparison scripts from `library/corrmat.py`.
- `pade_scan.py` — Padé-order scan driver (QHM vs HEOM): owns the `RUNLIST`, the solver
  settings and the output paths, and calls `mre.py::run` to score
  every admissible order and write `output/pade_scan.{md,json}`.
- `pade_orders.py` — computes the Padé-convergence curves selected by the scan
  (or `-picks m n ...`) for QHM and saves `output/data/<prefix>/corrmat_pade_orders.npz`
  (`<case>:m<m>n<n>` pairs, grouped schema), the data archive `talks/plot/FIG2@pade_conv.py`
  plots without solving.  `-prefix` restricts the
  scan to some configs (names or paths); because the JSON is replaced, the other configs'
  rows are dropped rather than mixed with a different convention's data.
- Surface-hopping reference: implemented and documented in the companion `sh4oqs`
  repository; `FIG3@reference.py` reads the reference scenario's FSSH matrix from that
  checkout (`-sh`, default `../../sh4oqs/source/output/data`, or `SH_REF_DATA`).  No SH
  data are linked into this repository (the SH figures are drawn in `sh4oqs`).
- The surface-hopping accuracy is reported as a table, not a figure: the runner
  `../sh4oqs/source/sh_error.py` writes `output/sh_error.json` / `.md` with the relative
  Frobenius error (`||C - C'||_F / ||C'||_F`, %, over `[0, tf]`) of every method against
  HEOM, per demo.  The per-method figures (`target-pade@`, `fssh@`, `mash@`, `dmrg@`) are drawn
  from the same metric's inputs in each method's own repository.
**Reference solver (`source/reference.py`).**  Linear coupling is compared against
qutip's `HEOMSolver`; polynomial (quadratic) coupling against the extended DEOM
(`source/library/extended_deom.py`), i.e. the extended dissipaton equation of motion of
Xu *et al.*, JCP 148, 114103 (2018), and Chen *et al.*, JCP 158, 074102 (2023).  It is
*not* the "extended nonlinear HEOM": the HEOM-side method of that paper is the
core-system hierarchy (BSM-HQME), which is not implemented here.  The hierarchy is built
in the dissipaton (square-root ladder) normalisation `Y_n = rho_n / sqrt(prod_k n_k! eta_k^n_k)`
so that a single absolute threshold `ferr` can prune negligible DDOs.  The threshold is **off
by default** (`reference.py` passes no `ferr`, so the solver's `None` applies) because on the
reference scenario it prunes nothing at any accuracy-preserving value: at `G-linear_quad` with
`max_depth = 6`, `ferr = 1e-8` keeps all 18564 states and reproduces the unfiltered curve
exactly, while `ferr = 1e-6` keeps 16542 and moves `P_0` by 6.9e-5.  The boundary DDOs of this
bath carry physical magnitude above `1e-8`, so the hierarchy is already tight and a per-chunk
rebuild only adds time; to shrink it, lower `max_depth`, not `ferr`.  The generator is
assembled from compressed edge lists (no `kron` block temporaries), and
`ExtendedDEOMSolver.run` marches adaptively in chunks of output points.  For `a2 = 0` the
hierarchy reduces to the standard linear HEOM.  `build_ohmic_bath` keeps qutip's
conjugate-closed exponents but **refits the amplitudes** (complex least squares) to the
full correlation function: qutip's `separate=False` coefficients reproduce only the real
part of `C(t)`, which would drop the dissipative part of the kernel.  The refit recovers
the full complex `C(t)` (max error ~2e-3 for both the reference and the quadratic bath)
and leaves no zero-amplitude dissipatons.  Its accuracy gates are listed under Validation.

`reference.py` writes only the basis correlation matrix of the harmonic (`qhm`) case —
`output/data/<prefix>/corrmat_heom.npz`, one `(t, C)` pair under `qhm` with `C(0) = I` — by
propagating the four basis units `phi_k^dagger` and measuring the four `phi_j` (the engine
follows the coupling: HEOM, or the extended DEOM when `quadratic`); `-prefix NAME` restricts it
to one config.  The five reported observables are contractions of that matrix
(`library/corrmat.py`), so they are no longer written separately.  The one reference serves all
four bath models, exactly as the shared reference data always did.

**Canonical shared pieces.**  `source/reference.py`, `source/config/`, and
`source/library/{qutils,fsutils,paths,extended_deom,mre,corrmat}.py` are versioned **here**.
The public `dmrg4oqs` and `sh4oqs` repositories keep **synced copies** of those compute pieces
(they need a public clone and CI without a token), so after changing any of them run
`bash tools/sync_from_mkct.sh` in each and commit.  Plotting scripts and plotting-only modules
live only in `talks` (which syncs the compute pieces and solvers it reads).  The HEOM/MPS method
documentation lives in `dmrg4oqs`; the `corrmat_heom.npz` reference data are linked into
`source/output/data/<prefix>/` by `source/tools/link_heom.sh`, and
`source/tools/session_check.sh` is the repository's declared session check (see *Validation*).

Library in `./source/library`:

- `moment/` — the moment engines, with the modules all share at the top (`bath_mode.py`,
  `bath_polynomial.py`, `memory.py`, `params.py` — the config to rescaled-model pipeline and
  the one owner of the `scale` rule) and one sub-package per engine:
  - `symbolic/` — the symbolic hierarchy (Liouvillian, bath modes, generating function):
    `poly_moments.py`, `apply_iLv.py`, `sb_general_term.py`, `expval_bath_poly.py`, `writer.py`.
  - `block_sp/` — the block-sparse Liouvillian: the truncated bath-string basis
    (`bath_basis.py`, BFS to `K_max`), one structured iLv application with `I`/`Hs`/`V` operator
    labels (`apply_iLv_blocks.py`), the CSR assembly (`block_L.py`), the unified scalar/matrix
    moment iteration (`block_moments.py`), and the fast Wick/hafnian expectation
    (`expval_bath_poly.py`).  The classical bath uses the Poisson `iLSB` branch and the
    classical variance; the quantum anharmonic term uses the family-1 `coth` weight.
  - `yterm/` — the **exact quartic bath** (the quantum anharmonic case), the closure's replacement:
    `algebra.py` (the `Y_m^{a,b}` action of `iL_0`/`iL_1`, the `[x, .]` collapse, the normal
    ordering `merge` and the factor `commutator`), `order.py` (canonical sorted strings),
    `table.py` (the single-oscillator equilibrium tables and the `J`-integrated kernels),
    `string.py` (bath strings, their Liouvillian action and the continuum pairing rule) and
    `moments.py` (`y_moments`, the driver's entry point).  Why it exists, what it measures and
    why `sum_k c_k f(w_k)` never appears are in `REJECTED.md` section 22; the conventions are
    under *The exact quartic bath* below.
- `mkct_rational/` — the rational reconstruction: the **moment algebra**, the **march engine**
  and the **shared barycentric denominator** that survived.  `algebra.py` holds three primitives and
  nothing else -- `kernel_series` (the Taylor vector `c_n = K_1^(n)(0)/n!`, every coefficient divided
  by its factorial), `pade_denominator` and `pade_numerator` (the elementwise Pade family that is the
  sample source).  `engine.py` holds `KernelConvolution`, the engine `MKCT_solver` delegates to
  (`conv_domain = 'time'` only): it samples a kernel object on the convolution's own axis and runs
  the same `MoriGQMESolver`, and it builds no rational function of its own.  `baryfit.py` is the
  surviving construction -- the same shared-`q` object built by vector AAA in barycentric form, one
  weight vector for all live elements, support points chosen by the stacked Loewner residual.  One
  knob, no Pade order pair, no polish; measured 0.953 / 0.763 / 0.368 % on the three scenarios.
  `recurrence.py` holds the Jacobi coefficients of a moment sequence -- the Stieltjes recurrence,
  its growth rescaling and the `precise` (mpmath) path -- because this package is their only
  consumer.  `jfraction.py` keeps only the **class correction**: `frequency_moments` (the rotation
  `nu_n = (-i)^n Omega_n`, which makes the sequence real), `hankel_eigenvalues` (which **refuses** a
  non-Hermitian Hankel: the unrotated one is complex symmetric, so `eigvalsh` on it is invalid),
  `usable_levels`, `coefficients` and `gauss_rule` (whose real nodes say the poles sit on
  `s = i*node`).  The continued fraction as a solver, the fitted shared denominator and the
  `diagnose.py` archive tables were all retired at the user's call; their numbers, mechanisms and
  defects are in `REJECTED.md`, sections 1 and 9.
- `mkct_pade/` — MKCT solver: one `MKCT_solver` (`mkct_solver.py`) with a pluggable convolution engine
  (`convolution.py`: `GQMEConvolution` for matrix moments, `ScalarConvolution` for scalar), the shared moment
  algebra (`core.py`), the matrix GQME engine (`matrix_gqme.py`), the legacy scalar functions
  (`scalar_gqme.py`).  The elementwise Padé system is built in `core.py::_pade_system`/`_pade_poly`
  because `scipy.interpolate.pade` is deprecated (removed in 1.20), and the numbers are unchanged.
  There is no solver-side fallback: an element whose Padé system is singular raises, because that pair
  is not admissible for that configuration — the scan records it as `E = inf`, and the production pair
  is the config's own scanned one.  The scalar path uses the same builder, and the mpmath branch's
  `mp.mp.dps` typo is `mp.dps`.
- `qutils.py` — shared quantum primitives used by every sub-library: operators/states (`Pauli`, `basis`,
  `qubit`, `ladder_ops`) and `comm`, the projection-shape detector (`detect_projection`), the spin-boson
  model (`spin_boson`) and the coupling-coefficient
  parser (`parse_coeffs`), the Ohmic spectral density with
  Gauss-Legendre modes (`ohmic_J`, `discretize`, `ohmic_modes`,
  `reorganization_energy`, `quartic_coefficient`), thermal statistics (`thermal_variances`,
  `thermal_weights`, `sample_bath`,
  `eta0`), and `get_expval_ABrho0`/`do_fft`.  The sub-libraries import these directly (adding
  `source/library` to `sys.path`), so the operators/states and the bath construction live in one place;
  high-level composition (the observable sets `A`/`Brho0`, the bath-tilt coefficients, the adiabatic-model
  helpers) stays explicit in the drivers and the surface-hopping modules of `sh4oqs`.
  `get_expval_ABrho0` pairs `Tr[A phi^dagger]` with `phi[m, n]`, i.e.
  `einsum("mn,kmn->k", A, basis_list.conj())`; a flipped index order conjugates non-real
  operators and shifts **only** the coherence phases (populations are unaffected), which the
  tDMRG regression suite catches (`dmrg4oqs/source/library/dmrg/validation.py`).
  `ohmic_J` has a single numpy definition: the moment kernels hand it to `mp.quad`, which
  accepts its `np.float64` result, so an mpmath twin would be a second implementation of the
  same formula for a difference at the 1e-16 level, and is not reintroduced.  The qutip
  coupling map `alpha = pi*lambd/wC` likewise stays written out at its call sites
  (`reference.py`).
- `mre.py` — shared relative error against HEOM (the relative Frobenius metric of the
  Padé-order scan, and now of the `dmrg4oqs`/`sh4oqs` comparisons) and the scan/report core;
  the driver is `source/pade_scan.py`.
- `corrmat.py` — the canonical basis (`BASIS`, `basis_list`), the method list (`METHODS`, which
  includes `bary`, so `available_methods` and therefore `FIG0`/`FIG4` see `corrmat_bary.npz`) and the
  operator tables `A`/`Brho0` of the reported observables, with `observables(C)` contracting a
  `(nt, 4, 4)` correlation matrix into `pop`/`cohe±`/`corr`/`xorr`.  `load_corrmat` reads one
  method's archives (grouped first, per-case fallback) and `available_methods` applies the same
  naming rules as a cheap existence scan, so `FIG0`/`FIG4` draw exactly the methods a data
  directory holds.  Every consumer rebuilds the curves from the stored `corrmat_*.npz` with it.
- `fsutils.py`, `paths.py` — shared filesystem/IO and the runtime
  resolver (`paths.resource_dir` picks `./config` or the frozen bundle's copy,
  `paths.install_cache_env` keeps the matplotlib/numba caches writable, `paths.n_cpus` honours
  a Slurm allocation, `paths.cpu_model` names the chip and its usable cores for a benchmark's
  `timing_host`, `paths.version_string` backs `-version`).  The chip is the `/proc/cpuinfo`
  *SKU*, which carries its own count (`AMD EPYC 7502 32-Core Processor`) while the recorded
  number is the allocation (`8 cores`), so `FIG1@cpu_time.py` strips the SKU's count before
  display and a 32-core node running an 8-core job cannot read as a contradiction.  `fsutils` holds the config
  loader (`load_config`, which merges a config's relative `"*x"`/`"/x"`/`"+x"`/`"-x"` overrides onto
  its `base:`), `ensure_dir` (every writer creates its output directory), the writers and loaders
  (`save_time`/`load_npz` for one `(t, y, identifier)` series, `save_group`/`load_group` for
  per-case series with their own time axes, `save_moments`/`load_moments` for the moments,
  `load_timing`), the canonical `moments_filename`, and the text formatter `tab_str`.  the `talks` plotting library
  holds the grid plotters (`GridPlt`) and `parse_xlims`; its error-matrix helpers are
  `GridPlt.log_range` (the log-colour limits, `ERROR_DECADES` decades wide, saturating the
  divergent tail), `GridPlt.matrix_panel` (one `m`/`n` error matrix drawn into an axes), and the
  private `_error_matrix` that turns scan rows into the displayed values — used by
  `FIG2@pade_conv.py`.  `GridPlt.panel_bar_height` sizes a side matrix's colour bar from its data
  aspect (`BAR_IN_MIN`…`BAR_IN_MAX`, thickest at 1:1), and
  `GridPlt._pin_ylabel` pins a side label 10.3 pt from its spine, while
  `GridPlt._pin_xlabel` does the same below the tick labels; `_pin_xlabel(..., inline = True)`
  instead centres the label **in** the tick row (the x counterpart of the y-label, used by
  `FIG2@pade_conv.py` for the `m` of the error matrix), so it costs no extra height.  The key bar
  (`_legend_bar`) keeps its legend border but no fill, so a slide background reads through.

## Conventions and pitfalls

- **Convention migration (2026-11-28).**  The code now builds the manuscript's Hamiltonian,
  `H_sys = (epsilon/2) sigma_z + Delta sigma_x` with `V = sigma_z/2`, and `A-base_line` runs at
  `epsilon = 2`, `Delta = 1`, `lambd = 0.5` (the reorganization energy of this coupling).  Its
  moments, HEOM reference, Padé scan, barycentric ladders and figures are regenerated; the numbers
  quoted for it below are the new measurements.  The manuscript and its figures live in the
  companion `talks` repository.  `A-base_line_tf6` data still carry the doubled convention and
  its quoted numbers are the pre-migration ones until that scenario is regenerated.  Numbers in
  this guide that trace back to the old `E-fast_bath` run (the 0.763 / 0.727
  / 44.6 / 19.4 entries of the cross-method comparisons) are pre-migration measurements of what is
  now `C-fast_bath` and have not been re-taken.
- **Every config's Padé pair is its own scan's best, verified at `dt = 1e-3`.**  Inheriting the
  base pair is wrong: `D-slow_bath` at the inherited `(6,11)` gives 7.75 %, `E-lowT` at `(4,9)`
  gives 5.02 % (and is ill-conditioned enough to raise on the CI's LAPACK), and the scan's own
  `dt = 1e-2` ranking is not the `1e-3` ranking.  The current production archives (regenerated
  2026-12-23 after the clean reset, reproduces the 2026-12-19/20 values at the parameter-only
  scale rule, `dt = 1e-3`, each config's own window and pairs) give

  | config | pair | N | L | window | Padé | bary |
  |---|---|---:|---:|---:|---:|---:|
  | A-base_line | 4/10 | 24 | 14 | [0, 32] | 1.749 % | 1.045 % |
  | B-no_bias | 3/7 | 24 | 14 | [0, 32] | 2.435 % | 0.577 % |
  | C-fast_bath | 9/14 | 25 (16 bary) | 9 | [0, 48] | 0.952 % | 0.810 % |
  | D-slow_bath | 8/13 | 23 | 13 | [0, 32] | 0.849 % | 1.032 % |
  | E-lowT | 6/14 | 25 | 14 | [0, 48] | 1.056 % | 0.919 % |
  | F-highT | 7/13 | 25 | 15 | [0, 16] | 0.432 % | 0.360 % |
  | G-linear_quad | 5/11 | 21 | 11 | cut to 36 | 0.944 % | 1.074 % |

  The 2026-12-22 selection chose, per scenario, the most accurate pair and degree verified
  at `dt = 1e-3` with at most 25 moments; an exhaustive `dt = 1e-3` screening of every admissible
  pair under each archive's `Nmax_Omega` (1317 pairs total; the temporary JSON was removed in
  the clean 2026-12-23 data reset) confirmed the selected pair is rank 1 for every
  scenario (B was updated `8/13 -> 3/7`, G `5/10 -> 5/11`).  All moments, Padé/bary matrices
  and scans were then regenerated from scratch on the cluster (2026-12-23) with the fixed
  timing binary and reproduce the same production errors.  `Nmax_Omega` is the archive length needed by the
  larger method, `Bary_nmax` the bary-centric depth when it differs, and all configs carry
  their `Bary_degree` explicitly because the child YAMLs inherit `A-base_line`.  `A`, `B`
  and `D` dropped from 25 to 24/24/23 moments; `G` rose from 17 to 21; `C`, `E` and `F` keep
  the 25-moment archive while their Padé/bary settings changed.  `C(0) = I` exactly in every
  archive.  `G-linear_quad`'s bary needs the pinned `Bary_degree: 11` (the default degree
  `N - 11 = 10` at N = 21 measures 16.754 %, not the minimum 1.082 % at L = 11).  The earlier 2026-12-02
  table measured different windows and pre-regeneration pairs; the old pairs were
  `A 10/13`, `B 7/16`, `C 9/14`, `D 9/14`, `E 8/15`, `F 10/13`, `G 5/10`.  `A-base_line`'s
  convergence-page scan was regenerated 2026-12-23 on the N = 24 archive (`dt = 1e-2`, `[0, 32]`,
  169 feasible pairs, best `[7/15]` at 1.108 %; displayed `[5/7]` 10.696 %, `[5/12]` 3.438 %,
  `[7/15]` 1.108 %); the page and the manuscript's `fig:pade` paragraph carry this scan, while
  production uses `[4/10]` (the `dt = 1e-3` best).
- **The classical-channel Padé singularity was a scale artefact (resolved 2026-12-19).**  At the
  old absolute scale (`A 0.25`, `E 0.4`, …) the stored order-25 moments reached `1e23` (`A`, `qhm`;
  `1e34` for `qah`) and `1e39` (`E`), and the elementwise Padé of `chm` raised `LinAlgError` for
  `A` (10/13), `C`/`D` (9/14), and `B` (7/16) also `cah`.  With the parameter-only scale rule (see the
  `scale` bullet: `scale = 0.04 / wC`, independent of the Padé pair), every case's Padé builds on
  every admissible `(m, n)` pair on every config and `corrmat_pade.npz` exists for all seven; the scipy
  `LinAlgWarning` (rcond ~1e-40) is the inherent conditioning of the monomial Padé solve, not a
  failure, and the kernel is invariant under rescaling (`check_scale.py`).  The `pade_scan.py` still
  scores **QHM only**, so its rows are not a four-case certificate; all seven production
  `corrmat_pade.npz` files were generated through the four physical cases plus the starred ones.
  The talk still draws the **bary family for every scenario** (`target-bary@A…G`,
  `corrmat-bary@A`); its regeneration is a separate step in `talks`.
- **The engines agree on the matrix moments, and that is what the figures use.**  block_sp versus
  symbolic, per order and case: worst relative difference 1.2e-07 on `A`, 6.0e-07 on `C`,
  1.5e-08 on `D`, 2.3e-07 on `E`, 7.8e-08 on `F`, 5.9e-10 on `G`.  `B-no_bias` differs in the
  **scalar** channel of `qhm` at odd orders by factors 0.06-57, while those orders sit 5-11 decades
  below their even neighbours and the matrix channel agrees to 7.3e-07; the scalar-curve comparison
  is the only thing affected and nothing plotted uses it.
- **A full node per config is the useful maximum.**  `moments.py` parallelizes with joblib inside
  one node (`-nproc` processes x `-njobs` inner workers), so a second node idles.  Measured on
  `douwj` at 64 cores (`-nproc 4 -njobs 16`): 9 m 36 s - 9 m 59 s per linear config (50 m at
  8 cores, a ~5x gain) and 2 h 31 m for `G-linear_quad` (`K_max = 75`); seven jobs at once ask for
  448 of the 640 free cores and cost nothing.
- **The moment budget is per scenario, chosen at `N <= 25` (updated 2026-12-22).**  Each
  shipped config sets its own `Nmax_Omega` (A 24, B 24, C 25, D 23, E 25, F 25, G 21), its
  best `Pade_m`/`Pade_n` verified at `dt = 1e-3` under the budget, and its `Bary_degree`;
  `C-fast_bath` carries `Bary_nmax: 16` because its 25-moment archive is needed by Padé while
  bary saturates at 16.  The production QHM errors are in the table above.  The older statement
  that every pair must land on 25 is superseded: with the old all-25 archive, the other
  scenarios' best under-25 choices are A 24/14, B 24/14, D 23/13, and the deeper-moment runs
  (N = 42/46) showed saturation rather than improvement.
  **The degree rule does not extrapolate (measured 2026-12-01).**  At `N = 36` (current
  convention, `-nmax 36`; the first 25 moments reproduce the production archive exactly)
  the `A-base_line`/`qhm` ladder is `5.478 % (L = 18)`, `1.0966 % (L = 20)`, `2.664 % (22)`,
  `6.111 % (24)`, and the inherited rule `L = N - 11 = 25` gives **7.186 %**.  So the budget
  buys little -- `1.3567 %` at `N = 25`/`L = 14` against `1.0966 %` at `N = 36`/`L = 20`, a
  19 % relative gain -- and an extended run needs its own degree scan.
  **All seven scenarios, measured 2026-12-22 (block_sp, `-case qhm`, QHM vs HEOM,
  `dt = 1e-2`, best degree of a ladder around `L = 0.55 N`).**  The first 25 moments of
  every new archive reproduce the production archive exactly (`max rel diff 0.0`).
  N = 42 (N = 46 for A/C) does not lower the plateau anywhere: A 1.075 -> 1.115 -> 1.156 %,
  B 0.612 -> 0.699 %, C 1.231 -> 0.884 -> 0.976 %, D 1.142 -> 1.071 %,
  E 0.919 -> 1.115 %, F 0.379 -> 0.618 % (N = 25 / 42 / 46; the common minimum degree at
  N = 42 is `L = 22-23` for every scenario, not a parameter-dependent one).  `G-linear_quad`
  at N = 21 reaches 1.082 % and N = 29 gives 1.444 %, so it too saturates near N = 21.
  The residual is not the reference or double precision: a tightened linear HEOM bath
  (`Nr = 6`, `separate = False`, fit tlist 0-400, 12 exponents, bath-fit max relative error
  `3.3e-4` A / `2.5e-3` C) moves the stored reference by only 0.158 / 0.338 % Frobenius
  (0.096 / 0.241 % population), and 50-digit mpmath Pade samples agree with the double
  samples to `2.2e-15`; perturbing the moments at `1e-15` leaves the kernel coefficients at
  `1e-15`.  Conclusion: the ~0.4-1.5 % floor is the moment-to-kernel rational reconstruction,
  already saturated at `N = 25` (the robust universal minimum is about 24-25; lower N helps
  only by noisy luck), and no parameter-sensitive moment-count rule exists in these data.
  The new archives are gitignored under `source/output/data/<prefix>_n{21,42,46}/`.

- **The classical coherence plateaus; it does not decay.**  `CHM`/`CAH` relax their populations but
  keep a finite imaginary coherence: `|Im cohe+| = 0.13` over the last two time units of `B-no_bias`
  (where `|Im pop| = 2e-3`), and `0.13` for `A-base_line`, whose populations plateau too at `0.15`;
  `QHM`/`QAH` stay at `<= 7e-3`.  Do not score the classical long-time imaginary part against HEOM,
  and do not read the plateau as a solver artefact: the two engines agree to `~1e-11` there and the
  classical Liouvillian annihilates `rho_eq`.  The physics is in the skill (*Classical coherence*).
- **No `mpmath` value in a stored array.**  `moments.py` keeps
  `anharmon = float(params["anharmon"] * mp.sqrt(7/6))`; dropping that `float` makes `Omega_n`
  `dtype=object`, and the failure surfaces later as `_UFuncOutputCastingError` (NumPy 2) or a
  format-string `TypeError`.  `FIG5@stability.py` asserts that every stored moment array
  is `float64`/`complex128` when it collects the archives, so the leak fails there instead.
- **One grid per pair of axes.**  `mkct_pade/convolution.py` derives the output time axis from the
  convolution's own array (`t = t_mem * solver.rescale`); a second `np.arange(0, tf + dt, dt)` in
  un-rescaled units can differ by one sample and then fails only at plot time (the historical
  `(240001,)` vs `(240002,)`).
- **The Padé Taylor vector's last coefficient is not normalised.**  `deriv_Kn_recursive` divides
  entries `0..m-1` by their factorial and leaves entry `m` as `K^(m)(0)`, which `scipy.pade` then
  reads as a coefficient `m!` too large (measured: `c_6 = 2.29e8` against `c_6/6! = 3.17e5`).  It is
  load-bearing for the published order scan, so it is left alone.  **Measured 2026-12-19 (270-row
  scale probe, seven configs, as-is against factorial-corrected):** the two constructions are both
  invariant under changing `scale` (the error is flat in `s` to printed precision), and the corrected
  vector reproduces the as-is one at one higher each side, `fixed(m, n) == as-is(m+1, n+1)`
  (`A: 1.714 %`, `B: 2.677 %`, `C: 0.965 %`, `D: 1.018 %`, `E: 1.593 %`, `F: 0.680 %`,
  `G: 1.207 %`, every pair in the probe).  Fixing it is therefore not needed to make Padé work — the
  scale rule alone removes the classical singularity on every config and case — and would only
  relabel every pair and require a regenerated scan, so it stays as-is.  New code that builds its
  own Taylor series divides by the factorial.
- **`conv_domain = 'frequency'` is unusable for matrix moments.**  `GQMEConvolution` defaults to
  it, but on the reference scenario it returns a correlation matrix about `1e9` times too large
  where `'time'` gives `2.071 %`, and every driver passes `'time'` explicitly (`mkct.py`
  `MATRIX_SOLVE`, `pade_scan.py` `SOLVE`, `FIG2@pade_conv.py`).  The scalar engine's frequency
  route is a different implementation and is fine.  Do not rely on the default.
- **Error-metric window.**  `pade_scan.py` and the `dmrg4oqs`/`sh4oqs` comparisons
  score only `[0, tf]` with
  `tf = parse_xlims(xlims_calc, reorder = True)[0][1]` --- the displayed maximum time (for a cut config the
  later window's right edge, so the unplotted gap is included).  MKCT is truncated with `tfout = tf`
  and the HEOM reference is interpolated onto the same grid, so numerator *and* denominator live on
  `[0, tf]`.  The reference `corrmat_heom.npz` normally already ends at the config window; a
  longer archive (e.g. produced with a legacy window) is clipped, and every metric module warns
  when that happens.  Each JSON row records its window as `tf`, and the markdown summary carries a
  `tf` column.  The surface-hopping and tDMRG matrices cover the current windows.
- **The error is a global norm ratio, not a per-element average.**  An element-wise relative
  error (`sum_ij ||dC_ij|| / ||C'_ij||`, the retired `E/32` variant) diverges whenever a matrix
  element decays to zero, and it gives a near-empty element the same weight as the largest one;
  on the reference scenario four small elements (norm `~5e-2`, about `5e-4` of the largest)
  carried about 88 % of the score, which inflated the config-order error from 0.6 % (Frobenius)
  to 15 %.  `||C - C'||_F / ||C'||_F` weights each element by its magnitude and measures the
  matrix as a whole; do not "sharpen" it back into a per-element average.
- **mpmath 1.4 does not pickle.**  From 1.4, `mpmath` is a module subclass instance
  (`_MPMathModule`), and `cloudpickle` refuses it: both engines' inner `joblib.Parallel`
  pickles a closure that captured `mp`, so every worker dies with
  `TypeError: cannot pickle '_MPMathModule' object` even though the same code runs serially.
  `requirements.txt` is unpinned, so a fresh environment picks 1.4.x; pin `mpmath=1.3.0` in
  an environment that runs the parallel engines (measured 2026-11-12: 1.4.1 fails, 1.3.0 runs).
- **Stale data symlinks after a workspace rename.**  `output/data/<prefix>/corrmat_heom.npz`
  is a symlink into `dmrg4oqs`; renaming a checkout leaves it dangling and `load_npz` raises
  `FileNotFoundError`.  Re-run `source/tools/link_heom.sh` to relink.
- **Configs** (`./source/config`): a config may set `base:` and override parameters with relative factors
  (`"*x"`, `"/x"`, `"+x"`, `"-x"`). `load_config` merges them relative to the base.  `Nmax_Omega`
  is the archived moment count (all shipped configs set it; A 24, B 24, C 25, D 23, E 25,
  F 25, G 21); without it the order follows `Pade_m + Pade_n + 2`.  `scale` is a numerical device and the rule is **parameter-only**:
  `scale = 0.04 / wC` (`0.01` at the `wC = 4` base line), independent of `Pade_m`, `Pade_n`
  and the moment count.  The YAMLs carry that calibration relatively: `A-base_line` sets
  `0.01`, `C-fast_bath` carries `"/2"`, `D-slow_bath` `"*2"`, and `B`, `E`, `F`, `G` inherit the
  base (temperature no longer drags the unit).  All shipped configs carry
  `Bary_degree` (`A 14`, `B 14`, `C 9`, `D 13`, `E 14`, `F 15`, `G 11`); `-degree` on
  `bary.py` still overrides it.  The optional `Bary_nmax` caps the moments bary consumes
  inside a longer archive (`C-fast_bath`: 16); the CLI `-nmax` overrides it.
- **`A-base_line_tf6`** is an out-of-band config, absent from every `RUNLIST`: it inherits
  `A-base_line` and cuts `xlims_calc` to `[[0, 6], 2]` for the converged MPS/tDMRG comparison.  The file
  records the reason: with that comparison's discrete bath (`wmax_factor = 6`, `w_max = 24`,
  `N = 32`) the recurrence sits at ~8.4, so `t <= 6` is safe.  Select it with `-prefix
  A-base_line_tf6`.
- **`xlims_calc`** (the window block in each config): 2 entries `[[0, T], n]` give a single-window figure with
  `n` tick pieces; 4 entries `[[t0,t1], n0, [t2,t3], n1]` give a cut (two-window) figure. After reorder,
  `xlims_calc[0][1]` is the calculation/output time `tfout` used by `mkct.py`, so
  **enlarging** a window requires re-running those drivers, whereas **shrinking** it only requires
  re-running `FIG4@robustness.py`.
- **`xlims_plot`** (optional, display only): two groups that re-assign the plotting windows per page
  family, e.g. `- [[0, 32], 4]` for the population and `- [[0, 24], 4]` for the correlation and
  coherence pages. Without it both families share `xlims_calc`. A plotting window that reaches past `xlims_calc[0][1]` warns (that part of the panel
  is blank, and the calculation range does not move); a cut `xlims_calc` rejects `xlims_plot`,
  because a cut page already assigns two windows of its own. `A-base_line` is the one config that
  sets the split (population `[0, 32]`, correlation and coherence `[0, 24]`, over an unchanged
  `xlims_calc` of `[0, 36]`); every config that inherits it — `A-base_line_tf6` and `B`–`G` —
  carries `xlims_plot: null`, so their figures keep their own window and, for `G-linear_quad`'s cut,
  do not hit that rejection. The combined page then sizes its three
  columns as `[pop span, corr span, corr span]`, so one time scale runs across the page instead of
  the former fixed `1:1:1`.
- **`mkct.py` time settings.** `DT = 1e-3` and `TF = 20` are shared by both paths; the solver runs to
  `tf = TF * xlims_calc[0][1]` so the frequency-domain result settles, and the output is truncated to
  `[0, xlims_calc[0][1]]`. `load_and_solve(params, prefix, name, projection, tf, tfout, dt)` passes both ends to
  `solve_pade`, whose engine truncates the result to `t <= tfout` (the GQME engine's time-domain march stops
  at `tfout`; the scalar engine runs the convolution to `tf` and cuts the output).
- **`scale` is a numerical device only.** Physical parameters are the raw YAML values and the reported
  time axis is physical; the solver internally rescales by `scale`. With `scale = s`, the stored moments
  (`Omega[k]`, array index `k = 0 .. N-1`) and kernels carry `Omega[k] ~ s^(k+1)` (equivalently
  `Omega_n^s = s^n Omega_n` for moment order `n >= 1`) and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the
  solver recovers physical values via `Omega/s` and `Kt/s^2`. Do not treat `scale` as a physical
  parameter.  Its value is **parameter-only**, `scale = 0.04 / wC` (`0.01` at the base line),
  so changing `Pade_m`/`Pade_n` or consuming fewer moments reuses the same archived moments and
  the same unit; the YAML factors track `wC` (`A` base `.01`, `C` `"/2"`, `D` `"*2"`,
  `B`/`E`/`F`/`G` inherit).  At this fixed unit the stored order-25 moment growth is
  `0.79`-`0.98` (`A .92`, `B .79`, `C .87`, `D .98`, `E .92`, `F .92`; `G .51` at N=17) and
  **every admissible `(m, n)` pair with `m, n >= 3` builds for all four cases** (measured:
  0 singular pairs over that ladder, 420 per A-F and 168 for G; the four extreme `m=2`,
  `m+n >= 21` `qah` pairs on B/D can be singular on the re-regenerated archives, gated by
  `check_scale.py`).  The old `s = 0.25`
  fixed only `s*wC = 1` and left `A` at `1e23` and `E` at `1e39`, where the classical-channel
  Padé went exactly singular.  If a future higher order ever needs preconditioning, that belongs
  inside the Padé solve, never in the archived `scale`.
- **Cayley moments: rejected.**  A third engine (moments of `U_gamma`, built from the Padé
  resolvent or by one shifted solve per order) and three descendants -- the thermally dressed
  hierarchy, the Hilbert-Schmidt metric, the star-to-chain MPS -- were implemented, measured and
  abandoned.  `REJECTED.md` sections 10-12 carry the mechanisms and the numbers; the code is in
  history at commit `82df281`.  Do not reintroduce them: the failure is the oblique truncation
  (poles at `Re lambda > 0`) and the degree wall, not the algebra.
- **Four cases**: `QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM` (classical harmonic),
  `CAH` (classical anharmonic). `anharmon` is the quartic (Morse-truncation) coefficient `a'`, with the
  physical coefficient `a = anharmon * sqrt(7/6)`.
- **Coding style**: see the global `repo-rules` skill.
- **Block-sparse moments** (`moment/block_sp/`, `moments.py -method block_sp`): an independent engine that builds the
  Liouvillian in the truncated bath-string basis and iterates it.  The projection is inferred by
  `detect_projection` (a single `(d,d)` operator vs an `(N,d,d)` list).  The bath strings are
  truncated at `K_max` (default `deg*Nmax_Omega`; exact for the first `Nmax_Omega` moments).
  Since one `iLv` application raises the string length by at most
  `d = len(poly_coeffs) - 1` (the degree of `U(q)`), `Ω_n` is exact iff `K_max >= d*n`; the default
  `K_max = d*Nmax_Omega` makes the length cap inactive, and a smaller `K_max`
  first truncates order `K_max//d + 1`.
  Each case runs in its own process (the four scalar cases, then the four tensorial
  cases, with `min(nproc, #cases)` workers); the inner engine (BFS included) uses the
  `-njobs` joblib workers (default: share the cores).  The scipy CSR assembly and matvec
  stay serial.
  `FIG5@stability.py` compares `output/data/<prefix>/moments.block_sp.*` with
  `moments.symbolic.*` (same directory) by `||new-ref||/||ref||` per order.
- **The string basis grows ×1.21 per order, so the moment budget is memory-bound near
  `N = 53`** (measured 2026-12-01, `A-base_line` linear bath).  `K_max = d*Nmax_Omega`
  makes `Ω_n` exact, but that ties the basis to the budget: `BathStringBasis` holds
  9 296 strings at `K_max = 25`, 99 133 at 36, 215 308 at 40, 313 065 at 42 (0.7 / 15 /
  46 / 94 s to build).  Peak RSS is **34.8 GiB** at `K_max = 46`, which ran in **17.5 min**
  on 64 cores -- wall time is not the constraint; a `-nmax 64` job was OOM-killed at
  156 GiB after 23 min, at level 62 with `6.6e6` strings.  Practical sizing on a
  160 GiB node: `-nmax 46` ~ 35 GiB, `-nmax 50` ~ 75 GiB, nothing above `~53`.  Raise `N`
  in steps of four and size the memory from the string count -- the run dies in the
  *basis*, before any matvec, so a short wall time buys no diagnosis.
  `REJECTED.md` section 19 records what the higher budgets actually bought: nothing
  (1.3567 / 1.0966 / 1.5821 / 1.1629 % at N = 25, 36, 42, 46 -- a wandering plateau,
  not a trend).
- **Coded Hamiltonians**: `spin_boson` builds the manuscript's convention directly. `LSBM`:
  `H_sys = (epsilon/2)*sigma_z + Delta*sigma_x`, `V = sigma_z/2`; `QSBM` (config
  `G-linear_quad`): `H_sys = epsilon|1><1| + Delta*sigma_x`, `V = |1><1|` (whose `sigma_z` part
  already carries the `1/2`). The config keys are the physical ones: `epsilon` is the gap
  (`E_+ - E_- = epsilon` at `Delta = 0`) and `Delta` the off-diagonal element (unbiased splitting
  `2*Delta`). The former `nohalf=True` doubling was removed: under it `lambd` was not the model's
  reorganization energy (the actual `E_r` was `4*lambd`), and the reference scenario ran at
  `E_r = 1.6` instead of `0.4`.
- **Ohmic conventions**: `lambd` is the *reorganization energy*, fixed by
  `lambd = π^{-1} ∫ dω ω^{-1} J(ω)`, which is what makes the prefactor `π/wC` in
  `J = π*lambd/wC*ω*exp(-ω/wC)` forced rather than chosen.  The correlation-function paper
  (`bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex`) writes
  `J = 2*lambd*ω*exp(-|ω|/wD)` instead, where `lambd` is a plain coupling coefficient (units of
  inverse frequency squared) and the `2` accompanies the symmetric `|ω|` extension; the two
  constants are therefore not supposed to agree.  The derivation of both, and of the
  `V = sigma_z/2` versus `V = sigma_z` bookkeeping in the two benchmark codes, is in
  `bibliography/01-scalar_MKCT/drafts/spectrum.tex`.
- **A discrete bath must carry a band that grows with the moment order.**  The production
  kernels are *continuous* (`theta_n = (2/pi) int J w^n dw` by mpmath quadrature), so every
  mode-based representation (Gauss-Legendre modes, star-to-chain, an orthonormal basis) is a
  discretisation of them and must state its band.  Measured on the reference bath
  (`lambd = 0.5`, `w_C = 4`): `w_max = 8 w_C` gives a relative error of exactly **1.000** on
  `theta_25` for every mode count from 16 to 256 -- more modes never repair a short cutoff --
  while `w_max = 60 w_C` with 32 modes gives **6.4e-7**.  `E_r` and `sqrt(theta_1/theta_0)`
  reach 0.5000 / 2.8284 in both cases, so the low orders cannot certify the discretisation:
  check the *highest* order the moment budget consumes.
- **Legends are transparent with a frame line, everywhere.**  the `talks` plotting library sets
  `legend.frameon = True`, `legend.facecolor = "none"` and `legend.edgecolor = "0.5"` in its
  rcParams block, so every legend — the `_legend_bar` page, an in-body legend, or a driver's own
  `ax.legend` — has a transparent interior and the same grey frame.  `FIG5@stability.py` used to
  build its bar with `frameon = False`; it now calls `GridPlt._legend_bar(...)` with
  `GridPlt._legend_xy([axs[0, 0], axs[0, 1]])` like the other drivers.
- **The error panel's column is fixed at the correlation columns' width.**
  `corrmat_page.convergence` takes `panel_width_in`, which gives the panel a column of that
  width and the grid the rest, so its top and bottom land on the grid's band instead of
  following an aspect.  `FIG6` (a line plot, aspect free) reaches the same shape through
  `panel_aspect = band / 122.4` and `bar = False`; `FIG2` passes `panel_width_in = 122.4/72`
  and drops `set_aspect("equal")` so the map fills the column — its cells are therefore
  rectangular, the price of matching the grid's width with square data cells being a column
  172.8 pt wide against the grid's 122.4.
- **`GridPlt.GRID_KW` is the page grid.**  The margins and gaps (`left 0.08`, `right 0.92`,
  `top 0.96`, `bottom 0.12`, `wspace 0.1`, `hspace 0.2`) live in one class constant — the values
  the majority of the pages already used, so a page with a different grid adopts these rather
  than the reference pages being changed.
  `_new_grid` merges it unless a page overrides a key, and every other layout reads it too: the
  combined body, the 1x2 population page, the two-window 2x2, `semilog_page`, `FIG1`'s body and
  `corrmat_page`'s 4x4 and convergence grids.
- **`bary@` and `pade@` converge pages are label-free too.**  Their 4x4 (or grid)
  page carries no `Time` and takes `GRID_KW` (top 9.1, bottom 18.7, sides 41.3); the error
  panel keeps its own axis label (`Moments consumed`, `$m$` with the colour bar), measured 1.4 pt
  (bary) and 4.3 pt (pade, the bar's label) above the paper edge.  Only `bary@A-base_line` and
  `pade@A-base_line` are generated; the C/F archives exist but no `bary@C` or `pade@F` page is
  wanted, and the archives stay because `target-*` and `corrmat-*` are built from them.  The
  error panel no longer carries a bottom label either: its right-hand vertical label reads
  `relative error (\%) vs moments consumed`, so the panel page takes `GRID_KW`'s band and its frame lines coincide with the
  grid's (measured 9.1 and 272.6 pt on page 3 for both).  `FIG2` falls back to the `bary`
  reference page when a `pade` one is missing: `A-base_line` has no `corrmat_pade` archive
  because the Padé solve fails there (`LinAlgError: singular matrix` in scipy's pade, for both
  `block_sp` and `symbolic` moments), so `pade@A` page 3 pairs the **bary** correlation page
  with the pade error panel — the layout is right, the method of the left half is not pade.
- **`cpu@` and `stability@` use the label-free layout too.**  Both take `GRID_KW`
  (top 9.1, bottom 18.7, sides 41.3 pt) and carry no bottom label: the x quantity joins the
  right-hand rotated label instead — `CPU time ($\lg$) vs number of moments` and
  `relative error ($\lg$) vs moment order`, both at `rotation = 270` and pinned by
  `_pin_ylabel`.  `stability@`'s interior panels hide their ticks with
  `tick_params(axis="y", left=False, labelleft=False)` and the same for x, which removes the
  *marks* as well; `set_yticklabels([])` leaves the dashes and is not the interface to use.
- **No bottom label on `corrmat-*`/`target-*`, and three margin sets.**  `GRID_KW` (label-free body
  pages) keeps the 0.84 x 0.84 grid span and gives `top = 0.968` (margin 9.1 pt) and
  `bottom = 0.064` (18.7 pt), the top a quarter of the bottom and the horizontal pair unchanged
  at 0.08.  The grid grows to 0.904 vertically inside the same 16:9 page, which is the point:
  the tick numbers then end ~1 pt above the paper edge (measured 0.5-1.0 pt), so this is the
  tightest margin in the family.  `GRID_KW_LABEL` keeps the labelled pages as they were
  (0.92/0.12, i.e. 23.0/35.0 pt), and `GRID_KW_SQUARE` gives the `corrmat-*` page equal margins
  on all four sides at 0.032 of the page (16.3 pt measured on the 518.4 pt sheet), so the page
  stays square and every cell stays square; at that width the y tick labels reach 1.4 pt from
  the paper edge, so this is the tightest horizontal margin in the family, which with the derived height makes the page and every cell
  square; that page also carries **no key row** any more — the vertical labels name the
  quantities and the caption carries the encoding.  These two families carry no `Time` label:
  the vertical labels name the quantities, and the tick numbers now end 15.8 pt below the frame
  with 7.2 pt to spare.  A page that *does* keep a label takes `GRID_KW_LABEL`, which restores
  `bottom = 0.12`; measured bands below the frame: ticks 7.7–16.3, label 19.2–26.9.
- **`GridPlt._grid_kw` equalises the gaps in points.**  `GAP = 0.5 x matplotlib's default
  wspace` is applied as a fraction of a *reference* panel (a third of the usable width, half the
  usable height) and converted to `wspace`/`hspace` for the page at hand, so a 2- or 3-column
  page is separated by the same distance: measured 13.9 / 14.4 pt across the pop+corr page and
  13.9 pt on the 2x2, with 12.0 pt vertically on both.  The square-celled `corrmat-*` grid keeps
  its own 10.1 pt: there the height is derived from the cell size, so a wider gap would make the
  page tall rather than square.
- **One bottom label, one size, one height.**  `GridPlt.BOTTOM_LABEL_SIZE = 12` and
  `BOTTOM_LABEL_EDGE = 6.9` (the baseline above the page edge), and `_supxlabel` places every
  bottom label — `Time`, `Moment order`, `Number of moments`, `Moments consumed` — at that
  baseline, so the clearance measures 6.78 pt on every page, whatever its height, and two
  labels on one page share a baseline.  Anchoring to the page edge is the point: a fraction of
  the page, or an offset from the tick labels, moves with the page height, and an axes label
  (`ax.set_xlabel`) cannot share a baseline with a figure label at all.
- **The error panel is its own page.**  `corrmat_page.panel_page` draws it at the body's
  geometry (`H_BODY`, axes on `GRID_KW`'s band), so `attach_right(..., match="page")` places it
  page-to-page with no rescaling and its label keeps the body's baseline.  A tight-cropped panel
  cannot do that: its label lives at its own page edge and the ink scaling moves it.
- **`semilog_page` is label-free on a 16:10 canvas.**  The kernel page's `$n$` label moved into
  the vertical label (`Bath kernel ($\lg$) vs $n$`), and the bottom margin comes from
  `_bottom_frac` (points, not a fraction of the page).  The canvas is `H_LEGEND` (16:10,
  324 pt) so the page's own key has a band, but the **frame keeps the body's size**: the axes
  span `top - bottom` of a 16:9 page, and the extra 32.4 pt becomes the band above, with the
  legend anchored 3 pt above the frame in points.  Measured 518.4 x 324 pt, frame
  T 40.8 / B 18.7 / sides 41.3 -- the same 435.8 x 264 pt box as `cpu@A`'s -- legend ink 5.8 pt
  below the top edge, lowest ink 1.4 pt.
- **`bathker.npz` carries `n = 0 .. Pade_m + Pade_n + 1`**, so `moments.py` must be re-run when
  a config's Padé order changes.  All seven configs were regenerated on 2026-12-23 with their
  new pairs; the saved lengths are A 16, B 12, C 25, D 23, E 22, F 22, G 18.  The kernel
  figure's tick step is 3.
- **The vertical legend column's frame is drawn in inches.**  `legend_column` builds its own
  `FancyBboxPatch` (a legend frame cannot be forced to the panel band), and a boxstyle radius
  given in axes fractions is elliptical on a tall, narrow column.  The patch is therefore laid
  out in `fig.dpi_scale_trans` with `rounding_size = 3/72 in`, giving the bar page's 3 pt
  corners isotropically.  Before that the radius was omitted and fell back to `pad = 0`, which
  is why the column had square corners while the bar was rounded.
- **Legend corners are a fraction of the page.**  matplotlib draws `rounding_size = 0.2 x fontsize`,
  i.e. 3.0 pt on the bar page (7.2 in, 15 pt legend) but only 3.2 pt on the doubled `compare@*`
  page, so at one printed width the bar's corners looked twice as round.  `FIG7` recomputes the
  style as `0.2 x 15 x (page_pt / (7.2 x 72)) / fontsize` — 0.375 at 16 pt on the 14.4 in page,
  i.e. 6.0 pt, the same 0.579 % of the page as the bar's 3.0 pt on 518.4 pt.
- **The 16:1 legend bar spans `0.04 .. 0.96` of its page**, not the body's axes span: the bar
  spans the body's own frame (`_legend_xy`), so the bar page lines up with page 2's grid: measured
  `40.8 .. -40.8 pt` on `cpu@A` and `stability@A`, `44.6 .. -40.8` on `bary@A` and `pade@A`, with
  page 2 reading the same.  The doubled `compare@*` page spans 0.04 .. 0.96 of its 14.4 in sheet
  — the same 41.5 pt inset but 92 % of that page against this one's 84 %; the two cannot coincide
  while the pages differ in width, and alignment to the body frame wins.
- **The bottom margin is in points, not a fraction.**  `GridPlt._bottom_frac` returns
  `(depth + BOTTOM_GAP_PT) / page height` with `depth = 17.3 + 0.13 (fs - 12)`, measured: the
  tick row is 17.3 pt deep at 12 pt and 17.8 pt at 16 pt, because tick length and pad dominate
  and the digits add only a fraction of the size.  That keeps a **1.4 pt** gap between the paper
  edge and the lowest tick ink on every page, whatever its height: `FIG7`'s 16 pt pages take
  19.2 pt (they took 24.5 with a linear guess, and 44.6 with a page fraction on the 695 pt
  stacked page, i.e. a 26.9 pt gap).
- **`GridPlt._supxlabel` hangs the page label from the tick labels.**  `fig.supxlabel(y = 0)` pins
  it to the page edge and collides with the ticks once the bottom margin shrinks; the helper
  measures the tick-label boxes and puts the baseline 14 pt below them.
- **`GridPlt._new_grid` takes `share_x`/`share_y`.**  The default (`"col"`/`"row"`) suits a Re/Im
  quantity grid; a grid of *cases* passes `share_x = share_y = False`, because shared ticks cannot be
  hidden per panel and set identical limits are enough.
- **A `±1` tick pair is signed; everything else is not.**  `GridPlt._unit_signed` formats a
  value equal to `±1` as `+1` / `-1` and leaves the rest as they are, so a correlation axis
  reads `+1, 0, -1` while a coherence axis with a `±0.5` range still reads `-0.5, 0, 0.5`.
  Installed by `_style_axes` (and the copy of that formatting block in `corrmat_page._panels`),
  which is now idempotent: `ticklabel_format` only accepts a ScalarFormatter, and a shared row
  hands the same axis to several panels, so it is applied only while the formatter is still
  scalar.  Population ticks keep their `0.0 / 0.5 / 1.0`.
- **Figure colours** (`FIG4@robustness.py` `VARIANTS`): QHM `C3` red solid, QAH `C0` blue dotted, CHM `C4` purple
  solid, CAH `C2` green dotted, HEOM black solid.
- **Figure pages carry no artboard** (the `talks` plotting library): the module's `rcParams` block sets
  `savefig.transparent = True`, so neither the figure nor any axes patch is painted and a PDF
  page holds only strokes and glyphs.  A beamer slide's background (the westlake theme's
  watermark sits behind every frame) therefore shows through instead of a white rectangle; on
  paper the page looks unchanged.  Nothing is composited: the backend writes **no** background
  fill at all, and the translucent legend frame (`alpha = 0.8`) and tag boxes (`alpha = 0.25`)
  keep their real vector alpha as `ExtGState`, so no text or line is rasterised.  Measured on
  `compare@AF.pdf`: the forced-opaque and transparent renders are pixel-identical over white
  (max |diff| = 0.000 on all pages), while the opaque page carries one MediaBox-sized fill per
  axes and the transparent page carries none.  Every `FIG*` driver inherits this because
  `PdfPages.savefig` reads the rcParam through `Figure.savefig`; a new driver needs no call.
  The one visual consequence: `FIG2`'s error matrix is a `pcolormesh`, so an infeasible (NaN)
  pair is a hole that shows the background rather than white.
- **Figure side labels** (the `talks` plotting library): the side labels (the left/right y-labels and the
  K-population split texts) are pinned by their **baseline** at `GridPlt.LABEL_BASE_PT` (10.3 pt)
  from the spine, via `_pin_ylabel`/`_pin_text` + `set_label_coords` (never measured by ink);
  the x-labels use `_pin_xlabel`, which pins the baseline `LABEL_BASE_PT` below (or above) the
  **tick-label bounding box** instead, because the tick numbers, not the spine, are the first
  neighbour there. matplotlib's `fig.align_ylabels` is not used, and no label copies another
  label's bounding box, so a descender (e.g. a subscript `y`) cannot shift the label.
- **Figure ticks** (the `talks` plotting library): the `talks` plotting library sets `axes.formatter.use_mathtext = True`, so
  every tick label is TeX math and `+`/`−` advance equally.  The 4-grid carries its y ticks on the
  **third** column's right side, keeping only `−1` and `+1` (the `0` is dropped, `$+g$` formatter);
  the first and last x labels are
  anchored west/east (`_anchor_end_xticks`), so a trailing `8` and the next column's leading `0`
  cannot read as one number.
- **Figure line caps** (the `talks` plotting library): solid caps stay `round`; dashed/dotted caps are
  also `round`, and each gap of the `dashed`/`dotted`/`dashdot` patterns is widened by one
  linewidth (the patterns are linewidth-scaled), so a round-capped gap has the same visible
  width as a plain butt-cap one instead of being eaten by the protruding caps.
- **Cluster runs write their joblib cache to node-local scratch.** The moment drivers keep
  `joblib.Memory` under `./output/cache/<config>/`, one file per kernel and per bath string, and on
  the cluster's network home every store costs about 0.5 s. Measured on `douwj`, the same `n = 24`
  symbolic run took 640 s from `$HOME` and 184 s from `/tmp`, and the `n = 36` block run fell from
  11.5 h to 28 min. Start the job in `cd /tmp/<tag>` (outputs still go to `$HOME` through
  `-outdir`), never from the home directory.  At `A-base_line` (N = 25, four cases, both
  projections) the block-sparse engine takes **5 m 36 s** (`-nproc 4 -njobs 1`) and the symbolic
  engine **50 m 17 s** at `-nproc 4 -njobs 2` (it was 82 m 49 s at `-njobs 1`): the symbolic
  engine is the long pole and the inner workers are worth using.
- **Figure boxes** (the `talks` plotting library): `GridPlt.round_box` draws a `FancyBboxPatch` whose
  corners stay circular in display space: it measures the display scale per axis and sets
  `mutation_aspect`, because `boxstyle="round,rounding_size=r"` measures `r` in the patch's own
  coordinates and would otherwise stretch the corner into a quarter-ellipse.  `GridPlt.TAG_BBOX`
  is the shared translucent tag style behind the `\Re`/`\Im` tags and the `C_ij(t)` corner tags
  of `FIG0@corrmat.py`.  A reduced fill opacity goes into the face colour, never into a
  patch-level `alpha`, which would fade the frame as well.
- **Figure top-row ticks** (the `talks` plotting library): in a two-row `Re`/`Im` grid the top row keeps no
  x tick marks and no tick labels (`labelbottom = False, bottom = False`); the bottom row carries
  them.  All three grid paths (the plain single-window page, the cut bodies, the combined body) do
  this, and `FIG2@pade_conv.py` repeats it for its correlation grid, so a new grid follows suit.
- **Output schema**: every archive goes through `fsutils`, whose writers create their output
  directory with `ensure_dir`.  The per-case results (surface hopping, HEOM) are written with
  `fsutils.save_group` / `fsutils.save_moments`; `save_time` remains the single-series writer
  (`<quantity>_<tag>.npz` with `t`, `y`, `identifier` when `compress = True`, otherwise a
  formatted text table whose columns are `t`/`Re`/`Im` for a complex series and one column per
  component for a real one), and no current driver calls it.  The correlation matrices are
  `corrmat_<method>[_<label>].npz` (surface hopping, one
  archive per method, keyed by case) / `corrmat_dmrg_<case>.npz` per case plus the grouped
  `corrmat_dmrg.npz` (full four-case tDMRG runs); the MKCT results are grouped as
  `corrmat_pade.npz` (matrix path; `y = C(t)` of shape `(nt, 4, 4)` with `branch`/`component`
  labelling its two axes) or `corr_pade.npz` (scalar path), one `(t, y)` pair per case with the
  time axis as `t_<case>`, written and read with `fsutils.save_group`/`load_group`; the reference
  `corrmat_heom.npz` (`reference.py`) stores the same matrix for `qhm`.
- **Classical bath** means the *system and interaction remain quantum*, the **bath is classical**; the
  classical system–bath coupling is derived from the canonical detailed-balance condition (`L rho_eq = 0`).
  Its Heisenberg form is `iL A = i[V,A]U - V{U,A}`, so the coupling carries `V` on the **left**
  (`-V {U,A}` in the symbolic engine, `{O,V}U - V O U'(q) sum_k mu_k P` in the block-sparse one);
  the sources note that keeping this order is what makes the generator consistent with detailed
  balance.
- The **quantum anharmonic** (`QAH`) bath uses a weight-family extension so that the quartic residual is
  linearised with the quantum thermal variance: `P_n -> -Q_{n+1} - (3a^2/2) R_{n+1}` with
  `R_{n+1} = sum_j c_j w_j^{n+1} coth(beta w_j/2) q_j`; the classical (`CAH`) branch keeps `-(3a^2/beta) Q_n`
  (i.e. `1/(beta*w)` variance).  **The family is the number of anharmonic vertices and must be carried
  through the Liouvillian**: a family `f` mode weighs `w_j^f`, `i[H_eff, .]` preserves it on the
  coordinate branch and raises it on the quantum anharmonic branch, and `_g` raises `coth` to that
  power.  Dropping it (before 2026-12-08) moved the matrix moments from `Omega_5` on by
  `6.5e-4`-`7.7e-4` and the scalar ones by up to `1.2e-2`; `check_anharm.py` gates it.  **The reported
  `qah` arrays predate that fix**, so they are stale from `Omega_5` on until the config is re-run —
  minutes of the closure engine, no cluster.  The exact residual hierarchy that would have replaced
  the closure was measured and rejected for its basis growth: `REJECTED.md` section 21.
- **The exact quartic bath** (`library/moment/yterm`; the quantum anharmonic case in `moments.py`) supersedes that closure for the
  quantum case: it is exact in the quartic coefficient, with no truncation in `a` and no basis
  growth.  The vertex `(1/4) sum_j w_j a^2 q_j^4` is a **sum** of fourth powers and has no
  representation in the linear-mode string basis, which is why the closure existed; the engine
  closes the algebra on `Y_m^{a,b} = sum_j c_j w_j^m q_j^a p_j^b`, where every term carries exactly
  one coupling constant.  `iL_0` and `iL_1` of one `Y` are the four- and one-term rules in
  `algebra.py` (both raise `m` by one, so `m = n` at order `n`; the note that proposed the basis
  omits the `a-2`/`b-2` descendant branches and the `iL_1` terms `l = 2..4`, so its demonstration
  table is wrong — `REJECTED.md` section 22).  `[x, .]` collapses the two mode sums into one
  `p = 2` factor.
  - **The bath average is not Wick's theorem.**  The equilibrium state factorizes over the modes,
    and in the continuum only the assignments giving every mode two couplings survive, so a string
    is averaged by summing perfect matchings of its `p = 1` factors (`string.py`), each pair a
    `J`-integrated *ordered* single-mode moment (`table.py`).
  - **No `sum_k c_k f(w_k)`.**  An odd coupling power has no continuum limit (`check_y --count`:
    `sum c_k f` grows `x5.45` from 16 to 512 modes, `sum c_k^4 f` falls `x29`), so it is dropped;
    the note's `I'` is zero rather than unknown, and the `sqrt(J)` prescription evaluates the
    divergent object.
  - **A pair's ordering matters**, so the matching sum may not group equal factors by type: two
    copies at different positions leave different remaining *orders*.  That bug was worth 10 % at
    `Omega_5`; the recursion is over the remaining sequence.
  - The single-mode table is the exact quartic equilibrium in the Fock basis of the
    **Hartree-renormalised** frequency `w sqrt(kappa)` — a basis only, never the dynamics; at
    `a = 0` it switches to the analytic hafnian, because a truncated state cannot hold the
    `1/(beta w)` spread of the deep-infrared nodes (that bias was `7e-3` on `eta_0`).
  - The `J` rule is composite: first interval `[0, 2/beta]`, then doubling to `wmax` (`-ywmax`,
    default 60 `w_C`), `-ynodes` per interval (24 against 32 agreed to `1e-15`),
    `-ylevels` the floor of the per-node Fock space; a node at the level cap warns.
  - The quartic coefficient is `a^2` (the manuscript's `(1/4) w_j a^2 q_j^4`), so `y_moments`
    squares the `anharmon` the driver passes — exactly the quantity the closure consumes
    (`1.5 * anharmon**2` in `apply_iLB`).
  - **Classical bath (``quantum=False``), exact as well.**  The same engine serves CAH with the
    Poisson substitutions: the action rules drop the commutator descendant branches and are real
    (``iL_0^cl = a Y^{a-1,b+1} - b Y^{a+1,b-1}``, ``iL_1^cl = -lam b Y^{a+3,b-1}``),
    ``{x, Y} = b sum_k c_k^2 w_k^m q_k^a p_k^{b-1}`` (no ``i``), the interaction's second branch is
    ``-V op {x,B}`` (V on the left, coefficient ``-coeff``), and the bath functions commute so the
    canonical ordering is a plain sort (no commutator terms).  The single-oscillator equilibrium is
    the classical canonical average (``p`` Gaussian with variance ``1/(beta w)``, ``q`` a 1-D
    quartic integral; ``<q^A p^B> = <q^A><p^B>``, even/even only, ``<q p> = 0``; analytic at
    ``lam = 0``).  ``moments.py`` routes both the quantum and classical anharmonic cases through
    ``y_moments(quantum=...)`` for A-F; only the quadratic-coupling G keeps the Gaussian
    decoupling for both.  Gates: ``check_y --classical`` (algebra against the explicit Poisson
    bracket, table/kernels against the analytic classical limits, the two-mode classical
    polynomial exact reference at 1e-16) and the ``chm`` part of ``check_y --archive``.
  - **Canonical (sorted) strings.**  A string keeps its operator order only up to sorting: the
    commutator of two `Y` factors is again one factor with `p -> p_1 + p_2`, so an out-of-order
    pair is swapped and the commutator inserted as a `p = 2` factor (`order.py`, `algebra.py`).
    The sorted multiset is the unique normal form (normally ordered products of single sums
    carry distinct mode-index patterns), equal factors are contiguous, and the average may group
    them again — the grouping that the ordered representation made wrong
    (`[B, A, C]` against `[A, B, C]`) and cost 10 % at `Omega_5`.  Gates:
    `check_y --canonical` (the expansion against the explicit one- and two-mode operators in the
    *interior* of the truncated space: the Y rules are identities of the infinite algebra, and a
    truncated commutator violates them at the boundary by `13.4` at 6 levels) and `--matching`
    (the grouped sum against explicit enumeration).  Both at `1e-14`/`0`.
  - **Growth and cost, measured** (`A-base_line`): canonical strings grow **x1.39** per order at
    `a = 0` (3 948 at order 18) and **x1.73** at the reference `a = 0.432` (89 943 at 18), against
    x2.15 / x2.5 in operator order (which capped the engine at `N ~ 15`).  Wall time on one core:
    2.0 s setup + 3.5 s for order 18 (`qah`, one projection); order 25 carries ~3.7e6 strings,
    which is the cluster regime and above `max_terms` (default 5e6, a memory guard).  Kernels are
    cheap: 168 `J` nodes, one Fock space each, 2 s; the sorting and matching memo tables are
    cleared per order (they would hold every string of every order otherwise).
- **`scale` is a numerical device, and the rescale rule is dimensional.**  `scale = s` means
  `H -> s H`, `beta -> beta/s`: the energies (`wC`, `Delta`, `epsilon`, `lambd`, `wB`) scale by `s`,
  the inverse temperature divides by `s`, and the dimensionless `anharmon` (`a`) and `theta_B` do
  **not** move: `w_j a^2 q_j^4 / 4` is already scaled through `w_j`, and the relative shift
  `3 a^2 <q^2>` is invariant only when `a` is.  `library/moment/params.py::rescaled` is the one
  owner of the rule (`moments.py`, `check_anharm.py`, `check_y.py` and `reference.py` all read it),
  and `check_y.py --scale` gates it: one config at `scale = 0.25` and `0.5` must give the same
  `Omega_n / s^n` -- **0.0** now, `3.4e-2` with the pre-2026-12-17 rule that multiplied `a` by `s`
  (which put `a^2 s^2 = 0.0117` into `A-base_line`'s anharmonic moments against the manuscript's
  `a^2 = 0.1867`).  **Regenerated 2026-12-17 on the cluster** (`douwj`, `block_sp`, all seven
  configs, all four cases): `qah` moves by 20x-1000x, `cah` by 1.5x-140x against the pre-fix
  archives, `qhm`/`chm` are unchanged (1e-9, quadrature); `check_anharm.py --moments` replays the
  closure in memory (the archive is the exact engine now, 7/7).  The same run evaluated the QAH
  case of A-F with the exact Y engine (25 moments,
  written into `moments.block_sp.{mat,scl}.npz`; `moments.py` routes the quantum anharmonic case
  to `y_moments`): the harmonic `qhm` moments of the Y engine against `block_sp` agree to
  **8.6e-8 (scl) / 3.7e-8 (mat) over orders 2-25**, growing smoothly with the order as the
  block_sp archive's own double-precision loss; the exact `qah` differs from the closure's from
  `Omega_2` on (the quartic equilibrium shifts the second moment) and by `1.7e4` at `Omega_25`.
  G-linear_quad's `qah` (quadratic coupling) stays the Gaussian decoupling and equals
  its starred twin.
  **Parameter-only scale (2026-12-19/20, regenerated on `douwj`).**  The dimensional rule above
  is unchanged, and the absolute value is now `scale = 0.04 / wC` -- independent of the Padé
  pair and the moment count (see `library/moment/params.py`); the YAMLs carry the `wC` factor
  relatively.  The old hand-chosen values made the stored order-25 moments reach `1e23` (`A`,
  `qhm`; `1e34` for `qah`) and `1e39` (`E`), and the classical-channel Padé Toeplitz block went
  exactly singular there.  At the fixed rule every production pair builds on all four cases and
  the admissible `m, n >= 3` ladder has no singular pair (`check_scale.py`; the extreme `m=2`,
  `m+n >= 21` `qah` tail on B/D can still be singular), and every physical result is unchanged.
  - **The starred cases.**  `qah*`/`cah*` in the same archive are the Gaussian (Hartree)
    decoupling of the quartic residual (the block-sparse engine, `quantum=True/False` with
    `anharmon`): the historical treatment, kept only for the record.  `mkct.py`/`bary.py` solve
    six cases into `corrmat_bary.npz` (no separate file); the four main figure pages read the
    unstarred four, and the two compiled-in-star pages (`FIG0@corrmat.py::exact_star_page`,
    `FIG4@robustness.py`, `FIG3@reference.py`) read both when the archive holds them.  They
    never appear in the manuscript, SI or talk text.
  The classical anharmonic case was regenerated on the cluster the same way
  (the exact Poisson engine, 2026-12-17): its `cah` changes from the Gaussian
  decoupling by 91x-4.5e3 across A-F, the classical harmonic `chm` is unchanged;
  `check_anharm.py --moments` now replays the closure in memory only (the
  stored `qah`/`cah` are the exact Y engine), and the `chm` half of
  `check_y.py --archive` gates the classical engine to 3.0e-15 / 2.2e-15.
- Set `sys.pycache_prefix = os.path.abspath("./output/pycache")` **after** third-party imports and **before**
  the first project import in every run script.

## Workflows

Standard pipeline (compute only; plotting lives in the companion `talks` repository):

```bash
python moments.py          # 1. moments
python mkct.py             # 2. MKCT solve (matrix, else scalar)
python reference.py        # 3. reference C(t) (shared by the four cases)
```

Or via `build.lua`: `texlua build.lua --all` (flags `--clean --moments --mkct`).

The converged MPS/tDMRG comparison uses the shorter window of `A-base_line_tf6`, which no
`RUNLIST` holds:

```bash
python moments.py -prefix A-base_line_tf6     # -> output/data/A-base_line_tf6/ (t <= 6)
```

Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -prefix A-base_line -method block_sp     # -> output/data/A-base_line/
python moments.py -prefix A-base_line -method symbolic     # -> same directory
# block_sp vs symbolic comparison is drawn by talks FIG5@stability.py
```

The surviving method and its regressions:

```bash
python mkct.py -prefix A-base_line -method bary         # -> corrmat_bary.npz
python check_bary.py --bary --jfraction
# reference-scenario comparison is drawn by talks FIG3@reference.py
```

CPU-time benchmark of the two engines (same archives, `-time`):

```bash
python moments.py -prefix A-base_line -time
python moments.py -prefix A-base_line -method symbolic -time
python FIG1@cpu_time.py            # -> output/figures/cpu@A-base_line.pdf
```

High-order cross-engine check at equal order (36 here; both runs write into a separate
directory so the production archives stay intact, then the comparison figure):

```bash
python moments.py -prefix A-base_line -method block_sp  -nmax 36 -outdir output/data/A-base_line_hi
python moments.py -prefix A-base_line -method symbolic -nmax 36 -outdir output/data/A-base_line_hi
python FIG5@stability.py -block "./output/data/A-base_line_hi/*/moments.block_sp.mat.npz" \
                         -symbolic "./output/data/A-base_line_hi/*/moments.symbolic.mat.npz"
```

The globs are needed because this checkout holds the high-order archives one subdirectory per
case (`A-base_line_hi/qhm/`, ...); a flat `-outdir` run is one file and is passed as a path.
The two `-outdir` lines above name the hyphenated `A-base_line_hi`, which does not exist here:
the local directory is `A-base_line_hi` (underscore), so a rerun as written creates a second
one and `FIG5` must then be pointed at whichever directory holds the archives.

Padé-order scan (QHM vs HEOM): the JSON records every pair (infeasible pairs as `null`) and the
markdown lists the worst-to-best ranking per config above a `1e3 %` error cutoff (the JSON
keeps the omitted ones). The metric is the global relative Frobenius error
`E = ||C - C'||_F / ||C'||_F` over all 16 complex elements of the basis correlation matrix,
reported in percent.

```bash
python pade_scan.py            # reuse cached JSON
python pade_scan.py --rescan   # fresh scan
```

Continued-fraction diagnostics: recomputes the six measurements that decide what the CF method has
to look like (prototype versus the article's fraction, the undamped prototype poles, the hierarchy
ring, the `Delta_n` recursion, the Taylor radius, the two production defects) and prints a report.
It writes nothing:

```bash
```

Padé-convergence figure for the reference scenario (QHM at three scan-selected orders + HEOM),
writes `output/figures/pade@A-base_line.pdf`:

```bash
python FIG2@pade_conv.py
```

The surviving method: the kernel, its ladders, its figures and the regressions.

```bash
python check_bary.py --bary                                  # shared barycentric denominator
python check_bary.py --jfraction                             # class correction: rotation, guarded Hankel
python bary.py -prefix A-base_line                   # -> corrmat_bary.npz
python check_bary.py --bary-prefix A-base_line        # the written archive, C(0) and HEOM error
python FIG0@corrmat.py -prefix A-base_line           # -> corrmat-bary@A-base_line.pdf (4x4 grid)
python FIG4@robustness.py -prefix A-base_line        # -> target-bary@A-base_line.pdf (pop/cohe/corr)
python bary_scan.py                                  # -> bary_scan.{json,md} (both ladders)
python bary.py -depths 20 22 25 -prefix A-base_line  # -> corrmat_bary_orders.npz (per depth)
python FIG6@bary_conv.py                             # -> bary@A-base_line.pdf (grid + error)
python bary.py -prefix A-base_line                   # -> corrmat_bary.npz (all moments)
python bary.py -prefix A-base_line -nmax 18          # the single knob
python FIG0@corrmat.py                            # -> corrmat-bary@A-base_line.pdf
python FIG4@robustness.py                         # -> bary@A-base_line.pdf
```

## Validation

The in-repository regressions, run from `./source`:

```bash
python FIG5@stability.py                         # block_sp vs symbolic, drawn per order
python check_bary.py --bary --jfraction            # the surviving method and the correction
python check_scale.py                             # stored-moment scale rule + all-case Pade build + scale invariance
python check_anharm.py --wick --lb --moments A-base_line   # the anharmonic weight family
python check_y.py --algebra --merge --canonical --matching --discrete --classical --scale \
                  --table --kernels --moment --count    # the exact quartic bath
python check_y.py --archive A-base_line                    # its a=0 gate against the archive
python check_bary.py --bary-prefix A-base_line    # archive integrity: C(0) = I, HEOM error
python reference.py -prefix G-linear_quad        # extended DEOM, quadratic coupling
```

**Session check.**  The `upkeep` plugin runs one check declared here at session start, with the
repository as the working directory, so it can cover what CI cannot: the gitignored local data.

Session check: `source/tools/session_check.sh`

`session_check.sh` (with `session_check.py`) exits 0 silently when clean, 1 with one line per
problem --- a dangling `output/data` symlink, an unparseable `config/*.yaml`, an archive that is not
a zip or whose `t_<case>` axis disagrees with its `<case>` array --- and 2 when no interpreter with
numpy and yaml can be found.  It reads array headers only, so it costs about a second.

`FIG5@stability.py` scores `||new - ref|| / ||ref||` per order; the recorded agreement at 36 orders
spans `1.7e-4` (quantum-harmonic) to `1.8e-11` (quantum-anharmonic), and every archive it collects is
asserted to be `float64`/`complex128`.  A prefix with only `block_sp` moments has nothing to compare
and is simply not a panel.
The surface-hopping regression suite lives in `sh4oqs`
(`python library/surface_hopping/validation.py`, run from its `source/`).

The reference solver is gated four ways, all from `./source` and all reported as
`|delta| / max|ref|`:

- the linear limit (`a2 = 0`) against qutip's `HEOMSolver` on the **same** decomposed bath,
  `1.9e-5`, which is the fit residual and not the solver's error;
- an exact single thermal oscillator (`mesolve`) with quadratic coupling, converging
  `5.3e-4 -> 2.9e-6` for `max_depth = 6 -> 22`, which is what fixes the truncation;
- the dissipaton rescaling against the plain (unrescaled) hierarchy, `4e-16`;
- the bath kernel itself, `max |sum_k eta_k exp(-gamma_k t) - C(t)|` of `1.4e-3` (reference
  bath) and `2.4e-3` (quadratic bath), with `build_ohmic_bath` raising above 5 % of `max|C|`.

The last gate is the one that matters in practice: qutip's `separate=False` amplitudes
reproduce only `Re C(t)`, so a regression there silently drops the dissipative part of the
kernel while the curves still look plausible.

## Continuous integration
**Dependencies: the bot proposes, CI decides** (the policy and its reasoning are in the
machine-global `repo-rules` skill, "Local and CI parity").  `.github/dependabot.yml` watches
`github-actions` daily and, for the `conda` ecosystem, ignores **patch** releases of `python` -- no
functional change, and the class most likely to break the compiled extensions.  The pin in
`source/environment.yaml` moves deliberately, in step with the sibling repositories, and only once
`build_env` resolves the environment and the suite is green.  `requirements.txt` is intentionally
unpinned, so the libraries float to latest at install time.

`.github/workflows/ci.yaml` runs on pushes to `main`, pull requests, manual dispatch, and the daily
`41 9 * * *` schedule (skipping `**/*.md`).  A `changes` job
(`dorny/paths-filter`) gates the rest, so only the affected suites run, and they run in parallel.
The gate also matches `github.event_name == 'schedule'`, without which the path filter would drop
the scheduled run, and the environment cache key carries the UTC day, so that run re-solves the
dependency set:

- `syntax` (conda-free, `setup-python` `3.x`) byte-compiles `source/` (`PYTHONPYCACHEPREFIX=$TMPDIR/pycache
  python -m compileall -q -x '(^|[/\\])output([/\\]|$)' source`, skipping the joblib `output/` cache,
  which holds non-module snippet files; the prefix keeps the checkout free of `__pycache__`).
- `build_env` creates or restores the cached `mkct` environment once (composite action
  `.github/actions/mkct-env`); `config` restores that environment and checks the `config/*.yaml`
  resolution through `load_config` + `parse_xlims` with the required keys.
- `kernel` restores that environment and runs `python check_bary.py --bary --jfraction`: the
  shared barycentric denominator and the class correction (rotation, guarded Hankel, positivity).
- `anharm` restores that environment and runs `python check_anharm.py --wick --lb` (the Gaussian
  identity the manuscript mistook for Wick's theorem and the closed Liouvillian's weight family) and
  `python check_y.py --algebra --merge --canonical --matching --discrete --classical --scale --table --kernels --moment --count`
  (the exact quartic bath: its algebra, ordering, matching, the discrete `a > 0` gate, single-mode
  tables, `J` kernels, one-oscillator moments and the coupling count).  `check_anharm.py --moments` and `check_y.py --archive` need `output/data`, so
  they are local only.

The `changes` filters map paths to jobs: `source/**` to `syntax`; `config/**` plus
`fsutils.py`/`pltools.py` to `config`; `check_bary.py`, `bary.py`, `library/mkct_rational/**`,
`library/mkct_pade/**` and `qutils.py` to `kernel`; `check_anharm.py` and
`library/moment/**` to `anharm` (the `check_bary.py` imports it exercises, so an
unrelated driver edit does not pay for it; its `--prefix` archive branch, which also uses
`corrmat`/`fsutils`/the `talks` plotting library, is not run in CI); any `environment.yaml`, `requirements.txt`, or `.github/`
change re-runs everything. `need_env` mirrors the `config`/`kernel` gates rather than `config`
alone: `kernel` depends on `build_env`, so a kernel-only change must still build the environment
or the job would be skipped. A new method is added the same way: a
filter, its `need_env` term, and a job (e.g. `moments`/`mkct`). The composite action caches the
conda package dir, pip, and the built environment (`$CONDA/envs`, refreshed weekly), following
setup-miniconda's documented caching pattern.

The interpreter is pinned in `source/environment.yaml` (currently `python=3.15`; `qutip` has no
wheel there yet, so `conda env create` builds it from source) while `requirements.txt` stays unpinned
(always the latest). Dependabot's `conda` ecosystem (directory `/source`, daily) bumps that pin. The heavy
pipeline (`moments.py` at the production Padé order) is deliberately excluded: it runs far longer
than a CI budget allows. `main.yaml` (the release stub) is unchanged.

### Local and CI parity

See the global `repo-rules` skill.  In short: the CI builds the same `mkct` environment from
`source/environment.yaml` and runs the same commands from `./source` (the config-resolution check
and the regression suites); `source/environment.yaml` is the single source of truth.

## Frozen binaries

`tools/build_binary.sh moments` freezes the driver with PyInstaller 6.22 (onedir) into
`dist/moments/`, packs `dist/moments-<os>-<arch>.tar.gz`, and runs `--version` plus
`tools/verify_binary.py` on the frozen executable **before** packing.  The bundle carries `_buildinfo.json` (git sha, build
date, interpreter, `pip freeze`, excluded modules) and **no configuration**: a packed binary takes
its YAMLs from the filesystem.  The platforms are `linux-x64`, `linux-arm64` and `macos-arm64`.

- **Configs are arguments, never payload.**  `-prefix` takes one or more names, `.yaml` paths or
  glob patterns (`'config/*.yaml'`), expanded by the driver itself so a node that does not expand
  globs still works; `-config-dir DIR` says where bare names live (default `./config`, then the
  `config/` beside the bundle when frozen).  Nothing is read from `_internal`, a missing config is
  `error: no config file at …` and exit 1, and a glob writes one `output/data/<name>/` per match.
  `-outdir DIR` with one config is the run directory itself and with several is the root.
- **The bundle is the compute path only.**  `qutip`, `matplotlib`, `PIL`, `lxml`, `tkinter`,
  `IPython` and `pytest` are excluded: matplotlib reached the graph through a lazy import under
  `sympy` even though nothing plots, and its data plus compiled deps were 23 MB of every bundle.
  `parse_xlims` therefore lives in `fsutils` (re-exported by the `talks` plotting library for the figure scripts), and
  `tools/verify_binary.py` runs a generated config through both moment engines, so a lost
  sympy fails there, not in a run.

- **Linux is built inside `quay.io/pypa/manylinux_2_28_*` (glibc 2.28), not on the runner.**  The
  HPC login node is Rocky Linux 9.6 / **glibc 2.34**, so a binary built on `ubuntu-22.04` (2.35)
  or `ubuntu-24.04` (2.39) does not start there.  The CI proves the floor twice: `objdump -T` over
  every bundled ELF for its highest `GLIBC_` symbol, then the packed tarball run in a bare
  `rockylinux:9` container with no Python installed.
- **macOS x86_64 is deliberately absent.**  `llvmlite` has shipped no Intel-mac wheel since
  0.46.0, so `sh4oqs` could not be built there at all, and Apple drops x86 with macOS 28; one
  platform set for the three drivers is worth more than a dying architecture.  The arm64 bundle
  needs macOS 14 (the wheel tags pip resolves on the macOS 15 runner).
- **Publishing.**  `.github/workflows/binaries.yaml` runs when the `CI` workflow finishes **green
  on `main`** (a broken commit cannot publish a binary) and on manual dispatch.  Each build is a
  release tagged `bin-<sha7>` — the tag *is* the commit, so source and binary cannot drift —
  holding the tarball, its `.sha256`, and `moments-<platform>.json`.  Releases, not workflow
  artifacts: this repository is private, and three 50–80 MB assets per build would consume the
  500 MB artifact allowance on the first run.
- **The build pins `mpmath==1.3.0`** for this driver.  The moment engines hand `mpmath` to
  their joblib workers and mpmath 1.4 cannot be pickled (see *Conventions and pitfalls*), so
  the frozen binary would break `-njobs -1` even though `requirements.txt` floats to 1.4.x.
- **Fetching.**  `bash tools/fetch-binaries.sh moments [-p PLATFORM]... [ref]` derives the tag
  from `git rev-parse` and downloads through the proxy: by default all three platforms into
  `./dist/` (gitignored), with `-p` to restrict.  Every asset is checksum-verified against its
  `.sha256`, its manifest sha must equal the commit, the archive must contain `moments/moments`,
  and `file` must report the platform's machine type — which catches a swapped upload without
  executing it.  Only the **host** asset is extracted to `dist/moments/` and run (`--version`
  and the numeric verifier, restoring the previous bundle on failure); a foreign asset's runtime proof is the
  CI run and, for `linux-x64`, the push below.  A commit with no release (a tools- or docs-only
  change builds none) falls back to the newest `bin-*` release and prints the sha it received.
- **Pushing to the cluster.**  `bash tools/push-binaries.sh moments [ref]` fetches `linux-x64`,
  uploads it with `source/config`, extracts in `~/oqs-bin` with up to three attempts (the login
  node killed `tar` mid-extraction twice), runs `--version` and the verifier there and closes
  the connection.  Manual only; it never runs in CI.

**The rule.**  A *fundamental* change is one that can change what the frozen bundle **computes or
writes** (the `.npz` path): a driver the bundle freezes, a library module on its import graph, a
`config/`, or the requirements.  It is not finished until the `CI` run on `main` is
green, the `bin-<sha7>` release exists for that commit, and `fetch-binaries.sh` has downloaded it
into `dist/` with a passing numeric check.  `*.md` is not fundamental; neither is
plotting and layout — `source/FIG*.py`, the `talks` plotting library, `library/corrmat.py`,
`library/corrmat_page.py` and `library/mre.py` are on no frozen driver's import graph (the
entrypoints are `moments`, `dmrg`, `sh`), so a change there is verified locally instead: regenerate
the PDF, then `latexmk` with 0 overfull and 0 undefined, and CI runs only `syntax`.  The
report quotes the sha and the verification line.

On the cluster: copy `dist/moments-linux-x64.tar.gz` and the configs into the home directory,
extract the tarball, and put the YAMLs where `-config-dir` points (or in a `config/` beside the
`moments/` directory, which the frozen binary finds on its own).  Run
`python3 verify_binary.py moments moments/moments` once on the login node, then
`./moments/moments -prefix A-base_line -nproc …` inside Slurm jobs.  The bundle needs no Python, no
network and no modules; `-outdir` redirects the data tree, and `-njobs -1` reads
`SLURM_CPUS_PER_TASK`/`SLURM_JOB_CPUS_PER_NODE` instead of the whole node.

**Measured (2026-11-12, macOS 27 arm64, Python 3.14.7)** — after the compute-only trimming the
tarballs are 35 MB (`moments`), 32 MB (`dmrg`) and 57 MB (`sh`) (59/60/152 MB unpacked), and each
frozen verification reproduces the source-run value (relative deviation 1.0e-13, 6.1e-10,
1.9e-14).  The Linux side is measured too: the workflow's bare `rockylinux:9` run passes, and on
the cluster itself (Rocky 9.6, glibc 2.34, login node) the `linux-x64` bundle reports its commit
sha and passes the numeric verification.

## Data generation and data releases

Data are generated on the HPC cluster (reachable only on the campus network),
not by a GitHub Actions workflow.  The old data workflows were retired; CI is
limited to the tests, the environment, and the frozen binaries.  Use the frozen
binary pushed with `tools/push-binaries.sh` and `hpc-job` for the production
runs, and bring the resulting `output/data/<scenario>/` archives back into the
local gitignored `source/output/data/` tree for inspection.

A **verified** run is not a release.  A request to generate or regenerate a
scenario only produces the local archives; never publish data unless the user
explicitly asks for a new data release (after a full A-G regeneration the agent
may ask whether to release it).

```bash
bash tools/release-data.sh --plan       # validate and list the seven scenarios
bash tools/release-data.sh --pack       # build dist/data-YYYYMMDD/ + SHA256SUMS
bash tools/release-data.sh --release    # publish the data-YYYYMMDD release
bash tools/fetch-data.sh                # fetch newest data-* release locally
```

`release-data.sh` packs only the seven production scenarios `A-base_line`,
`B-no_bias`, `C-fast_bath`, `D-slow_bath`, `E-lowT`, `F-highT`,
`G-linear_quad`, excluding test prefixes (`A-base_line_n46` and the like) and
labelled experiment archives.  Each scenario is one `<scenario>.zip` holding
the canonical `corrmat*.npz` archives (including `corrmat_heom.npz`,
`corrmat_pade_orders.npz` and `corrmat_bary_orders.npz`), `moments.*.npz` and `bathker.npz`; the scan JSONs
(`pade_scan_results.json`, `bary_scan.json`) and `SHA256SUMS` ride beside the
zips in the same release.  Data releases are tagged `data-YYYYMMDD` (with `-N`
on a same-day collision), parallel to the `bin-<sha7>` binary releases.
`fetch-data.sh` selects the newest `data-*` release by date, never GitHub's
`latest` (which may be a binary release).

## Git style

See the global `repo-rules` skill: `type(scope): short summary`, commit only when asked, never
commit secrets or `output/`, and after every push check and report the run (Dependabot PRs are
merged once green; other PRs go to the user).

