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

`REJECTED.md` at the root is the record of every rejected method -- what was tried,
the mechanism of failure, the measured numbers -- and it is the only thing a removed method may not
take with it.  The user-facing README is at the repository root (`README.md`; the code underneath is
described there with root-relative links, and the drivers run from `./source`). Running
scripts in `./source`:

- `moments.py` — compute the moments for the four cases in both projections
  (`moments.<method>.{mat,scl}.npz`, one array per case under its case name) with either
  engine, selected by `-method`: `block_sp` (default; the block-sparse Liouvillian in the
  truncated bath-string basis), `symbolic` (the symbolic hierarchy), or `cayley` (Cayley
  moments of the same block-sparse generator, by one shifted solve per order); all engines write
  into `output/data/<name>/`.  `-prefix` takes the configs to run — names, `.yaml` paths or
  glob patterns such as `'config/*.yaml'`, expanded by the driver — and `-config-dir DIR` says
  where bare names live (`./config` by default).  Two diagnostic overrides serve a high-order
  run: `-nmax N` replaces the Padé-derived moment order (the `K_max` default follows as `d*N`,
  and the bath-kernel archive keeps the Padé order) and `-outdir DIR` redirects the archives
  (the run directory itself for one config, the root for several).
  The four scalar cases then the four tensorial cases run as
  `-nproc` independent processes (default 4; `min(nproc, #cases)` workers per group), each
  using `-njobs` inner joblib workers (default `-1`: share the cores over the cases in
  each group, `cpu // min(nproc, #cases)`; pass `-njobs 1` for the fastest multi-case run,
  as nested joblib adds overhead).  `-version` prints the build identity (git sha, interpreter,
  loaded dependency versions) identifies a binary; the frozen artifacts are verified by
  `tools/verify_binary.py`, which drives them through their normal flags.  Each worker returns its moments and the driver writes the
  two archives once, after both groups, so no two processes write the same file.  `-time`
  (benchmark mode) forces a serial engine and stores the per-order timing as
  `timing_<case>` `(n_orders+1, 3)` = `[order, cpu_s, wall_s]` (order 0 the setup).  It also
  writes the four bath-kernel families to
  `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`, `eta_q_01`, `eta_c`); the
  Cayley engine additionally writes its diagnostics to
  `output/data/<prefix>/cayley_meta.json` (shift, convention, solve residuals, moment and
  Cayley growth factors).
- `check.py` — compares `output/data/<prefix>/moments.block_sp.{scl,mat}.npz` against
  `moments.symbolic.{scl,mat}.npz` in the same directory, over the four cases and both
  projections, using the scale-invariant per-order relative error; both archives are made
  with `python moments.py -prefix <p>` (one per `-method`).
- `cayley.py` — Cayley reconstruction driver: reads a moments archive (`-method`), builds the
  Cayley moments (from the `[M-1/M]` Padé resolvent for the ordinary engines, or takes the
  stored ones for `-method cayley`), reconstructs the correlation function by the reduced
  generator `G_M = gamma (T_M + I)(T_M - I)^{-1}` and by the Laguerre series, and writes
  `output/data/<prefix>/cayley_red.npz` (`red_<case>`/`lag_<case>`) plus
  `output/cayley_report.{json,md}` with the errors against HEOM and against the Padé MKCT
  matrix.  `-gamma` sets the physical Cayley scale, `-M` the reduced order, `-dt` the time
  step.
- `check_cayley.py` — Cayley regressions: `--unit` (closed-form algebra against a synthetic
  three-pole resolvent), `--engine` (the block-sparse Cayley moments: normalisation, the
  binomial identity with the exact shifted inverse moments, the `W_tau = -U_gamma` relation,
  the large-`gamma` asymptotics, the resolvent-route convergence and the growth diagnostic),
  `--dressed` (the dressed hierarchy and its 4x4 basis matrix against exact diagonalization),
  `--chain` (the star-to-chain mapping), `--mps` (the MPS/TEBD kernel against exact
  diagonalization: round trip, canonical form, compression, and the chain quench) and
  `--prefix NAME` (archive integrity: `C(0) = 1`, finiteness, HEOM error).
- `cdfit.py` — CDF driver: solves the matrix GQME with the memory kernel reconstructed as **one**
  rational function of time for the whole 4x4 kernel (one shared pole set, numerators from the Pade
  equations) and writes `corrmat_cdfit.npz` in the usual grouped schema; a front end to
  `mkct.py -method cdfit`, which owns the run list, the case styles and the archive writing.  `-prefix`
  restricts it to one config, `-moments` selects the moment archive (`block_sp` by default) and
  `-nmax N` is the **single CF parameter**: consume the first `N` moments (default: the whole
  archive), the denominator degree being chosen inside the family.
- `cdfit_scan.py` — the CF convergence scan: one solve per number of moments consumed, scored like the
  Pade scan, writing `output/cdfit_scan.{json,md}` (`{prefix: [{N_mom, E, tf, converged, degree,
  delta, pole_shift, stationary}]}`, `E` null when infeasible).  `--baseline` regenerates the
  reference pair scan under the same series convention into `output/cdfit_baseline.{json,md}`;
  `FIG6@cf_conv.py -scan PATH` reads either (its default stays the production cache).
- `bary.py` — the **shared barycentric kernel driver**: a front end to `mkct.py` (`-method bary`,
  same run list, case styles and archive writing), writing `output/data/<prefix>/corrmat_bary.npz`
  in the grouped schema so `FIG0`/`FIG4`/`FIG3` pick it up once `bary` is in `corrmat.METHODS`.
  `-degrees L1 L2 ...` caches `corrmat_bary_degrees.npz` at the full moment set (one `(t, C)` under
  `L<degree>`), and `-depths ... -fixed-l L` caches `corrmat_bary_fixedL.npz` with the denominator
  held instead of following the rule.  `-depths N1 N2 ...` instead caches the matrix at those depths as `corrmat_bary_orders.npz`
  (one `(t, C)` under `N<depth>`, the `corr_cdfit_orders.npz` convention) for `FIG9`, without
  touching the production archive.  `-nmax` is the single knob and `-moments symbolic` is needed for
  `CF-verification`, whose archive
  ships only `qhm` in the symbolic engine (both `bary.py` and `cdfit.py` filter the run list through
  `mkct.cases_present`, or they raise `KeyError` on the second case).  Measured read back from the
  archives at the production `dt = 1e-3`: `A-base_line` 0.615 % (fitted 0.580), `E-fast_bath`
  0.763 % (0.876), `CF-verification` 0.368 % (0.282), with `C(0) = I` exactly.
- `bary_scan.py` — the scan of the shared barycentric denominator: the **degree ladder**
  (`L` over the admissible range at the full moment set) and the **depth ladder** (`N_mom` with the
  degree rule applied), both through the production march and the matrix Frobenius metric, plus the
  scalar autocorrelation at three orders.  Writes `output/bary_scan.json`.  Measured: the ladder has
  an optimum (`A-base_line` 0.634 % at `L = 14`, `E-fast_bath` 0.727 % at `L = 14`,
  `CF-verification` 0.198 % at `L = 19`), and past it the error rises — more poles fit the samples
  and extrapolate worse.  The depth ladder falls from `86.9 %` at `N = 20` to `0.755 %` at `N = 24`
  on the reference scenario while the chosen degree grows (`L = 3 -> 14`).
- `check_cdfit.py` — CF regressions: `--unit` (a synthetic common-denominator matrix kernel with three
  poles and a quadratic numerator: the Pade denominator recovers the poles, a degree one short does
  not, the vector fit recovers the common pole set, the shared denominator reproduces the kernel and
  satisfies the Pade equations), `--engine` (the Taylor vector against `deriv_Kn_recursive`,
  `K(0) = Omega_2 - Omega_1**2`, the elementwise denominator's Pade equations, the active support,
  the growth/terminator read-out, the rescaling round trip), `--bary` (the shared
  barycentric denominator: every live element found, the single weight vector, the
  recovered degree against a synthetic three-pole kernel, and a degree one short
  failing), `--bary-prefix NAME` (the written `corrmat_bary.npz`: existence, `C(0) = I`
  and the matrix/scalar HEOM errors; it needs `output/data`, so it is a local check and is not in
  CI), `--jfraction` (the rotation, the guarded
  Hankel, the synthetic three-atom Gauss rule, the kernel's `K(0) = -beta_1`, the unordered-element
  flag, and the vector recursion against the moment coefficients) and `--prefix NAME` (archive
  integrity, `C(0) = 1`, HEOM error, the rotation defect and the level count).
- `dressed.py` — thermally dressed Cayley hierarchy for the quantum harmonic case: discretizes
  the Ohmic bath (`-N` nodes, `-factor * omega_C` cutoff), builds the Hilbert-Schmidt
  orthonormal doubled-oscillator hierarchy (`-K` total degree), and compares the direct
  propagation, the Cayley reduced-generator reconstruction and the Laguerre reconstruction of
  the `sigma_x` autocorrelation against HEOM and against the Padé MKCT.  Writes
  `output/data/<prefix>/corr_cayley_dressed.npz` (`qhm`) and
  `output/dressed_report@<prefix>.{json,md}`.  ``-corrmat`` builds the full 4x4 basis correlation matrix
  (the four initial states `phi_k^dagger` and the four readouts `Tr[phi_j .]`, normalised to
  `C(0) = I` in the `reference.py` convention), writes `corrmat_cayley_dressed.npz` (the `qhm`
  page for `FIG0`/`FIG3`) and the Frobenius error against HEOM; the bath discretization error
  is part of the residual, so the direct and reconstructed columns are the meaningful
  comparison.  Only the quantum harmonic case is covered (the anharmonic and classical baths
  are not Gaussian), and the method is registered as `cayley_dressed` (drawn by `FIG0` and, on
  the QHM body, by `FIG3`; `FIG4` skips it because it requires all four cases).  At N=12, K=3
  the 4x4 matrix is 43 % off HEOM on the reference scenario (20 % over t <= 4)
  and 41 % on `I-weak_coupling` (lambda = 0.25, 20 % over t <= 4); the two-mode
  exact-diagonalization errors are 2.4e-2 / 4.4e-3 / 7.9e-4 at K = 4 / 6 / 8.  The residual is
  dominated by the **total-degree truncation**, not by the bath resolution: the
  discrete-bath pure-dephasing deviation from the exact continuum is 5.9e-2 at N=12
  (the long-time recoil reaches 0.37 for the weaker coupling, where N modes alias the
  continuum), and the truncated hierarchy relaxes to a non-thermal stationary state
  (0.33/0.47 versus the HEOM 0.25/0.75).  The method is therefore a short-time/few-mode
  diagnostic; `cayley_dressed` is deliberately absent from `compare@` and is drawn only as the
  standalone `corrmat-cayley_dressed@` page.  The degree wall is what the star-to-chain mapping
  (`moment/chain.py`, validated) prepares for a bond-dimension (MPS/TDVP) truncation.
- `FIG0@corrmat.py` — the basis correlation matrix of one method (the page itself lives in
  `library/corrmat_page.py`, shared with `FIG9`): reads
  `output/data/<prefix>/corrmat_<method>.npz` (matrix MKCT from `mkct.py`, or the FSSH/MASH
  archive written by the surface-hopping driver) and draws the 4x4 grid of `C_ij(t)` elements,
  real (blue) and imaginary (red), one page per case, as
  `output/figures/corrmat-<method>@<prefix>.pdf` (the supporting-
  information figure style of the tensorial MKCT); every method whose matrix is present in
  the data directory is drawn (`mkct`, `fssh`, `mash`, `dmrg`; grouped or per-case), and
  methods without an archive are skipped.  This repository keeps the canonical copy and
  draws `mkct` only (the SH/DMRG data are not linked here); the public repos run their
  synced copy for their own methods.  Each panel
  carries its `C_ij(t)` tag in the same rounded box as the `\Re`/`\Im` tags, at the
  south-east corner.  `-label TAG` selects a tagged run and `-tmax T` overrides the axis
  window (default: the config `tf`), which is how a run that stops earlier — or one extended
  beyond `tf` — is drawn on its own range; the file is then suffixed `_t<T>`.
  The panels are square, with the combined bodies' tight `wspace`/`hspace = 0.1` (the shared
  y-axis keeps the y ticks and numbers on the left column only).  All panels share the 4-grid
  y-range (ticks at -1/0/1, limits a hair beyond).  It plots the
  full computed window `[0, xlims[0][1]]`, not the cut of the dynamics figures.  The `qhm`
  page (the first) of every method additionally overlays the HEOM/extDEOM reference `C(t)`
  read from `-ref DIR` (default `.`, the same data directory) in dashed black when it
  exists; the other pages stay method-only.  `-prefix NAME` restricts the run to one
  config.
- `FIG1@cpu_time.py` — the CPU-time comparison of the two engines for `A-base_line`
  (`output/figures/cpu@A-base_line.pdf`; page 1 the 16:1 legend bar, page 2 the 16:9 semilog
  body; colour = case, marker = engine).  It reads the `timing_<case>` arrays of
  `moments.block_sp.mat.npz` and `moments.symbolic.mat.npz`, produced by
  `python moments.py -prefix A-base_line -time` (one per `-method`), and plots the
  accumulated iteration cost with the basis construction excluded.  The source of
  `fig:cputime`.
- `FIG5@stability.py` — the high-order cross-engine check: reads the
  `moments.block_sp.mat.npz` and `moments.symbolic.mat.npz` written at the **same**
  `-nmax` (normally one cluster job per case, `-case` and `-outdir`), collects the cases
  across the per-case archives, and draws `err_n = ||Omega_n^bs - Omega_n^sym||_F /
  ||Omega_n^sym||_F` on a `$\lg$` axis, one 2x2 panel set for the four cases.  The moments
  alternate parity (real at even `n`, purely imaginary at odd `n`), so the two curves are
  the real and the imaginary content: `Re` on the even orders (blue), `Im` on the odd ones
  (red).  Page 1 the 16:1 legend bar, page 2 the 16:9 body;
  `output/figures/stability@A-base_line.pdf`.
- `mkct.py` — MKCT driver: for each prefix it runs the **matrix** path (populations, coherence,
  auto-/cross-correlation) when the matrix moments (`moments.<method>.mat.npz`, case-keyed) exist,
  otherwise the **scalar** path (autocorrelation only) when only the scalar moments
  (`moments.<method>.scl.npz`) exist; `-method {block_sp,symbolic,cayley,cdfit}` selects the engine
  (default `block_sp`), and the mode is resolved per prefix by `resolve_mode`.  `-method cdfit` keeps
  the default engine's moments (`-moments` chooses between `block_sp` and `symbolic`) and replaces
  the Pade kernel by the CF fraction, writing `corrmat_cdfit.npz`; `cdfit.py` is its front end.  Both paths solve
  via the unified `mkct_pade/mkct_solver.py`.  Only the correlation matrix is written, as
  `corrmat_mkct.npz` (one `(t, C)` pair per case under the case name, the time axis as
  `t_<case>`, `C` the `(nt, 4, 4)` basis matrix with `branch = component =
  ("00", "01", "10", "11")` for its two axes), via `fsutils.save_group`.  The scalar path
  writes its single autocorrelation in `corr_mkct.npz`.  The populations, coherences and
  auto-/cross-correlations are contractions of `C` and are rebuilt on the fly by the
  plotting and comparison scripts from `library/corrmat.py`.
- `pade_scan.py` — Padé-order scan driver (QHM vs HEOM): owns the `RUNLIST`, the solver
  settings and the output paths, and calls `mre.py::run` to score
  every admissible order and write `output/pade_scan.{md,json}`.
- Surface-hopping reference: implemented and documented in the companion `sh4oqs`
  repository; `FIG3@reference.py` reads the reference scenario's FSSH matrix from that
  checkout (`-sh`, default `../../sh4oqs/source/output/data`, or `SH_REF_DATA`).  No SH
  data are linked into this repository (the SH figures are drawn in `sh4oqs`).
- `FIG4@robustness.py` — per-method comparison figures, one `<group>@<prefix>.pdf` per
  (`mkct`, `fssh`, `mash`, `dmrg`) group and config; every group present in the data
  directory is drawn and `-ref DIR` is the HEOM/extDEOM reference overlaid on each.  This
  repository keeps the canonical copy and draws `mkct` only; the public repos run their
  synced copy for their own method groups.  Every curve is rebuilt from the
  `corrmat_*.npz` archives with `library/corrmat.py`.  A group that holds only some of the
  four cases (e.g. `cayley_dressed`, quantum harmonic only) draws its reduced pages from the
  cases present, with the HEOM reference overlaid and the population pairing falling back to
  the case's own style.  A **scalar-only** prefix
  (only `corr_mkct.npz`, from `mkct.py`) gets instead a reduced one-page autocorrelation figure
  (`mkct@<prefix>.pdf`), the population/coherence/cross pages being dropped for lack of data.
- The surface-hopping accuracy is reported as a table, not a figure: the runner
  `../sh4oqs/source/sh_error.py` writes `output/sh_error.json` / `.md` with the relative
  Frobenius error (`||C - C'||_F / ||C'||_F`, %, over `[0, tf]`) of every method against
  HEOM, per demo.  The per-method figures (`mkct@`, `fssh@`, `mash@`, `dmrg@`) are drawn
  from the same metric's inputs in each method's own repository.
- `FIG3@reference.py` — the consolidated reference-scenario comparison figure
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend; page 2 the classical-bath legend;
  page 3 the quantum-family body (HEOM plus the MKCT, Cayley and FSSH archives that exist, for
  `qhm`/`qah`); page 4 the classical-family body (the same for `chm`/`cah`); pages 5–6 the two
  coherence± bodies; page 7 the bath kernels.
  Colour encodes the case and linestyle the method (MKCT solid, Cayley dash-dot, FSSH dashed, HEOM black solid), with one
  legend per family; see `COMPARE_GROUPS` / `LEGEND_QUANTUM` / `LEGEND_CLASSICAL`.  A method enters
  only when its `corrmat_<method>.npz` is present: the current `A-base_line` data hold MKCT and
  FSSH, so the drawn figure has those two and HEOM, and `mkct.py -method cayley` adds the Cayley
  curves.  All curves are rebuilt from the `corrmat_*.npz` archives
  (`library/corrmat.py`).  A scalar-only prefix gets a reduced one-page MKCT-autocorrelation figure instead.
- `FIG2@pade_conv.py` — Padé-convergence figure for the reference scenario: takes the displayed orders
  from the Padé-order scan (`output/pade_scan_results.json`) via the explicit `PICKS` list (falling
  back, when `PICKS` is None, to the best-ranked pair plus two others spanning the bounded error
  range), solves the QHM GQME at those orders, saves
  `output/data/<prefix>/{corr,xorr}_pade.npz` (one array per displayed order under the key `"m/n"`,
  via `save_group`), and writes
  `output/figures/pade@<prefix>.pdf`: page 1 the legend bar, page 2 the
  auto-/cross-correlation Re/Im grid (left) beside the square reference-scenario error matrix with
  its colour bar (right; best pair starred, selected orders boxed), all overlaying the HEOM
  reference.
- `FIG6@cdfit_conv.py` — convergence of the memory kernel against the number of moments consumed: reads
  the cached scan (`output/pade_scan_results.json`, no solve is repeated) and draws, per
  configuration, the diagonal Padé `[m/m]` and the *best-so-far* envelope (the smallest error any
  admissible pair reaching at most `N` moments achieves, i.e. what the two-parameter scan buys when
  it may look at the answer), on a log error axis capped at the scan's own `1e3 %` cutoff with the
  off-scale diagonal points counted in the axes.  When `output/cdfit_scan_results.json` exists (written
  by `cdfit_scan.py`) the cdfit curve joins the same axes, one series per configuration.  Page 1 the
  16:1 legend bar, page 2 the 16:9 body, written as `output/figures/cdfit_conv@<first-prefix>.pdf`;
  `-prefix`/`-prefix2` choose the two configurations (default `A-base_line`, `E-fast_bath`) and
  `-scan PATH` the Padé cache the diagonal and envelope are read from (default the production scan;
  `output/cdfit_baseline_results.json` is the corrected-series one, the like-for-like comparison).  The
  name is `cdfit_conv@`, not `cdfit@`: `FIG4@robustness.py` names every per-method figure
  `<method>@<prefix>.pdf` and the method is registered as `cdfit`.
- `FIG7@cdfit_bench.py` — the CF benchmark page, the one-dimensional analogue of `FIG2@pade_conv.py`:
  the auto-/cross-correlation Re/Im grid at a few depths (left, HEOM underneath) beside the **error
  against the moments consumed** (right, a curve rather than a heatmap, with the corrected-series
  diagonal and two-parameter envelope on the same abscissa and the selected depths starred).  The
  depths are the `PICKS` list or, when it is None, the best plus two others spanning the observed
  error (`-picks` overrides both); the curves are re-solved and cached as
  `corr_cdfit_orders.npz`/`xorr_cdfit_orders.npz`, one `(t, y)` pair per depth under `N<depth>`.  Page 1
  the 16:1 legend bar (the correlation curves only, as in `FIG2`; the error curves are labelled
  inside their panel), page 2 the 16:9 body, written as `output/figures/cdfit_bench@<prefix>.pdf`.
  `-prefix`/`-method` choose the config (default `A-base_line`) and the moment archive.
- `FIG8@bary_conv.py` — the shared barycentric denominator's convergence, three panels on one page:
  (a) error against the degree `L` at the full moment set (the ladder has a **minimum**, starred,
  with the fitted method's error as a dotted reference), (b) error against the moments consumed with
  the degree the rule chose printed at the last depth, and (c) the deviation of the scalar
  autocorrelation from HEOM at `L = 13, 14, 18` — below, at and above the optimum — which is the
  visual form of (a).  Reads `output/bary_scan.json`, repeats no solve.  The error panels are clipped
  to `ERR_LO..ERR_HI` with out-of-band points pinned to the edge and ringed, because the shallow end of
  the ladder spans ten decades and an unclipped axis flattens the region the figure is about.
  Page 1 the 16:1 legend bar, page 2 the body, written as `output/figures/bary_conv.pdf`.
- `FIG10@bary_degree.py` — the **degree ladder in the `corrmat` page format**: the same 4x4 grid
  with one curve per denominator degree at the full moment set, `L = 12, 14, 20` on the reference
  scenario (7.09 %, **0.615 %**, 13.7 %) and on the fast bath (44.6 %, **0.763 %**, 28.4 %).  It
  exists to state the opposite of `FIG9` on purpose: the error has an interior optimum in `L`, so
  `L` is not a knob -- the method carries one parameter, `N`, and the rule `L = N - 11` places the
  degree.  The legend leads with `N = 25 (fixed)`, so the control is stated inside the figure.  Two pages
  (Re, Im), written as `output/figures/corrmat-bary-degree@<prefix>.pdf`, and
  `output/bary_degree@<prefix>.md` also carries the third measurement: `L` fixed at 14 with `N`
  growing, which is monotone on the fast bath (19.4, 12.8, 9.24, 0.851, 0.763 % for
  `N = 18 ... 25`) and nearly so on the reference scenario (4.88, 5.31, 4.30, 1.27, 0.615).  That
  separates "more information" from "the rule catching up": at `N = 20` the rule picks `L = 9`
  (86.8 %) where `L = 14` gives 5.3 %, so the coarse end of `FIG9` is rule-driven, not
  information-driven.
- `FIG9@bary_depth.py` — the **depth ladder in the `corrmat` page format**, drawn twice because the
  rule `L = N - 11` couples the two quantities:
  - default (controlled): `N` runs and the denominator is held at `-fixed-l` (13); draws `N = 16,
    18, 20, 22, 24` and the table keeps `N = 25` too.  Reads `corrmat_bary_fixedL.npz`, writes
    `output/figures/corrmat-bary-fixedL@<prefix>.pdf` and `output/bary_depth@<prefix>.md` (one table
  section per case; `E` against HEOM for `qhm`, self-consistency `sc` -- the relative change of `C`
  between consecutive depths, reference-free and **not** an error -- for the rest).
  - `-rule` (coupled, the shipped behaviour): `N` runs and `L` follows the rule.  Reads
    `corrmat_bary_orders.npz`, writes `output/figures/corrmat-bary-depth-rule@<prefix>.pdf`.
  **Page map: page 1 the 16:1 legend bar (`pltools.GridPlt._legend_bar`, no title, so its height is
  the house `W/16` of the other figures), then one body page per case (`qhm`, `qah`, `chm`, `cah`),
  each with `Re` solid and `Im` at `corrmat_page.IM_ALPHA` (0.45).**  The four cases are the physical
  ones, not four methods; `corrmat_heom.npz` holds `qhm` only -- `reference.py` computes the
  quantum-harmonic matrix and nothing else -- so the `HEOM` overlay and the `E` column exist on the
  `qhm` page only, and the other three carry the five curves alone.  The entries are only the moving value (`N = 16`) plus
  `{\ttfamily HEOM}`, with no error and no word "fixed"; the **control is the page tag**, in
  typewriter where `Re` used to sit (`\texttt{L = 13}`, or `\texttt{L = N - 11}` for the coupled
  case).  Because both parts share the body page, the *caption* must state the solid/faded convention
  — the figure no longer carries a Re/Im key.  The numbers live in the table, one source for the
  caption.  Measured at `L = 13`: `A-base_line` 46.9, 3.64, 4.70, 2.75,
  0.740 % and `E-fast_bath` 45.8, 18.4, 8.79, 5.79, 0.923 %.  The ladder is a **step then flat**, not
  a gradual convergence: at `L = 12` it drops from 46.9 % to 5.56 % between `N = 15` and `N = 16` and
  barely moves after, because at `N = L + 3` the elementwise sample source has a single numerator
  coefficient.  That is why only the knee separates visually and the table carries the rest.
- `FIG10@bary_degree.py` — the **degree ladder in the `corrmat` page format**: `L` runs at fixed `N`
  on the same grid, same page map (bar without title, then one combined Re/Im page per case),
  entries `L = 12, 13, 14, 18, 20`, tag `\texttt{<case>} $\cdot$ $N$ = 25`.  Measured `A-base_line` 7.09, 2.07, **0.615**, 6.15, 13.7 % and
  `E-fast_bath` 44.6, 2.05, **0.763**, 14.7, 28.4 %: the error has an interior minimum, so `L` is not
  a knob.  This is the figure with five visibly distinct curves; the depth figure cannot have them.
  `output/bary_degree@<prefix>.md` also carries the `L = 13`, `N`-varying table.
- `bary.py` — the **shared barycentric kernel driver**: a front end to `mkct.py` (`-method bary`,
  same run list, case styles and archive writing), writing `output/data/<prefix>/corrmat_bary.npz`
  in the grouped schema so `FIG0`/`FIG4`/`FIG3` pick it up once `bary` is in `corrmat.METHODS`.
  `-degrees L1 L2 ...` caches `corrmat_bary_degrees.npz` at the full moment set (one `(t, C)` under
  `L<degree>`), and `-depths ... -fixed-l L` caches `corrmat_bary_fixedL.npz` with the denominator
  held instead of following the rule.  `-depths N1 N2 ...` instead caches the matrix at those depths as `corrmat_bary_orders.npz`
  (one `(t, C)` under `N<depth>`, the `corr_cdfit_orders.npz` convention) for `FIG9`, without
  touching the production archive.  `-nmax` is the single knob and `-moments symbolic` is needed for
  `CF-verification`, whose archive
  ships only `qhm` in the symbolic engine (both `bary.py` and `cdfit.py` filter the run list through
  `mkct.cases_present`, or they raise `KeyError` on the second case).  Measured read back from the
  archives at the production `dt = 1e-3`: `A-base_line` 0.615 % (fitted 0.580), `E-fast_bath`
  0.763 % (0.876), `CF-verification` 0.368 % (0.282), with `C(0) = I` exactly.
- `bary_scan.py` — the scan of the shared barycentric denominator: the **degree ladder**
  (`L` over the admissible range at the full moment set) and the **depth ladder** (`N_mom` with the
  degree rule applied), both through the production march and the matrix Frobenius metric, plus the
  scalar autocorrelation at three orders.  Writes `output/bary_scan.json`.  Measured: the ladder has
  an optimum (`A-base_line` 0.634 % at `L = 14`, `E-fast_bath` 0.727 % at `L = 14`,
  `CF-verification` 0.198 % at `L = 19`), and past it the error rises — more poles fit the samples
  and extrapolate worse.  The depth ladder falls from `86.9 %` at `N = 20` to `0.755 %` at `N = 24`
  on the reference scenario while the chosen degree grows (`L = 3 -> 14`).
- `check_cdfit.py` — CF regressions: `--unit` (a synthetic common-denominator matrix kernel with three
  poles and a quadratic numerator: the Pade denominator recovers the poles, a degree one short does
  not, the vector fit recovers the common pole set, the shared denominator reproduces the kernel and
  satisfies the Pade equations), `--engine` (the Taylor vector against `deriv_Kn_recursive`,
  `K(0) = Omega_2 - Omega_1**2`, the elementwise denominator's Pade equations, the active support,
  the growth/terminator read-out, the rescaling round trip), `--bary` (the shared
  barycentric denominator: every live element found, the single weight vector, the
  recovered degree against a synthetic three-pole kernel, and a degree one short
  failing), `--bary-prefix NAME` (the written `corrmat_bary.npz`: existence, `C(0) = I`
  and the matrix/scalar HEOM errors; it needs `output/data`, so it is a local check and is not in
  CI), `--jfraction` (the rotation, the guarded
  Hankel, the synthetic three-atom Gauss rule, the kernel's `K(0) = -beta_1`, the unordered-element
  flag, and the vector recursion against the moment coefficients) and `--prefix NAME` (archive
  integrity, `C(0) = 1`, HEOM error, the rotation defect and the level count).
- `dressed.py` — thermally dressed Cayley hierarchy for the quantum harmonic case: discretizes
  the Ohmic bath (`-N` nodes, `-factor * omega_C` cutoff), builds the Hilbert-Schmidt
  orthonormal doubled-oscillator hierarchy (`-K` total degree), and compares the direct
  propagation, the Cayley reduced-generator reconstruction and the Laguerre reconstruction of
  the `sigma_x` autocorrelation against HEOM and against the Padé MKCT.  Writes
  `output/data/<prefix>/corr_cayley_dressed.npz` (`qhm`) and
  `output/dressed_report@<prefix>.{json,md}`.  ``-corrmat`` builds the full 4x4 basis correlation matrix
  (the four initial states `phi_k^dagger` and the four readouts `Tr[phi_j .]`, normalised to
  `C(0) = I` in the `reference.py` convention), writes `corrmat_cayley_dressed.npz` (the `qhm`
  page for `FIG0`/`FIG3`) and the Frobenius error against HEOM; the bath discretization error
  is part of the residual, so the direct and reconstructed columns are the meaningful
  comparison.  Only the quantum harmonic case is covered (the anharmonic and classical baths
  are not Gaussian), and the method is registered as `cayley_dressed` (drawn by `FIG0` and, on
  the QHM body, by `FIG3`; `FIG4` skips it because it requires all four cases).  At N=12, K=3
  the 4x4 matrix is 43 % off HEOM on the reference scenario (20 % over t <= 4)
  and 41 % on `I-weak_coupling` (lambda = 0.25, 20 % over t <= 4); the two-mode
  exact-diagonalization errors are 2.4e-2 / 4.4e-3 / 7.9e-4 at K = 4 / 6 / 8.  The residual is
  dominated by the **total-degree truncation**, not by the bath resolution: the
  discrete-bath pure-dephasing deviation from the exact continuum is 5.9e-2 at N=12
  (the long-time recoil reaches 0.37 for the weaker coupling, where N modes alias the
  continuum), and the truncated hierarchy relaxes to a non-thermal stationary state
  (0.33/0.47 versus the HEOM 0.25/0.75).  The method is therefore a short-time/few-mode
  diagnostic; `cayley_dressed` is deliberately absent from `compare@` and is drawn only as the
  standalone `corrmat-cayley_dressed@` page.  The degree wall is what the star-to-chain mapping
  (`moment/chain.py`, validated) prepares for a bond-dimension (MPS/TDVP) truncation.
- `FIG0@corrmat.py` — the basis correlation matrix of one method (the page itself lives in
  `library/corrmat_page.py`, shared with `FIG9`): reads
  `output/data/<prefix>/corrmat_<method>.npz` (matrix MKCT from `mkct.py`, or the FSSH/MASH
  archive written by the surface-hopping driver) and draws the 4x4 grid of `C_ij(t)` elements,
  real (blue) and imaginary (red), one page per case, as
  `output/figures/corrmat-<method>@<prefix>.pdf` (the supporting-
  information figure style of the tensorial MKCT); every method whose matrix is present in
  the data directory is drawn (`mkct`, `fssh`, `mash`, `dmrg`; grouped or per-case), and
  methods without an archive are skipped.  This repository keeps the canonical copy and
  draws `mkct` only (the SH/DMRG data are not linked here); the public repos run their
  synced copy for their own methods.  Each panel
  carries its `C_ij(t)` tag in the same rounded box as the `\Re`/`\Im` tags, at the
  south-east corner.  `-label TAG` selects a tagged run and `-tmax T` overrides the axis
  window (default: the config `tf`), which is how a run that stops earlier — or one extended
  beyond `tf` — is drawn on its own range; the file is then suffixed `_t<T>`.
  The panels are square, with the combined bodies' tight `wspace`/`hspace = 0.1` (the shared
  y-axis keeps the y ticks and numbers on the left column only).  All panels share the 4-grid
  y-range (ticks at -1/0/1, limits a hair beyond).  It plots the
  full computed window `[0, xlims[0][1]]`, not the cut of the dynamics figures.  The `qhm`
  page (the first) of every method additionally overlays the HEOM/extDEOM reference `C(t)`
  read from `-ref DIR` (default `.`, the same data directory) in dashed black when it
  exists; the other pages stay method-only.  `-prefix NAME` restricts the run to one
  config.
- `FIG1@cpu_time.py` — the CPU-time comparison of the two engines for `A-base_line`
  (`output/figures/cpu@A-base_line.pdf`; page 1 the 16:1 legend bar, page 2 the 16:9 semilog
  body; colour = case, marker = engine).  It reads the `timing_<case>` arrays of
  `moments.block_sp.mat.npz` and `moments.symbolic.mat.npz`, produced by
  `python moments.py -prefix A-base_line -time` (one per `-method`), and plots the
  accumulated iteration cost with the basis construction excluded.  The source of
  `fig:cputime`.
- `FIG5@stability.py` — the high-order cross-engine check: reads the
  `moments.block_sp.mat.npz` and `moments.symbolic.mat.npz` written at the **same**
  `-nmax` (normally one cluster job per case, `-case` and `-outdir`), collects the cases
  across the per-case archives, and draws `err_n = ||Omega_n^bs - Omega_n^sym||_F /
  ||Omega_n^sym||_F` on a `$\lg$` axis, one 2x2 panel set for the four cases.  The moments
  alternate parity (real at even `n`, purely imaginary at odd `n`), so the two curves are
  the real and the imaginary content: `Re` on the even orders (blue), `Im` on the odd ones
  (red).  Page 1 the 16:1 legend bar, page 2 the 16:9 body;
  `output/figures/stability@A-base_line.pdf`.
- `mkct.py` — MKCT driver: for each prefix it runs the **matrix** path (populations, coherence,
  auto-/cross-correlation) when the matrix moments (`moments.<method>.mat.npz`, case-keyed) exist,
  otherwise the **scalar** path (autocorrelation only) when only the scalar moments
  (`moments.<method>.scl.npz`) exist; `-method {block_sp,symbolic,cayley,cdfit}` selects the engine
  (default `block_sp`), and the mode is resolved per prefix by `resolve_mode`.  `-method cdfit` keeps
  the default engine's moments (`-moments` chooses between `block_sp` and `symbolic`) and replaces
  the Pade kernel by the CF fraction, writing `corrmat_cdfit.npz`; `cdfit.py` is its front end.  Both paths solve
  via the unified `mkct_pade/mkct_solver.py`.  Only the correlation matrix is written, as
  `corrmat_mkct.npz` (one `(t, C)` pair per case under the case name, the time axis as
  `t_<case>`, `C` the `(nt, 4, 4)` basis matrix with `branch = component =
  ("00", "01", "10", "11")` for its two axes), via `fsutils.save_group`.  The scalar path
  writes its single autocorrelation in `corr_mkct.npz`.  The populations, coherences and
  auto-/cross-correlations are contractions of `C` and are rebuilt on the fly by the
  plotting and comparison scripts from `library/corrmat.py`.
- `pade_scan.py` — Padé-order scan driver (QHM vs HEOM): owns the `RUNLIST`, the solver
  settings and the output paths, and calls `mre.py::run` to score
  every admissible order and write `output/pade_scan.{md,json}`.
- Surface-hopping reference: implemented and documented in the companion `sh4oqs`
  repository; `FIG3@reference.py` reads the reference scenario's FSSH matrix from that
  checkout (`-sh`, default `../../sh4oqs/source/output/data`, or `SH_REF_DATA`).  No SH
  data are linked into this repository (the SH figures are drawn in `sh4oqs`).
- `FIG4@robustness.py` — per-method comparison figures, one `<group>@<prefix>.pdf` per
  (`mkct`, `fssh`, `mash`, `dmrg`) group and config; every group present in the data
  directory is drawn and `-ref DIR` is the HEOM/extDEOM reference overlaid on each.  This
  repository keeps the canonical copy and draws `mkct` only; the public repos run their
  synced copy for their own method groups.  Every curve is rebuilt from the
  `corrmat_*.npz` archives with `library/corrmat.py`.  A group that holds only some of the
  four cases (e.g. `cayley_dressed`, quantum harmonic only) draws its reduced pages from the
  cases present, with the HEOM reference overlaid and the population pairing falling back to
  the case's own style.  A **scalar-only** prefix
  (only `corr_mkct.npz`, from `mkct.py`) gets instead a reduced one-page autocorrelation figure
  (`mkct@<prefix>.pdf`), the population/coherence/cross pages being dropped for lack of data.
- The surface-hopping accuracy is reported as a table, not a figure: the runner
  `../sh4oqs/source/sh_error.py` writes `output/sh_error.json` / `.md` with the relative
  Frobenius error (`||C - C'||_F / ||C'||_F`, %, over `[0, tf]`) of every method against
  HEOM, per demo.  The per-method figures (`mkct@`, `fssh@`, `mash@`, `dmrg@`) are drawn
  from the same metric's inputs in each method's own repository.
- `FIG3@reference.py` — the consolidated reference-scenario comparison figure
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend; page 2 the classical-bath legend;
  page 3 the quantum-family body (HEOM plus the MKCT, Cayley and FSSH archives that exist, for
  `qhm`/`qah`); page 4 the classical-family body (the same for `chm`/`cah`); pages 5–6 the two
  coherence± bodies; page 7 the bath kernels.
  Colour encodes the case and linestyle the method (MKCT solid, Cayley dash-dot, FSSH dashed, HEOM black solid), with one
  legend per family; see `COMPARE_GROUPS` / `LEGEND_QUANTUM` / `LEGEND_CLASSICAL`.  A method enters
  only when its `corrmat_<method>.npz` is present: the current `A-base_line` data hold MKCT and
  FSSH, so the drawn figure has those two and HEOM, and `mkct.py -method cayley` adds the Cayley
  curves.  All curves are rebuilt from the `corrmat_*.npz` archives
  (`library/corrmat.py`).  A scalar-only prefix gets a reduced one-page MKCT-autocorrelation figure instead.
- `FIG2@pade_conv.py` — Padé-convergence figure for the reference scenario: takes the displayed orders
  from the Padé-order scan (`output/pade_scan_results.json`) via the explicit `PICKS` list (falling
  back, when `PICKS` is None, to the best-ranked pair plus two others spanning the bounded error
  range), solves the QHM GQME at those orders, saves
  `output/data/<prefix>/{corr,xorr}_pade.npz` (one array per displayed order under the key `"m/n"`,
  via `save_group`), and writes
  `output/figures/pade@<prefix>.pdf`: page 1 the legend bar, page 2 the
  auto-/cross-correlation Re/Im grid (left) beside the square reference-scenario error matrix with
  its colour bar (right; best pair starred, selected orders boxed), all overlaying the HEOM
  reference.
- `FIG6@cdfit_conv.py` — convergence of the memory kernel against the number of moments consumed: reads
  the cached scan (`output/pade_scan_results.json`, no solve is repeated) and draws, per
  configuration, the diagonal Padé `[m/m]` and the *best-so-far* envelope (the smallest error any
  admissible pair reaching at most `N` moments achieves, i.e. what the two-parameter scan buys when
  it may look at the answer), on a log error axis capped at the scan's own `1e3 %` cutoff with the
  off-scale diagonal points counted in the axes.  When `output/cdfit_scan_results.json` exists (written
  by `cdfit_scan.py`) the cdfit curve joins the same axes, one series per configuration.  Page 1 the
  16:1 legend bar, page 2 the 16:9 body, written as `output/figures/cdfit_conv@<first-prefix>.pdf`;
  `-prefix`/`-prefix2` choose the two configurations (default `A-base_line`, `E-fast_bath`) and
  `-scan PATH` the Padé cache the diagonal and envelope are read from (default the production scan;
  `output/cdfit_baseline_results.json` is the corrected-series one, the like-for-like comparison).  The
  name is `cdfit_conv@`, not `cdfit@`: `FIG4@robustness.py` names every per-method figure
  `<method>@<prefix>.pdf` and the method is registered as `cdfit`.
- `FIG7@cdfit_bench.py` — the CF benchmark page, the one-dimensional analogue of `FIG2@pade_conv.py`:
  the auto-/cross-correlation Re/Im grid at a few depths (left, HEOM underneath) beside the **error
  against the moments consumed** (right, a curve rather than a heatmap, with the corrected-series
  diagonal and two-parameter envelope on the same abscissa and the selected depths starred).  The
  depths are the `PICKS` list or, when it is None, the best plus two others spanning the observed
  error (`-picks` overrides both); the curves are re-solved and cached as
  `corr_cdfit_orders.npz`/`xorr_cdfit_orders.npz`, one `(t, y)` pair per depth under `N<depth>`.  Page 1
  the 16:1 legend bar (the correlation curves only, as in `FIG2`; the error curves are labelled
  inside their panel), page 2 the 16:9 body, written as `output/figures/cdfit_bench@<prefix>.pdf`.
  `-prefix`/`-method` choose the config (default `A-base_line`) and the moment archive.
- `FIG8@bary_conv.py` — the shared barycentric denominator's convergence, three panels on one page:
  (a) error against the degree `L` at the full moment set (the ladder has a **minimum**, starred,
  with the fitted method's error as a dotted reference), (b) error against the moments consumed with
  the degree the rule chose printed at the last depth, and (c) the deviation of the scalar
  autocorrelation from HEOM at `L = 13, 14, 18` — below, at and above the optimum — which is the
  visual form of (a).  Reads `output/bary_scan.json`, repeats no solve.  The error panels are clipped
  to `ERR_LO..ERR_HI` with out-of-band points pinned to the edge and ringed, because the shallow end of
  the ladder spans ten decades and an unclipped axis flattens the region the figure is about.
  Page 1 the 16:1 legend bar, page 2 the body, written as `output/figures/bary_conv.pdf`.
- `FIG10@bary_degree.py` — the **degree ladder in the `corrmat` page format**: the same 4x4 grid
  with one curve per denominator degree at the full moment set, `L = 12, 14, 20` on the reference
  scenario (7.09 %, **0.615 %**, 13.7 %) and on the fast bath (44.6 %, **0.763 %**, 28.4 %).  It
  exists to state the opposite of `FIG9` on purpose: the error has an interior optimum in `L`, so
  `L` is not a knob -- the method carries one parameter, `N`, and the rule `L = N - 11` places the
  degree.  The legend leads with `N = 25 (fixed)`, so the control is stated inside the figure.  Two pages
  (Re, Im), written as `output/figures/corrmat-bary-degree@<prefix>.pdf`, and
  `output/bary_degree@<prefix>.md` also carries the third measurement: `L` fixed at 14 with `N`
  growing, which is monotone on the fast bath (19.4, 12.8, 9.24, 0.851, 0.763 % for
  `N = 18 ... 25`) and nearly so on the reference scenario (4.88, 5.31, 4.30, 1.27, 0.615).  That
  separates "more information" from "the rule catching up": at `N = 20` the rule picks `L = 9`
  (86.8 %) where `L = 14` gives 5.3 %, so the coarse end of `FIG9` is rule-driven, not
  information-driven.
- `FIG9@bary_depth.py` — the **depth ladder in the `corrmat` page format**, drawn twice because the
  rule `L = N - 11` couples the two quantities:
  - default (`-vary N`, controlled): `N` runs and the denominator is held at `-fixed-l` (14).  Reads
    `corrmat_bary_fixedL.npz`, writes `output/figures/corrmat-bary-fixedL@<prefix>.pdf` and
    `output/bary_depth@<prefix>.md`.
  - `-rule` (coupled, the shipped behaviour): `N` runs and `L` follows the rule, so both move.  Reads
    `corrmat_bary_orders.npz`, writes `output/figures/corrmat-bary-depth-rule@<prefix>.pdf` and
    `output/bary_depth_rule@<prefix>.md`, whose table carries the degree of every depth.
  The legend's first entry states the control (`L = 14 (fixed)` / `coupled: L = N-11`) and every
  other entry is the moving value with its measured error, so the figure carries its own comparison.
  Two pages (Re, Im).  Measured: controlled `A-base_line` 4.88, 5.31, 4.30, 1.27, 0.615 % and
  `E-fast_bath` 19.4, 12.8, 9.24, 0.851, 0.763 % for `N = 18 ... 25`; coupled `A-base_line`
  8.3e5, 86.8, 3.97, 0.740, 0.615 %.  The coupled sweep is not the figure to present: at `N = 20`
  the rule picks `L = 9` (86.8 %) where `L = 14` gives 5.3 %, so its coarse end is the rule
  catching up rather than information.

**Reference solver (`source/reference.py`).**  Linear coupling is compared against
qutip's `HEOMSolver`; polynomial (quadratic) coupling against the extended DEOM
(`source/library/extended_deom.py`), i.e. the extended dissipaton equation of motion of
Xu *et al.*, JCP 148, 114103 (2018), and Chen *et al.*, JCP 158, 074102 (2023).  It is
*not* the "extended nonlinear HEOM": the HEOM-side method of that paper is the
core-system hierarchy (BSM-HQME), which is not implemented here.  The hierarchy is built
in the dissipaton (square-root ladder) normalisation `Y_n = rho_n / sqrt(prod_k n_k! eta_k^n_k)`
so that a single absolute threshold `ferr` can prune negligible DDOs.  The threshold is **off
by default** (`reference.py` passes no `ferr`, so the solver's `None` applies) because on the
reference scenario it prunes nothing at any accuracy-preserving value: at `K-linear_quad` with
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

**Canonical shared pieces.**  `source/reference.py`, `source/FIG0@corrmat.py`,
`source/FIG4@robustness.py`, `source/config/`, and
`source/library/{qutils,fsutils,pltools,paths,extended_deom,mre,corrmat}.py` are versioned **here**.
The public
`dmrg4oqs` and `sh4oqs` repositories keep **synced copies** (they need a public clone and
CI without a token), so after changing any of them run `bash tools/sync_from_mkct.sh` in each and
commit.  The HEOM/MPS method documentation lives in `dmrg4oqs`; the `corrmat_heom.npz`
reference data are linked into `source/output/data/<prefix>/` by `source/tools/link_heom.sh`, and
`source/tools/session_check.sh` is the repository's declared session check (see *Validation*).

Library in `./source/library`:

- `moment/` — the moment engines, with the modules both share at the top (`bath_mode.py`,
  `bath_polynomial.py`, `memory.py`) and one sub-package per engine:
  - `symbolic/` — the symbolic hierarchy (Liouvillian, bath modes, generating function):
    `poly_moments.py`, `apply_iLv.py`, `sb_general_term.py`, `expval_bath_poly.py`, `writer.py`.
  - `block_sp/` — the block-sparse Liouvillian: the truncated bath-string basis
    (`bath_basis.py`, BFS to `K_max`), one structured iLv application with `I`/`Hs`/`V` operator
    labels (`apply_iLv_blocks.py`), the CSR assembly (`block_L.py`), the unified scalar/matrix
    moment iteration (`block_moments.py`), the Cayley moments of the same generator by one shifted
    solve per order (`block_cayley.py`), and the fast Wick/hafnian expectation
    (`expval_bath_poly.py`).  The classical bath uses the Poisson `iLSB` branch and the
    classical variance; the quantum anharmonic term uses the family-1 `coth` weight.
- `mkct_cayley/` — the Cayley algebra, independent of the moment representation:
  `resolvent.py` (the `[M-1/M]` scalar and block matrix Padé of the resolvent, the shifted
  inverse moments `R_k`, the Cayley moments of `U_gamma` and `W_tau`, the Jacobi/continued-
  fraction coefficients, and `generator_from_reduced`), `reconstruct.py` (Laguerre coefficients
  and reconstruction, the reduced generator `G_M` with the leading-zero shift of the
  off-diagonal matrix elements), `discrete.py` (the discrete Cayley-MKCT memory kernel and
  recurrence).  The moment sequences are rescaled by their growth rate before the Padé/Jacobi
  recurrences, which is required for the spin-boson moments.
- `moment/metric.py` — the Hilbert-Schmidt metric prototype for the truncated
  bath-string basis (continuum, no discretization): the ordered Gaussian overlap of two bath
  monomials (daggering the row reverses the mode order, which makes the Gram Hermitian; verified
  against Fock-space traces), the full-overlap generator `D` including out-of-basis strings, and
  `B = S^{-1}D` with the intended `B^dag S + S B = 0`.  **Negative result:** the
  collective-monomial Gram is catastrophically ill conditioned (`cond(S) = 3.3e8, 4.9e12,
  7.4e16` at `K = 4, 5, 6`), so the orthogonalisation destroys the skewness and the Cayley norm
  is not conserved; the route is not viable in double precision beyond `K ~ 5`.  Kept as the
  documented prototype of the feasibility study; not wired into any driver or CI check.
- `moment/mps.py` — the MPS/TEBD kernel for the chain: open-boundary MPS with SVD
  canonicalisation and bond-dimension compression, one/two-site gate application, transfer-matrix
  expectations and overlaps, and a second-order Strang TEBD step (complex `dt` gives imaginary
  time).  The chain Hamiltonian sits on the `(spin, chain...)` ordering.
- `moment/chain_model.py` — the spin-boson chain terms in that ordering (one- and two-site
  Hamiltonians for TEBD, and the sparse full Hamiltonian for the ED reference).
- `moment/chain.py` — the star-to-chain mapping: Lanczos tridiagonalisation of
  `diag(omega)` from the coupling vector, giving the chain on-site energies and hoppings,
  the coupling norm and the first-orbital spectral weights; exact for a discrete bath
  (resolvent and moments reproduced to ~1e-15) and the prerequisite for a tensor-network
  (MPS/TDVP) truncation that replaces the per-mode total-degree cutoff.  The MPS/TEBD kernel
  (`moment/mps.py`, `moment/chain_model.py`) is validated for the pure-state (T = 0) chain:
  state overlap with exact diagonalization 8.3e-7 and convergence in the bond dimension
  (`chi = 16 -> 64`).  The finite-temperature layer must use the vectorized density-matrix
  (LPTN) formulation with ket/bra gates, not a thermofield double (the infinite-temperature TFD
  is maximally entangled and its bond dimension is `d^N`); the Cayley integrator is the layer
  after that.
- `moment/dressed/` — the thermally dressed (Hilbert-Schmidt orthonormal) hierarchy for the
  quantum harmonic bath: the doubled-oscillator basis with `nbar(2 beta omega)`, the
  anti-Hermitian generator `G = i[H,.]`, the initial vector and trace readout, the shifted Cayley
  moments, the sparse exponential action, the full 4x4 basis correlation matrix, and the exact
  two-mode diagonalization (energies and correlation matrix) and discretized pure-dephasing
  references.  Exact for the Gaussian bath; the anharmonic and classical branches are not
  Gaussian and are not implemented in the dressed engine.  Validated against exact
  diagonalization: the 4x4 matrix reaches 2.4e-2 / 4.4e-3 / 7.9e-4 at K = 4 / 6 / 8 on the
  two-mode model.
- `mkct_cdfit/` — the continued-fraction (CF) kernel, one shared-denominator rational function of
  time for the whole 4x4 kernel.  `fraction.py` holds the family: the Taylor vector
  (`kernel_series`, every coefficient divided by its factorial), the growth instrument
  (`growth`/`terminator`), the Pade algebra, the elementwise reference, the common-denominator
  vector fit (`pole_fit`, Sanathanan-Koerner sweeps, optional real denominator), its polish against
  the *shipped* misfit (`polish_denominator`), the degree rule (`degree_floor`/`degree_ceiling`,
  `choose_degree`) and the evaluator (`Fraction`, `fraction_from_moments`).  `recurrence.py` holds
  the Jacobi (J-fraction) coefficients of a moment sequence -- the Stieltjes recurrence, its
  growth rescaling and the `precise` (mpmath) path -- because this package is their only consumer;
  they moved here out of the Cayley algebra when that was deleted (`REJECTED.md`, section 10).
  `solver.py` holds `CFConvolution`, the engine `MKCT_solver` delegates to (same signature as
  `GQMEConvolution`, `conv_domain = 'time'` only), plus the original Thron-type prototype, which is
  kept only as the object `diagnose.py` compares against.  `PLAN.md` is the design record: the
  rejected constructions, every defect found with its number, and the measured gate table.
  `diagnose.py` recomputes the class correction of skill section 11 from the archives.
  `baryfit.py` is the **shared barycentric denominator** — the same shared-`q`
  object built by vector AAA instead of the two-stage monomial fit: one weight
  vector for all live elements, evaluated in barycentric form (`BaryFraction`,
  duck-typed for `CDFConvolution`), with the elementwise Padé family as its sample
  source.  One knob, no Padé order pair, no polish; measured 0.634 / 0.727 / 0.338 %
  on the three scenarios against the fitted method's 0.600 / 0.841 / 0.256.
  `jfraction.py` is the **frequency-variable J-fraction** — the real continued fraction, as opposed
  to the fitted denominator above: `frequency_moments` (the rotation `nu_n = (-i)^n Omega_n`, which
  makes the sequence real), `coefficients` (the Stieltjes/Gautschi recurrence, delegated to
  `mkct_cdfit.recurrence.jacobi_coeffs`), `usable_levels`, `gauss_rule` (the kernel's rule drops level 0 and
  carries `-beta_1`, since `K(0) = Omega_2 - Omega_1**2 = -beta_1`), `hankel_eigenvalues` (which
  **refuses** a non-Hermitian Hankel: the unrotated one is complex symmetric and `eigvalsh` on it
  is invalid), `jf_from_moments` (the `JFrac` object the march consumes, one rule per element) and
  `lanczos_coefficients` (the same coefficients from a two-sided vector recursion instead of the
  moment matrix, which is where they are stable), and the **terminator**
  (`terminator_ladder`, `spectral_density`): the ladder extended past the last measured level by a
  constant tail, whose fraction has a square-root branch point instead of poles, so the density
  `rho = -Im F(omega + i eta)/pi` is continuous and the curve decays.  A cross element's moment
  sequence carries no positive measure, so it is flagged (`-1`) rather than fitted; the
  matrix-valued (block) fraction needs the Hermitian doubled basis and is not built.
- `mkct_pade/` — MKCT solver: one `MKCT_solver` (`mkct_solver.py`) with a pluggable convolution engine
  (`convolution.py`: `GQMEConvolution` for matrix moments, `ScalarConvolution` for scalar), the shared moment
  algebra (`core.py`), the matrix GQME engine (`matrix_gqme.py`), the legacy scalar functions
  (`scalar_gqme.py`).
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
- `corrmat_page.py` — the **4x4 basis-correlation page**, the one owner of that figure
  specification: `page(case, series, tf, parts, ref, ref_label, tag)` draws the `C_ij(t)` grid for a
  *list* of `(t, C, colour, style, label)` series, with the real part blue and the imaginary part red
  for the single-method case and one colour per series otherwise, the reference dashed black, and
  `parts = ("re",)` / `("im",)` for the split pages.  `FIG0` (one method) and `FIG9` (one curve per
  depth) both import it; the `FIG0` render was verified pixel-identical across all four pages after
  the move.
- `corrmat.py` — the canonical basis (`BASIS`, `basis_list`), the method list (`METHODS`, which
  includes `bary`, so `available_methods` and therefore `FIG0`/`FIG4` see `corrmat_bary.npz`) and the
  operator tables `A`/`Brho0` of the reported observables, with `observables(C)` contracting a
  `(nt, 4, 4)` correlation matrix into `pop`/`cohe±`/`corr`/`xorr`.  `load_corrmat` reads one
  method's archives (grouped first, per-case fallback) and `available_methods` applies the same
  naming rules as a cheap existence scan, so `FIG0`/`FIG4` draw exactly the methods a data
  directory holds.  Every consumer rebuilds the curves from the stored `corrmat_*.npz` with it.
- `fsutils.py`, `pltools.py`, `paths.py` — shared filesystem/plot utilities and the runtime
  resolver (`paths.resource_dir` picks `./config` or the frozen bundle's copy,
  `paths.install_cache_env` keeps the matplotlib/numba caches writable, `paths.n_cpus` honours
  a Slurm allocation, `paths.version_string` backs `-version`).  `fsutils` holds the config
  loader (`load_config`, which merges a config's relative `"*x"`/`"/x"`/`"+x"`/`"-x"` overrides onto
  its `base:`), `ensure_dir` (every writer creates its output directory), the writers and loaders
  (`save_time`/`load_npz` for one `(t, y, identifier)` series, `save_group`/`load_group` for
  per-case series with their own time axes, `save_moments`/`load_moments` for the moments,
  `load_timing`), the canonical `moments_filename`, and the text formatter `tab_str`.  `pltools`
  holds the grid plotters (`GridPlt`) and `parse_xlims`; its error-matrix helpers are
  `GridPlt.log_range` (the log-colour limits, `ERROR_DECADES` decades wide, saturating the
  divergent tail), `GridPlt.matrix_panel` (one `m`/`n` error matrix drawn into an axes), and the
  private `_error_matrix` that turns scan rows into the displayed values — used by
  `FIG2@pade_conv.py`.

## Conventions and pitfalls

- **The classical coherence plateaus; it does not decay.**  `CHM`/`CAH` relax their populations but
  keep a finite imaginary coherence: `|Im cohe+| = 0.13` over the last two time units of `C-no_bias`
  (where `|Im pop| = 2e-3`), and `0.13` for `A-base_line`, whose populations plateau too at `0.15`;
  `QHM`/`QAH` stay at `<= 7e-3`.  Do not score the classical long-time imaginary part against HEOM,
  and do not read the plateau as a solver artefact: the moments pass `check.py` at `~1e-11` and the
  classical Liouvillian annihilates `rho_eq`.  The physics is in the skill (*Classical coherence*).
- **No `mpmath` value in a stored array.**  `moments.py` keeps
  `anharmon = float(params["anharmon"] * mp.sqrt(7/6))`; dropping that `float` makes `Omega_n`
  `dtype=object`, and the failure surfaces later as `_UFuncOutputCastingError` (NumPy 2) or a
  format-string `TypeError`.  `check.py` asserts that every stored moment array is
  `float64`/`complex128`, so the leak fails at the check instead.
- **One grid per pair of axes.**  `mkct_pade/convolution.py` derives the output time axis from the
  convolution's own array (`t = t_mem * solver.rescale`); a second `np.arange(0, tf + dt, dt)` in
  un-rescaled units can differ by one sample and then fails only at plot time (the historical
  `(240001,)` vs `(240002,)`).
- **The Padé Taylor vector's last coefficient is not normalised.**  `deriv_Kn_recursive` divides
  entries `0..m-1` by their factorial and leaves entry `m` as `K^(m)(0)`, which `scipy.pade` then
  reads as a coefficient `m!` too large (measured: `c_6 = 2.29e8` against `c_6/6! = 3.17e5`).  It is
  load-bearing for the published order scan, so it is left alone: fixing it shifts the effective
  order rather than improving it (`fixed(m, n)` reproduces `as-is(m-1, n-1)`), and any fix must be
  paired with a regenerated `pade_scan.md`.  New code that builds its own Taylor series divides by
  the factorial.
- **`conv_domain = 'frequency'` is unusable for matrix moments.**  `GQMEConvolution` defaults to
  it, but on the reference scenario it returns a correlation matrix about `1e9` times too large
  where `'time'` gives `0.6578 %`, and every driver passes `'time'` explicitly (`mkct.py`
  `MATRIX_SOLVE`, `pade_scan.py` `SOLVE`, `FIG2@pade_conv.py`).  The scalar engine's frequency
  route is a different implementation and is fine.  Do not rely on the default.
- **Error-metric window.**  `pade_scan.py` and the `dmrg4oqs`/`sh4oqs` comparisons
  score only `[0, tf]` with
  `tf = parse_xlims(xlims, reorder = True)[0][1]` --- the displayed maximum time (for a cut config the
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
  (`"*x"`, `"/x"`, `"+x"`, `"-x"`). `load_config` merges them relative to the base.
- **`A-base_line_tf6`** is an out-of-band config, absent from every `RUNLIST`: it inherits
  `A-base_line` and cuts `xlims` to `[[0, 6], 2]` for the converged MPS/tDMRG comparison.  The file
  records the reason: with that comparison's discrete bath (`wmax_factor = 6`, `w_max = 24`,
  `N = 32`) the recurrence sits at ~8.4, so `t <= 6` is safe.  Select it with `-prefix
  A-base_line_tf6`.
- **`CF-verification`** is an out-of-band config, absent from every `RUNLIST` and from every
  manuscript figure: it is the model of the published CF-MKCT article (coupling diagonal in the
  energy basis, so the populations do not move), used only to show that the continued-fraction
  machinery reaches a known converged answer and that the `nohalf`/Ohmic conventions are mapped
  correctly.  It inherits `A-base_line` and overrides `wC = 1`, `epsilon = 10` (bias `20/2`),
  `Delta = 0` (no tunnelling), `beta = 5` and `lambd = 1/pi`.  Its moments come from the symbolic
  engine (`-method symbolic`, about a minute for `qhm` at 25 moments) and its reference from
  `reference.py`.  The diagonal Padé converges there and not on the reference scenario; the numbers
  are in `REJECTED.md` at the repository root.
- **`xlims`** (a plotting block in each config): 2 entries `[[0, T], n]` give a single-window figure with
  `n` tick pieces; 4 entries `[[t0,t1], n0, [t2,t3], n1]` give a cut (two-window) figure. After reorder,
  `xlims[0][1]` is the calculation/output time `tfout` used by `mkct.py`, so
  **enlarging** a window requires re-running those drivers, whereas **shrinking** it only requires
  re-running `FIG4@robustness.py`.
- **`mkct.py` time settings.** `DT = 1e-3` and `TF = 20` are shared by both paths; the solver runs to
  `tf = TF * xlims[0][1]` so the frequency-domain result settles, and the output is truncated to
  `[0, xlims[0][1]]`. `load_and_solve(params, prefix, name, projection, tf, tfout, dt)` passes both ends to
  `solve_pade`, whose engine truncates the result to `t <= tfout` (the GQME engine's time-domain march stops
  at `tfout`; the scalar engine runs the convolution to `tf` and cuts the output).
- **`scale` is a numerical device only.** Physical parameters are the raw YAML values and the reported
  time axis is physical; the solver internally rescales by `scale`. With `scale = s`, the stored moments and
  kernels carry `Omega_n^s = s^n Omega_n` and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the solver recovers
  physical values via `Omega/s` and `Kt/s^2` (i.e. `Omega_n = Omega_n^s / s^n`). Do not treat `scale` as a
  physical parameter.
- **Cayley moments (`moments.py -method cayley`, `library/mkct_cayley/`, `block_sp/block_cayley.py`).**
  The engine builds the same truncated block-sparse Liouvillian as `block_sp` and replaces the
  power iteration by one shifted solve per order,
  `(G - gamma I) B_{n+1} = (G + gamma I) B_n`, so `mu_n = phi . B_n` is the moment of
  `U_gamma = (G + gamma)(G - gamma)^{-1}` (convention `U`; `W` returns the moments of
  `W_tau = -U_gamma`, which are `(-1)^n mu_n`).  The projector and the initial state are those
  of `block_moments`, so `mu_0 = 1` (the identity matrix for the operator basis).  The archive
  `moments.cayley.{scl,mat}.npz` stores `mu_1 .. mu_N` exactly like the other engines, and
  `cayley_meta.json` records the physical and rescaled `gamma`, the convention, the solve
  residuals and the growth factors.  The Cayley moments are **scale invariant** (the shift
  scales with the generator), so they are stored in physical units and must not be rescaled by
  `scale` again.  The shifted solve is done inside the truncated space, i.e. it is the
  hard-cutoff variant: the bath-string basis is not orthonormal and the compressed generator is
  not skew, so the iteration amplifies modes with `Re lambda > 0` (the engine reports
  `cayley_growth = max |(lambda + gamma)/(lambda - gamma)|`).  At the production order this
  makes the direct moments and any moment-only reconstruction numerically unusable; the stable
  realization is the dressed hierarchy.  The engine settings are the optional config keys
  `Cayley_depth` (default: the moments' `K_max`), `Cayley_orders` (default:
  `Pade_m + Pade_n + 2`; the bath-kernel archive keeps the Padé-derived order either way),
  `Cayley_gamma` (physical, default 1), `Cayley_convention` (`U`/`W`), `Cayley_solver`
  (`auto`/`splu`/`gmres`; `auto` uses the LU below 20000 projected unknowns and GMRES above),
  `Cayley_rtol` and `Cayley_eigs`.  At `Cayley_depth = D` the ordinary moments are exact only
  through order `D` (linear coupling), so `Cayley_orders <= Cayley_depth` is the
  self-consistent choice; the reference scenario uses `16/16`.
- **Cayley reconstruction (`cayley.py`).**  From ordinary moments the Cayley moments come from
  the `[M-1/M]` Pade of the resolvent (`R_k = (-1)^{k-1} F^{(k-1)}(gamma)/(k-1)!`, then the
  binomial sum); the scalar and block matrix versions are both implemented (the matrix one is
  needed because the off-diagonal `Omega_0` vanish).  Two physical-time routes are available:
  the reduced generator `G_M = gamma (T_M + I)(T_M - I)^{-1}` from the Jacobi/continued-fraction
  coefficients (matrix elements with leading vanishing moments are shifted, `F(z) = z^{-m}
  F_s(z)`, and integrated `m` times), and the Laguerre series with the Abel damping.  The
  moment-to-resolvent route is exponentially ill-conditioned on the spin-boson moment sequences
  (the stored `|Omega_n|` span ~20 orders of magnitude); the Padé/Jacobi recurrences are built
  on the growth-rescaled moments to remain usable, and the report records the condition number
  and the errors.  At the production order this route is a diagnostic, not a production solver.
- **CDF kernel (`library/mkct_cdfit/`, `cdfit.py`, `cdfit_scan.py`).**  One scalar denominator shared by the
  whole 4x4 kernel, `K_1(tau) = P(tau)/q(tau)` with `deg q = L >= deg P = M`, `L + M = N_mom - 2`.
  The **numerators** are the moment Pade equations (`P = q . c` truncated); the **denominator is
  fitted**, so this is a common-denominator rational reconstruction and not a continued fraction —
  the tag `cdfit` names what it is, a common-denominator fit.  The moment-only route (the truncated hierarchy or
  block J-fraction, one pole set by construction) was implemented and measured dead: the truncation
  has right-half-plane eigenvalues (`max Re lambda +3.1 ... +10.2`), `expm` of it overflows
  (`max|K| 1e187`), the stable-half projection gives `5.45 %` on `CF-verification` and is unusable
  on `A-base_line`, and a modelled tail reaches only `4.37 %` against a `1 %` stop condition.  The
  numbers and the rejected variants are in `source/library/mkct_cdfit/PLAN.md`.
  The class itself does **not** rule the route out, and the earlier record was wrong on that
  point: the archived moments satisfy `Omega_n = i^n R_n` with `R_n` real, so after the rotation
  `nu_n = (-i)^n Omega_n` the moment Hankel is Hermitian positive semidefinite (`min eig -3e-17`
  relative, `0/13` negative) and every `beta_n` is real and positive at 60 digits, in both
  projections — the sequence *is* Stieltjes, and a terminator is legitimate.  The old "indefinite
  Hankel (`-4.2e-2`, `-2.7e-1`)" came from applying `eigvalsh` to the **unrotated** Hankel, which is
  complex *symmetric* (`||H - H^T|| = 0`) and outside that routine's contract, and the
  right-half-plane pole count was the mirror image of the same set under the variable change.
  What limits the route is **conditioning and resolution** (5-11 usable quadrature levels from 25
  moments; a finite Gauss rule of a positive measure cannot represent the decay), and the constant-
  tail terminator bought 400 % -> 7-137 % without reaching the fitted method.  The fraction *as a
  solver* was therefore rejected on measurement: every number, the terminator included, is in
  `REJECTED.md` at the repository root, and its code is gone.  The **correction** above is a result
  and its code stays (`library/mkct_cdfit/jfraction.py`, `diagnose.py` finding 7,
  `check_cdfit.py --jfraction`).
  Five things are load-bearing:
  the denominator must be the **long** one (the good pairs are `14/9` at 25 moments and `12/6` at
  20; the opposite regime, forced by "the numerator eats the rest of the series" for small degrees,
  fills the window with poles and gave `1e3`-`1e140 %`); the Pade solve must be **direct**
  (`lstsq`'s minimum-norm member is a different, much worse approximant: `0.73 %` against `40.9 %`);
  the denominator comes from a **well-conditioned fit** (one scalar `q` plus a free numerator per
  element, Sanathanan-Koerner sweeps) which only places the poles — a borrowed or least-squares
  denominator leaves residues that explode; the degree is chosen by the **shipped** misfit (a free
  numerator reproduces the samples to `1e-13` while the moment numerator misses by `1e11`); and the
  engine samples the kernel on `[0, tfout]`, the interval the march needs.  Measured against the
  corrected-series baselines at 25 moments: `A-base_line` `0.600 %` (envelope `0.658 %`),
  `E-fast_bath` `0.841 %` (envelope `0.741 %`), `CF-verification` `0.256 %` (diagonal `0.598 %`).
  `converged` is `false` at every depth available: the reconstructed matrix still moves ~`1e-2`
  between depths.  The single parameter is `-nmax`, the number of moments consumed
  (`cdfit.py`/`mkct.py -method cdfit`/`check_cdfit.py --prefix`); the scan sweeps the same quantity as
  `N_mom`.  Note the two time steps: `cdfit_scan.py` scores at `dt = 1e-2` (the Padé scan's convention)
  while `cdfit.py` runs at `mkct.py`'s `DT = 1e-3`, so the same depth scores `0.580 %` through the
  driver against `0.600 %` in the scan on `A-base_line` — the time step, not the depth.
- **Thermally dressed hierarchy (`library/moment/dressed/`, `dressed.py`).**  The Hilbert-Schmidt
  orthonormal doubled-oscillator basis with `nbar(2 beta omega)`; the generator `G = i[H,.]` is
  anti-Hermitian (asserted at build), the Cayley coefficient norm is conserved
  (`norm_defect ~ 1e-15`) and the reduced reconstruction reproduces the direct propagation at
  the same `K` (2.5e-3 at `K = 6` on the two-mode benchmark, where the Laguerre route gives
  ~1e-2).  It is exact for the quantum harmonic bath; the anharmonic and classical branches are
  not Gaussian and are not implemented in the dressed engine.  `check_cayley.py --dressed`
  reproduces the two-mode benchmark (pure dephasing `K = 4,6,8 -> 1.6e-2, 2.3e-3, 2.7e-4`;
  full spin sector against exact diagonalization `2.5e-3` at `K = 6`).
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
  `check.py` compares `output/data/<prefix>/moments.block_sp.*` with
  `moments.symbolic.*` (same directory) by `||new-ref||/||ref||` per order.
- **Coded Hamiltonians (`nohalf=True`)**: every driver calls `spin_boson(..., nohalf=True)`, so the `1/2`
  factors of the papers are doubled — `LSBM` has `H_sys = epsilon*sigma_z + Delta*sigma_x`, `V = sigma_z`; `QSBM`
  (config `K-linear_quad`) has `H_sys = 2*epsilon|1><1| + Delta*sigma_x`, `V = |1><1|`. The config keys
  `epsilon` (bias) and `Delta` (tunnelling) match the paper symbols.
- **Coupling strength**: a larger `lambd` means a stronger system–bath coupling. `I-weak_coupling` uses
  `lambd: "/1.6"` (λ=0.25) and `J-strong_coupling` uses `lambd: "*2.5"` (λ=1.0).
- **Ohmic conventions**: `lambd` is the *reorganization energy*, fixed by
  `lambd = π^{-1} ∫ dω ω^{-1} J(ω)`, which is what makes the prefactor `π/wC` in
  `J = π*lambd/wC*ω*exp(-ω/wC)` forced rather than chosen.  The correlation-function paper
  (`bibliography/01-scalar_MKCT/drafts/01-mkct_2.tex`) writes
  `J = 2*lambd*ω*exp(-|ω|/wD)` instead, where `lambd` is a plain coupling coefficient (units of
  inverse frequency squared) and the `2` accompanies the symmetric `|ω|` extension; the two
  constants are therefore not supposed to agree.  The derivation of both, and of the
  `V = sigma_z/2` versus `V = sigma_z` bookkeeping in the two benchmark codes, is in
  `bibliography/01-scalar_MKCT/drafts/spectrum.tex`.
- **Doubled Hamiltonian stays out of the manuscript**: the `nohalf=True` convention above is a
  property of the code, recorded here for maintainers; the manuscript states no remark about
  omitted `1/2` factors.
- **Figure colours** (`FIG4@robustness.py` `VARIANTS`): QHM `C3` red solid, QAH `C0` blue dotted, CHM `C4` purple
  solid, CAH `C2` green dotted, HEOM black solid.
- **Figure side labels** (`library/pltools.py`): the side labels (the left/right y-labels and the
  K-population split texts) are pinned by their **baseline** at `GridPlt.LABEL_BASE_PT` (10.3 pt)
  from the spine, via `_pin_ylabel`/`_pin_text` + `set_label_coords` (never measured by ink);
  the x-labels use `_pin_xlabel`, which pins the baseline `LABEL_BASE_PT` below (or above) the
  **tick-label bounding box** instead, because the tick numbers, not the spine, are the first
  neighbour there. matplotlib's `fig.align_ylabels` is not used, and no label copies another
  label's bounding box, so a descender (e.g. a subscript `y`) cannot shift the label.
- **Figure ticks** (`library/pltools.py`): `pltools` sets `axes.formatter.use_mathtext = True`, so
  every tick label is TeX math and `+`/`−` advance equally.  The 4-grid carries its y ticks on the
  **third** column's right side, keeping only `−1` and `+1` (the `0` is dropped, `$+g$` formatter);
  the first and last x labels are
  anchored west/east (`_anchor_end_xticks`), so a trailing `8` and the next column's leading `0`
  cannot read as one number.
- **Figure line caps** (`library/pltools.py`): solid caps stay `round`; dashed/dotted caps are
  also `round`, and each gap of the `dashed`/`dotted`/`dashdot` patterns is widened by one
  linewidth (the patterns are linewidth-scaled), so a round-capped gap has the same visible
  width as a plain butt-cap one instead of being eaten by the protruding caps.
- **Cluster runs write their joblib cache to node-local scratch.** The moment drivers keep
  `joblib.Memory` under `./output/cache/<config>/`, one file per kernel and per bath string, and on
  the cluster's network home every store costs about 0.5 s. Measured on `douwj`, the same `n = 24`
  symbolic run took 640 s from `$HOME` and 184 s from `/tmp`, and the `n = 36` block run fell from
  11.5 h to 28 min. Start the job in `cd /tmp/<tag>` (outputs still go to `$HOME` through
  `-outdir`), never from the home directory.
- **Figure boxes** (`library/pltools.py`): `GridPlt.round_box` draws a `FancyBboxPatch` whose
  corners stay circular in display space: it measures the display scale per axis and sets
  `mutation_aspect`, because `boxstyle="round,rounding_size=r"` measures `r` in the patch's own
  coordinates and would otherwise stretch the corner into a quarter-ellipse.  `GridPlt.TAG_BBOX`
  is the shared translucent tag style behind the `\Re`/`\Im` tags and the `C_ij(t)` corner tags
  of `FIG0@corrmat.py`.  A reduced fill opacity goes into the face colour, never into a
  patch-level `alpha`, which would fade the frame as well.
- **Figure top-row ticks** (`library/pltools.py`): in a two-row `Re`/`Im` grid the top row keeps no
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
  `corrmat_mkct.npz` (matrix path; `y = C(t)` of shape `(nt, 4, 4)` with `branch`/`component`
  labelling its two axes) or `corr_mkct.npz` (scalar path), one `(t, y)` pair per case with the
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
  (i.e. `1/(beta*w)` variance).
- Set `sys.pycache_prefix = os.path.abspath("./output/pycache")` **after** third-party imports and **before**
  the first project import in every run script.

## Workflows

Standard pipeline (order matters so references exist before plotting):

```bash
python moments.py          # 1. moments
python mkct.py             # 2. MKCT solve (matrix, else scalar)
python reference.py        # 3. reference C(t) (shared by the four cases)
python FIG0@corrmat.py     #    C_ij(t) per method found (corrmat-<method>@)
python FIG4@robustness.py  #    per-method figures (every method found)
python FIG3@reference.py   #    reference-scenario comparison figure (compare@A-base_line.pdf)
```

Or via `build.lua`: `texlua build.lua --all` (flags `--clean --moments --mkct --push`).

The converged MPS/tDMRG comparison uses the shorter window of `A-base_line_tf6`, which no
`RUNLIST` holds:

```bash
python moments.py -prefix A-base_line_tf6     # -> output/data/A-base_line_tf6/ (t <= 6)
```

The continued-fraction verification benchmark is out-of-band and verification-only: it is the
published article's model, its populations do not move, and the symbolic engine is enough.

```bash
python moments.py -prefix CF-verification -case qhm -method symbolic   # ~1 min at 25 moments
python reference.py -prefix CF-verification                            # HEOM reference
python library/mkct_cdfit/diagnose.py -prefix CF-verification -method symbolic
```


Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -prefix A-base_line -method block_sp     # -> output/data/A-base_line/
python moments.py -prefix A-base_line -method symbolic     # -> same directory
python check.py --prefix A-base_line                       # block_sp vs symbolic
```

Cayley moments (the third engine) and the algebra checks:

```bash
python moments.py -prefix A-base_line -method cayley   # -> moments.cayley.* + cayley_meta.json
python check_cayley.py --unit --engine --dressed --chain --mps   # algebra/engine/dressed/chain/mps
python cayley.py -prefix A-base_line -method cayley    # -> cayley_report.{json,md}
python mkct.py -prefix A-base_line -method cayley      # -> corrmat_cayley.npz
python dressed.py -prefix A-base_line                  # -> dressed_report@A-base_line.{json,md}
python dressed.py -prefix A-base_line -corrmat         # -> corrmat_cayley_dressed.npz (qhm)
python FIG0@corrmat.py                                 # -> corrmat-cayley_dressed@<prefix>.pdf
python FIG3@reference.py                               # -> compare@<prefix>.pdf (MKCT, Cayley, FSSH)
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
python FIG5@stability.py -block "./output/data/A-base_line_hi/moments.block_sp.mat.npz" \
                         -symbolic "./output/data/A-base_line_hi/moments.symbolic.mat.npz"
```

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
python library/mkct_cdfit/diagnose.py -prefix A-base_line
```

Padé-convergence figure for the reference scenario (QHM at three scan-selected orders + HEOM),
writes `output/figures/pade@A-base_line.pdf`:

```bash
python FIG2@pade_conv.py
```

cdfit: the kernel, the scan, the reference curves and the regressions.  The scan writes the
curve, `--baseline` regenerates the elementwise reference under the same series convention, and
`FIG6 -scan` draws the like-for-like figure (`cdfit_conv@`, page 1 the legend bar, page 2 the body); the
production `corrmat_cdfit.npz` and its per-method figure come from `cdfit.py`:

```bash
python check_cdfit.py --unit --engine                        # family, pole finder, moment algebra
python check_cdfit.py --bary                                  # shared barycentric denominator
python check_cdfit.py --jfraction                            # class correction: rotation, guarded Hankel
python check_cdfit.py --prefix A-base_line                   # archive, C(0) = 1, HEOM error
python cdfit_scan.py -prefix A-base_line CF-verification E-fast_bath   # -> output/cdfit_scan.{json,md}
python cdfit_scan.py --baseline -prefix A-base_line CF-verification E-fast_bath \
                                                  # -> output/cdfit_baseline.{json,md}
python FIG6@cdfit_conv.py -scan output/cdfit_baseline_results.json        # -> cdfit_conv@A-base_line.pdf
python FIG7@cdfit_bench.py                           # -> cdfit_bench@A-base_line.pdf
python FIG7@cdfit_bench.py -picks 10 14 25           # explicit depths
python bary.py -prefix A-base_line                   # -> corrmat_bary.npz
python bary.py -prefix CF-verification -moments symbolic
python check_cdfit.py --bary-prefix A-base_line       # the written archive, C(0) and HEOM error
python FIG0@corrmat.py -prefix A-base_line           # -> corrmat-bary@A-base_line.pdf (4x4 grid)
python FIG4@robustness.py -prefix A-base_line        # -> bary@A-base_line.pdf (pop/cohe/corr/xorr)
python bary_scan.py                                  # -> output/bary_scan.json (degree + depth ladders)
python FIG8@bary_conv.py                             # -> bary_conv.pdf (three panels)
python bary.py -depths 20 22 25 -prefix A-base_line  # -> corrmat_bary_orders.npz (per depth)
python FIG9@bary_depth.py -prefix A-base_line        # -> corrmat-bary-fixedL@A-base_line.pdf
python FIG9@bary_depth.py -prefix A-base_line -rule  # -> corrmat-bary-depth-rule@A-base_line.pdf
python bary.py -degrees 12 13 14 18 20 -prefix A-base_line   # -> corrmat_bary_degrees.npz
python bary.py -depths 16 18 20 22 24 25 -fixed-l 13 -prefix A-base_line  # -> corrmat_bary_fixedL.npz
python FIG10@bary_degree.py -prefix A-base_line      # -> corrmat-bary-degree@A-base_line.pdf
python cdfit.py -prefix A-base_line                  # -> corrmat_cdfit.npz (all moments)
python cdfit.py -prefix A-base_line -nmax 18         # the single CF parameter
python FIG0@corrmat.py                            # -> corrmat-cdfit@A-base_line.pdf
python FIG4@robustness.py                         # -> cdfit@A-base_line.pdf
```

## Manuscript (`./context`)

The draft `context/mkct4oqs.tex` (RevTeX; bibliography in `context/reference.bib`)
is compiled with `latexmk`, which runs the bibtex passes automatically. Run from `./context`:

```bash
latexmk -pdf -synctex=1 mkct4oqs.tex
```

**Contribution.** Following the scalar MKCT of `10.1063/5.0273707` and the tensorial MKCT of
`bi2026gqme`, the manuscript extends the framework to anharmonic (`QAH`/`CAH`) and classical
(`CHM`) baths, computes populations, coherences, and auto-/cross-correlations from matrix
moments, and benchmarks them against HEOM and the FSSH surface-hopping reference. It uses
the Ohmic density `J(omega) = pi*lambd/wC * omega * exp(-omega/wC)`; reference parameters
(`A-base_line`): `epsilon=Delta=1`, `beta=0.6`, `lambd=0.4`, `wC=4`, `a'=0.4`; the robustness
scenarios are `B`–`J` (bias, tunnelling, bath timescale, temperature, coupling) plus `K`
(linear–quadratic).

**Structure.** Theory (Model and observables; Action of the Liouvillian; Thermal bath
averages and weight families; Tensorial MKCT and the GQME), Numerical Results
(Model, parameters, and methods; Reference scenario; Robustness across parameter
regimes, which includes the linear--quadratic coupling), and the Conclusion, followed
by three appendices: "Detailed workflow of the moment calculation" (Setup and
conventions; Basis algebra and the Liouvillian; The moment matrices; Bath averages and
observables), "Derivation of the Ohmic bath kernels", and "Computational cost".

**Structure of the argument.** The theory section states only how an arbitrary system
operator evolves from the basis correlation matrix, `⟨A(t)⟩ = Σ_ij A_i C_ij(t) σ*_0,j`;
the formulas for the quantities actually plotted (populations, auto-correlation,
cross-correlation) belong to the numerical section, which specialises that expression.
Keep the split: a reader of the theory should not meet a scenario-specific observable,
and the numerical section should not re-derive the moment hierarchy.

**End matter (do not reorder).** The journal requires Conclusion, `\appendix`,
Acknowledgments, Author Declarations (Conflict of Interest; Author Contributions; Data
Availability), the appendix sections, then References.  Note that `\appendix` only
switches the numbering scheme: the `\section*` blocks stand between it and the appendix
sections, so moving the appendix material earlier breaks the required order.

**Preamble patches.** The RevTeX 4.2 front matter is patched and must be kept when the
preamble is edited: `\def\@email#1#2` (e-mail without the class's counter), a
`\patchcmd` on `\@affil@script` for the affiliation font, and
`\renewcommand\bibsection` so the bibliography is titled References.  Captions use
`ragged2e` loaded before `caption` with `justification = Justified`; the class-trap
reason is in the global `repo-rules` skill.

**Bibliography.** `context/reference.bib` uses a canonical field order, aligned `=`,
lowercase field names, braced values, numeric months, and official journal abbreviations;
duplicate keys are merged (currently ~35 entries).

**Figure layout.** For a single-window config (2-entry `xlims`), each per-method PDF (`mkct@`/`fssh@`)
is: page 1 the **legend bar** — a 7.2×0.45 in (16:1) legend-only strip copied from the combined figure,
spanning the same left/right margins (`GridPlt._legend_bar`); page 2 the **combined body** — population
on the left and the autocorrelation/cross-correlation Re/Im 2×2 grid on the right, no legend
(7.2×4.05 in, 16:9; `GridPlt.reim4gridplt(..., pop_lines=...)`), a `2×3` gridspec of **three equal
columns** (`width_ratios = [1, 1, 1]`, `wspace = 0.1`, `hspace = 0.1`) with the population spanning
both rows; page 3 the **coherence± body** (16:9, no legend; plain `reim4gridplt` without `pop_lines`).
Every page pins `left = 0.08, right = 0.92` (the bodies also `top = 0.96, bottom = 0.12`), so the
frame margins are symmetric and the legend bar spans the axes' full width; a cut body uses
`width_ratios = [3, 2]`, `wspace = 0.05`, `hspace = 0`. A cut (two-window) PDF is shorter: page 1 the
legend bar, page 2 the **population** page (a 1×2 cut with no Re/Im row), pages 3–4 the
**correlation** and **coherence±** bodies, both the standard single-window 4-grid (rows = quantities,
columns = Re/Im) over `[[0, 24], 4]`, i.e. ticks every `xlims[0][1]/xlims[1]*2 = 6` in config order
(`FIG4@robustness.py::std_xlims` forces that window for the two grids, while the population keeps the
config's cut `xlims`). The
reference scenario (`A-base_line`) is additionally consolidated by
`FIG3@reference.py` into a single `compare@A-base_line.pdf`: page 1 the **quantum-bath legend**, page 2
the **classical-bath legend**, page 3 the **quantum-family body** (HEOM plus the methods whose
archives exist, MKCT/Cayley/FSSH, for QHM/QAH; the reference data hold MKCT and FSSH), page 4 the
**classical-family body** (the same for CHM/CAH), pages 5–6 the two
**coherence± bodies**, page 7 the **bath kernels**. Colour encodes the case and linestyle the method
(MKCT solid, Cayley dash-dot, FSSH dashed, HEOM black solid), with one legend per family. The thermally
dressed Cayley result is not in `compare@`: it is not converged at the reference coupling and stays a
standalone `corrmat-cayley_dressed@` diagnostic. `FIG4@robustness.py` still writes the per-method
`mkct@A-base_line.pdf`, because its `RUNLIST` is shared with the sibling repositories, whose only
scenario is the reference one; the manuscript uses the consolidated pages for that figure. The
legend bar is included once per LaTeX figure via `\legendbar{X}` (page 1), while `\benchfig{X}` includes
the legend-free body (page 2); the reference scenario is included via
`\comparepage{n}{X}` as legend (page 1),
quantum body (page 3), classical body (page 4), legend (page 2), and the appendix bath-kernel figure
reads page 7 of `compare@A-base_line.pdf`; the quadratic coupling (`K`) is a single-column
float (`\legendbar` plus the cut population page and the standard 4-grid correlation page, i.e. PDF
pages 2–3; its page-4 coherence body is not included), and
each `B`–`J` robustness scenario a single-column `\benchfig`
(`mkct@` only); all copies live in `context/figures/`. The Padé-convergence figure (`FIG2@pade_conv.py`)
reuses the same bar + body layout for the reference scenario, overlaying the Padé orders with HEOM, as
`pade@A-base_line.pdf` (page 1 the bar, page 2 the correlations beside the square reference-scenario
error matrix, best pair starred and selected orders boxed).  The basis-correlation figure
(`FIG0@corrmat.py`) uses its own `4x4`-element layout (one page per case; `C_ij(t)` real blue,
imaginary red) and is not part of the method-comparison float family.  Float placement and labels
follow the global `repo-rules` skill.

**Writing style.**
- Name scenarios by physical descriptions, not config codes; give the real parameter values
  once, at first use (the reference scenario), and let later captions say "the parameters are
  those of the reference scenario of Fig.~X"; keep trend statements qualitative (natural units
  make numerical values meaningless). A caption states the physics and the encoding; it does not
  narrate a legend the reader can read off the figure.
- Appendix moments: the moment matrices are given as the scalar triple `(a_n, c_n, d_n)` together
  with the block form `Omega_n = [[A_n, B_n], [B_n, (-1)^n A_n^#]]` and the rule
  `B_n = [[(-1)^n c_n, -a_n], [-a_n, -c_n]]`, not as explicit 4x4 blocks.
- Shared LaTeX writing and source conventions (impersonal prose, label-strong cross-references,
  `\ab` sizing, display environments, matrices, `\odv`, `simplewick`, float labels) live in the
  global `repo-rules` skill.

**Figures.** Read from `context/figures/`, which holds copies of `source/output/figures/*.pdf`
(and is gitignored). After changing the pipeline, regenerate and re-copy them. A figure may be
stubbed with the TeX Live demo `example-image.pdf` while its real plot is pending.

**Talk.** The group-meeting deck is `context/mkct4oqs-talk.tex` and its transcript is
`context/speech_mkct4oqs-talk.tex` (a three-column article, one rule per frame change, one paragraph
per beamer stop). The deck is the university class in beamer mode,
`\documentclass[mode = beamer]{westlakethesis}`, which loads beamer at 16:10, the `westlake` theme
and its decorations (from the package's own `media/`, so nothing is copied into the repository), and
`libertine`; the deck states `\westlakeset{ title, author, date, bibsource = reference }` and keeps
only what the theme does not set (`caption` with `labelformat = empty`, `physics3`, `tikz`,
`booktabs`, `siunitx`, `CJKutf8`). The title and author use the class's `full/short` slash syntax, so
a `/` inside either string splits it. Both files run from `./context`:

```bash
latexmk -pdf -synctex=1 mkct4oqs-talk.tex
latexmk -pdf -synctex=1 speech_mkct4oqs-talk.tex
```

The deck reads the manuscript's own figures from `context/figures/` by page number, every call
written out as `\includegraphics[…, page = n]{…}`; the page maps are the ones recorded above
(`compare@` page 1/2 the legends, 3 the quantum body, 4 the classical body, 7 the bath kernels;
`pade@`, `cpu@` and `stability@` page 2; `mkct@` page 1 the 16:1 legend bar, page 2 a single-window
scenario, pages 2--3 for the quadratic one). **Every comparison frame carries the legend bar** as its
first line, then its bodies: a scenario pair is a `figure` with two `minipage`s at
`.48\linewidth`, and the physics of the pairing — not a description of the legend — goes into the
`\caption`. **Vertical distribution is explicit:** `\vspread` (`\par\vskip0pt plus 1filll` — the
definition the deck ships) stands before the first element of a frame, between each pair of top-level
elements, and after the last.  The one exception is a frame whose last element is `\refline`: no
`\vspread` goes after it, or the trailing glue lifts the line off the bottom (measured: 4.4 pt).

**Centre with the environment, not with `\centering`:** a table, a tikzpicture or a figure block at
frame level sits in `\begin{center} … \end{center}`, while `\centering` stays where it belongs —
inside `figure`, `minipage`, `column` and `tikzpicture`.  A results frame is one block:
`\begin{center}`, the two `minipage`s of the pairing, then `\par\vskip2pt` and
`\captionof{figure}{…}` *inside* the same `center`, so the caption cannot drift away from its figure
and the block takes part in the frame's `\vspread` glue.  A real `figure` float is avoided there: it
is placed by the float mechanism and the surrounding glue then has no effect.

References are **not** collected at the end.  Each frame that uses one ends with
`\refline{…}` — `\par\vspread` followed by a gray `\scriptsize` block, entries one per line
(`\refline{\refA\\\refB}`) — so every reference block ends on the same baseline, `y = 270.84` pt on
the 16:10 page (measured with `mutool draw -F stext`; the footline text starts at 276.3), and a
multi-entry one grows upward.  The short form each line names comes from a `\newcommand` block at the
top of the preamble whose comment gives the `reference.bib` key it transcribes, so a changed
reference is a one-line edit and the mapping is auditable.  **Every author is written out — `et al.`
is never used**, and initials precede the surname (`W.~Liu, Y.~Su, Y.~Wang, and W.~Dou`; a hyphenated
given name keeps its hyphen, `R.-H.~Bi`), because most of the cited work is this group's own.

The deck runs no BibTeX pass and sets no `bibsource`. The solver references ride on the pages that
plot them, not on a methods page: HEOM and FSSH at the foot of *The Reference Scenario* (HEOM in
black on the left, surface hopping dashed on the right) and the extended DEOM at the foot of
*Linear--Quadratic Coupling*, whose legend bar already reads `extDEOM`. *Do the Two Evaluations
Agree?* carries the moment engines only — the ε_n definition, the cases that agree, the empty
quantum-anharmonic panel — plus the one metric sentence, and no reference at all. A `\footnote` is
not used: inside a block beamer typesets its text inside the block.

**The talk moves with the manuscript (red rule).** Any change the manuscript records — a parameter,
a case, a claim, a trend, a number, a figure or its page map, the theory chain — is carried into
`context/mkct4oqs-talk.tex` and `context/speech_mkct4oqs-talk.tex` in the same task, before the work
is reported. The deck quotes the manuscript and introduces no result of its own: a new figure is
added to both, a removed one is removed from both, and a renumbered figure page is updated in the
`\includegraphics` call that reads it. A session that edits `source/` and leaves the manuscript
unchanged owes the talk nothing; a session that touches the manuscript owes both files.

Two gates enforce it rather than trusting the paragraph. The machine-wide `commit-msg` hook refuses a
commit that stages `context/mkct4oqs.tex` without a staged `*-talk.tex` beside it, unless the message
carries `Talk-Reviewed: unchanged, because …`. The session check (`source/tools/session_check.py`,
the canonical copy the `upkeep` plugin runs at every session start) reports `talk older than the
manuscript` when the talk's newest commit is an ancestor of the manuscript's, so a state left behind
by a bypassed commit is in front of the next session before it starts.

## Validation

The in-repository regressions, run from `./source`:

```bash
python check.py --prefix A-base_line             # block_sp moments against the symbolic engine
python check_cayley.py --unit --engine           # Cayley algebra and engine diagnostics
python check_cayley.py --dressed --chain --mps   # dressed hierarchy, star-to-chain, MPS/TEBD
python check_cayley.py --prefix A-base_line      # archive integrity: C(0) = 1, finiteness, HEOM error
python reference.py -prefix K-linear_quad        # extended DEOM, quadratic coupling
```

**Session check.**  The `upkeep` plugin runs one check declared here at session start, with the
repository as the working directory, so it can cover what CI cannot: the gitignored local data.

Session check: `source/tools/session_check.sh`

`session_check.sh` (with `session_check.py`) exits 0 silently when clean, 1 with one line per
problem --- a dangling `output/data` symlink, an unparseable `config/*.yaml`, an archive that is not
a zip or whose `t_<case>` axis disagrees with its `<case>` array --- and 2 when no interpreter with
numpy and yaml can be found.  It reads array headers only, so it costs about a second.

`check.py` scores `||new - ref|| / ||ref||` per order; the recorded agreement is `~1e-7` for the
harmonic moments and `~1e-11`-`1e-13` for the anharmonic and classical ones.  It also asserts that
every stored moment array is `float64`/`complex128`, and that gate runs on the produced archive even
when no reference archive exists: a prefix with only `block_sp` moments (for instance `C-no_bias`)
is dtype-checked but can never be compared, and the run then exits 1 after `nothing to compare`.
`check_cayley.py
--dressed` reproduces the two-mode benchmarks quoted above (pure dephasing `K = 4,6,8 ->
1.6e-2, 2.3e-3, 2.7e-4`; full spin sector `2.5e-3` at `K = 6`), and `--mps` matches exact
diagonalization to `8.3e-7`.  The surface-hopping regression suite lives in `sh4oqs`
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
`41 9 * * *` schedule (skipping `context/**` and `**/*.md`).  A `changes` job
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
- `cayley` restores that environment and runs `python check_cayley.py --unit --engine --dressed
  --chain --mps`, the algebra/engine/dressed-hierarchy/chain/MPS checks.
- `cdfit` restores that environment and runs `python check_cdfit.py --unit --engine --bary
  --jfraction`: the common-denominator family, the pole finder, the moment algebra, the shared
  barycentric denominator, and the class correction (rotation, guarded Hankel, positivity).

The `changes` filters map paths to jobs: `source/**` to `syntax`; `config/**` plus
`fsutils.py`/`pltools.py` to `config`; `check_cayley.py`, `library/mkct_cayley/**`,
`library/moment/**` and `qutils.py` to `cayley`, and `check_cdfit.py`, `library/mkct_cdfit/**`,
`library/mkct_pade/**` and `qutils.py` to `cdfit` (the `check_cdfit.py` imports it exercises, so an
unrelated driver edit does not pay for it; its `--prefix` archive branch, which also uses
`corrmat`/`fsutils`/`pltools`, is not run in CI); any `environment.yaml`, `requirements.txt`, or `.github/`
change re-runs everything. `need_env` mirrors the `config`/`cayley` gates rather than `config`
alone: `cayley` depends on `build_env`, so a cayley-only change must still build the environment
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
  `parse_xlims` therefore lives in `fsutils` (re-exported by `pltools` for the figure scripts), and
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

**The rule.**  A *fundamental* change — anything under `source/` that changes a driver, a shared
library module, a config, or the requirements — is not finished until the `CI` run on `main` is
green, the `bin-<sha7>` release exists for that commit, and `fetch-binaries.sh` has downloaded it
into `dist/` with a passing numeric check.  `context/**` and `*.md` are not fundamental.  The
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

## Data generation on CI

Heavy data is generated on GitHub Actions by `.github/workflows/data.yaml`, one job per
`<config> × <leg>` where the legs are `moments` (the moments alone) and `mkct` (the moments, then
the MKCT solve); `methods: all` selects the `mkct` leg. The
moments step calls `moments.main(prefix)`, i.e. the default `block_sp` engine.
Each job uploads a `data-<config>-<leg>` artifact holding
`data/<config>/` (the moments land there too). The workflow runs:

- manually (`workflow_dispatch`) for a chosen `methods` value and `configs` list (default: the whole
  A–K `RUNLIST`); and
- automatically on any `source/config/*.yaml` change (`push`/`pull_request`), running **all methods
  but only for the changed configs**.

Keep its default config list in step with the drivers' `RUNLIST`. To retrieve a run:
`gh workflow run data.yaml`, `gh run watch <id> --exit-status`, `gh run download <id> -D <tmp>`, then
copy each `<tmp>/data-<config>-<leg>/*` into `source/output/` (the generic watch/download mechanics
live in the global `ci-artifacts` skill). The automatic path is very heavy (a config edit launches
one long `mkct` job per changed config), so the lightweight checks stay in
`.github/workflows/ci.yaml`.

## Git style

See the global `repo-rules` skill: `type(scope): short summary`, commit only when asked, never
commit secrets or `output/`, and after every push check and report the run (Dependabot PRs are
merged once green; other PRs go to the user).

