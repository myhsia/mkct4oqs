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
  truncated bath-string basis), `symbolic` (the symbolic hierarchy) or `y` (the exact quartic
  bath, quantum cases only — see *The exact quartic bath*); all engines write
  into `output/data/<name>/`.  `-prefix` takes the configs to run — names, `.yaml` paths or
  glob patterns such as `'config/*.yaml'`, expanded by the driver — and `-config-dir DIR` says
  where bare names live (`./config` by default).  Two diagnostic overrides serve a high-order
  run: `-nmax N` replaces the Padé-derived moment order (the `K_max` default follows as `d*N`,
  and the bath-kernel archive keeps the Padé order) and `-outdir DIR` redirects the archives
  (the run directory itself for one config, the root for several).  A config may also set
  `Nmax_Omega` explicitly, but the shipped configs do not: the moment count follows from the
  Padé pair (`N = Pade_m + Pade_n + 2`), and each pair is chosen so that this lands on 25,
  the budget the barycentric degree rule is calibrated for.  `Nmax_Omega` remains available
  for a one-off run that needs a different count.
  The four scalar cases then the four tensorial cases run as
  `-nproc` independent processes (default 4; `min(nproc, #cases)` workers per group), each
  using `-njobs` inner joblib workers (default `-1`: share the cores over the cases in
  each group, `cpu // min(nproc, #cases)`; pass `-njobs 1` for the fastest multi-case run,
  as nested joblib adds overhead).  `-version` prints the build identity (git sha, interpreter,
  loaded dependency versions) identifies a binary; the frozen artifacts are verified by
  `tools/verify_binary.py`, which drives them through their normal flags.  Each worker returns its moments and the driver writes the
  two archives once, after both groups, so no two processes write the same file.  The per-order
  timing is stored as `timing_<case>` `(n_orders+1, 3)` = `[order, cpu_s, wall_s]` (order 0 the
  setup) on **every run whose engine forks nothing** -- `n_inner == 1` and the threads pinned,
  which `-njobs 1` gives and which is the fastest multi-case setting anyway -- so a moments
  regeneration refreshes it as a by-product.  A forked run cannot see its workers' CPU, so it
  keeps whatever `timing_<case>` the archive already holds, guarded by
  `max(order) == len(moments)` (a run at a different `-nmax` inherits nothing) and printed as
  `kept the timing of … (this run forked workers)`.  A timed run also records **which machine**
  measured it and **when its run began**, as `timing_host` (`paths.cpu_model()`, verbatim, e.g.
  `AMD EPYC 7502 32-Core Processor, 8 cores`) and `timing_start` (ISO 8601 with the time zone);
  the start and not the end, because the four cases run in parallel and stop minutes to hours
  apart -- across midnight for a long config -- while they all begin together.
  A keeping run keeps them with the timing, so a figure can label the benchmark rather than the
  machine that draws it.  `-time` therefore only *forces* the serial
  engine, which matters for a one-case run where the default `-njobs -1` would fork.  It also
  writes the four bath-kernel families to
  `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`, `eta_q_01`, `eta_c`).
- `FIG5@stability.py` — draws the scale-invariant per-order relative error between
  `moments.block_sp.*` and `moments.symbolic.*` (same directory), one panel per case,
  real on even orders and imaginary on odd ones; both archives are made with
  `python moments.py -prefix <p>` (one per `-method`).  It also asserts that every
  stored moment array is `float64`/`complex128`.  `check.py`, which gated the same
  comparison against a flat tolerance, is retired — see `REJECTED.md` §14.
- `bary.py` — the **shared barycentric kernel driver**: a front end to `mkct.py` (`-method bary`,
  same run list, case styles and archive writing), writing `output/data/<prefix>/corrmat_bary.npz`
  in the grouped schema so `FIG0`/`FIG4`/`FIG3` pick it up once `bary` is in `corrmat.METHODS`.
  `-depths N1 N2 ...` caches the matrix at those depths as `corrmat_bary_orders.npz`
  (one `(t, C)` under `<case>:N<depth>`, the `corr_<method>_orders.npz` convention) for `FIG6`,
  without touching the production archive.  The degree ladder is not cached as a matrix at all:
  its numbers are in `bary_scan.{json,md}`, and the figure it once fed was retired.  `-degree L`
  pins the denominator instead of the rule `L = N - 11`, which is how a degree scan's best value
  reaches the production archive; `-nmax` is the depth knob and `-moments symbolic` is needed for  `CF-verification`, whose archive
  ships only `qhm` in the symbolic engine (`bary.py` filters the run list through
  `mkct.cases_present`, or it raises `KeyError` on the second case).  Measured read back from the
  archives at the production `dt = 1e-3`: `A-base_line` 0.951 %, `C-fast_bath` 1.317 %,
  `CF-verification` 0.368 % (`CF` still carries the doubled convention, see *Convention
  migration*), with `C(0) = I` exactly.  The fitted denominator these were once compared
  with was retired; its 0.580 / 0.876 / 0.282 and its defects are in `REJECTED.md`.
- `bary_scan.py` — the scan of the shared barycentric denominator: the **degree ladder**
  (`L` over the admissible range at the full moment set) and the **depth ladder** (`N_mom` with the
  degree rule applied), both through the production march and the matrix Frobenius metric, plus the
  scalar autocorrelation at three orders.  Writes `output/bary_scan.json`.  Measured: the ladder has
  an optimum (`A-base_line` 0.953 % at `L = 14`, `C-fast_bath` 1.292 % at `L = 14`,
  `CF-verification` 0.198 % at `L = 19`), and past it the error rises — more poles fit the samples
  and extrapolate worse.  The depth ladder falls from `9313 %` at `N = 20` to `2.54 %` at `N = 24`
  on the reference scenario while the chosen degree grows (`L = 9 -> 13`), and `0.951 %` at
  `N = 25` (`L = 14`); on `C-fast_bath` it goes `791.8, 10.4, 1.292 %` at `N = 20, 22, 25`.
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
  `--count` (the coupling-count table and the reachable `Y`-term count) and `--archive NAME` (end
  to end: the engine at `a = 0` against the stored `qhm` moments of a config, both projections;
  local, since it needs `output/data`).  Measured: 21/21 checks, `1e-13`-`1e-16` where the algebra
  or a kernel is compared, `2.6e-14`/`7.4e-14` on the archive gate.
- `FIG0@corrmat.py` — the basis correlation matrix of one method (the page itself lives in
  `library/corrmat_page.py`, shared with `FIG6`): reads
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
  correlation/coherence window — `xlims_plot`'s second group, with that group's tick
  spacing, so the page stops where the dynamics pages stop — not the cut of the dynamics
  figures; a cut config keeps its full computed width `[0, xlims_calc[0][1]]`, and `-tmax`
  overrides either.  The `qhm`
  page (the first) of every method additionally overlays the HEOM/extDEOM reference `C(t)`
  read from `-ref DIR` (default `.`, the same data directory) in dashed black when it
  exists; the other pages stay method-only.  `-prefix NAME` restricts the run to one
  config.
- `FIG1@cpu_time.py` — the CPU-time comparison of the two engines for `A-base_line`
  (`output/figures/cpu@A-base_line.pdf`; page 1 the 16:1 legend bar, page 2 the 16:9 semilog
  body; colour = case, marker = engine).  It reads the `timing_<case>` arrays of
  `moments.block_sp.mat.npz` and `moments.symbolic.mat.npz`, written by any run whose engine
  forks nothing (`-njobs 1`, or `-time` for a one-case run), so the figure tracks the machine and
  the run that last refreshed the moments: measure it deliberately on the machine the number is
  meant to describe, and re-read it after any moments regeneration elsewhere.  It plots the
  accumulated iteration cost with the basis construction excluded.  One line inside the frame, at
  its south-east corner, reads `Run on \underline{\strut\texttt{<model>}} on
  \underline{\strut\texttt{<date>}}`: the machine
  and the day the benchmark's run began (the archive keeps the full ISO start; the cases stop at
  different times, so the start is the one they share), both read from the archive, with
  `-model TEXT` overriding the name.  The line is right-aligned inside the axes, where the
  block-sparse curves reach only ~0.2 of the height at `N = 25`; at 13 pt it is 395 pt wide against
  a 435-pt axes, measured.  The rotated y-label carries only `CPU time (lg)` — the verbatim model
  string does not fit a 233-pt axes (measured 360 pt at 13 pt) and trimming it would misname the
  machine.  The `\strut` inside each underline is load-bearing: `\underline` puts its
  rule at the depth of the box it wraps, so a model string with a comma or a descender drew its
  rule one step below the date's (measured: rows 50 and 51 at 220 dpi before, both on 50-51 after).
  The source of `fig:cputime`.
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
  (`moments.<method>.scl.npz`) exist; `-method {block_sp,symbolic,bary}` selects the engine
  (default `block_sp`), and the mode is resolved per prefix by `resolve_mode`.  `-method bary` keeps
  the default engine's moments (`-moments` chooses between `block_sp` and `symbolic`) and replaces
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
  every admissible order and write `output/pade_scan.{md,json}`.  `-prefix` restricts the
  scan to some configs (names or paths); because the JSON is replaced, the other configs'
  rows are dropped rather than mixed with a different convention's data.
- Surface-hopping reference: implemented and documented in the companion `sh4oqs`
  repository; `FIG3@reference.py` reads the reference scenario's FSSH matrix from that
  checkout (`-sh`, default `../../sh4oqs/source/output/data`, or `SH_REF_DATA`).  No SH
  data are linked into this repository (the SH figures are drawn in `sh4oqs`).
- `FIG4@robustness.py` — per-method comparison figures, one `<group>@<prefix>.pdf` per
  (`mkct`, `fssh`, `mash`, `dmrg`) group and config; every group present in the data
  directory is drawn and `-ref DIR` is the HEOM/extDEOM reference overlaid on each.  This
  repository keeps the canonical copy and draws `mkct` only; the public repos run their
  synced copy for their own method groups.  Every curve is rebuilt from the
  `corrmat_*.npz` archives with `library/corrmat.py`.  A quantity is drawn when every case
  carries it.  A **scalar-only** prefix
  (only `corr_pade.npz`, from `mkct.py`) gets instead a reduced one-page autocorrelation figure
  (`target-pade@<prefix>.pdf`), the population/coherence/cross pages being dropped for lack of data.
- The surface-hopping accuracy is reported as a table, not a figure: the runner
  `../sh4oqs/source/sh_error.py` writes `output/sh_error.json` / `.md` with the relative
  Frobenius error (`||C - C'||_F / ||C'||_F`, %, over `[0, tf]`) of every method against
  HEOM, per demo.  The per-method figures (`target-pade@`, `fssh@`, `mash@`, `dmrg@`) are drawn
  from the same metric's inputs in each method's own repository.
- `FIG3@reference.py` — the consolidated reference-scenario comparison figure
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend; page 2 the classical-bath legend;
  page 3 the quantum-family body (HEOM plus the MKCT and FSSH archives that exist, for
  `qhm`/`qah`); page 4 the classical-family body (the same for `chm`/`cah`); pages 5–6 the two
  coherence± bodies; page 7 the bath kernels.
  Colour encodes the case and linestyle the method (MKCT solid, FSSH dashed, HEOM black solid), with one
  legend per family; see `COMPARE_GROUPS` / `LEGEND_QUANTUM` / `LEGEND_CLASSICAL`.  A method enters
  only when its `corrmat_<method>.npz` is present: the current `A-base_line` data hold MKCT and
  FSSH, so the drawn figure has those two and HEOM.  All curves are rebuilt from the `corrmat_*.npz` archives
  (`library/corrmat.py`).  A scalar-only prefix gets a reduced one-page MKCT-autocorrelation figure instead.
- `FIG2@pade_conv.py` — Padé-convergence figure for the reference scenario: takes the displayed orders
  from the Padé-order scan (`output/pade_scan_results.json`) via the explicit `PICKS` list (falling
  back, when `PICKS` is None, to the best-ranked pair plus two others spanning the bounded error
  range), solves the QHM GQME at those orders **in memory** and writes
  `output/figures/pade@<prefix>.pdf`: page 1 the legend bar, page 2 the
  auto-/cross-correlation Re/Im grid beside the square reference-scenario error
  matrix with its colour bar (only the best pair is marked, with the star; the displayed orders are
  not boxed on the map), and page 3 a
  **wide** page pairing `target-pade@<prefix>.pdf`'s second page (copied, never
  redrawn, width unchanged) with that same matrix scaled to the page's ink top and
  bottom, plus a **legend column** that keys the body the page carries — `QHM`, `QAH`, `CHM`, `CAH`
  and the reference (`HEOM`, or `extDEOM` for a quadratic config) — taken from
  `FIG4@robustness.py`'s `VARIANTS` by import, the same way `FIG7` does, so the column and the body
  cannot drift; page 2's order key stays on page 1's bar.  The page carries no case tag, and all
  panels overlay the HEOM
  reference.  The grid's x window and ticks are the correlation/coherence group of
  `xlims_plot` (the dynamics window), while the solve still runs to `xlims_calc`; a cut config
  keeps the full computed width.  The solved curves are not archived: every curve a figure or a comparison draws is
  rebuilt from a `corrmat_*` archive through `library/corrmat.py`, so a per-order copy here would
  be a second source of truth that nothing reads.
- `FIG6@bary_conv.py` — **the barycentric convergence page**: `output/figures/bary@<prefix>.pdf`,
  page 1 the 16:1 legend bar, page 2 the 16:9 body, the 4x4 basis-correlation grid of the
  quantum-harmonic case at three moment depths (left, the HEOM matrix dashed underneath) beside the
  error against the moments consumed (right, log axis), page 3 the same wide `target-bary@…` +
  error-panel pairing as `FIG2` (with the ladder in place of the matrix), whose legend column keys
  the body's cases rather than page 2's depths.
  It is the barycentric counterpart of
  `FIG2`, and the same `library/corrmat_page.py::convergence` layout draws both, so the two pages
  cannot drift apart.  Reads `output/bary_scan.json` for the ladder and the selected depths and
  `corrmat_bary_orders.npz` for the curves; repeats no solve.  The error axis is clipped to a decade
  above the best measured value with the out-of-band points pinned to the top edge and ringed,
  because the shallow end of the ladder spans many decades and an unclipped axis flattens the region
  the figure is about.  `-picks N1 N2 ...` overrides the three depths.  Its x window, and its tick
  spacing, are the correlation/coherence group of `xlims_plot` — the same as the dynamics and
  `FIG0` pages, and a cut config keeps the full computed width.
  The **degree** ladder -- where the error has an interior optimum, so `L` is not a knob and the
  method carries one parameter -- is text, not a figure: `output/bary_scan.md` lists it per config
  beside the depth ladder, with the optimum starred.
- `FIG7@demo.py` — **the paired demo pages** for the conference abstract, one per entry of its
  `PAIRS` list (`A/F`, `C/D`, `E/F`) and one per entry of its `STACKS` list (`EFCD`: the two
  temperature limits above the two bath timescales), written as
  `output/figures/compare@<letters>.pdf` (or `compare-short@<letters>.pdf` under `--short`, below)
  and named after the config letters unless `-out` overrides
  it for a single `-pair`/`-stack`; `-stack EFCD` rebuilds the stacked page alone.  A stacked page
  puts one pair per band (band seam `PAIRSEAM = 0.095`, chosen so the gap between two stacked pairs is 2x the gap
  between the Re and Im panels of one pair (measured 26.5 against 13.25 pt)), gives the letters in order (`a b1 b2 c d1 d2`
  then `e f1 f2 g h1 h2`) and carries the legend as a **transparent 16:1 strip above the bands** — the frame's face is
  `"none"` while its grey edge stays, which `framealpha` alone cannot do — stretched across the
  whole drawing width (`left = 0.04`, `right = 0.96`, no legend column), while a single pair
  keeps the fitted column on the right, and the `Time` label hangs under the bottom row's tick labels, with the
  bottom margin a **fixed 36 pt** rather than a fraction of the page (`bottom = 36 / page height`),
  so its ink sits 6.48 pt above the page edge on a 291.6 pt and on a 638.6 pt page alike; four
  columns, two rows, each config drawn as the same pair — population spanning both rows, then the
  auto-correlation with `Re` above `Im` (HEOM overlaid).  The reference scenario (`-a`, default
  `A-base_line`) comes first and a second scenario (`-b`, default `F-highT`) second, so the two
  halves are read identically; the column widths keep each config's own population:correlation
  window ratio while each config takes half the page.  **Only the two outer edges carry a scale**:
  the reference population keeps `0/0.5/1.0` on the left with its `rho` labels inside that band,
  between the ticks (the family's `_pop_split_labels` pin), while the high-temperature population
  and the reference correlation column are bare — they share those scales — and the
  high-temperature correlation column carries `+-1` on the right of *both* `Re` and `Im`, its label
  at the same pin, inside the numbers' column at the height the dropped `0` would occupy.  The panel letters `(a)`, `(b_1)`, `(b_2)`, `(c)`, `(d_1)`, `(d_2)` are plain `$\mathtt{(b_1)}$` text with **no frame** — `pltools` sets `text.usetex`, so the typesetting goes through LaTeX and `\mathtt` covers the parentheses and the subscript digit as well (matplotlib's own mathtext would take the parens from the symbol font whatever is wrapped).  `_align_letters` pins their **ink** box **4 pt inside the right spine and 4 pt below the top spine, both constants**, measured after a draw and corrected once — the relative inset of `_align_corner_badges` would put a full-height population panel's letter 5.8 pt down against a half-height correlation panel's 2.8 pt, and a wider panel's 2.9 pt in against 2.2 pt, so neither the tops nor the right-hand gaps would match.  Measured: 4.00 pt on both axes for all six, glyph tops 275.94 pt for `(a) (b_1) (c) (d_1)` and 147.63 pt for `(b_2) (d_2)`.  One per grid,
  `(a)`/`(c)` for the two populations and a pair for each correlation column — sit at the
  **north-east** corner (the curves start at the north-west one, `C(0) = 1` and `rho_11(0) = 1`, so a
  box there would land on the data), and the `Re`/`Im` tags at the south-east corner.  A
  **legend** fills the right of the wider canvas: `left = 0.04`, `right = 0.84` and a frameless
  legend axes at `[0.8878, 0.15, 0.10, 0.81]` (the population panel's band), one entry per case in
  the `VARIANTS` order with its
  own line sample.  The entry spacing is **fitted**, not fixed: the frame grows by
  `(n-1) * font.size` per unit of `labelspacing`, so the driver draws, measures the frame
  against the population panel's band and corrects `labelspacing` (at most three passes); the
  two rectangles then coincide at `y 43.74..279.94 pt` (height 236.20) with residuals
  `+0.00 / -0.00 pt`.  The **frame is matplotlib's default** — the rounded light box with a grey edge that the
  `_legend_bar` pages also carry, so the two legible legends of the family look alike; nothing
  about that box is retyped here.  The margins
  are **fractions of a 14.4 in page**, so matching the family's 0.08 would double them in
  points: `left = 0.04` gives the same 41.5 pt as `target-*.pdf`; the legend sits in its own band on the right (there is no
  separator rule; one was drawn and removed, its position kept): the frame is
  `x 922.3..1022.3 pt`, `y 46.2..274.6 pt`, 51.4 pt clear of the last panel and 14.5 pt from the
  page edge.  The labels are `FIG4`'s `\ttfamily` strings, so the legend matches the panel
  letters, and `Time` is centred on the plotting area (`x = (0.04 + 0.84)/2`), not on the figure.  Both are
  placed by `GridPlt._align_corner_badges` (a 2.5 % inset of the axes width and height, measured on
  the patch), not by a fraction of the axes given at the call site.  The **letters** use a local
  `_align_letters` instead, with both insets constant at 4 pt, so the six letters match in
  their top and right-hand gaps whatever each panel's size; the top row lands on one line
  (measured `y = 275.94 pt` for all four) and `(b_2) (d_2)` on another (`147.63 pt`).  The page is **nested grids** — an outer `2 x 2`
  (`wspace = SEAM = 0.10`) holding one `subgridspec(2, 2, wspace = hspace = 0.1)` per scenario —
  so the pair keeps the family's geometry while the scenario seam gets its own value: measured
  `18.81 / 39.50 / 18.81 pt`, the seam 2.10 x the inner gap.  The same numeric `0.10` gives both
  because the outer gap is a fraction of a *half* page and the inner one of a panel.  Margins are the
  family's (`left = 0.08`, `right = 0.92`, `top = 0.96`, `bottom = 0.12`) and the labelled ink stays
  20.4 pt inside them; the narrow inner gaps are only possible because no panel carries numbers on
  an inner edge.  The page is drawn **twice the family's width**,
  `figsize = 2 * GridPlt.W` = 14.4 x 4.05 in, so each panel carries twice the points per unit time;
  the fonts are absolute points and are raised to **16 pt** for this page (`plt.rcParams[...] = 16`,
  set after `pltools`' 15), so the figure is meant to be inserted at its **natural size** (~28 cm) —
  squeezed back into 14 cm the text would halve.  The correlation label sits *between* the `+-1`
  numbers (`GridPlt._pin_ylabel`, 10.3 pt from the spine) with 2.95 pt of vertical clearance, and
  the `Time` label needs `bottom = 0.15` with `va = "bottom"` to clear the x tick labels
  (measured 3.9 pt).  At that width the config's own tick
  count fits again (four x labels; the three-label cap was for the narrow page, where a fourth
  collided into `2432`).  Measured clearances: `rho` labels 28.9 pt from the
  nearest number, the correlation labels 8.1 pt, the two middle columns none.  The case styles and
  the loader are imported from `FIG4@robustness.py`, so the two figures cannot drift; `--bar`
  prepends the 16:1 legend bar.  It reads the archives only and solves nothing.
  **`--short` is the two-column sheet.**  It writes a second group,
  `output/figures/compare-short@{AF,CD,EF,EFCD}.pdf`, and leaves `compare@*` alone: the four long
  pages regenerate pixel-identical (`magick compare -metric AE` = 0 on all four at 150 dpi).  Three
  things change.  (i) *Every window loses its last tick range*:
  `[[lo, hi], n] -> [[lo, hi - (hi-lo)/n], n-1]`, the step unchanged, so A/D read `0 8 16 24` +
  `0 8 16`, C/E `0 12 24 36` + `0 12 24` and F `0 4 8 12` + `0 4 8`, and the axis ends on the last
  tick it keeps (measured from the page text on all four).  Every pair becomes 3:2, where the long
  page's A/D and C/E are 4:3, so the three single-pair shorts share one geometry.  (ii) *The
  right-hand column's entry is one rounded box stood on its side*: the line sample's 2.6 em becomes
  the chip's **height**, 41.60 pt, and its 16.40 pt cell height its **width** (both measured on the
  PDF's stroke path), so the column is 1.025 em + 2 borderpad = **29.20 pt** wide where the
  line+text column took 54.40; 3 pt circular corners, edge = the curve's colour and dash, face a
  **10 % tint of that colour** — put into the
  face colour, never a patch-level `alpha`, which would fade the edge too, as the `Re`/`Im` tags
  do; measured over white `rgb(250,233,234)` QHM, `(233,241,247)` QAH, `(244,240,248)` CHM,
  `(234,245,234)` CAH, `(230,230,230)` HEOM, each the 0.1 blend within 1/255.  The label runs
  **clockwise** (`rotation = 270`, the family's right-hand `ylabel` convention) with
  `rotation_mode = "anchor"` and its baseline `_CAP_EM/2` left of the cell centre, so the cap band
  is centred across the 16.40 pt width and the label's length across the 41.60 pt height: measured
  `HEOM` 32.77 pt long with 4.4 pt at each end, `QHM/QAH/CHM/CAH` 24.58 pt, cap ink 2.95-3.33 pt
  from either side (the 0.19 pt CMTT overshoot, as before).  The legend's own labels stay empty with
  `handletextpad = 0`.  **Only the column is boxed**: the stacked page's strip keeps the family's
  line + text, which has the horizontal room for it (five entries across 681 pt, the strip 27.76 pt
  tall in its 34.0 pt band), and `--bar` carries line samples, since a chip on its side cannot sit
  in the 34 pt strip.  The box fills the legend's handle
  cell, whose lower-left is `(-xdescent, -ydescent)` — the convention `HandlerPatch` draws with —
  so the chip is centred in its cell; drawing at `(xdescent, ydescent)` lifts every entry by
  `2 * ydescent` (5.6 pt at 16 pt), which put `QHM` against the frame's top
  and left `HEOM` adrift from its bottom (measured 0.80 / 12.96 pt).  Centred, the same
  measurement reads **6.40 pt above and 7.36 pt below** on the column and on the EFCD strip alike;
  the 0.96 pt residual is matplotlib's own frame slack, 0.34 mm at the page's natural size.  Three
  details keep the chip a sample of the curve rather than a look-alike.  Its edge takes the
  **curve's linewidth** and is **round-capped**: a patch keeps `Patch`'s butt caps, which drew the
  dotted entries as short square dashes (PDF `linecap="0,0,0"`) where the panels draw long round
  ones (`1,1,1`).  Its dash is **scaled so whole periods tile the closed path**: `BoxStyle.Round` is one
  path that starts and ends at the same point, the loop is `2(w+h) - 1.5072 dr` (the corners are
  quadratic Beziers, `1.6232 dr` each, not quarter circles) = 111.48 pt against a 5.475 pt dotted
  period, and a pattern cannot wrap a path, so the seam cuts one gap into two pieces that sum to
  `off + (L mod P)` whatever the phase is — measured 5.955 pt against 3.975 pt elsewhere (4.18
  against 2.2 pt of visible gap), which no phase can equalise.  `_loop_pattern` instead scales the
  whole sequence by `L / (kP)` with `k = round(L/P)` (20 here, scale 1.018: `1.527 / 4.047` against
  the curve's `1.500 / 3.975`, the on:off ratio untouched), so the seam falls on a period boundary
  and the raster measures 20 dots and 20 gaps, all 2.12-2.40 pt (median 2.28), the seam included.
  And the label is
  set on its **baseline**, `0.6325 em` below the cell centre (the measured CMTT cap height,
  10.12 pt at 16 pt), because `va="center"` centres the text box, whose descent carries no ink and
  lifted the capitals 1.16 pt; the caps now sit 3.14 pt from either edge (measured cap top 3.145,
  baseline 3.135), and the ink reads 3.33 / 2.95 only because CMTT's capitals dip 0.19 pt below
  their baseline, while `QHM`/`QAH` keep that cap line with the Q's tail 0.92 pt off the bottom.
  The
  handler is a `HandlerBase` in
  this driver, **not** in `pltools`, so the shared copy stays byte-identical and nothing needs
  syncing; the chip takes its colour and dash from the handles the population axes already carry,
  so it cannot drift from the panels, and the outer frame, the fitted `labelspacing` and the stacked
  strip's `mode="expand"` are reused unchanged.  (iii) *The width is content-driven*.  The long page
  fixes `2W` first and lets the points-per-time-unit fall out of it (6.717 for a pair, 5.150 for
  EFCD); the short page keeps that unit and takes the band the shortened spans need, plus the long
  page's margins **in points**, each the long page's value less half its 14.5 pt edge gap: 34.22
  left, 44.15 to the legend frame, 7.25 to the paper edge (the long page keeps 41.47 / 51.4 /
  14.5), and the measured boxed column, 1.825 em = 29.20 pt against the line+text column's
  100.0 pt.  The
  **gaps are distances taken from the long page's own**: the population|correlation and the
  scenario seam a **third** (18.81 -> 6.27 and 39.50 -> 13.17 pt) and the Re|Im row gap **half**
  (12.53 -> 6.27), which is why the two horizontal-into-vertical gaps agree; because a fraction of
  a shrinking average is not a shrinking distance, each is converted back to the wspace that draws
  it (`w = 2g/(band - g)`, and for the rows `2h/(4 + h)` = 0.0488), and the short page's own scales
  give 7.21 / 15.14 / 7.04 pt on EFCD.  Measured MediaBoxes:
  `677.90 x 291.60 pt` (ratio 2.325, was 3.56 before the short group existed) for all three pairs
  and `715.99 x 694.13 pt` (1.032, was 1.49) for EFCD; the height never moves, so the ratio falls,
  and the trim leaves the ink 9.36 pt from the left edge and 7.20 pt from the right (12.48 pt on
  EFCD, whose right column carries tick labels), with the pair page's right-hand labels still
  22.56 pt clear of the legend frame.
  At `\textwidth` (17.8 cm) the 16 pt text prints at 10.7 pt against the long page's 7.8 pt, while at
  `\columnwidth` it would still be 5.2 pt — this group targets a float spanning the two columns, not
  a single-column float.  The driver prints the fit: the boxed frame lands in its reserved slot
  `29.20 pt` in `29.20 pt` (residual `0.00`), the column's `borderpad` leaves 6.40 pt at each end
  and the fitted spacing 10.56 pt between the five chips (measured 10.56 on all four), and the
  stacked strip measures 27.76 pt in its 34.0 pt band with the line + text entries.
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
    moment iteration (`block_moments.py`), and the fast Wick/hafnian expectation
    (`expval_bath_poly.py`).  The classical bath uses the Poisson `iLSB` branch and the
    classical variance; the quantum anharmonic term uses the family-1 `coth` weight.
  - `yterm/` — the **exact quartic bath** (`-method y`), the closure's replacement:
    `algebra.py` (the `Y_m^{a,b}` action of `iL_0`/`iL_1` and the `[x, .]` collapse),
    `table.py` (the single-oscillator equilibrium tables, the normal ordering `merge`, and the
    `J`-integrated kernels), `string.py` (ordered bath strings, their Liouvillian action and the
    continuum pairing rule) and `moments.py` (`y_moments`, the driver's entry point).  Why it
    exists, what it measures and why `sum_k c_k f(w_k)` never appears are in `REJECTED.md`
    section 22; the conventions are under *The exact quartic bath* below.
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
- `corrmat_page.py` — the **4x4 basis-correlation page**, the one owner of that figure
  specification: `page(case, series, tf, parts, ref, ref_label, tag)` draws the `C_ij(t)` grid for a
  *list* of `(t, C, colour, style, label)` series, with the real part blue and the imaginary part red
  for the single-method case and one colour per series otherwise, the reference dashed black, and
  `parts = ("re",)` / `("im",)` for the split pages.  `convergence(case, series, tf, right, ...)`
  is the same grid beside a right-hand panel, which is what the two convergence pages (`FIG2`,
  `FIG6`) draw.  The panel callback is `right(ax, cax)`: `cax` is that panel's colour-bar axes
  (`None` when the panel has none).  Passing `panel_aspect` (the panel's data `dy / dx`) sizes the
  column to it instead of to a flat share — the panel's top lands on the grid's top spine, its bar
  (thickness `GridPlt.panel_bar_height`) flush with the grid's bottom spine, the cells square — so
  the column carries no dead space; the grid yields the width.  `FIG2` passes it, `FIG6` keeps the
  flat slot.  `page` and `convergence` draw **no case tag** when `tag = None`, which is how `FIG2`
  emits its two panels.  `FIG0` (one method) and `FIG6` (one curve per depth) both import it; the `FIG0`
  render was verified pixel-identical across all four pages after the panel split.
- `pdfpage.py` — PDF composition for the wide figure pages: `attach_right(base, page, panel, gap,
  out, front)` copies a page at its own width, scales a tight-cropped panel to that page's **ink**
  top and bottom (measured by rendering at 300 dpi and thresholding, with a warning-and-page-box
  fallback when no rasteriser exists), and writes the wider sheet.  `strip_ground` turns every
  white fill into an unpainted path end (`f` → `n`, `b` → `S`), so no page carries a white artboard
  or an opaque axes patch and a beamer background reads through; it is applied to every page
  written, our own included, and `strip_file(path)` applies it to an existing PDF in place — the
  repair for a figure produced before pages were drawn without an artboard, since a regenerated
  figure already comes out transparent.  Needs `pypdf` (plotting-only; no frozen entrypoint
  imports it).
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
  a Slurm allocation, `paths.cpu_model` names the chip and its usable cores for a benchmark's
  `timing_host`, `paths.version_string` backs `-version`).  The chip is the `/proc/cpuinfo`
  *SKU*, which carries its own count (`AMD EPYC 7502 32-Core Processor`) while the recorded
  number is the allocation (`8 cores`), so `FIG1@cpu_time.py` strips the SKU's count before
  display and a 32-core node running an 8-core job cannot read as a contradiction.  `fsutils` holds the config
  loader (`load_config`, which merges a config's relative `"*x"`/`"/x"`/`"+x"`/`"-x"` overrides onto
  its `base:`), `ensure_dir` (every writer creates its output directory), the writers and loaders
  (`save_time`/`load_npz` for one `(t, y, identifier)` series, `save_group`/`load_group` for
  per-case series with their own time axes, `save_moments`/`load_moments` for the moments,
  `load_timing`), the canonical `moments_filename`, and the text formatter `tab_str`.  `pltools`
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
  quoted for it below are the new measurements.  The manuscript's `context/figures/` copies are
  still the old-convention plots until the text is migrated.  `A-base_line_tf6` and
  `CF-verification` data still carry the doubled convention and their quoted numbers are the
  pre-migration ones until those scenarios are regenerated; `CF-verification`'s config also moved
  to `epsilon = 20` (see its bullet), so its existing archive is no longer what that config
  produces.  Numbers in this guide that trace back to the old `E-fast_bath` run (the 0.763 / 0.727
  / 44.6 / 19.4 entries of the cross-method comparisons) are pre-migration measurements of what is
  now `C-fast_bath` and have not been re-taken.
- **Every config's Padé pair is its own scan's best, verified at `dt = 1e-3`.**  Inheriting the
  base pair is wrong: `D-slow_bath` at the inherited `(6,11)` gives 7.75 %, `E-lowT` at `(4,9)`
  gives 5.02 % (and is ill-conditioned enough to raise on the CI's LAPACK), and the scan's own
  `dt = 1e-2` ranking is not the `1e-3` ranking.  The measured set at `[0, 36]` with 25 moments is

  | config | pair | Padé | bary |
  |---|---|---:|---:|
  | A-base_line | 7/13 | 2.071 % | 0.951 % |
  | B-no_bias | 6/11 | 2.676 % | 0.939 % |
  | C-fast_bath | 9/14 | 1.272 % | 1.317 % |
  | D-slow_bath | 7/14 | 0.888 % | 0.861 % |
  | E-lowT | 5/12 | 1.003 % | 1.053 % |
  | F-highT | 7/14 | 0.169 % | 0.526 % |
  | G-linear_quad | 5/10 | 0.721 % | 2.475 % |

  All seven satisfy `m + n + 2 <= 25`.  `G-linear_quad` is the one config where bary loses to Padé
  by a wide margin, so its barycentric curve should not be presented without its own degree scan.
  **Drift, 2026-12-02.**  The table predates the configs as they now stand: the shipped pairs are
  `A 10/13`, `B 7/16`, `C 9/14`, `D 9/14`, `E 8/15`, `F 10/13`, `G 5/10`, and the windows are no
  longer `[0, 36]` (`A`, `B`, `D` `[0, 32]`; `C`, `E` `[0, 48]`; `F` `[0, 16]`; `G` `[0, 13.5]`).
  Only the rows above were measured, at `dt = 1e-3`; the pairs in the table are those
  measurements, not the configs' current values, and none of the rows was re-verified after the
  configs moved.  `A-base_line`'s scan was re-taken for the convergence page (`dt = 1e-2`,
  `[0, 32]`, 138 feasible pairs): its best pair is `[7/15]` at 1.108 %, and the page displays
  `[7/15]`, `[6/14]` (2.955 %) and `[5/7]` (10.696 %) — what the manuscript's `fig:pade`
  paragraph quotes.  That best pair is **not** the config's production `[10/13]`, so the
  headline claim of this bullet no longer holds for `A-base_line`.
- **The Padé kernel is singular in the classical channel for A–D, so their `corrmat_pade.npz` cannot be
  built.**  Measured 2026-12-02 with scipy 1.18.1: at the shipped pairs the kernel Padé of `chm` raises
  `LinAlgError` for `A` (`10/13`), `C` and `D` (`9/14`), and `B` (`7/16`) raises for `chm` and `cah`; `E`, `F`
  and `G` are fine.  The offending object is one element of the 4x4 kernel matrix (element `(0,2)` for
  `A`/`chm`), whose Toeplitz block is exactly singular.  scipy now raises on an exactly singular `solve`
  where the version that produced the old archives only warned, which is why those files existed once and
  are gone.  For `A`/`chm` the only admissible block-sparse pairs are low order — the best is `(5,7)` at
  **10.7 %** against HEOM — so no high-order Padé exists for that channel.  The symbolic engine does run at
  the same pair but returns **10.08 %** where `block_sp` gives **1.72 %** for `A`/`qhm` (the moments agree to
  1e-8; the derived coefficients reach ~1e23), so it is not a substitute.  `pade_scan.py` scores **QHM only**,
  so its `null` rows are not a four-case certificate and the scan never sees this failure.  Consequence:
  `FIG0`/`FIG4` draw whichever archive exists, and the talk uses the **bary family for every scenario**
  (`target-bary@A…G`, `corrmat-bary@A`) instead of mixing the two methods.  Measured bary against HEOM (QHM,
  the displayed window): `A` 1.362, `B` 0.576, `C` 1.588, `D` 1.146, `E` 1.125, `F` 0.369, `G` 2.475 %.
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
- **The moment budget is the pair's, and 25 is the number to hit.**  With the degree chosen by a
  scan, 21 moments reach 2.139 % on `A-base_line` while 25 reach 1.362 %, and the rule
  `L = N - 11` lands on its optimum only at `N = 25` (`L = 10` at `N = 21` gives 8.515 %).  The
  configs therefore state pairs with `m + n + 2 = 25` (`A [10/13]`, `B [7/16]`, `C [9/14]`,
  `D [9/14]`, `E [8/15]`, `F [9/14]`) and no `Nmax_Omega`.
  **The degree rule does not extrapolate (measured 2026-12-01).**  At `N = 36` (current
  convention, `-nmax 36`; the first 25 moments reproduce the production archive exactly)
  the `A-base_line`/`qhm` ladder is `5.478 % (L = 18)`, `1.0966 % (L = 20)`, `2.664 % (22)`,
  `6.111 % (24)`, and the inherited rule `L = N - 11 = 25` gives **7.186 %**.  So the budget
  buys little -- `1.3567 %` at `N = 25`/`L = 14` against `1.0966 %` at `N = 36`/`L = 20`, a
  19 % relative gain -- and an extended run needs its own degree scan.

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
  load-bearing for the published order scan, so it is left alone: fixing it shifts the effective
  order rather than improving it (`fixed(m, n)` reproduces `as-is(m-1, n-1)`), and any fix must be
  paired with a regenerated `pade_scan.md`.  New code that builds its own Taylor series divides by
  the factorial.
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
  (optional, no longer used by the shipped configs) is the moment budget; without it the order
  follows `Pade_m + Pade_n + 2`.
- **`A-base_line_tf6`** is an out-of-band config, absent from every `RUNLIST`: it inherits
  `A-base_line` and cuts `xlims_calc` to `[[0, 6], 2]` for the converged MPS/tDMRG comparison.  The file
  records the reason: with that comparison's discrete bath (`wmax_factor = 6`, `w_max = 24`,
  `N = 32`) the recurrence sits at ~8.4, so `t <= 6` is safe.  Select it with `-prefix
  A-base_line_tf6`.
- **`CF-verification`** is an out-of-band config, absent from every `RUNLIST` and from every
  manuscript figure: it is the model of the published CF-MKCT article (coupling diagonal in the
  energy basis, so the populations do not move), used only to show that the continued-fraction
  machinery reaches a converged answer against the same solver's reference.  It inherits
  `A-base_line` and overrides `wC = 1`, `epsilon = 20` (`epsilon/2 = 10` is the article's
  `Delta/2`), `Delta = 0` (no tunnelling), `beta = 5` and `lambd = 1/pi` (the article's
  `J = 2*gamma*omega*exp(-omega/omega_D)`).  Because this repository's `V = sigma_z/2` carries a
  `1/2` that the article's `Q = sigma_x` does not, the model coupling is one quarter of the
  article's at that `lambd`: the config is a self-consistent continued-fraction-versus-reference
  check, not a quantitative reproduction of the article's curve.  Its moments come from the
  symbolic engine (`-method symbolic`, about a minute for `qhm` at 25 moments) and its reference
  from `reference.py`.  The diagonal Padé converges there and not on the reference scenario; the
  numbers are in `REJECTED.md` at the repository root.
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
  time axis is physical; the solver internally rescales by `scale`. With `scale = s`, the stored moments and
  kernels carry `Omega_n^s = s^n Omega_n` and `theta_n^s = eta_n^s = s^{n+2}(...)`, and the solver recovers
  physical values via `Omega/s` and `Kt/s^2` (i.e. `Omega_n = Omega_n^s / s^n`). Do not treat `scale` as a
  physical parameter.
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
- **Legends are transparent with a frame line, everywhere.**  `library/pltools.py` sets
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
  (bary) and 4.3 pt (pade, the bar's label) above the paper edge.  Only `bary@A_base_line` and
  `pade@A_base_line` are generated; the C/F archives exist but no `bary@C` or `pade@F` page is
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
  a config's Padé order changes: A's file stopped at 20 while its config allows 24 (25 points),
  and the file was rebuilt with `moments.py -prefix A-base_line -nproc 8 -njobs -1
  -inner_max_num_threads 1` (3 min 11 s wall on this Mac).  The tick step is 3, so the axis runs
  0, 3, ..., 24.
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
- **Figure pages carry no artboard** (`library/pltools.py`): the module's `rcParams` block sets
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
  `-outdir`), never from the home directory.  At `A-base_line` (N = 25, four cases, both
  projections) the block-sparse engine takes **5 m 36 s** (`-nproc 4 -njobs 1`) and the symbolic
  engine **50 m 17 s** at `-nproc 4 -njobs 2` (it was 82 m 49 s at `-njobs 1`): the symbolic
  engine is the long pole and the inner workers are worth using.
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
- **The exact quartic bath** (`-method y`, `library/moment/yterm`) supersedes that closure for the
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
  - Not implemented, and both raise: the classical bath (Poisson branch, so `cah`) and nonlinear
    coupling.  `-method y` therefore drops the classical cases.
  - **Cost, measured** (`A-base_line`, one core, `-case qhm,qah`, both projections): **12.8 s** at
    `-nmax 10` and **17.1 s** at `-nmax 12`.  The limit is not the kernels but the number of distinct
    *ordered* bath strings — 1 873 at order 10 and 8 641 at 12 for `a = 0` (x2.15 per order), 5 607
    and 34 390 for the reference `a = 0.108` (x2.5) — against the block-sparse engine's x1.21,
    because that basis is normally ordered while this one must keep the order (a pair's kernel is
    ordered).  So the engine reaches `N ~ 18` at `a = 0` and `N ~ 15` at the reference `a` before the
    `max_terms` cap (5e5, refused with a message); the 25-moment production archive needs a
    **normal-ordered canonical form** first, which is the next step and the only obstacle between
    this engine and the `qah` archive.  The kernels are cheap: 168 `J` nodes, one Fock space each,
    seconds.
- **`anharmon` is rescaled with `scale`, and it should not be.**  `moments.py` multiplies the
  (dimensionless) quartic coefficient by `rescale` along with the frequencies, so the archived
  `qah`/`cah` moments carry `a^2 s^2`, while a Hamiltonian that scales as `s H` keeps `a^2` fixed
  (`a^2` multiplies `w_j q_j^4/4`).  Measured on `A-base_line` (`s = 0.25`, `a' = 0.4`): the archive
  reproduces exactly with `a^2 = 0.0117 = 0.1867/16`, while the manuscript quotes `a = 0.432`,
  `a^2 = 0.1867`.  Flagged 2026-12-15, **decision pending**: fixing it changes every `qah`/`cah`
  number and figure, so it is not done silently.  The Y engine consumes the same value the closure
  does (it squares `anharmon`), so the two stay comparable either way.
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
```


Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -prefix A-base_line -method block_sp     # -> output/data/A-base_line/
python moments.py -prefix A-base_line -method symbolic     # -> same directory
python FIG5@stability.py                                   # block_sp vs symbolic, drawn
```

The surviving method and its regressions:

```bash
python mkct.py -prefix A-base_line -method bary         # -> corrmat_bary.npz
python check_bary.py --bary --jfraction
python FIG3@reference.py                               # -> compare@<prefix>.pdf (MKCT, FSSH, HEOM)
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
python bary.py -prefix CF-verification -moments symbolic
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
(`A-base_line`): `epsilon=2`, `Delta=1`, `beta=0.5`, `lambd=0.5`, `wC=4`, `a'=0.4`; the robustness
scenarios are `B`–`F` (no bias, bath timescale, temperature) plus `G`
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

**Figure layout.** For a single-window config (2-entry `xlims_calc`), each per-method PDF (`target-pade@`/`fssh@`)
is: page 1 the **legend bar** — a 7.2×0.45 in (16:1) legend-only strip copied from the combined figure,
spanning the same left/right margins (`GridPlt._legend_bar`); page 2 the **combined body** — population
on the left and the autocorrelation/cross-correlation Re/Im 2×2 grid on the right, no legend
(7.2×4.05 in, 16:9; `GridPlt.reim4gridplt(..., pop_lines=..., pop_xlims=...)`), a `2×3` gridspec
with `wspace = 0.1`, `hspace = 0.1` and the population spanning both rows; its three column widths
are `[pop span, corr span, corr span]`, so they are equal while `xlims_plot` gives both families one
window and scale with the spans when it does not; page 3 the **coherence± body** (16:9, no legend;
plain `reim4gridplt` without `pop_lines`).
Every page pins `left = 0.08, right = 0.92` (the bodies also `top = 0.96, bottom = 0.12`), so the
frame margins are symmetric and the legend bar spans the axes' full width; a cut body uses
`width_ratios = [3, 2]`, `wspace = 0.05`, `hspace = 0`. A cut (two-window) PDF is shorter: page 1 the
legend bar, page 2 the **population** page (a 1×2 cut with no Re/Im row), pages 3–4 the
**correlation** and **coherence±** bodies, both the standard single-window 4-grid (rows = quantities,
columns = Re/Im) over the config's full span with its own tick spacing
(`FIG4@robustness.py::std_xlims` derives it from the cut's windows, taking the spacing from the
window that reaches the end of the run, while the population keeps the
config's cut `xlims_calc`). The
reference scenario (`A-base_line`) is additionally consolidated by
`FIG3@reference.py` into a single `compare@A-base_line.pdf`: page 1 the **quantum-bath legend**, page 2
the **classical-bath legend**, page 3 the **quantum-family body** (HEOM plus the methods whose
archives exist, MKCT/FSSH, for QHM/QAH; the reference data hold MKCT and FSSH), page 4 the
**classical-family body** (the same for CHM/CAH), pages 5–6 the two
**coherence± bodies**, page 7 the **bath kernels**. Colour encodes the case and linestyle the method
(MKCT solid, FSSH dashed, HEOM black solid), with one legend per family. `FIG4@robustness.py` still writes the per-method
`target-pade@A-base_line.pdf`, because its `RUNLIST` is shared with the sibling repositories, whose only
scenario is the reference one; the manuscript uses the consolidated pages for that figure. The
legend bar is included once per LaTeX figure via `\legendbar{X}` (page 1), while `\benchfig{X}` includes
the legend-free body (page 2); the reference scenario is included via
`\comparepage{n}{X}` as legend (page 1),
quantum body (page 3), classical body (page 4), legend (page 2), and the appendix bath-kernel figure
reads page 7 of `compare@A-base_line.pdf`; the quadratic coupling (`K`) is a single-column
float (`\legendbar` plus the cut population page and the standard 4-grid correlation page, i.e. PDF
pages 2–3; its page-4 coherence body is not included), and
each `B`–`J` robustness scenario a single-column `\benchfig`
(`target-pade@` only); all copies live in `context/figures/`. The Padé-convergence figure (`FIG2@pade_conv.py`)
reuses the same bar + body layout for the reference scenario, overlaying the Padé orders with HEOM, as
`pade@A-base_line.pdf` (page 1 the bar, page 2 the correlations beside the square reference-scenario
error matrix with only the best pair starred, page 3 the same body beside that matrix with a legend
column naming the four cases and the reference).  The basis-correlation figure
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

`context/figures/abstract.tex` and `context/figures/workflow.tex` are the two hand-drawn figures,
generated by no script: the TikZ teaser for the conference abstract and the method's workflow.
Their sources are tracked and the directory's PDFs stay ignored. Each is built with
`latexmk -pdf <name>.tex` from `./context/figures` and follows the modular TikZ convention of the
global `repo-rules` skill. `abstract.tex` draws one module per part (the energy levels and
each oscillator have their own frame), both panels fitted — the shorter one also to one point on the
taller body's far edge — so they share a height and a top edge, every placement by anchor rather than by coordinate, each bath oscillator
drawn as the article's quartic potential `V = q²/2 + a²q⁴/4` with its first-order levels
`E_n = (n+½) + (3/16)a²(2n²+2n+1)`, all derived from the file's `\anharmon` (a' of the reference
scenario) and `\Etop`, the well's depth at the rim, which decides how many levels fit (`\nmax` is the floor of the inverted spectrum), so changing either number re-renders the well and its ladder. The middle column is the
interaction: the two Hamiltonians and the `\hat H_\text{int}` box share one measured height
(`\blockh`, from the two formula macros and one `\pad`), and the block style also sets `text height`/`text depth` from `\syseq`, so the three `H` letters share one baseline (measured bottoms `59.39 pt` for all three) while the boxes stay equal at `y 38.93..92.51 pt` and stand on one line, and three coupling springs hang from
that line — the first at the centre of the two titles, `\blockspace` further out each time — so the
interaction term sits centred in the upper space and the `J(ω)` inset, an Ohmic curve whose peak is
marked at `ω_C`, centred in the lower one. The whole interaction column fades from the system's
colour to the bath's: the springs and the density are drawn twice, the bath pass under a system pass
that `path fading = east`, and the `\hat H_\text{int}` chip is shaded `left color = sys!10, right
color = bath!10`. The level module carries the populations as balls on the rails --- four in the
bath's colour on `|0>`, two in the system's on `|1>`, the gap closed to `1.2cm` to hold them. The
bath panel runs title, Hamiltonian, the four cases
(`QHM`, `QAH`, `CHM`, `CAH` in typewriter and in matplotlib's `tab:` colours --- red, blue,
purple, green by their HTML values, filled at 10 % --- against `Harmonic`/`Anharmonic` and
`Quantum`/`Classical`)
with the thermal variance of each statistics, then the ladder.

`workflow.tex` draws the pipeline and nothing else, and the pair is orthogonal by rule: neither
figure restates the other. `abstract.tex` owns the model — the Hamiltonians, `U(q)`, `J(ω)`, the
four cases with their variances, the parameters — so `workflow.tex` states no formula, draws no
spectral density, lists no four cases and carries no operator grid; the poster and the deck state
those already. What it carries is a neutral full-height panel, `The model`, whose one-line body names the objects
(`H_sys`, `H_int`, `J(ω)`, `etc.`; `H_int` rather than a bare `V`, which reads as a potential) and
whose footer band carries the parameters (`ε, Δ, λ, ω_C, β`; the anharmonic coefficient `a′` is
deliberately left out), followed by four stages, unnumbered because the arrows already carry the order. `Moments`,
`Dynamics` and `Observables` are title + one capitalised body line + footer band (`Bath summed`,
`One convolution`, `Read off 𝒞`; `{Ω_n}`, `C_ij(t)`, `ρ_ii, C_AB, etc.`), while
**`Padé kernel`** is a title band and an object band with no body — one body line shorter than the
rest, which is what opens the corridor under it (a single band carrying both lines was tried and
read as crowded). A dashed return arrow then runs **straight** under the short kernel, from the
east edge of `Moments` to the west edge of `Dynamics`, because the first moment is also the
frequency matrix and the GQME therefore has two inputs rather than one; an arc was only needed
while all five blocks stood at one height.

Two alignments carry the row, both derived, never typed:

- the **flow arrows** are one horizontal line at `\flowh = \panelwd/2 + \pad + \titleh/2`, the
  centre of the title bands the five panels share (taking `east`/`west` slants every arrow once one
  panel ends higher);
- the **return arrow** is one horizontal line at `\bandmid = \panelwd/2 + \pad + \titleh +
  \titlegap + \stageht + \vgap + \bandh/2`, the centre of the footer bands, so it leaves
  `Moments` at the level of what it produces and enters `Dynamics` at the level of what it will
  produce.

Both carry `\panelwd/2` because the module's bounding box includes the panel's stroke, which is
drawn centred on its path: an anchor taken from outside (`s1.north`) sits half a stroke above the
panel's edge, and leaving it out put the return 0.72 pt high. The offset is taken from the **top**
edge, not the south, because the drop shadow puts a 3 pt copy of the panel's bottom into the box.
`stage out` takes `minimum height = \bandh` (15 pt), so the band's height is a declared number
rather than whatever its text needs, which is what makes the formula exact.

The gaps and the measured heights are set **after `\begin{document}`**, in the sans family the
picture uses: `\vgap` and `\titlegap` are lengths, not macros, because a `2ex` read in the preamble
is libertine's x-height while the same `2ex` inside the picture is biolinum's — the 0.73 pt between
them was the other half of this error. Measured on the built sheet: the return lies on the band box
centre to `0.00 pt` and the flow arrows on the title box centre to `0.00 pt`.

The sheet is set in the sans family (`\renewcommand*\familydefault{\sfdefault}`) so it reads as a
diagram, while `abstract.tex` keeps its libertine body; the maths stays serif in both, which is the
intended mixture and not a defect to "fix".

`The model` is a stage in shape, not in content: the same title band, the same measured body height
and the same one-line footer band, so the five panels share one top edge without a `fit` hack; the
four bodies are measured together and the tallest sets `\stageht`. All five blocks are one width,
`\blockwd` 2.5 cm, and every body is `\parbox[c][\stageht][c]{\blockwd}{\centering …}`; the
titles and bands take `\blockwd - 2\pad`, which is why the width is a measured need and not a
preference: a `text width` node overflows without a warning. The tightest is the title
`Observables`, `56.10 pt` in `60.87 pt`. The gaps are `\titlegap`, `\vgap` (lengths, set in the
body — see below) and `\gap = 16pt`.

`\pad`, `\gap`, `\blockwd` and `\panelwd` are length registers, never `pt` macros: a number
written before such a macro concatenates inside `\dimexpr` (`3\gap` became `322pt`), which silently
made an earlier version's input strip 27 cm wide. Measured: MediaBox `481.852 × 79.02 pt`, and every
string against its own box — titles `Observables` `56.10/60.87`, `Padé kernel` `54.49/60.87`,
`The model` `48.99/60.87`; bodies `Read off 𝒞` `43.04/70.87`, `Bath summed` `57.51/70.87`, `One
convolution` `68.07/70.87`; bands `ε, Δ, λ, ω_C, β` `52.12/60.87`, `ρ_ii` `48.96/60.87`, `C_ij(t)`
`47.37/60.87`, `K₁(t)` `46.80/60.87`, `{Ω_n}` `44.57/60.87`. The tightest spare is the body `One
convolution` at `2.80 pt`.

`context/NCTCC2026摘要_夏明宇.docx` is the NCTCC submission (kept local, like the figure): the
shortened abstract body, one figure, a centred caption and the keywords.  The figure is
`output/figures/compare@AF.pdf` from `source/FIG7@demo.py` — four columns, each scenario a
population + auto-correlation pair (`Re` above `Im`), the reference on the left and the
high-temperature one on the right — so the caption carries the left/right contrast and the legend
bar carries the encoding; the body sentence about the anharmonic correction must stay visible
in those panels (it is "largest where the quantum and classical variances differ most", not "loud in
the populations").  Maths in the `.docx` is OMML (`m:oMath`), never plain text with a superscript
written as a character, and the caption's text runs split around it.

**The docx is built, not tracked.**  A `.docx` is a zip, and git cannot review a zip, so the document
is kept as its unpacked tree under `context/NCTCC2026/docx/` (the twelve text parts, verbatim) and
rebuilt by `tools/pack-docx.py`; `*.docx` stays ignored, as `source/output/**` already is, and the
poster lives beside it in `context/NCTCC2026/poster/`.  The packer pins
what a folder cannot hold: the entry order, `date_time = (2026, 11, 30, 20, 0, 0)` on every entry,
`external_attr = 0o600 << 16` and `create_system = 3`, which is what the submitted file carries.
The one binary, `word/media/compare@AF.png`, is **not** in the tree: the packer reads it from
`source/output/figures/compare@AF.png`, so re-rendering the figure makes `--check` fail until the
docx is rebuilt — that is the stale-document alarm, not a defect.  `python3 tools/pack-docx.py`
writes the docx, `--check` rebuilds in a temporary directory and compares sha256; a mismatch that
still shows every part byte-identical is a Python/zlib change, which is accepted.  Measured at the
2026-12-09 pack: 412 957 bytes, sha256 `65d7c823722ead80…`, identical to the submitted file.

**Programme selection.** `context/NCTCC2026/timetable.md` is one table — date, time, symposium
(`S<n>`), room, speaker, title, tier (★★★ / ★★ / ★) — of the congress reports worth attending, drawn
from `NCTCC2026会议日程.pdf` (programme updated 2026-12-13, 20 pages).  The plenary, poster, closing
and unarranged blocks carry `S = —`.  It is a selection and not a copy of the programme: what was
dropped stays unlisted, the tier is a relevance judgement against this repository's method line and
the *Outlook* frame of `context/mkct4oqs-talk.tex`, and nothing of the manuscript depends on it, so
it carries no build step.

**Poster.** The conference poster is the single file `context/NCTCC2026/poster/poster.tex`, the
university class in poster mode (`\documentclass[mode = poster]{westlakethesis}`) with
`beamerposter` on a 90 × 120 cm sheet (the 3:4 ratio the conference asks for) and `scale = 1.75`,
which puts the body at 43.4 pt with a cap height of 0.99 cm — measured on the built sheet, and the
pair to change if the type ever looks wrong. It builds from its own directory with

```bash
latexmk -lualatex poster.tex
```

`pdflatex` cannot run it: `LuaCJK` is loaded (the author names are Chinese) and refuses that engine,
which is why an earlier `latexmk -pdf` attempt left only a `.fls` behind. `latexmk` also drives
`biber`, since the bibliography is `biblatex`.

**It reads four figures, and two of them have to be built first.** `\includegraphics` takes
`../../figures/abstract.pdf` (the System Overview), `workflow.pdf` (the pipeline, at the top of the
method block), `compare@AF.pdf` and `compare@CD.pdf` (Results). The first two are hand-drawn and
tracked only as `.tex`: `context/figures/*.pdf` is gitignored, exactly like every other build product
here, so a fresh clone must run `latexmk -pdf abstract.tex workflow.tex` in `./context/figures`
before the poster will compile.  The left logo is `poster/media/ccs.pdf`, the conference's own
badge; `/**/media/` ignores it, so it is **not** tracked -- it is the CCS's material, not ours, and
no workflow builds LaTeX anyway.  A checkout that lacks the file still typesets the sheet, with a
draft box where the badge belongs and one `File 'ccs.pdf' not found` warning. `workflow.tex` is a `standalone` sheet whose own body is 10 pt; at
`width = \linewidth` on the 90 cm sheet that renders at 23.3 pt against the poster's 43.4 pt, 0.54 of
the body text — legible at arm's length, and the reason the figure is given the full column width
rather than a fraction of it.  (23.3 pt is the 20.2 pt measured when the sheet was 20.05 cm wide,
rescaled by `20.05/17.4` after the three width levels narrowed it to 17.4 cm.)

**The bibliography is the poster's own, and `bibsource` is deliberately absent.**
`\westlakeset{bibsource = …}` makes `wu-depend.code.tex` load `gbt7714` and impose
`\bibliographystyle{gbt7714-2025-numeric}`, and that style abbreviates every given name that is not
pinyin — `format.latin.name` keeps a full name only when `is.name.pinyin` succeeds, and the 90 keys
of the `.sty` (v3.1.2) contain no switch for it. Measured: `checkpinyin = false` abbreviates
everything, and bracing the entry as `{Tanimura, {Yoshitaka}}` changes nothing, because the bst calls
`format.name$` with `{ff}`. So the poster loads `biblatex` itself, with
`style = chem-angew, giveninits = true, sorting = none`, clears `title`/`subtitle` per item, takes
its entry size from `\renewcommand*{\bibfont}` — a size set before `\printbibliography` is discarded
when the list opens its group — and prints bracketed labels through
`\DeclareFieldFormat{labelnumberwidth}{[#1]\hspace{0.6em}}` (`\biblabelsep` has no effect there).
The Oxford comma the other documents use comes from `finalnamedelim`, conditional on
`listtotal > 2`. A bibliography for a preview list keeps the full author list: `maxbibnames` is not
set.

**The acknowledgement row** closes the right column: the poster's online copy and the group's
homepage as two QR codes, with the laboratory's name beside them, all inside one `tikzpicture` that
`\resizebox{\linewidth}{!}` scales to the column.  Each code and its label form one node, the label
`\footnotesize\ttfamily` underneath (`Poster Online`, `Group Homepage`), so a label cannot drift
from the code it names; the row is width-fitted, so a label wider than its code would widen the cell
and shrink every glyph in the row, which is why the labels are set small.  Every horizontal gap is
stated in QR heights — `2.75\baselineskip` between the codes, `1.375\baselineskip` before the
name — never in ems, so the gaps scale with the codes, and the name block is a `\parbox` of
`\textwidth - 6\baselineskip`.  The heights are set at frame level before the picture, in `\wuqrh`
(`2.75\baselineskip`) and `\wuqrl` (7/29 of it, the university logo inside the second code); the
build log's requested height for the logo, 45.30 pt, is 7/29 of `\wuqrh`, so each code is 6.60 cm
square on the 90 × 120 sheet.  `\newsavebox`/`\newcommand`/`\FancyQrLoad` sit in the preamble: a
`#1` inside a beamer frame body is read as a parameter of `\iterate`, which fails at `\end{frame}`;
`\vcalign`, the centre-on-baseline helper the row used while it was three boxes, remains defined but
the row no longer calls it.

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
`pade@`, `cpu@` and `stability@` page 2; `target-pade@` page 1 the 16:1 legend bar, page 2 a single-window
scenario, pages 2--3 for the quadratic one). **Every comparison frame carries the legend bar** as its
first line, then its bodies: a scenario pair is a `figure` with two `minipage`s at
`.48\linewidth`, and the physics of the pairing — not a description of the legend — goes into the
`\caption`. **Slides speak in fragments, not sentences.**  A block body is at most three items of about eight
words, a caption at most two lines; the argument lives in the speech, not on the slide.  Anything
longer reads as a paragraph and is what the audience stops reading.

**Vertical distribution is explicit:** `\vspread` (`\par\vskip0pt plus 1filll` — the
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
python FIG5@stability.py                         # block_sp vs symbolic, drawn per order
python check_bary.py --bary --jfraction            # the surviving method and the correction
python check_anharm.py --wick --lb --moments A-base_line   # the anharmonic weight family
python check_y.py --algebra --merge --table --kernels --moment --count  # the exact quartic bath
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
- `kernel` restores that environment and runs `python check_bary.py --bary --jfraction`: the
  shared barycentric denominator and the class correction (rotation, guarded Hankel, positivity).
- `anharm` restores that environment and runs `python check_anharm.py --wick --lb` (the Gaussian
  identity the manuscript mistook for Wick's theorem and the closed Liouvillian's weight family) and
  `python check_y.py --algebra --merge --table --kernels --moment --count` (the exact quartic bath:
  its algebra, normal ordering, single-mode tables, `J` kernels, one-oscillator moments and the
  coupling count).  `check_anharm.py --moments` and `check_y.py --archive` need `output/data`, so
  they are local only.

The `changes` filters map paths to jobs: `source/**` to `syntax`; `config/**` plus
`fsutils.py`/`pltools.py` to `config`; `check_bary.py`, `bary.py`, `library/mkct_rational/**`,
`library/mkct_pade/**` and `qutils.py` to `kernel`; `check_anharm.py` and
`library/moment/**` to `anharm` (the `check_bary.py` imports it exercises, so an
unrelated driver edit does not pay for it; its `--prefix` archive branch, which also uses
`corrmat`/`fsutils`/`pltools`, is not run in CI); any `environment.yaml`, `requirements.txt`, or `.github/`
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

**The rule.**  A *fundamental* change is one that can change what the frozen bundle **computes or
writes** (the `.npz` path): a driver the bundle freezes, a library module on its import graph, a
`config/`, or the requirements.  It is not finished until the `CI` run on `main` is
green, the `bin-<sha7>` release exists for that commit, and `fetch-binaries.sh` has downloaded it
into `dist/` with a passing numeric check.  `context/**` and `*.md` are not fundamental; neither is
plotting and layout — `source/FIG*.py`, `library/pltools.py`, `library/corrmat.py`,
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

## Data generation on CI

Heavy data is generated on GitHub Actions by `.github/workflows/data.yaml`, one job per
`<config> × <leg>` where the legs are `moments` (the moments alone) and `mkct` (the moments, then
the MKCT solve); `methods: all` selects the `mkct` leg. The
moments step calls `moments.main(prefix)`, i.e. the default `block_sp` engine.
Each job uploads a `data-<config>-<leg>` artifact holding
`data/<config>/` (the moments land there too). The workflow runs:

- manually (`workflow_dispatch`) for a chosen `methods` value and `configs` list (default: the whole
  `RUNLIST`); and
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

