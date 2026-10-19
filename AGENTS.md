# Guard Rules

The following directories, files, and patterns MUST NOT be read or accessed under any circumstances:

- `*.log`
- `.git/`
- `**/__pycache__/`
- `**/*_legacy/`

Any tool that reads files (`read`, `glob`, `grep`, `shell` with file-reading commands) must respect these restrictions.

Scientific background, MKCT theory, and the former/current work are described in
[`.opencode/skills/SKILL.md`](./.opencode/skills/SKILL.md); load the `mkct` skill for the physics.

## Daily upkeep (`opencode-hpc-update`)

Not a scheduled job and never runs on its own --- it rides along with a message. When a user message
arrives, quietly consult `.opencode/scripts/update-due.sh` (from the repository root). If it prints
`DUE`, load the `opencode-hpc-update` skill, refresh the config, and stamp the day with
`.opencode/scripts/update-due.sh --mark`; otherwise carry on normally, without mentioning it.

Timing is Asia/Shanghai (GMT+0800), at most once per calendar day: due from 17:00 onward on a day not
yet checked, or immediately on the next day's first message if a whole day passed with no session.
The last check date is kept in `.opencode/.update-check` (gitignored).

## Session upkeep (`session-hygiene`)

Keep each session whole and continue in a new branch session rather than compacting; give every
session a `type(things): …` title (rename any agent auto-title that does not conform). Load the
`session-hygiene` skill for the title convention and the export -> prune -> import rebuild procedure
(and its pitfalls). Never edit the session store by hand.

## Working with this repository

- **Preserve the user's uncommitted changes.** If `git status` shows uncommitted changes you did
  not make, treat them as the user's intentional edits: never discard, revert, overwrite, or "fix"
  them back. Build on top of them; if they cause a problem (e.g., a compile overfull), flag it
  instead of silently undoing.
- **Preserve the user's staging.** When `git status` shows some paths staged and others unstaged,
  leave the index exactly as found --- never run `git add`, `git reset`, `git restore --staged`, or
  `git stash` to "tidy" it. Partly-staged work is intentional: the user keeps the remaining changes
  unstaged so they stay visible in `git diff`.
- **Keep these guides in sync (routine).** At the end of every task, review whether `AGENTS.md`
  and `.opencode/skills/SKILL.md` need updating --- new or changed files/scripts, commands,
  conventions, figures/plotting, or pitfalls --- and, if so, update them as part of the same task.
  Treat this as standard practice, not an afterthought.

## Environment

1. A conda virtual environment `mkct` has been created from `./source/environment.yaml` (the pinned
   interpreter `python=3.15.0` plus the packages in `./source/requirements.txt`, which stay unpinned).
2. All project commands assume the working directory is `./source` and the `mkct` env is active
   (the drivers use paths relative to `./source`, e.g. `./config`, `./output`).

## opencode (v2)

`opencode.json` is kept in strict v2 form. `permissions` is an ordered array of
`{action, resource, effect}` rules (the `edit` guard on restricted paths plus the matching `shell`
guard on `rm`); v2 names the shell action `shell`, not `bash`. `compaction` tunes context handling
(`auto: true`, `keep.tokens: 60000` kept verbatim beside the summary, `buffer: 25000` tokens kept
free below the model limit), so automatic compaction starts only near the 1M window rather than at
the default 10% buffer.

The provider lives in the machine-global `~/.config/opencode/opencode.json`, using the native v2
`providers` block (`package: "aisdk:@ai-sdk/openai-compatible"`, `settings.baseURL`; the Westlake HPC
endpoint stays on its `/v1` API path). The CLI moved under `session`
(`opencode session export|import|list|delete`). Tool names follow v2: `shell` (not `bash`),
`subagent` (not `task`), and `read`/`edit`/`write` take `path` (not `filePath`).

## Network access

Governed by the global `network-access` skill: try a direct connection first and use the proxy
address in `~/.config/opencode/service.json` → `env.HTTPS_PROXY`; only when a host is blocked or times
out.

## Project layout

The user-facing README is at the repository root (`README.md`; the code underneath is
described there with root-relative links, and the drivers run from `./source`). Running
scripts in `./source`:

- `moments.py` — compute the moments for the four cases in both projections
  (`moments_<case>.{mat,scl}.npz`) with either engine, selected by `-method`: `block_sp`
  (default; the block-sparse Liouvillian in the truncated bath-string basis) or `symbolic`
  (the symbolic hierarchy).  It also writes the four bath-kernel families to
  `output/data/<prefix>/bathker.npz` (`n`, `theta`, `eta_q`, `eta_q_01`, `eta_c`).
- `check.py` — compares the block-sparse `output/moments/<prefix>/` against the symbolic
  method's `output/moments.backup/<prefix>/` over the four cases and both projections, using
  the scale-invariant per-order relative error; the backup is a local, gitignored artifact
  made with `python moments.py -method symbolic`.
- `mkct.py` — MKCT driver: for each prefix it runs the **matrix** path (populations, coherence,
  auto-/cross-correlation) when the matrix moments (`moments_<case>.mat.npz`) exist, otherwise the
  **scalar** path (autocorrelation only) when only the scalar moments
  (`moments_<case>.scl.npz`) exist; the mode is resolved per prefix by `resolve_mode`.  Both paths solve
  via the unified `mkct_pade/mkct_solver.py`.
- `heom.py` — numerical reference dynamics (HEOM for linear coupling; extended HEOM/DEOM for quadratic).
- `sh.py` — surface-hopping reference dynamics (FSSH; a MASH implementation is retained but disabled by
  default).  Runs the four cases for each config in its `RUNLIST` and writes
  `output/data/<prefix>/{pop,cohe,cohem,corr,xorr}_<method>_<case>.npz` (`<method>` = `fssh`, `<case>` =
  `qhm/qah/chm/cah`); supports the linear (`V = sigma_z`) and quadratic (`V = |1><1|`, `K-linear_quad`)
  couplings.  Selection is by the `METHODS`/`CASES` lists (comment out entries); flags
  `-method -n_traj -N -wmax_factor -dt -seed`, with `-n_traj` defaulting to the per-method `N_TRAJ`
  budget.  Long-running; runs all configs when no prefix is given.
- `dmrg.py` — **temporary** MPS/tDMRG reference dynamics (TeNPy): the spin-boson wavefunction is
  time-evolved as a matrix product state (two-site TDVP; the `-engine onesite` alternative is
  **numerically wrong** — it oscillates/collapses — so use the default two-site) with a purified
  finite-temperature bath,
  writing `output/data/<prefix>/{pop,cohe,cohem,corr,xorr}_dmrg_<case>[-<tag>].npz`.  Not part of the
  manuscript; `FIG3@robustness.py` no longer plots it (the reference scenario is consolidated, see below).
  Run `python dmrg.py A-base_line` (flags `-N -nmax -chi -dt -dtau -engine -tag -geometry`);
  only `A-base_line` is in its `RUNLIST`.  **The bath needs many modes**: with `N` Gauss-Legendre
  modes the discrete bath correlation recurs at `t ≈ 2πN/w_max`, so matching HEOM over `t ≤ 12`
  requires `N ≳ 80` (FSSH uses `N = 200`); `nmax ≥ 8`, `χ ≳ 64` and `dt ≲ 0.3` are needed too
  (`dt = 0.5` over-relaxes).  These together exceed a 350-min CI job, so converged runs need
  time-sharding or an HPC.
- `FIG3@robustness.py` — per-method figures.  Every config except the reference scenario gets three groups:
  `mkct@` (MKCT + HEOM), `fssh@` (FSSH + HEOM), and `dmrg@` (tDMRG + HEOM, skipped for prefixes without
  DMRG data).  `A-base_line` is skipped here (handled by `FIG2@reference.py`).  A **scalar-only** prefix
  (only `corr_<case>.npz`, from `mkct.py`) gets instead a reduced one-page autocorrelation figure
  (`mkct@<prefix>.pdf`), the population/coherence/cross pages being dropped for lack of data.
- `FIG2@reference.py` — the consolidated reference-scenario comparison figure
  `compare@A-base_line.pdf`: page 1 the quantum-bath legend; page 2 the classical-bath legend;
  page 3 the quantum-family body (HEOM plus MKCT and FSSH for `qhm`/`qah`); page 4 the classical-family
  body (MKCT and FSSH for `chm`/`cah`); pages 5–6 the two coherence± bodies; page 7 the bath kernels.
  Colour encodes the case and linestyle the method (MKCT solid, FSSH dashed, HEOM black solid), with one
  legend per family; see `COMPARE_GROUPS` / `LEGEND_QUANTUM` / `LEGEND_CLASSICAL`.  A scalar-only prefix
  gets a reduced one-page MKCT-autocorrelation figure instead.
- `FIG1@pade_conv.py` — Padé-convergence figure for the reference scenario: takes the displayed orders
  from the Padé-order scan (`output/pade_scan_results.json`) via the explicit `PICKS` list (falling
  back, when `PICKS` is None, to the best-ranked pair plus two others spanning the bounded error
  range), solves the QHM GQME at those orders, saves
  `output/data/<prefix>/{corr,xorr}_pade<m>-<n>.npz` (via `save_time`), and writes
  `output/figures/pade@<prefix>.pdf`: page 1 the legend bar, page 2 the
  auto-/cross-correlation Re/Im grid (left) beside the square reference-scenario error matrix with
  its colour bar (right; best pair starred, selected orders circled), all overlaying the HEOM
  reference.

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
- `mkct_pade/` — MKCT solver: one `MKCT_solver` (`mkct_solver.py`) with a pluggable convolution engine
  (`convolution.py`: `GQMEConvolution` for matrix moments, `ScalarConvolution` for scalar), the shared moment
  algebra (`core.py`), the matrix GQME engine (`matrix_gqme.py`), the legacy scalar functions
  (`scalar_gqme.py`), and `pade_scan.py` (Padé-order scan vs HEOM: full ranking).
- `pade_mkct/` — **removed**; the scalar solver is merged into the unified `mkct_pade/mkct_solver.py`
  (scalar engine functions in `mkct_pade/scalar_gqme.py`), sharing the matrix-core moment algebra.
- `contfrac_mkct_legacy/` — legacy scalar continued-fraction solver (reference only).
- `surface_hopping/` — FSSH implementation (`fssh.py`; `mash.py` retained unused) and `validation.py`; the
  bath primitives (Ohmic modes, thermal sampling) come from `qutils`.
- `dmrg/` — **temporary** tDMRG reference (`chain.py` maps the star bath to a Lanczos chain and runs
  two-site TDVP with an imaginary-time-prepared thermofield-double bath; `model.py` builds the star
  MPS and the per-mode squeezed classical surrogate; `tdmrg.py` has the shared observable extraction;
  `validation.py` is the regression suite).  Backend `physics-tenpy`.  Quantum cases (`qhm`/`qah`) use
  the chain; the classical bath lies below the quantum zero-point, so `chm`/`cah` use the star
  geometry with a per-mode squeezed thermal state (approximate).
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
  helpers) stays explicit in the drivers and the surface-hopping modules.
- `extended_heom.py`, `fsutils.py`, `pltools.py` — extended HEOM and filesystem/plot utilities.

## Conventions and pitfalls

- **Configs** (`./source/config`): a config may set `base:` and override parameters with relative factors
  (`"*x"`, `"/x"`, `"+x"`, `"-x"`). `load_config` merges them relative to the base.
- **`xlims`** (a plotting block in each config): 2 entries `[[0, T], n]` give a single-window figure with
  `n` tick pieces; 4 entries `[[t0,t1], n0, [t2,t3], n1]` give a cut (two-window) figure. After reorder,
  `xlims[0][1]` is the calculation/output time `tfout` used by `heom.py`, `sh.py`, and `mkct.py`, so
  **enlarging** a window requires re-running those drivers, whereas **shrinking** it only requires
  re-running `FIG3@robustness.py`.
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
- **Unified MKCT solver with pluggable engines.** `mkct_pade/mkct_solver.py` is one `MKCT_solver` for
  both paths (the `mkct.py` driver); it selects its convolution engine from the moment rank (`GQMEConvolution`
  for `(N, d, d)`, `ScalarConvolution` for `(N,)`, both in `convolution.py`) and shares the moment algebra
  (`get_Kn_initial`, `tilde_Omega_from_Omega_recursive`, `deriv_Kn_recursive`). The scalar engine is a
  faithful port of the former `pade_mkct` code: same algorithm, bit-identical results (the legacy FFT inverse
  keeps `C(0) ≈ 0.5`, unlike the matrix GQME's `C(0) = 1`). The matrix path is unchanged.
- **Four cases**: `QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM` (classical harmonic),
  `CAH` (classical anharmonic). `anharmon` is the quartic (Morse-truncation) coefficient `a'`, with the
  physical coefficient `a = anharmon * sqrt(7/6)`.
- **Coding style** (all Python code in the repository, not just the moment modules): spaces
  around `=` in keyword arguments and decorator parameters (`BathMode(sig = -1, n = ...)`,
  `key = lambda x: (x.n, x.fam)`, `@dataclass(frozen = True, slots = True)`), with consecutive
  keyword-argument lines of a call aligning their `=` to one column; one parameter per
  line in multi-line signatures with `) -> type` on the closing line, and a `# %%` marker at the
  top of a module.  File trees/tables align their inline comments to a common column, and a
  related group of imports aligns the `import` keyword.
- **Block-sparse moments** (`moment/block_sp/`, `moments.py -method block_sp`): an independent engine that builds the
  Liouvillian in the truncated bath-string basis and iterates it.  The projection is inferred by
  `detect_projection` (a single `(d,d)` operator vs an `(N,d,d)` list).  The bath strings are
  truncated at `K_max` (default `deg*Nmax_Omega`; exact for the first `Nmax_Omega` moments).
  The bath-string BFS is parallelized with joblib (`njobs`/`innermax`, chunked and
  order-preserving); the scipy CSR assembly and matvec stay serial, which bounds the speedup
  (~1.4x on this 8-core machine).
  `check.py` compares `output/moments/<prefix>` (block) with
  `output/moments.backup/<prefix>` (symbolic) by `||new-ref||/||ref||` per order.
- **Coded Hamiltonians (`nohalf=True`)**: every driver calls `spin_boson(..., nohalf=True)`, so the `1/2`
  factors of the papers are doubled — `LSBM` has `H_sys = epsilon*sigma_z + Delta*sigma_x`, `V = sigma_z`; `QSBM`
  (config `K-linear_quad`) has `H_sys = 2*epsilon|1><1| + Delta*sigma_x`, `V = |1><1|`. The config keys
  `epsilon` (bias) and `Delta` (tunnelling) match the paper symbols.
- **Coupling strength**: a larger `lambd` means a stronger system–bath coupling. `I-weak_coupling` uses
  `lambd: "/1.6"` (λ=0.25) and `J-strong_coupling` uses `lambd: "*2.5"` (λ=1.0).
- **Figure colours** (`FIG3@robustness.py` `VARIANTS`): QHM `C3` red solid, QAH `C0` blue dotted, CHM `C4` purple
  solid, CAH `C2` green dotted, HEOM black solid.
- **Figure side labels** (`library/pltools.py`): the left/right y-labels and the K-population split texts
  are pinned by their **baseline** at `GridPlt.LABEL_BASE_PT` (10.3 pt) from the spine, via
  `_pin_ylabel`/`_pin_text` + `set_label_coords` (never measured by ink); matplotlib's
  `fig.align_ylabels` is not used, so a descender (e.g. a subscript `y`) cannot shift the label.
- **Output schema**: results are written with `fsutils.save_time` as
  `output/data/<prefix>/<quantity>_<tag>.npz` (`t`, `y`, `identifier`); `<tag>` is `qhm/qah/chm/cah`,
  `heom`, `fssh_<case>`, `mash_<case>`, or `dmrg_<case>`.
- **Classical bath** means the *system and interaction remain quantum*, the **bath is classical**; the
  classical system–bath coupling is derived from the canonical detailed-balance condition (`L rho_eq = 0`).
- The **quantum anharmonic** (`QAH`) bath uses a weight-family extension so that the quartic residual is
  linearised with the quantum thermal variance: `P_n -> -Q_{n+1} - (3a^2/2) R_{n+1}` with
  `R_{n+1} = sum_j c_j w_j^{n+1} coth(beta w_j/2) q_j`; the classical (`CAH`) branch keeps `-(3a^2/beta) Q_n`
  (i.e. `1/(beta*w)` variance).
- `surface_hopping/validation.py` is the regression suite for the SH solvers (run directly).
- Set `sys.pycache_prefix = os.path.abspath("./output/pycache")` **after** third-party imports and **before**
  the first project import in every run script.

## Workflows

Standard pipeline (order matters so references exist before plotting):

```bash
python moments.py          # 1. moments
python heom.py             # 2. reference dynamics
python sh.py               # 3. surface-hopping reference (long-running)
python mkct.py             # 4. MKCT solve (matrix, else scalar)
python FIG3@robustness.py  # 5. per-method figures (mkct@ / fssh@ / dmrg@)
python FIG2@reference.py   #    reference-scenario comparison figure (compare@A_base_line.pdf)
```

Or via `build.lua`: `texlua build.lua --all` (flags `--clean --moments --heom --sh --mkct --push`).

Block-sparse moments (the default engine) and their comparison with the symbolic moments:

```bash
python moments.py -method block_sp    # -> output/moments/<prefix>/
python check.py --prefix A-base_line      # vs output/moments.backup/<prefix>/
```

Temporary tDMRG reference (not in `build.lua`; not part of the article): runs MPS/TDVP dynamics for
`A-base_line`, writing `output/data/A-base_line/*_dmrg_*.npz`.  The reference scenario is consolidated
into the single `compare@A-base_line.pdf`, so `FIG3@robustness.py` no longer emits a `dmrg@` figure for
`A-base_line`; the data and the regression suite remain available.

```bash
python dmrg.py A-base_line                 # all four cases -> output/data/A-base_line/*_dmrg_*.npz
python library/dmrg/validation.py          # tDMRG regression suite
```

Padé-order scan (QHM vs HEOM): the JSON records every pair (infeasible pairs as `null`) and the
markdown lists the full worst-to-best ranking per config.

```bash
python library/mkct_pade/pade_scan.py            # reuse cached JSON
python library/mkct_pade/pade_scan.py --rescan   # fresh scan
```

Padé-convergence figure for the reference scenario (QHM at three scan-selected orders + HEOM),
writes `output/figures/pade@A-base_line.pdf`:

```bash
python FIG1@pade_conv.py
```

## Manuscript (`./context`)

The draft `context/mkct4sys-bath.tex` (RevTeX; bibliography in `context/reference.bib`)
is compiled with `latexmk`, which runs the bibtex passes automatically. Run from `./context`:

```bash
latexmk -pdf -synctex=1 mkct4sys-bath.tex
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
by the appendix "Detailed workflow of the moment calculation" (Setup and conventions;
Basis algebra and the Liouvillian; The moment matrices; Bath averages and observables).

**Bibliography.** `context/reference.bib` uses a canonical field order, aligned `=`,
lowercase field names, braced values, numeric months, and official journal abbreviations;
duplicate keys are merged (currently ~35 entries).

**Figure layout.** For a single-window config (2-entry `xlims`), each per-method PDF (`mkct@`/`fssh@`)
is: page 1 the **legend bar** — a 7.2×0.45 in (16:1) legend-only strip copied from the combined figure,
spanning the same left/right margins (`GridPlt._legend_bar`); page 2 the **combined body** — population
on the left and the autocorrelation/cross-correlation Re/Im 2×2 grid on the right, no legend
(7.2×4.05 in, 16:9; `GridPlt.reim4gridplt(..., pop_lines=...)`); page 3 the **coherence± body** (16:9,
no legend; plain `reim4gridplt` without `pop_lines`). A cut (two-window) PDF is analogous: page 1 the
legend bar and pages 2–6 the legend-free bodies (population; auto; cross; coherence+; coherence−). The
reference scenario (`A-base_line`) is instead consolidated by
`FIG2@reference.py` into the single `compare@A-base_line.pdf`: page 1 the **quantum-bath legend**, page 2
the **classical-bath legend**, page 3 the **quantum-family body** (HEOM plus MKCT and FSSH for QHM/QAH),
page 4 the **classical-family body** (MKCT and FSSH for CHM/CAH), pages 5–6 the two **coherence±
bodies**, page 7 the **bath kernels**. Colour encodes the case and linestyle the method (MKCT solid,
FSSH dashed, HEOM black solid), with one legend per family. In the manuscript the legend bar is included
once per LaTeX figure via `\legendbar{X}` (page 1) and `\benchfig{X}` / `\benchrow{group}{X}` include the
legend-free body (page 2); the reference scenario is included via `\comparepage{n}{X}` as legend (page 1),
quantum body (page 3), classical body (page 4), legend (page 2), and the appendix bath-kernel figure
reads page 7 of `compare@A-base_line.pdf`; the quadratic coupling (`K`, cut) is a single-column
float (`\legendbar` + pages 2–4), and each `B`–`J` robustness scenario a single-column `\benchfig`
(`mkct@` only); all copies live in `context/figures/`. The Padé-convergence figure (`FIG1@pade_conv.py`)
reuses the same bar + body layout for the reference scenario, overlaying the Padé orders with HEOM, as
`pade@A-base_line.pdf` (page 1 the bar, page 2 the correlations beside the square reference-scenario
error matrix, best pair starred and selected orders circled). Floats always use `[htbp]`, never `[tbp]`;
full-width floats are a `figure` environment inside `\onecolumngrid` … `\twocolumngrid` (RevTeX), never
`figure*`.

**Writing style.**
- Impersonal prose (no first-person "we"); prefer "detailed workflow" over "by hand".
- Avoid em dashes (`---`) and long itemized lists; prefer prose with paragraph breaks.
- Name scenarios by physical descriptions, not config codes; put the real parameter values
  in the figure captions; keep trend statements qualitative (natural units make numerical
  values meaningless).
- Define each acronym once at first body use (the abstract defines only those it reuses,
  e.g. MKCT).
- LaTeX: `\kbproj0`/`\kbproj1` for same-label outer products and `\ketbra|a><b|` for cross
  products; `\iu` (imaginary), `\upe^{}` (exponential), `\d` (differential; never `\,`/`\!`
  or `\, \mathrm d`), `\ab(...)` delimiters (not `\left/\right`), and `\mathord\cdot`
  (not bare `\cdot`); use the `physics3` macros.
- No code-like strings in the rendered text (`\texttt{A-base\_line}`, filenames such as
  `moments.py`); describe physically and `\eqref`/`\zref` the relevant definition or section.
- Move over-long or multi-line inline formulas to a display (`\[...\]`, `align*`, `multline*`);
  label and `\eqref` only if the equation is actually referenced.
- After an equation environment the text continues *without* paragraph indent; insert a blank
  line when the following sentence begins a new paragraph.
- Put a float's label **after** its `\caption`, not inside the caption. Floats and cross-referenced
  sections use `\zlabel` (their references are `\zref`); `\label` is reserved for `\ref`/`\eqref`
  targets (equations and the remaining sections). There is no auto-label hook.
- Use `\equiv` when defining a new symbol; use `=` for derived relations and physical
  assignments.
- Keep cross-references label-strong: every symbol used should link, directly or via a chain,
  to its defining equation, and each `\eqref` should point to the equation that *explains* the
  quantity; after moving an equation, fix any ranges that then read backwards.
- LaTeX source style (spacing is cosmetic but kept uniform): put spaces around relations and
  binary operators (`a = b`, `a + b`, `a - b`), space before operator-like macros and before
  `\d` (`\lambda\omega_C \int ... \d x`), and align continuation lines under the leading
  expression; leave scripts compact (`\sum_{k=1}`). Write single-token `\frac` arguments
  without braces (`\frac12`, `\frac2\pi`, `\frac\iu2`), and unbrace single-token sub/superscripts
  and `\text` arguments (`x^*`, `\omega_C^n`, `\text P`; keep braces for `^{-1}`, `^{\dagger}`).
  Do not use `\,` in math.
- Fractions: write reciprocals as negative powers (`\omega^{-1}`, `\omega_C^{-2}`) rather than the
  `1/` slash; avoid a literally nested `\frac`-in-`\frac` (flatten the inner one); otherwise keep
  flat `\frac` (`\frac12`, `\frac2\pi`).
- Delimiters: wrap a math delimiter in `\ab` only when its content is tall enough --- it
  contains a large operator (`\prod`, `\sum`, `\int`, `\frac`), a `\hat` on an ascender
  (uppercase Latin; lowercase `b,d,f,h,i,j,k,l,t`; small Greek except non-ascenders such as
  `\rho`, `\sigma`), `^\dagger`, or a `\hat` raised into an exponent (e.g.
  `\upe^{-a'\hat q_j}`). Content whose tallest hat is on a baseline non-ascender (`\hat q`,
  `\hat\sigma`), a lone baseline superscript (`^2`), or a `\upe^{...}` with no such hat stays
  plain (`U(\hat q)`, `[\hat\sigma_x,\hat\sigma_y]`, `\coth(\beta\omega/2)`, `o(\hat q_j^5)`).
  Use plain `\ab` (auto) when a large operator is present, `\ab\big` when the height is from a
  `\hat`/`^\dagger`, and `\ab*` to keep a related set uniform at natural size (e.g. the
  commutator table, where `\sigma` would not grow but `\phi` would). `\ab` already wraps
  `\left...\right` in `\mathopen{}\mathclose` (so never use bare `\left...\right`); a delimiter
  that must span a `\\` uses manual sizes (`\big`/`\Big`/`\Biggl`).
- Derivatives: do not use inline `\d A/\d B` (the `/` over-grows); use `\odv{A}{B}` (the `derivative`
  package's `\derivset{\odv}[style-frac-/ = \slashfrac[none]]` keeps its slash at natural size) or the display form.
- Alignment: `align`/`aligned` align the trivial `=`; use `alignat` when the left-of-`=` parts
  have quite different lengths (then left-align them).
- Alignment style: in `align`/`aligned`/`alignat` etc. write `& =` with a space (never `&=`);
  column-align the entries of matrices (`pmatrix`), `dcases`/`cases`, and tables in the source
  (pad each column to its maximum width, single ` & ` separators).
- Labelled (first-row/first-col) matrices: use `kbordermatrix` (`\kbordermatrix(){...}`);
  `nicematrix` cannot be used because it is incompatible with RevTeX (`revtex4-2`).
  Leave the `\kbordermatrix` source layout as is (its label row/column need not be
  column-aligned); do not ``tidy'' it.
- Multi-line displays: a single formula broken at a binary operator (`+`, `-`, `\times`) uses
  `multline`/`multline*`; a display with two or more relations (several `=`) stays
  `align`/`aligned`.
- Case distinctions: use `dcases*` with `(QAH)`/`(CAH)` labels when the operator is identical
  across cases; when each case already has its own symbol (e.g. `\eta_0^\text q` vs
  `\eta_0^\text c`), keep `align`/`aligned` with the labels on the left-hand side.
- Matrices: pure-numerical matrices are set in `psmallmatrix*` to fit the two-column width
  (e.g. the 4x4 moment matrices); symbolic or structured matrices keep `pmatrix*`.
- Long value enumerations: wrap a `\quad`-separated list that would overflow the column into an
  `alignedat` grid; otherwise keep it on one line.
- Appendix moments: the moment matrices are given as the scalar triple `(a_n, c_n, d_n)` together
  with the block form `Omega_n = [[A_n, B_n], [B_n, (-1)^n A_n^#]]` and the rule
  `B_n = [[(-1)^n c_n, -a_n], [-a_n, -c_n]]`, not as explicit 4x4 blocks.
- Standard identities: cite standard results (e.g. `DLMF` for the Gamma/polygamma integrals and
  kernels), not just the physics references.
- Single-letter superscript labels that could be misread as powers are parenthesized and upright
  (`\eta_n^{\text{(q)}}`, `\eta_n^{\text{(c)}}`, `\bm\Omega_n^{\text{(P)}}`); multi-letter labels
  (`^\text{bath}`, `^\text{anh}`) stay unparenthesized.
- Wick contraction diagrams: draw the contraction lines with the `simplewick` package
  (`\contraction` above, `\bcontraction` below), giving explicit rises and pre-args so that all
  pairings sit on one line. The bath thermal variance and the Bose-Einstein occupation are stated
  explicitly at their point of use.

**Figures.** Read from `context/figures/`, which holds copies of `source/output/figures/*.pdf`
(and is gitignored). After changing the pipeline, regenerate and re-copy them. A figure may be
stubbed with the TeX Live demo `example-image.pdf` while its real plot is pending.

## Validation

```bash
python source/library/surface_hopping/validation.py     # SH regression suite (bare, harmonic, quartic, QSBM)
python source/library/dmrg/validation.py                # tDMRG regression suite (bare, harmonic, quartic, chain)
```

## Continuous integration

`.github/workflows/ci.yaml` runs on pushes to `main`, pull requests, and manual dispatch (skipping
`context/**`, `bibliography/**`, and `**/*.md`). A `changes` job (`dorny/paths-filter`) gates the rest,
so only the affected suites run, and they run in parallel:

- `syntax` (conda-free, `setup-python` `3.x`) byte-compiles `source/` (`python -m compileall -q -x
  'output' source`, skipping the joblib `output/` cache, which holds non-module snippet files).
- `build_env` creates or restores the cached `mkct` environment once (composite action
  `.github/actions/mkct-env`); `config`, `surface_hopping`, and `dmrg` each restore that environment
  and run one check: the `config/*.yaml` resolution through `load_config` + `parse_xlims` with the
  required keys, the surface-hopping suite, and the tDMRG suite respectively.

The `changes` filters map paths to jobs: `source/**` to `syntax`; `config/**` plus
`fsutils.py`/`pltools.py` to `config`; `library/surface_hopping/**` plus `qutils.py` to
`surface_hopping`; `library/dmrg/**` plus `qutils.py` to `dmrg`; any `environment.yaml`,
`requirements.txt`, or `.github/` change re-runs everything. A new method is added the same way: a
filter and a job (e.g. `moments`/`mkct`). The composite action caches the conda package dir, pip, and
the built environment (`$CONDA/envs`, refreshed weekly), following setup-miniconda's documented
caching pattern.

The interpreter is pinned in `source/environment.yaml` (currently `python=3.15.0`; `qutip` has no
wheel there yet, so `conda env create` builds it from source) while `requirements.txt` stays unpinned
(always the latest). Dependabot's `conda` ecosystem (directory `/source`, daily) bumps that pin. The heavy
pipeline (`moments.py` at the production Padé order) is deliberately excluded: it runs far longer
than a CI budget allows. `main.yaml` (the release stub) is unchanged.

### Local and CI parity

The runner must mirror the local setup: it builds the same `mkct` environment from the same
`source/environment.yaml` (same pinned interpreter, same channels, same `requirements.txt`) and runs
the same commands from `./source` (the config-resolution check and the two regression suites). When
either end changes, update both in the same change set:

- the interpreter pin or the channel list in `source/environment.yaml`;
- a dependency added to or removed from `source/requirements.txt`;
- a new case, method, or validation suite (add a filtered job for it, see the job list above);
- a change in the conda/miniconda interface (action inputs, renamed or deprecated knobs, default
  channels, Terms of Service handling).

`source/environment.yaml` is the single source of truth: the workflow must not hard-code its own
interpreter version or channel list. Recreate the local environment from that file
(`conda env create -f source/environment.yaml`) rather than by ad-hoc installs, so a fresh CI run and
a fresh local env agree.

## Data generation on CI

Heavy data is generated on GitHub Actions by `.github/workflows/data.yaml`, one job per
`<config> × <leg>` where the legs are `mkct` (which computes the moments first), `heom`, `sh`, and
`dmrg`. The moments step calls `moments.main(prefix)`, i.e. the default `block_sp` engine.
Each job uploads a `data-<config>-<leg>` artifact holding `moments/<config>/` and
`data/<config>/`. The workflow runs:

- manually (`workflow_dispatch`) for a chosen `methods` value and `configs` list (default: the whole
  A–K `RUNLIST`); and
- automatically on any `source/config/*.yaml` change (`push`/`pull_request`), running **all methods
  but only for the changed configs**.

Keep its default config list in step with the drivers' `RUNLIST`. To retrieve a run:
`gh workflow run data.yaml`, `gh run watch <id> --exit-status`, `gh run download <id> -D <tmp>`, then
copy each `<tmp>/data-<config>-<leg>/*` into `source/output/` (the generic watch/download mechanics
live in the global `ci-artifacts` skill). The automatic path is very heavy (a config edit launches
`configs × 4` long jobs), so the lightweight checks stay in `.github/workflows/ci.yaml`.

The heavy tDMRG reference runs its own dispatch-only `.github/workflows/dmrg.yaml` (matrix over
`config × case`, one artifact `dmrg-<config>-<case>` per job, non-default `N`/`nmax`/`χ`/`dt`/`engine`
as inputs) so the multi-hour runs go out in parallel and are downloaded back the same way; this is the
intended path for the converged `dmrg_<case>` data (`N ≈ 80–160`, `engine=onesite`), since the
interleaved-lattice TDVP is far too slow locally.

## Git style

Commits follow the existing history: `type(scope): short summary` with `type` among
`feat`, `fix`, `tune`, `refactor`, `docs`, `chore`; keep the subject imperative and concise.
Only commit when explicitly requested; never commit secrets or `output/` artifacts (gitignored).
Never restage the user's work (see "Preserve the user's staging" above); a mixed staged/unstaged
index is intentional.

`gh` (GitHub CLI) is installed and authenticated (account `myhsia`; scopes `gist, read:org`,
`repo`, `workflow`). Prefer it for GitHub-side and remote interactions: `gh repo view` (instead of
`git remote -v`), `gh pr`/`gh issue`/`gh release`/`gh run`, and `gh api` (instead of `curl` for
GitHub endpoints). Local history operations (`git add`/`commit`/`push`) still use `git`; its remote
auth is backed by `gh` (run `gh auth setup-git` if push auth ever fails).

### Push and pull-request status

After every push, check the result and report it: `gh run list --limit 3`, or `gh run watch <id>` for
the run just triggered, and `gh pr checks <n>` when a PR is open.

Triage pull requests:

- **Dependabot version updates** (the `conda` and `github-actions` ecosystems): once the checks pass,
  approve and merge directly (`gh pr review <n> --approve`, then `gh pr merge <n> --squash
  --delete-branch`); no need to ask first.
- **Anything else** (contributor PRs, and external ones once the repository is public): read the change
  and its checks, summarize, and ask the user before approving or merging; never merge on your own.
