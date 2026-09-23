# Guard Rules

The following directories, files, and patterns MUST NOT be read or accessed under any circumstances:

- `.github/`
- `*.log`
- `.git/`
- `**/__pycache__/`
- `**/*_legacy/`

Additionally, `./output/` and all its subdirectories except for `./output/data/` and `./output/moments/` must NOT be read or accessed:

- `output/` (deny all)
- `output/data/` (allow — this is one exception)
- `output/moments/` (allow — this is another exception)

Any tool that reads files (`read`, `glob`, `grep`, `bash` with file-reading commands) must respect these restrictions.

## Environment

1. A conda virtual environment `mkct` has been created with the packages in `./source/requirements.txt` installed.
2. All project commands assume the working directory is `./source` and the `mkct` env is active
   (the drivers use paths relative to `./source`, e.g. `./config`, `./output`).

## Network access

An HTTP/HTTPS proxy for international access is available at `10.11.50.100:1082`.

- The built-in `webfetch` tool does not use the proxy and may time out; prefer the
  proxy with CLI tools and parse the output (e.g. pipe to `python3`).
- Export it for `curl`, `wget`, `pip`, `git` (https), etc.:

```bash
export https_proxy=http://10.11.50.100:1082 http_proxy=http://10.11.50.100:1082
curl -s --max-time 30 "https://api.crossref.org/works/<doi>"
```

- Always pass `--max-time` to avoid hangs.

## Project layout

Running scripts in `./source`:

- `moments.py` — compute the moments (symbolic hierarchy) for the four cases.
- `mkct_matrix.py` — matrix MKCT: populations, coherence, auto-/cross-correlation.
- `mkct_scalar.py` — scalar MKCT: memory kernel, autocorrelation, absorption lineshape.
- `heom.py` — numerical reference dynamics (HEOM for linear coupling; extended HEOM/DEOM for quadratic).
- `sh.py` — surface-hopping reference dynamics (MASH / FSSH).
- `npzplot.py` — figures; writes three groups of PDFs per config: `matrix@` (MKCT + HEOM), `mash@`, `fssh@`.

Library in `./source/library`:

- `symb_moments/` — symbolic moment hierarchy (Liouvillian, bath modes, generating function).
- `mkct_pade_matrix/` — matrix MKCT solver (`mkct_solver.py`, `matrix_mori_gqme_solver.py`) plus
  `pade_scan.py` (Padé-order scan vs HEOM).
- `pade_mkct/`, `contfrac_mkct_legacy/` — legacy scalar solvers (reference only).
- `surface_hopping/` — MASH/FSSH implementation (`bath.py`, `fssh.py`, `mash.py`) and `validation.py`.
- `extended_heom.py`, `qutils.py`, `fsutils.py`, `pltools.py` — extended HEOM and shared utilities.

## Conventions and pitfalls

- **Configs** (`./source/config`): a config may set `base:` and override parameters with relative factors
  (`"*x"`, `"/x"`, `"+x"`, `"-x"`). `load_config` merges them relative to the base.
- **`scale` is a numerical device only.** Physical parameters are the raw YAML values and the reported
  time axis is physical; the solver internally rescales by `scale`. Do not treat `scale` as a physical parameter.
- **Four cases**: `QHM` (quantum harmonic), `QAH` (quantum anharmonic), `CHM` (classical harmonic),
  `CAH` (classical anharmonic). `anharmon` is the quartic (Morse-truncation) coefficient `a'`, with the
  physical coefficient `a = anharmon * sqrt(7/6)`.
- **System–bath coupling**: `LSBM` uses `V = sigma_z`; `QSBM` (config `L-linear_quad`) uses `V = |1><1|`
  (quadratic coupling), with `H_sys = 2*ws|1><1| + Omega*sigma_x`.
- **Output schema**: results are written with `fsutils.save_time` as
  `output/data/<prefix>/<quantity>_<tag>.npz` (`t`, `y`, `identifier`); `<tag>` is `qhm/qah/chm/cah`,
  `heom`, or `<method>_<case>` (`mash`/`fssh`).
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
python mkct_matrix.py      # 4. matrix MKCT + solve
python mkct_scalar.py      #    scalar MKCT (optional)
python npzplot.py          # 5. figures (matrix@ / mash@ / fssh@)
```

Or via `build.lua`: `texlua build.lua --all` (flags `--clean --moments --heom --sh --mkct --push`).

Padé-order scan (QHM vs HEOM), writes `output/pade_scan.md` and `output/pade_scan_results.json`:

```bash
python library/mkct_pade_matrix/pade_scan.py            # reuse cached JSON
python library/mkct_pade_matrix/pade_scan.py --rescan   # fresh scan
```

## Manuscript (`./context`)

The draft `context/mkct4sys-bath.tex` (RevTeX; bibliography in `context/reference.bib`)
is compiled with `latexmk`, which runs the bibtex passes automatically. Run from `./context`:

```bash
latexmk -pdf -synctex=1 mkct4sys-bath.tex
```

Figures are read from `context/figure/` (copies of `source/output/figures/*.pdf`).

## Validation

```bash
python source/library/surface_hopping/validation.py     # SH regression suite (bare, harmonic, quartic, QSBM)
```

## Git style

Commits follow the existing history: `type(scope): short summary` with `type` among
`feat`, `fix`, `tune`, `refactor`, `docs`, `chore`; keep the subject imperative and concise.
Only commit when explicitly requested; never commit secrets or `output/` artifacts (gitignored).
