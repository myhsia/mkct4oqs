#!/usr/bin/env python
"""Moments: scalar and tensorial, the four cases, two engines.

Model: two-level spin-boson system, coupling ``H_SB = V (a0 + a1 q + ...)``
(linear by default), Ohmic spectral density ``J(w) = pi * lambd / wC * w *
exp(-w / wC)``.  Two interchangeable engines compute ``Omega_1 .. Omega_Nmax``
for the four cases (quantum/classical x harmonic/anharmonic, i.e.
qhm/qah/chm/cah) in both projections (scalar ``basis_mono``/``sigma_0_mono`` and
tensorial, the four matrix units ``E_ij``):

- ``-method symbolic``: the symbolic moment hierarchy (commutator algebra with
  Wick expectation values);
- ``-method block_sp``: the block-sparse Liouvillian (normally ordered bath
  strings with Wick expectation values, plus a global scipy CSR matrix for
  ``x <- L x``; the projection is inferred from the shape);
- ``-method cayley``: the Cayley moments of the same block-sparse Liouvillian,
  one shifted solve ``(L - gamma) B_{n+1} = (L + gamma) B_n`` per order (see
  ``library/moment/block_sp/block_cayley.py`` and ``cayley_meta.json``).

The four cases of each projection (scalar first, then tensorial) run as
``-nproc`` independent processes (default 4), each using ``-njobs`` inner
joblib workers (default: share the cores over the group's cases,
``cpu // min(nproc, #cases)``).

For each config (a name, a ``.yaml`` path, or a glob such as
``'config/*.yaml'``) the moments go to
``output/data/<name>/moments.<method>.{scl,mat}.npz`` (one array per case;
with ``-time`` the per-order CPU/wall time is stored as ``timing_<case>``) and
the bath kernels to ``output/data/<prefix>/bathker.npz``.  ``-nmax`` and
``-outdir`` are diagnostic overrides for a high-order run, so the production
archives stay untouched.

Usage:
    python moments.py [-method {symbolic,block_sp,cayley}]
                      [-prefix SPEC ...] [-config-dir DIR]
                      [-time]
                      [-nmax N] [-outdir DIR]
                      [-nproc N] [-njobs J] [-inner_max_num_threads T]
"""
# %%
# 1. Requirements
import os, sys, argparse, json, multiprocessing
from concurrent.futures import ProcessPoolExecutor
# single-threaded BLAS in the (process-parallel) moment workers
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
import mpmath as mp
mp.mp.dps = 31
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
import paths
paths.install_cache_env()
if not paths.is_frozen():
    sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import (load_config, ensure_dir, save_moments, moments_filename,
                     resolve_configs)
from qutils import spin_boson, Pauli, basis, ohmic_J, parse_coeffs
from moment.symbolic.poly_moments     import poly_moments
from moment.symbolic.expval_bath_poly import expval_BathPoly as expval_symbolic
from moment.block_sp.block_moments    import block_moments
from moment.block_sp.block_cayley     import block_cayley
from moment.block_sp.expval_bath_poly import expval_BathPoly as expval_block
from moment.memory import memory_cache

METHOD = "block_sp"  # default engine; override with -method


## 2. Arguments for joblib
parser = argparse.ArgumentParser(
    description = "Parse command-line arguments for job settings.")
# Define expected arguments
parser.add_argument("-nproc", type = int, default = 4,
                    help = "Number of cases to run in parallel (default: %(default)s)")
parser.add_argument("-njobs", type = int, default = -1,
                    help = "Inner joblib workers per case (-1 shares the cores)")
parser.add_argument("-inner_max_num_threads", type = int, default = 1,
                    help = "Max number of threads per inner job")
parser.add_argument("-method", type = str, default = METHOD,
                    choices = ["symbolic", "block_sp", "cayley"],
                    help = "moment engine (default: %(default)s)")
parser.add_argument("-time", action = "store_true",
                    help = "record the per-order CPU/wall time in the archive "
                           "(forces a serial engine; benchmark mode)")
parser.add_argument("-prefix", type = str, nargs = "+", default = None,
                    help = "run these configs: names, .yaml paths or glob "
                           "patterns such as 'config/*.yaml' (default: RUNLIST)")
parser.add_argument("-config-dir", type = str, default = None,
                    help = "where bare config names are looked up (default: "
                           "./config, else the config/ beside a frozen binary)")
parser.add_argument("-nmax", type = int, default = None,
                    help = "diagnostic override of the moment order Nmax_Omega "
                           "(default: Pade_m + Pade_n + 2; K_max follows as d*N)")
parser.add_argument("-outdir", type = str, default = None,
                    help = "write the archives here instead of output/data/<name>; "
                           "with several configs this is the root and each gets "
                           "a subdirectory (benchmark and per-case runs)")
parser.add_argument("-selftest", "--selftest", action = "store_true",
                    help = "run a three-moment smoke of the whole pipeline "
                           "(a generated config, both engines, the process "
                           "pool) and exit")
parser.add_argument("-version", "--version", action = "version",
                    version = paths.version_string("moments"),
                    help = "print the build identity and exit")
args = parser.parse_args()
nproc = args.nproc
njobs = args.njobs
inner_max_num_threads = args.inner_max_num_threads
method = args.method


# 3. Common Configurations
## 3.1 Basis operators: single
basis_mono = Pauli("x")
## 3.2 Basis operators: spans the entire 2x2 space
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
## 3.3 Initial system density matrix: single
# This basically assmues the initial time density matrix is ρ = σ_0 ⊗ ρ_B
# σ_0 is the initial system density matrix and ρ_B is the bath density matrix
sigma_0_mono = basis(2, 0, kind = "ketbra")
## 3.4 Initial system density matrix: spans the entire 2x2 space
sigma_0_list = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)


## 3.5 Per-case runner (module level so a process pool can pickle it)
_JOB = {}


def _case_tag(quantum, anharmon):
    """Case key of the moments archive (qhm/qah/chm/cah)."""
    if quantum:
        return "qah" if anharmon else "qhm"
    return "cah" if anharmon else "chm"


def _run_case(case):
    _quantum, _anharmon, _A, _sigma_0 = case
    theta   = _JOB["theta"]
    eta     = _JOB["eta"]
    wrapper = _JOB["expval"]
    timing  = []
    result  = _JOB["solve"](
        *_JOB["settings"],
        _JOB["Hs"], _JOB["V"], _A, _sigma_0, _JOB["poly_coeffs"],
        lambda n, fa = 0, fb = 0: theta(n, fa, fb),
        lambda n, fa = 0, fb = 0: eta(n, quantum = _quantum,
                                      fa = fa, fb = fb),
        lambda bp_str: wrapper(bp_str, quantum = _quantum),
        quantum = _quantum, anharmon = _anharmon, beta = _JOB["beta"],
        **_JOB.get("kwargs", {}), timing = timing)
    if _JOB["has_diagnostics"]:
        return result[0], timing, result[1]
    return result, timing, None


def main(source: str, method: str = METHOD, name: str = None):
    """Moments for one config; ``source`` is a name or a ``.yaml`` path."""
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    name        = name or os.path.splitext(os.path.basename(source))[0]
    params      = load_config(source, args.config_dir)
    linear      = params["linear"]
    quadratic   = params["quadratic"]
    Nmax_kernel = params["Pade_m"] + params["Pade_n"] + 2
    # The Cayley engine may ask for fewer moments than the Padé order needs;
    # the bath-kernel archive keeps the Padé-derived order either way.
    Nmax_Omega  = (int(params.get("Cayley_orders", Nmax_kernel))
                   if method == "cayley" else Nmax_kernel)
    # Diagnostic override for high-order scans; the production order stays the
    # Padé-derived one, and the bath-kernel archive keeps Nmax_kernel.
    if args.nmax is not None:
        Nmax_Omega = args.nmax
    rescale     = params["scale"]
    lambd       = params["lambd"]
    theta_B     = params["theta_B"]
    wB          = params["wB"]
    wC          = params["wC"]
    Delta       = params["Delta"]
    epsilon     = params["epsilon"]
    beta        = params["beta"]
    anharmon    = float(params["anharmon"] * mp.sqrt(7/6))
    ## 4.2 Rescale the parameters to avoid numerical issues
    beta /= rescale
    wC, Delta, epsilon, lambd, wB, anharmon = [x * rescale \
                                for x in [wC, Delta, epsilon, lambd, wB, anharmon]]
    ## 4.3 System Hamiltonian, Interaction Operator, and Coupling Coefficients
    Hs, V = spin_boson(
        model   = "QSBM" if quadratic else "LSBM",
        epsilon = epsilon, Delta = Delta, nohalf = True)
    #### a. Linear coupling
    ####    In the convention of this file, `poly_coeffs` are dimensionless
    #### b. Quadratic coupling
    ####    Parameters adapted from https://doi.org/10.1063/5.0134700.
    # In the convention of this file, poly_coeffs has the dimension of energy,
    # hence the J(w) will have the dimension of 1/[w], so we rescaled it here.
    alp0          = lambd * theta_B**2
    alp1          = -(2.0 * lambd * wB)**0.5 * theta_B**2
    alp2          = 0.5 * wB * (theta_B**2 - 1.0)
    poly_coeffs   = parse_coeffs([alp2, alp1, alp0],
                                 linear = linear, quadratic = quadratic)
    ## 4.4 Spectral Density and Memory Cache
    expval_BathPoly = expval_symbolic if method == "symbolic" else expval_block
    theta, eta, expval_BathPoly_wrapper = memory_cache(
        J_mp            = lambda w: ohmic_J(w, lambd, wC),
        rescale         = rescale,
        beta            = beta,
        expval_BathPoly = expval_BathPoly,
        quadratic       = quadratic,
        cache_dir       = "./output/cache/" + name,
    )


    # 5. Calculation Cases
    if method == "block_sp":
        # Default bath-string truncation K_max
        kmax       = params.get("depth", (len(poly_coeffs) - 1) * Nmax_Omega)
        solve      = block_moments
    elif method == "cayley":
        # Cayley moments use the block-sparse generator; the bath-string
        # truncation is the same unless Cayley_depth overrides it.
        kmax       = params.get("Cayley_depth",
                                params.get("depth",
                                           (len(poly_coeffs) - 1) * Nmax_Omega))
        solve      = block_cayley
    else:
        solve      = poly_moments
    # The projection mode is inferred from the shapes of _A and _sigma_0.
    cases = [
        (True,  0.0,      basis_mono, sigma_0_mono),
        (True,  anharmon, basis_mono, sigma_0_mono),
        (False, 0.0,      basis_mono, sigma_0_mono),
        (False, anharmon, basis_mono, sigma_0_mono),
        (True,  0.0,      basis_list, sigma_0_list),
        (True,  anharmon, basis_list, sigma_0_list),
        (False, 0.0,      basis_list, sigma_0_list),
        (False, anharmon, basis_list, sigma_0_list),
    ]
    _JOB.update(solve = solve, Hs = Hs, V = V, poly_coeffs = poly_coeffs,
                theta = theta, eta = eta, expval = expval_BathPoly_wrapper,
                beta = beta, has_diagnostics = (method == "cayley"))
    ## 5.1 Cayley settings (evaluated in the rescaled units of the generator)
    cayley_gamma = float(params.get("Cayley_gamma", 1.0)) * rescale
    cayley_conv  = str(params.get("Cayley_convention", "U"))
    cayley_solve = str(params.get("Cayley_solver", "auto"))
    cayley_rtol  = float(params.get("Cayley_rtol", 1e-11))
    cayley_eigs  = bool(params.get("Cayley_eigs", True))
    # the four scalar cases, then the four tensorial cases, as processes
    groups = (("scalar", [c for c in cases if c[2].ndim == 2]),
              ("matrix", [c for c in cases if c[2].ndim == 3]))
    # The workers return their moments and the parent writes one archive per
    # projection, so no two processes ever write the same file.
    series = {"scalar": {}, "matrix": {}}
    timings = {"scalar": {}, "matrix": {}}
    diagnostics = {"scalar": {}, "matrix": {}}
    for projection, group in groups:
        if not group:
            continue
        workers = max(1, min(nproc, len(group)))
        # benchmark mode: a serial engine, so process_time is the true CPU
        n_inner = 1 if args.time else (
            njobs if njobs > 0 else max(1, paths.n_cpus() // workers))
        t_inner = 1 if args.time else inner_max_num_threads
        if method == "block_sp":
            _JOB["settings"] = (Nmax_Omega, kmax, n_inner, t_inner)
            _JOB["kwargs"] = {}
        elif method == "cayley":
            _JOB["settings"] = (Nmax_Omega, kmax, n_inner, t_inner)
            _JOB["kwargs"] = dict(gamma = cayley_gamma,
                                  convention = cayley_conv,
                                  solver = cayley_solve,
                                  rtol = cayley_rtol,
                                  eigs_check = cayley_eigs)
        else:
            _JOB["settings"] = (Nmax_Omega, n_inner, t_inner)
            _JOB["kwargs"] = {}
        with ProcessPoolExecutor(max_workers = workers,
                mp_context = multiprocessing.get_context("fork")) as pool:
            for case, (moments, timing, diag) in zip(
                    group, pool.map(_run_case, group)):
                tag = _case_tag(case[0], case[1])
                series[projection][tag] = moments
                if args.time:
                    timings[projection][tag] = \
                        np.asarray(timing, dtype = float).reshape(-1, 3)
                if diag is not None:
                    diagnostics[projection][tag] = diag

    outdir = args.outdir or ("./output/data/" + name)
    ensure_dir(outdir)
    # 6. Moments archives: one per (method, projection), one array per case
    for projection in ("scalar", "matrix"):
        if series[projection]:
            save_moments(
                os.path.join(outdir,
                             moments_filename(method, projection)),
                series[projection],
                timing = timings[projection] if args.time else None)

    # 6.1 Cayley diagnostics (shift, convention, residuals, growth factors)
    if method == "cayley":
        meta = {
            "gamma_scaled":   cayley_gamma,
            "gamma_physical": cayley_gamma / rescale,
            "convention":     cayley_conv,
            "solver":         cayley_solve,
            "rtol":           cayley_rtol,
            "K_max":          kmax,
            "diagnostics":    {
                projection: {
                    case: {
                        "gamma":          d["gamma"],
                        "convention":     d["convention"],
                        "n_strings":      d["n_strings"],
                        "dimension":      d["dimension"],
                        "nnz":            d["nnz"],
                        "max_residual":   d["max_residual"],
                        "norm_growth":    d["norm_growth"],
                        "moment_growth":  d["moment_growth"],
                        "cayley_growth":  d["cayley_growth"],
                        "mu0_absmax":     float(np.max(np.abs(d["mu0"]))),
                    }
                    for case, d in diagnostics[projection].items()
                }
                for projection in ("scalar", "matrix")
                if diagnostics[projection]
            },
        }
        with open(os.path.join(outdir, "cayley_meta.json"), "w") as f:
            json.dump(meta, f, indent = 2)


    # 7. Bath kernels
    ns       = np.arange(Nmax_kernel)
    theta_k  = np.array([theta(n, 0, 0) for n in ns])
    etaq_k   = np.array([eta(n, quantum = True,  fa = 0, fb = 0) for n in ns])
    etaq01_k = np.array([eta(n, quantum = True,  fa = 0, fb = 1)
                         if n >= 1 else np.nan for n in ns])
    etac_k   = np.array([eta(n, quantum = False, fa = 0, fb = 0) for n in ns])
    np.savez(outdir + "/bathker.npz", n = ns, theta = theta_k,
             eta_q = etaq_k, eta_q_01 = etaq01_k, eta_c = etac_k)


# Frozen-binary self-test: the production path at a negligible order (three
# moments, one scalar case, one worker).  It writes its own YAML config into a
# temporary directory first, because a packed binary carries no configuration:
# the smoke proves that the binary parses a user config, runs the block-sparse
# engine and its process pool, and writes an archive.  The symbolic engine is
# exercised too, so a missing sympy (or one that dragged matplotlib in) fails
# here instead of in a production run.
# ``moments`` is the complex ``Omega_1..3`` of the quantum-harmonic case; the
# reference was measured on macOS arm64 (Python 3.14.7, numpy 2.5.3,
# scipy 1.18.1) and the check is rtol 1e-6, far wider than the platform spread
# of the mpmath quadrature and the CSR iterate.
_SELFTEST = {
    "config": {
        "Pade_m": 9, "Pade_n": 14, "linear": True, "quadratic": False,
        "Delta": 1.0, "epsilon": 1.0, "beta": 0.6, "lambd": 0.4,
        "theta_B": 1.33, "wB": 1.0, "wC": 4.0, "anharmon": 0.4, "scale": 0.3,
        "Cayley_depth": 16, "Cayley_orders": 16, "xlims": [[0, 12], 4],
    },
    "case": "qhm", "nmax": 3,
    "block_sp": [[0.0, 6.000000000000e-01],
                 [-1.137824048904e+00, 0.0],
                 [0.0, -1.832083288027e+00]],
    "symbolic": [[0.0, 6.000000000000e-01],
                 [-1.137824048904e+00, 0.0],
                 [0.0, -1.832083288027e+00]],
}


def _selftest() -> int:
    """Run the three-moment smoke; return a process exit code."""
    import shutil, tempfile
    import yaml
    from fsutils import load_moments
    print(paths.version_string("moments"))
    tmp = tempfile.mkdtemp(prefix = "oqs-moments-selftest-")
    cwd = os.getcwd()
    try:
        config = os.path.join(tmp, "config", "selftest.yaml")
        os.makedirs(os.path.dirname(config), exist_ok = True)
        with open(config, "w") as f:
            yaml.safe_dump(_SELFTEST["config"], f)
        os.chdir(tmp)
        args.nmax = _SELFTEST["nmax"]
        args.outdir = os.path.join(tmp, "data")
        args.time = False
        args.config_dir = None
        globals().update(nproc = 1, njobs = 1, inner_max_num_threads = 1)
        for engine in ("block_sp", "symbolic"):
            main(config, method = engine, name = engine)
            series = load_moments(os.path.join(
                args.outdir, moments_filename(engine, "scalar")))
            got = np.asarray(series[_SELFTEST["case"]], dtype = complex)
            ref = np.asarray([complex(re, im)
                              for re, im in _SELFTEST[engine]])
            if got.shape != ref.shape:
                print(f"selftest: FAIL {engine} shape {got.shape} != {ref.shape}")
                return 1
            dev = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)))
            ok = bool(np.all(np.isfinite(got))
                      and np.allclose(got, ref, rtol = 1e-6, atol = 1e-12))
            print(f"selftest: {engine} {'ok' if ok else 'FAIL'} "
                  f"(case={_SELFTEST['case']} nmax={_SELFTEST['nmax']} "
                  f"max rel dev {dev:.2e})")
            if not ok:
                return 1
        return 0
    except Exception as exc:                      # noqa: BLE001 - report, never raise
        print(f"selftest: FAIL {type(exc).__name__}: {exc}")
        return 1
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors = True)


# Define the running demo list
RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-strong_tunneling",
    "E-fast_bath",
    "F-slow_bath",
    "G-lowT",
    "H-highT",
    "I-weak_coupling",
    "J-strong_coupling",
    "K-linear_quad",
]
if __name__ == "__main__":
    if args.selftest:
        raise SystemExit(_selftest())
    try:
        configs = resolve_configs(args.prefix or RUNLIST, args.config_dir)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}")
    root = args.outdir
    for name, path in configs:
        # One config: -outdir is the run directory itself (the documented
        # benchmark layout).  Several: it is the root, and each config gets
        # output/data-like subdirectory so two configs cannot overwrite.
        args.outdir = (os.path.join(root, name)
                       if root and len(configs) > 1 else root)
        main(path, method = method, name = name)

# %%
