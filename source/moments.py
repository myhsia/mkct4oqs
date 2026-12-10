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
  ``x <- L x``; the projection is inferred from the shape).

The four cases of each projection (scalar first, then tensorial) run as
``-nproc`` independent processes (default 4), each using ``-njobs`` inner
joblib workers (default: share the cores over the group's cases,
``cpu // min(nproc, #cases)``).

For each config (a name, a ``.yaml`` path, or a glob such as
``'config/*.yaml'``) the moments go to
``output/data/<name>/moments.<method>.{scl,mat}.npz`` (one array per case;
a run whose engine forks nothing also stores the per-order CPU/wall time as
``timing_<case>``, and a forked run keeps the timing already there) and
the bath kernels to ``output/data/<prefix>/bathker.npz``.  ``-nmax`` and
``-outdir`` are diagnostic overrides for a high-order run, so the production
archives stay untouched.

Usage:
    python moments.py [-method {symbolic,block_sp}]
                      [-prefix SPEC ...] [-config-dir DIR]
                      [-time]
                      [-nmax N] [-outdir DIR]
                      [-nproc N] [-njobs J] [-inner_max_num_threads T]
"""
# %%
# 1. Requirements
import os, sys, argparse, multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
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
from moment.block_sp.expval_bath_poly import expval_BathPoly as expval_block
from moment.memory import memory_cache

METHOD = "block_sp"  # default engine; override with -method


## 2. Arguments for joblib
parser = argparse.ArgumentParser(
    description = "Parse command-line arguments for job settings.",
    allow_abbrev = False)
# Define expected arguments
parser.add_argument("-nproc", type = int, default = 4,
                    help = "Number of cases to run in parallel (default: %(default)s)")
parser.add_argument("-njobs", type = int, default = -1,
                    help = "Inner joblib workers per case (-1 shares the cores)")
parser.add_argument("-inner_max_num_threads", type = int, default = 1,
                    help = "Max number of threads per inner job")
parser.add_argument("-method", type = str, default = METHOD,
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine (default: %(default)s)")
parser.add_argument("-time", action = "store_true",
                    help = "force a serial engine so a one-case run still "
                           "records the per-order CPU/wall time (a run with "
                           "-njobs 1 records it without this flag)")
parser.add_argument("-prefix", type = str, nargs = "+", default = None,
                    help = "run these configs: names, .yaml paths or glob "
                           "patterns such as 'config/*.yaml' (default: RUNLIST)")
parser.add_argument("-config-dir", type = str, default = None,
                    help = "where bare config names are looked up (default: "
                           "./config, else the config/ beside a frozen binary)")
parser.add_argument("-nmax", type = int, default = None,
                    help = "diagnostic override of the moment order Nmax_Omega "
                           "(default: Pade_m + Pade_n + 2; K_max follows as d*N)")
parser.add_argument("-prewarm", action = "store_true",
                    help = "fill the bath-kernel cache for this config and exit "
                           "(call it before a wide job: every worker would "
                           "otherwise recompute the same integral); it warms the "
                           "leading weight families fa+fb <= 2, higher ones are "
                           "computed on demand")
parser.add_argument("-anharmonic", type = str, default = None,
                    choices = ("residual", "hartree"),
                    help = "anharmonic model: the Gaussian/Hartree "
                           "closure (default, config key 'anharmonic') or the "
                           "exact quartic residual hierarchy, which is a "
                           "low-order reference: its basis grows x2.36 per "
                           "moment order and cannot reach 25")
parser.add_argument("-clear-cache", action = "store_true",
                    help = "wipe the bath-kernel cache of this config first "
                           "(default: reuse it, so a rerun costs no integrals)")
parser.add_argument("-outdir", type = str, default = None,
                    help = "write the archives here instead of output/data/<name>; "
                           "with several configs this is the root and each gets "
                           "a subdirectory (benchmark and per-case runs)")
parser.add_argument("-case", type = str, default = None,
                    help = "restrict the run to these case tags, comma separated "
                           "(qhm/qah/chm/cah, e.g. 'qhm,qah'); both projections of "
                           "a named case are kept, so one cluster job can carry one "
                           "case with the whole node")
parser.add_argument("-version", "--version", action = "version",
                    version = paths.version_string("moments"),
                    help = "print the build identity and exit")
# joblib/loky starts its helpers through the interpreter: a worker as
# ``<executable> -m joblib.externals.loky.backend.popen_loky_posix ...`` and the
# resource tracker as ``<executable> -B -S -I -c "from ... import main; ..."``.
# In a frozen bundle ``<executable>`` is this program, so those invocations must
# be dispatched before the command line is parsed as ours (argparse would read
# ``-m`` as an abbreviation of ``-method`` and reject the tracker's ``-c``).
_argv = sys.argv[1:]
if _argv[:1] == ["-m"] and _argv[1:2] and _argv[1].startswith(
        "joblib.externals.loky"):
    import runpy
    _module = _argv[1]
    sys.argv = [_module] + _argv[2:]
    runpy.run_module(_module, run_name = "__main__", alter_sys = True)
    raise SystemExit(0)
if "-c" in _argv[:4]:
    _i = _argv.index("-c")
    _code = _argv[_i + 1]
    sys.argv = ["-c"] + _argv[_i + 2:]
    exec(compile(_code, "<string>", "exec"), {"__name__": "__main__"})
    raise SystemExit(0)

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
    if _JOB["anharmonic"] == "residual" and _anharmon != 0.0:
        # the exact quartic residual hierarchy: no closure, both projections.
        # The sparse assembly builds the basis once and iterates a CSR matrix;
        # the plain dict engine reapplies every transition every order and is
        # what made a 25-moment run unable to finish.
        from moment.anharm_mode import anharm_moments_sparse
        result = anharm_moments_sparse(
            _JOB["settings"][0], _JOB["Hs"], _JOB["V"], _A, _sigma_0,
            _anharmon, _JOB["beta"], quantum = _quantum,
            poly_coeffs = _JOB["poly_coeffs"], lambd = _JOB["r_lambd"],
            wC = _JOB["r_wC"], rescale = _JOB["r_rescale"],
            quadratic = _JOB["r_quadratic"], max_factors = _JOB["settings"][0],
            timing = timing, njobs = _JOB["settings"][2],
            innermax = _JOB["settings"][3])
        return result, timing, None
    result  = _JOB["solve"](
        *_JOB["settings"],
        _JOB["Hs"], _JOB["V"], _A, _sigma_0, _JOB["poly_coeffs"],
        lambda n, fa = 0, fb = 0: theta(n, fa, fb),
        lambda n, fa = 0, fb = 0: eta(n, quantum = _quantum,
                                      fa = fa, fb = fb),
        lambda bp_str: wrapper(bp_str, quantum = _quantum),
        quantum = _quantum, anharmon = _anharmon, beta = _JOB["beta"],
        **_JOB.get("kwargs", {}), timing = timing)
    return result, timing, None


def main(source: str, method: str = METHOD, name: str = None):
    """Moments for one config; ``source`` is a name or a ``.yaml`` path."""
    # The start of this config's run, recorded with the timing.  The cases run
    # in parallel and do not finish together (minutes to hours apart, across
    # midnight for a long config), so their common instant is the start.
    started = datetime.now().astimezone().isoformat(timespec = "seconds")
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    name        = name or os.path.splitext(os.path.basename(source))[0]
    params      = load_config(source, args.config_dir)
    linear      = params["linear"]
    quadratic   = params["quadratic"]
    Nmax_kernel = params["Pade_m"] + params["Pade_n"] + 2
    # The moment budget: by default the production Padé pair fixes it
    # (N = m + n + 2); a config may set ``Nmax_Omega`` explicitly when the solve
    # uses a lower pair than the budget (the barycentric method consumes the
    # whole set).  The bath-kernel archive keeps the Padé order.
    Nmax_Omega  = params.get("Nmax_Omega", Nmax_kernel)
    # Diagnostic override for high-order scans.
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
    anharmonic  = (getattr(args, "anharmonic", None)
                   or params.get("anharmonic", "hartree"))
    if anharmonic not in ("residual", "hartree"):
        raise SystemExit(f"error: unknown anharmonic model {anharmonic!r}; "
                         "expected 'residual' or 'hartree'")
    if anharmonic == "residual" and method == "symbolic":
        raise SystemExit("error: the residual hierarchy has no symbolic "
                         "engine; use -method block_sp")
    anharmon    = float(params["anharmon"] * mp.sqrt(7/6))
    ## 4.2 Rescale the parameters to avoid numerical issues
    beta /= rescale
    wC, Delta, epsilon, lambd, wB, anharmon = [x * rescale \
                                for x in [wC, Delta, epsilon, lambd, wB, anharmon]]
    ## 4.3 System Hamiltonian, Interaction Operator, and Coupling Coefficients
    Hs, V = spin_boson(
        model   = "QSBM" if quadratic else "LSBM",
        epsilon = epsilon, Delta = Delta)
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
    engine = "symbolic" if method == "symbolic" else "block"
    theta, eta, expval_BathPoly_wrapper = memory_cache(
        lambd     = lambd,
        wC        = wC,
        beta      = beta,
        rescale   = rescale,
        engine    = engine,
        quadratic = quadratic,
        cache_dir = "./output/cache/" + name,
        clear     = args.clear_cache,
    )


    if args.prewarm:
        # one serial pass over the leading kernels the run can ask for: theta
        # and eta for orders up to 2*Nmax and the weight families reachable at
        # low order (fam is now the number of anharmonic vertices, so the
        # highest orders ask for families up to about n/2; those are left to be
        # computed on demand rather than flooding the cache with O(N^2) files)
        for _n in range(2 * Nmax_Omega + 3):
            for _fa in range(3):
                for _fb in range(3 - _fa):
                    theta(_n, _fa, _fb)
                    for _q in (True, False):
                        eta(_n, quantum = _q, fa = _fa, fb = _fb)
        print("prewarm done: %d orders, families fa+fb <= 2, cache in "
              "./output/cache/%s" % (Nmax_Omega, name))
        return

    # 5. Calculation Cases
    if method == "block_sp":
        # Default bath-string truncation K_max
        kmax       = params.get("depth", (len(poly_coeffs) - 1) * Nmax_Omega)
        solve      = block_moments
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
    if args.case:
        wanted = {c.strip() for c in args.case.split(",") if c.strip()}
        unknown = wanted - {"qhm", "qah", "chm", "cah"}
        if unknown:
            parser.error("unknown -case value(s): " + ", ".join(sorted(unknown)))
        # a tag names both of its projections: the scalar and the tensorial run
        cases = [c for c in cases if _case_tag(c[0], c[1]) in wanted]
    _JOB.update(anharmonic = anharmonic, r_lambd = lambd, r_wC = wC,
                r_rescale = rescale,
                r_quadratic = bool(params["quadratic"]))
    _JOB.update(solve = solve, Hs = Hs, V = V, poly_coeffs = poly_coeffs,
                theta = theta, eta = eta, expval = expval_BathPoly_wrapper,
                beta = beta)
    # the four scalar cases, then the four tensorial cases, as processes
    groups = (("scalar", [c for c in cases if c[2].ndim == 2]),
              ("matrix", [c for c in cases if c[2].ndim == 3]))
    # The workers return their moments and the parent writes one archive per
    # projection, so no two processes ever write the same file.
    series = {"scalar": {}, "matrix": {}}
    timings = {"scalar": {}, "matrix": {}}
    for projection, group in groups:
        if not group:
            continue
        workers = max(1, min(nproc, len(group)))
        # benchmark mode: a serial engine, so process_time is the true CPU
        n_inner = 1 if args.time else (
            njobs if njobs > 0 else max(1, paths.n_cpus() // workers))
        t_inner = 1 if args.time else inner_max_num_threads
        # Per-case CPU time is only complete when nothing is forked and the
        # threads are pinned, so every run in that mode records it (`-njobs 1`
        # is the fastest multi-case setting anyway).  A forked run cannot
        # measure it and keeps whatever benchmark the archive already holds.
        timing_ok = (n_inner == 1 and t_inner == 1)
        if method == "block_sp":
            _JOB["settings"] = (Nmax_Omega, kmax, n_inner, t_inner)
            _JOB["kwargs"] = {}
        else:
            _JOB["settings"] = (Nmax_Omega, n_inner, t_inner)
            _JOB["kwargs"] = {}
        if workers == 1:
            # one case: run it here, so a frozen bundle forks nothing
            results = [_run_case(case) for case in group]
        else:
            with ProcessPoolExecutor(
                    max_workers = workers,
                    mp_context = multiprocessing.get_context("fork")) as pool:
                results = list(pool.map(_run_case, group))
        for case, (moments, timing, diag) in zip(group, results):
            tag = _case_tag(case[0], case[1])
            series[projection][tag] = moments
            if timing_ok:
                timings[projection][tag] = \
                    np.asarray(timing, dtype = float).reshape(-1, 3)

    outdir = args.outdir or ("./output/data/" + name)
    ensure_dir(outdir)
    # The benchmark describes the machine that measured it and the instant its
    # config's run began, not the machine that later draws it.
    host = paths.cpu_model()
    # 6. Moments archives: one per (method, projection), one array per case
    for projection in ("scalar", "matrix"):
        if series[projection]:
            timed = timings[projection]
            kept = save_moments(
                os.path.join(outdir,
                             moments_filename(method, projection)),
                series[projection],
                timing = timed or None,
                host = host if timed else None,
                start = started if timed else None)
            if timed:
                print(f"{projection}: timing recorded for "
                      f"{', '.join(sorted(timed))} on {host}, started {started}",
                      flush = True)
            elif kept:
                print(f"{projection}: kept the timing of "
                      f"{', '.join(kept)} (this run forked workers)",
                      flush = True)

    # 7. Bath kernels
    ns       = np.arange(Nmax_kernel)
    theta_k  = np.array([theta(n, 0, 0) for n in ns])
    etaq_k   = np.array([eta(n, quantum = True,  fa = 0, fb = 0) for n in ns])
    etaq01_k = np.array([eta(n, quantum = True,  fa = 0, fb = 1)
                         if n >= 1 else np.nan for n in ns])
    etac_k   = np.array([eta(n, quantum = False, fa = 0, fb = 0) for n in ns])
    np.savez(outdir + "/bathker.npz", n = ns, theta = theta_k,
             eta_q = etaq_k, eta_q_01 = etaq01_k, eta_c = etac_k)


# Define the running demo list
RUNLIST = [
    "A-base_line",
    "B-no_bias",
    "C-fast_bath",
    "D-slow_bath",
    "E-lowT",
    "F-highT",
    "G-linear_quad",
]
if __name__ == "__main__":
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
