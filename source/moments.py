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

For each prefix the moments go to
``output/data/<prefix>/moments.<method>.{scl,mat}.npz`` (one array per case;
with ``-time`` the per-order CPU/wall time is stored as ``timing_<case>``) and
the bath kernels to ``output/data/<prefix>/bathker.npz``.

Usage:
    python moments.py [-method {symbolic,block_sp}] [-prefix NAME] [-time]
                      [-nproc N] [-njobs J] [-inner_max_num_threads T]
"""
# %%
# 1. Requirements
import os, sys, argparse, multiprocessing
from concurrent.futures import ProcessPoolExecutor
# single-threaded BLAS in the (process-parallel) moment workers
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
import mpmath as mp
mp.mp.dps = 31
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from fsutils import load_config, ensure_dir, save_moments, moments_filename
from qutils import spin_boson, Pauli, basis, ohmic_J, parse_coeffs
from moment.symbolic.poly_moments     import poly_moments
from moment.symbolic.expval_bath_poly import expval_BathPoly as expval_symbolic
from moment.block_sp.block_moments    import block_moments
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
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine (default: %(default)s)")
parser.add_argument("-time", action = "store_true",
                    help = "record the per-order CPU/wall time in the archive "
                           "(forces a serial engine; benchmark mode)")
parser.add_argument("-prefix", type = str, default = None,
                    help = "run a single config (default: the whole RUNLIST)")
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
    moments = _JOB["solve"](
        *_JOB["settings"],
        _JOB["Hs"], _JOB["V"], _A, _sigma_0, _JOB["poly_coeffs"],
        lambda n, fa = 0, fb = 0: theta(n, fa, fb),
        lambda n, fa = 0, fb = 0: eta(n, quantum = _quantum,
                                      fa = fa, fb = fb),
        lambda bp_str: wrapper(bp_str, quantum = _quantum),
        quantum = _quantum, anharmon = _anharmon, beta = _JOB["beta"],
        timing = timing)
    return moments, timing


def main(prefix: str, method: str = METHOD):
    # 4. Parameter & Model
    ## 4.1 Loading parameters from YAML
    params      = load_config(prefix)
    linear      = params["linear"]
    quadratic   = params["quadratic"]
    Nmax_Omega  = params["Pade_m"] + params["Pade_n"] + 2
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
        cache_dir       = "./output/cache/" + prefix,
    )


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
            njobs if njobs > 0 else max(1, (os.cpu_count() or 1) // workers))
        t_inner = 1 if args.time else inner_max_num_threads
        _JOB["settings"] = ((Nmax_Omega, kmax, n_inner, t_inner)
                            if method == "block_sp" else
                            (Nmax_Omega, n_inner, t_inner))
        with ProcessPoolExecutor(max_workers = workers,
                mp_context = multiprocessing.get_context("fork")) as pool:
            for case, (moments, timing) in zip(
                    group, pool.map(_run_case, group)):
                tag = _case_tag(case[0], case[1])
                series[projection][tag] = moments
                if args.time:
                    timings[projection][tag] = \
                        np.asarray(timing, dtype = float).reshape(-1, 3)

    outdir = "./output/data/" + prefix
    ensure_dir(outdir)
    # 6. Moments archives: one per (method, projection), one array per case
    for projection in ("scalar", "matrix"):
        if series[projection]:
            save_moments(
                os.path.join(outdir,
                             moments_filename(method, projection)),
                series[projection],
                timing = timings[projection] if args.time else None)


    # 7. Bath kernels
    ns       = np.arange(Nmax_Omega)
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
    for prefix in ([args.prefix] if args.prefix else RUNLIST):
        main(prefix = prefix, method = method)

# %%
