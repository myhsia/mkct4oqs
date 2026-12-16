# %%
"""The ``Y``-basis moment engine: the quartic bath without a closure.

Entry point :func:`y_moments`, interchangeable with ``block_moments`` and
``poly_moments``.  The bath is

    H_B = sum_j w_j (p_j^2 + q_j^2)/2 + lam sum_j w_j q_j^4/4 ,
    x   = sum_j c_j q_j ,        J(w) = pi/2 sum_j c_j^2 delta(w - w_j) ,

evaluated in the **exact quartic equilibrium** (``iL rho_eq = 0`` holds, which the
Gaussian closure's reference does not), with linear coupling.  No truncation in
``lam``: the only truncations are the Fock space of the single oscillator
(``nlevels``), the ``J`` quadrature (``nnodes``, ``wmax``) and the moment order.

The moment is ``Omega_n = <op (iL)^n op>`` in the operator form of the symbolic
engine (``(X, Y) = Tr[X Y^dag sigma_0] / Tr[op op^dag sigma_0]``), and the bath
average of each string follows the continuum pairing rule of
:mod:`moment.yterm.string`.

Not implemented here: the classical bath (``quantum = False``) and nonlinear
coupling, both rejected with an explicit error rather than silently wrong.
"""
import time

import numpy as np

from moment.yterm.order import place
from moment.yterm.string import StringMoments
from moment.yterm.table import BathKernels

# %%


def y_moments(
    Nmax_Omega: int,
    njobs: int,
    innermax: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A,
    sigma_0,
    poly_coeffs,
    theta_func = None,
    eta_func = None,
    expval_func = None,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    timing: list = None,
    jfunc = None,
    wmax: float = None,
    nnodes: int = 24,
    nlevels: int = 200,
    maxlevels: int = 2400,
    amax: int = None,
    max_terms: int = 5000000,
    verbose: bool = True,
):
    """Moments ``Omega_1 .. Omega_Nmax_Omega`` of the quartic bath.

    ``jfunc`` is the spectral density ``J(w)`` of the (already rescaled) units of
    the run; ``wmax`` defaults to ``60 * w_C`` as the bath-kernel convention
    requires, and is checked by ``check_y.py``.  ``theta_func``/``eta_func``/
    ``expval_func`` are accepted for interface parity and ignored: this engine
    builds its own single-mode kernels.  Timing entries are ``(order, cpu, wall)``
    with ``order = 0`` the setup, as the other engines write them.
    """
    if not quantum:
        raise NotImplementedError(
            "the Y engine implements the quantum bath only; the classical "
            "quartic bath (CAH) needs the Poisson branch and the classical "
            "single-mode state")
    if len(poly_coeffs) != 2 or poly_coeffs[0] != 1.0:
        raise NotImplementedError(
            "the Y engine implements linear coupling only "
            f"(poly_coeffs = {list(poly_coeffs)})")
    if jfunc is None:
        raise ValueError("y_moments needs the spectral density jfunc")

    t_cpu, t_wall = time.process_time(), time.perf_counter()
    A = np.asarray(A, dtype = complex)
    Hs = np.asarray(Hs, dtype = complex) + poly_coeffs[-1] * np.asarray(V)
    amax = 2 * Nmax_Omega + 4 if amax is None else amax
    # ``anharmon`` is the coefficient ``a`` of the manuscript's quartic
    # ``(1/4) w_j a^2 q_j^4``; the Liouvillian consumes ``a^2``.
    lam = anharmon ** 2

    kernels = BathKernels(jfunc = jfunc, beta = beta, lam = lam,
                          wmax = wmax, nnodes = nnodes, amax = amax,
                          nlevels = nlevels, maxlevels = maxlevels)
    if kernels.capped:
        print(f"warning: {kernels.capped} J nodes hit the Fock level cap "
              f"({max(kernels.levels)}); their single-mode state is truncated",
              flush = True)
    engine = StringMoments(kernels, Hs, V)
    terms = {(): A.copy()}
    moments = []
    if timing is not None:
        timing.append((0, time.process_time() - t_cpu,
                       time.perf_counter() - t_wall))
    for order in range(1, Nmax_Omega + 1):
        # the sorting and matching memo tables are per-order working sets: at
        # high order they would hold every string of every order (3.7e6 at
        # N = 25) and triple the peak memory
        place.cache_clear()
        engine.match_cache.clear()
        terms = engine.apply(terms, lam)
        if len(terms) > max_terms:
            raise RuntimeError(
                f"the Y expansion reached {len(terms)} bath strings at order "
                f"{order}, above max_terms = {max_terms}; the canonical strings "
                f"grow x1.39 (a = 0) and x1.73 (a = 0.108) per order "
                f"(AGENTS.md *The exact quartic bath*), so order 25 carries "
                f"~3.7e6 strings -- raise max_terms, or run it on the cluster")
        moments.append(engine.project(terms, A, sigma_0))
        if verbose and (order % 5 == 0 or order == Nmax_Omega):
            print(f"  Y engine order {order}: {len(terms)} strings", flush = True)
        if timing is not None:
            timing.append((order, time.process_time() - t_cpu,
                           time.perf_counter() - t_wall))
    if engine.dropped_terms:
        # the continuum pairing rule keeps only 1- or 2-coupling factors; the
        # rest have no continuum limit (REJECTED.md section 22)
        print(f"Y engine: {engine.dropped_terms} string projections outside the "
              f"continuum pairing rule were zero ({engine.dropped_odd} of them "
              f"with an odd coupling count)", flush = True)
    return moments
