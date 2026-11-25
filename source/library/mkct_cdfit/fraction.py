# %%
"""Common-denominator rational family for the MKCT memory kernel ``K_1(t)``.

The family is one rational function of the **time** variable shared by the whole
4x4 kernel::

    K_1(tau) = P(tau) / q(tau),   deg q = L,  deg P = M,  M + L = N_mom - 2,

with a single scalar denominator ``q`` (so every element shares the pole set)
and a matrix numerator ``P`` whose entries are the Pade equations,
``P = q . c`` truncated at ``M``, where ``c_n = K_1^(n)(0) / n!`` is the Taylor
vector of the kernel.  ``tau`` is the *rescaled* time ``tau = t / rescale`` that
the solver works in: the moments arrive already carrying
``Omega_n = rescale**n Omega_n^phys``, so the series built here is the stored
kernel ``K_stored(tau) = rescale**2 K_phys(rescale * tau)``.

Everything numeric happens in the window variable ``z = tau / tau_ref`` with
``tau_ref`` the end of the reporting window.  The kernel is smooth there but its
series coefficients grow like the inverse Taylor radius, so a monomial
``tau**M`` would have to cancel 30 digits; in ``z`` the arguments are ``O(1)``
and the coefficients carry the whole scale.

Two measurements shape the construction (see ``PLAN.md`` beside this file):

- The denominator is **not** obtained by inverting the Pade equations.  Those
  systems are ill conditioned (``|q|`` reaches ``1e15`` with near-cancelling
  pole/zero pairs) and their denominators differ per element, so a borrowed or
  least-squares ``q`` makes ``P/q`` explode on the other elements.
- The shared denominator is therefore found by a common-denominator **vector
  fit** on the reporting window: samples of the elementwise family are fitted
  with one scalar ``q`` and a free numerator per element (a polynomial of degree
  ``M``, because the kernel is improper), by Sanathanan-Koerner-iterated linear
  least squares, then polished against the *shipped* misfit so that the object
  the solver runs is the one optimised.  The degree is the smallest one within
  ``MISFIT_MARGIN`` of the best shipped misfit over the proper regime.  The
  shipped numerators are then the moment ones, so the low-order moments are
  matched exactly and ``N_mom`` stays the only parameter.

This is a *rational reconstruction*: the numerators are the moment Pade equations,
but the denominator is fitted (see the module docstring above), so it is not a
continued fraction despite the tag.  The moment-only route is measured dead in
``PLAN.md`` — for accuracy and resolution, not for the function class: the class
objection recorded there is withdrawn, and the real J-fraction (frequency
variable, level-1 kernel, guarded Hankel, vector recursion) lives in
:mod:`mkct_cdfit.jfraction`.

Every routine works in double precision on ``complex128``/``float64`` arrays;
the module prints nothing and writes nothing.
"""
# %%
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mkct_pade.core import get_Kn_initial, tilde_Omega_from_Omega_recursive

#: Samples per fitted pole in the common-denominator search.
SAMPLES_PER_POLE = 8
#: Smallest number of window samples, whatever the degree.
MIN_SAMPLES = 96
#: Pole-relocation (Sanathanan-Koerner) sweeps.
VF_SWEEPS = 12
#: Relative movement of the denominator that ends the sweeps.
VF_TOL = 1e-8
#: Relative fit residual below which one more pole is provably useless.
RESIDUAL_FLOOR = 1e-12
#: Shipped misfit a degree may have over the best one and still be preferred
#: when it is simpler (the parsimony margin of the degree rule).
MISFIT_MARGIN = 1.2
#: Relative element amplitude below which an element counts as identically zero.
ZERO_TOL = 1e-9
#: Smallest numerator degree the family allows.  The measured good pairs have a
#: denominator **longer** than the numerator (``A-base_line`` 14/9 at
#: ``Nmax = 25``, ``CF-verification`` 12/6 at ``Nmax = 20``), and the opposite
#: regime — numerator longer than denominator, which is what "the numerator eats
#: the rest of the series" forces for small degrees — has a denominator whose
#: last equations are noise-dominated and whose window fills with poles.
NUM_MIN = 2


# %% ------------------------------------------------------------ moment algebra
def kernel_series(
    mom: NDArray[np.complex128],
    order: int = None,
) -> NDArray[np.complex128]:
    """Taylor vector of ``K_1(tau)`` on the rescaled time axis.

    ``mom`` holds the **stored** moments ``Omega_1 .. Omega_N`` of the matrix
    projection, shape ``(N, d, d)`` (or ``(N,)`` for the scalar projection),
    already carrying the config's numerical rescaling
    ``Omega_n = rescale**n Omega_n^phys`` -- the convention of the archives and
    of ``MKCT_solver``.  The result has shape ``(order + 1, d, d)`` and holds
    ``c_n = K_1^(n)(0)/n!`` in the rescaled variable ``tau = t / rescale``.

    The kernel's Laplace transform is ``K_1(s) = mu_0/s + mu_1/s**2 + ...``, so
    ``K_1(tau) = sum_n mu_n tau**n / n!``; the ``mu`` sequence is the tail of the
    Stieltjes expansion of ``s - Omega_1 - 1/C~(s)``, which the MKCT moment
    algebra evaluates as the ``K_1`` derivative vector.

    ``order`` defaults to ``N - 2``, the last coefficient the moments determine.
    ``deriv_Kn_recursive`` cannot be reused for it: that function leaves entry
    ``m`` un-normalised (``K^(m)(0)`` instead of ``K^(m)(0)/m!``), which is
    load-bearing for the published Pade scan, so the factorial is applied to
    every entry here.
    """
    om = np.asarray(mom, dtype = np.complex128)
    scalar = om.ndim == 1
    if scalar:
        om = om.reshape(-1, 1, 1)
    n_mom = om.shape[0]
    top = n_mom - 2
    order = top if order is None else int(order)
    if order < 0 or order > top:
        raise ValueError(f"order must lie in [0, {top}] for {n_mom} moments, "
                         f"got {order}")
    stored = om
    aux = tilde_Omega_from_Omega_recursive(stored)
    kn_0 = get_Kn_initial(stored)
    out = np.zeros((order + 1, om.shape[1], om.shape[1]), np.complex128)
    for n in range(order + 1):
        if n == 0:
            poly = kn_0[0].copy()
        else:
            poly = stored[n + 1].copy()
            for j in range(n + 1):
                poly -= aux[n - j] @ stored[j]
        out[n] = poly / math.factorial(n)
    return out[:, 0, 0] if scalar else out


def growth(mom: NDArray[np.complex128]) -> NDArray[np.float64]:
    """``r_n = ||Omega_n||_F**(1/n)`` for ``n = 1 .. N``: the moment instrument.

    On a sequence a rational interpolant can follow, ``r_n`` settles; on an
    asymptotic one it climbs, because the Ohmic cutoff contributes factorial
    moments and higher moments are then dominated by the bath tail.  The
    settling value is the band edge the moments resolve, and the trend is what
    tells the caller whether a one-parameter family can be monotone at this
    depth.  Pass *physical* moments (the stored ones divided by
    ``rescale**n``) to read the numbers in physical units.
    """
    om = np.asarray(mom, dtype = np.complex128)
    amp = np.abs(om.reshape(om.shape[0], -1))
    norm = np.sqrt(np.sum(amp ** 2, axis = 1))
    n = np.arange(1, len(norm) + 1)
    return norm ** (1.0 / n)


def terminator(r: NDArray[np.float64], tol: float = 0.02) -> dict:
    """Read the growth curve: band edge, stationary verdict and usable depth.

    ``r`` is the output of :func:`growth`.  The band edge is ``min(r)``; ``depth``
    is the order of that minimum, the last moment that still adds a new scale;
    ``stationary`` says whether the last third of the curve stays within ``tol``
    in relative terms, i.e. whether the series is non-asymptotic at the depth
    available.  The dict is reported verbatim by the scan, so that "converged at
    ``N_mom = k``" can be judged from the moments alone.
    """
    r = np.asarray(r, dtype = np.float64)
    if r.size == 0:
        return {"band": 0.0, "depth": 0, "stationary": False, "slope": 0.0}
    band = float(np.min(r))
    depth = int(np.argmin(r)) + 1
    tail = r[-max(3, r.size // 3):]
    slope = float(tail[-1] / tail[0] - 1.0) if tail[0] > 0 else 0.0
    return {"band": band, "depth": depth, "stationary": abs(slope) <= tol,
            "slope": slope}


# %% --------------------------------------------------------- the Pade equations
def pade_denominator(seq: NDArray[np.complex128],
                     degree: int) -> NDArray[np.complex128]:
    """Ascending denominator of the ``[M / degree]`` Pade approximant (``q_0 = 1``).

    ``seq`` holds ``c_0 .. c_{M+degree}``; ``M`` follows from its length.  The
    equations are ``sum_{k=0}^{degree} q_k c_{n-k} = 0`` for ``n = M+1 ..
    M+degree``, a square system in ``q_1 .. q_degree``.  It is solved **directly**,
    not in the least-squares sense: the system is ill conditioned by construction
    (the tail coefficients decay), and the minimum-norm member of a truncated
    solve is a different, much worse approximant — measured on
    ``CF-verification`` at ``N_mom = 25``: the direct solve gives ``0.73 %``,
    ``numpy.linalg.lstsq`` ``40.9 %``.  A structurally singular system (a series
    with zeros) falls back to the minimum-norm solution.
    """
    seq = np.asarray(seq, dtype = np.complex128)
    num = seq.shape[0] - 1 - degree
    if num < 0:
        raise ValueError(f"{seq.shape[0]} coefficients cannot carry degree {degree}")
    mat = np.empty((degree, degree), np.complex128)
    rhs = np.empty(degree, np.complex128)
    for i in range(degree):
        n = num + 1 + i
        for k in range(1, degree + 1):
            mat[i, k - 1] = seq[n - k] if n - k >= 0 else 0.0
        rhs[i] = -seq[n]
    try:
        sol = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(mat, rhs, rcond = None)[0]
    if not np.all(np.isfinite(sol)):
        sol = np.linalg.lstsq(mat, rhs, rcond = None)[0]
    return np.concatenate(([1.0 + 0j], sol))


def pade_numerator(seq: NDArray[np.complex128],
                   den: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Ascending numerator ``p = q . c`` truncated at ``M = n_coef - 1 - deg q``.

    ``seq`` may carry trailing matrix axes; the multiplication runs over the
    leading coefficient axis and returns the same trailing shape.
    """
    seq = np.asarray(seq, dtype = np.complex128)
    degree = den.shape[0] - 1
    num = seq.shape[0] - 1 - degree
    if num < 0:
        raise ValueError(f"{seq.shape[0]} coefficients cannot carry degree {degree}")
    out = np.zeros((num + 1,) + seq.shape[1:], np.complex128)
    for n in range(num + 1):
        for k in range(min(n, degree) + 1):
            out[n] += den[k] * seq[n - k]
    return out


def horner(coef: NDArray[np.complex128],
           x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Ascending-coefficient polynomial by Horner; trailing matrix axes allowed."""
    out = np.array(np.broadcast_to(coef[-1], (np.size(x),) + coef.shape[1:]),
                   dtype = np.complex128, copy = True)
    for c in coef[-2::-1]:
        out = out * np.asarray(x).reshape((-1,) + (1,) * (out.ndim - 1)) + c
    return out


def elementwise_kernel(
    series: NDArray[np.complex128],
    z: NDArray[np.float64],
    degree: int = None,
) -> NDArray[np.complex128]:
    """Elementwise family evaluated on ``z``: the sample source of the pole finder.

    ``series`` has shape ``(n_coef, d, d)``; ``degree`` is the denominator degree
    (default ``(n_coef - 1) // 2``, which leaves the numerator the rest of the
    series).  Every element gets its own fraction here, which is exactly what the
    common denominator replaces: this is the *reference* object, used to sample
    the response and in the unit test, never the production kernel.

    A structurally zero element is returned as zero, as the production Pade does
    (its denominator system would otherwise be singular).
    """
    series = np.asarray(series, dtype = np.complex128)
    z = np.asarray(z, dtype = np.float64)
    n_coef, dim, _ = series.shape
    degree = (n_coef - 1) // 2 if degree is None else int(degree)
    out = np.zeros((z.size, dim, dim), np.complex128)
    for i in range(dim):
        for j in range(dim):
            seq = series[:, i, j]
            if not np.any(seq):
                continue
            den = pade_denominator(seq, degree)
            num = pade_numerator(seq, den)
            out[:, i, j] = horner(num, z) / horner(den, z)
    return out


def active(series: NDArray[np.complex128]) -> tuple:
    """Rows and columns that carry the kernel (the rest is structural zero).

    Measured on both production configs: the content lives in rows ``{1, 2}``,
    everything outside is exact zero or at the moment noise floor.  A square
    block system built on all four indices is singular, because a zero row
    contributes ``0 = 0``.
    """
    series = np.asarray(series, dtype = np.complex128)
    amp = np.abs(series).max(axis = 0)
    top = float(amp.max()) if amp.size else 0.0
    rows = [i for i in range(amp.shape[0]) if amp[i, :].max() > ZERO_TOL * top]
    cols = [j for j in range(amp.shape[1]) if amp[:, j].max() > ZERO_TOL * top]
    return rows, cols


def active_pairs(series: NDArray[np.complex128]) -> list:
    """``(i, j)`` of the elements that are not identically zero."""
    series = np.asarray(series, dtype = np.complex128)
    amp = np.abs(series).max(axis = 0)
    top = float(amp.max()) if amp.size else 0.0
    return [(i, j) for i in range(amp.shape[0]) for j in range(amp.shape[1])
            if amp[i, j] > ZERO_TOL * top]


# %% ------------------------------------------------------------ the pole finder
def window_samples(
    series: NDArray[np.complex128],
    tau_ref: float,
    degree: int = None,
) -> tuple:
    """Sample the elementwise family on the reporting window ``[0, tau_ref]``.

    A Chebyshev grid clusters at both ends: at the origin, where the response is
    largest, and at the far end, where the fraction is judged.  The samples are
    taken from the *tau*-unit family, which is the numerically sound way to
    build it (the production Pade solves the same way).  ``degree`` sets the
    denominator degree of that source and the sample count; it defaults to the
    largest degree the series allows, which is the only order at these depths
    whose own window is not dominated by a pole (measured: at ``N_mom = 25`` the
    source is unusable below degree 11 on both configs).
    """
    degree = (series.shape[0] - 1) // 2 if degree is None else int(degree)
    n = max(MIN_SAMPLES, SAMPLES_PER_POLE * (degree + 1))
    theta = np.pi * np.arange(n) / (n - 1)
    tau = 0.5 * tau_ref * (1.0 - np.cos(theta))
    return tau, elementwise_kernel(series, tau, degree)


def _z_coefficients(den: NDArray[np.complex128], tau_ref: float) -> NDArray[np.complex128]:
    """Rewrite a denominator from ``tau`` units into the window variable ``z``."""
    return np.asarray(den, np.complex128) * tau_ref ** np.arange(den.shape[0])


def _tau_coefficients(den_z: NDArray[np.complex128], tau_ref: float) -> NDArray[np.complex128]:
    """Rewrite a denominator from ``z`` units back into ``tau`` units."""
    return np.asarray(den_z, np.complex128) / tau_ref ** np.arange(den_z.shape[0])


def pole_fit(
    kernel: NDArray[np.complex128],
    z: NDArray[np.float64],
    degree: int,
    num: int,
    pairs: list = None,
    sweeps: int = VF_SWEEPS,
    tol: float = VF_TOL,
    real: bool = False,
) -> dict:
    """One common denominator of degree ``degree`` from window samples.

    ``kernel`` is the sampled response on the abscissa ``z`` (the window variable
    ``tau/tau_ref``, so the monomial basis stays ``O(1)``), shape ``(ns, d, d)``.
    The model is ``K_ij(z) ~ p_ij(z)/q(z)`` with one scalar ``q`` and a **free**
    numerator of degree ``num`` per element; the kernel is improper
    (``deg P = M > deg q``), so a strictly proper basis cannot fit it.
    ``q(z) K_ij(z) - p_ij(z) = 0`` is linear in ``q_1 .. q_degree`` and every
    numerator coefficient, and the Sanathanan-Koerner sweep reweights the samples
    by ``1/|q_prev(z_n)|`` so the linearised solve does not drift towards small
    coefficients.  Each element's rows are scaled by its own amplitude, so a
    quiet element counts as much as a loud one.

    This fit only *places the poles*; the shipped numerator comes from the
    moment series (:func:`build_fraction`).  ``q`` is returned in ``z`` units.

    ``real`` constrains the denominator to have real coefficients, so its roots
    come in conjugate pairs.  That is the natural form when two elements are
    conjugates of each other -- ``CF-verification``'s response is
    ``K_(2,2) = conj K_(1,1)`` -- because one complex ``q`` can then hold only one
    of the two pole sets, while a real ``q`` holds both.  The unknowns become real
    ``q_1 .. q_degree`` and the real and imaginary parts of every numerator
    coefficient, one real row per part.

    Returns ``{"q", "poles", "residual", "sweeps", "movement"}``; ``residual`` is
    the relative misfit of this free-numerator model on the samples.
    """
    kernel = np.asarray(kernel, dtype = np.complex128)
    z = np.asarray(z, dtype = np.float64)
    ns, dim, _ = kernel.shape
    pairs = active_pairs(kernel) if pairs is None else list(pairs)
    if not pairs:
        raise ValueError("no active element to fit")
    n_p = len(pairs)
    n_pq = n_p * (num + 1)
    amp = {(i, j): float(np.max(np.abs(kernel[:, i, j]))) for i, j in pairs}
    if real:
        n_unk = degree + 2 * n_pq
        mat = np.zeros((2 * ns * n_p, n_unk), np.float64)
        rhs = np.zeros(2 * ns * n_p, np.float64)
        for n in range(ns):
            basis_q = z[n] ** np.arange(1, degree + 1)
            basis_p = z[n] ** np.arange(num + 1)
            for k, (i, j) in enumerate(pairs):
                value = kernel[n, i, j] / amp[(i, j)]
                row = 2 * (n * n_p + k)
                mat[row, :degree] = basis_q * value.real
                mat[row + 1, :degree] = basis_q * value.imag
                base = degree + k * (num + 1)
                imat = degree + n_pq + k * (num + 1)
                mat[row, base:base + num + 1] = -basis_p
                mat[row + 1, imat:imat + num + 1] = -basis_p
                rhs[row] = -value.real
                rhs[row + 1] = -value.imag
    else:
        n_unk = degree + n_pq
        mat = np.zeros((ns * n_p, n_unk), np.complex128)
        rhs = np.zeros(ns * n_p, np.complex128)
        for n in range(ns):
            basis_q = z[n] ** np.arange(1, degree + 1)
            basis_p = z[n] ** np.arange(num + 1)
            for k, (i, j) in enumerate(pairs):
                row = n * n_p + k
                value = kernel[n, i, j] / amp[(i, j)]
                mat[row, :degree] = basis_q * value
                base = degree + k * (num + 1)
                mat[row, base:base + num + 1] = -basis_p
                rhs[row] = -value
    weight = np.ones(ns)
    den = np.concatenate(([1.0 + 0j], np.zeros(degree, np.complex128)))
    movement, done, sol = np.inf, 0, None
    for sweep in range(sweeps):
        w = np.repeat(weight, 2 * n_p if real else n_p)
        try:
            sol = np.linalg.lstsq(mat * w[:, None], rhs * w, rcond = None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(sol)):
            break
        new = np.concatenate(([1.0], sol[:degree].astype(np.complex128)))
        movement = float(np.max(np.abs(new - den) / np.maximum(np.abs(new), 1e-300)))
        den = new
        sigma = horner(den, z)
        sigma_max = float(np.max(np.abs(sigma)))
        weight = 1.0 / np.maximum(np.abs(sigma), 1e-30 * max(sigma_max, 1.0))
        done = sweep + 1
        if movement <= tol:
            break
    if sol is None:
        raise np.linalg.LinAlgError("the common-denominator system could not be solved")
    if real:
        coef = (sol[degree:degree + n_pq]
                + 1j * sol[degree + n_pq:degree + 2 * n_pq])
    else:
        coef = sol[degree:degree + n_pq]
    model = np.zeros_like(kernel)
    dval = horner(den, z)
    for k, (i, j) in enumerate(pairs):
        num_k = coef[k * (num + 1):(k + 1) * (num + 1)] * amp[(i, j)]
        model[:, i, j] = horner(num_k, z) / dval
    top = float(np.linalg.norm(kernel))
    residual = float(np.linalg.norm(model - kernel) / top) if top > 0 else np.inf
    return {"q": den, "poles": np.roots(den[::-1]), "residual": residual,
            "sweeps": done, "movement": movement}


def shipped_misfit(
    q_tau: NDArray[np.complex128],
    series: NDArray[np.complex128],
    tau: NDArray[np.float64],
    reference: NDArray[np.complex128],
) -> float:
    """Relative misfit of the *shipped* fraction ``P/q`` on ``tau``.

    ``P`` is the moment numerator (``P = q . c`` truncated), not the fitted one,
    so this is the number the solver actually produces — the only meaningful
    objective for the denominator and for the degree ladder.
    """
    num = pade_numerator(series, q_tau)
    model = horner(num, tau) / horner(q_tau, tau)[:, None, None]
    top = float(np.linalg.norm(reference))
    return float(np.linalg.norm(model - reference) / top) if top > 0 else np.inf


def polish_denominator(
    q_tau: NDArray[np.complex128],
    series: NDArray[np.complex128],
    tau: NDArray[np.float64],
    reference: NDArray[np.complex128],
    tau_ref: float,
    real: bool = False,
    max_nfev: int = 400,
) -> tuple:
    """Refine the denominator against the shipped misfit (nonlinear least squares).

    The free-numerator fit of :func:`pole_fit` is an excellent *initial* pole set
    but a poor objective: a free numerator can reproduce the samples while the
    moment numerator cannot, and it is the latter the solver runs.  The
    parameters are the ``z``-unit coefficients ``q_1 .. q_degree`` (well scaled),
    the residual the shipped misfit on the sample grid, and the optimiser
    ``scipy.optimize.least_squares`` in its Levenberg-Marquardt mode.

    Returns ``(q_tau, residual)``; when the optimiser cannot improve on its start
    the input denominator comes back with its own residual.
    """
    from scipy.optimize import least_squares

    q_z = _z_coefficients(np.asarray(q_tau, np.complex128), tau_ref)
    degree = q_z.shape[0] - 1
    start = shipped_misfit(q_tau, series, tau, reference)

    def unpack(x):
        if real:
            return np.concatenate(([1.0 + 0j], x.astype(np.complex128)))
        return np.concatenate(([1.0 + 0j], x[:degree] + 1j * x[degree:]))

    def residual(x):
        q = _tau_coefficients(unpack(x), tau_ref)
        num = pade_numerator(series, q)
        model = horner(num, tau) / horner(q, tau)[:, None, None]
        flat = (model - reference).ravel() / max(float(np.linalg.norm(reference)), 1e-300)
        return np.concatenate((flat.real, flat.imag))

    x0 = (q_z[1:].real.copy() if real
          else np.concatenate((q_z[1:].real, q_z[1:].imag)))
    try:
        out = least_squares(residual, x0, method = "lm", xtol = 1e-14,
                            ftol = 1e-14, gtol = 1e-14, max_nfev = max_nfev)
    except (np.linalg.LinAlgError, ValueError):
        return np.asarray(q_tau, np.complex128), start
    best = _tau_coefficients(unpack(out.x), tau_ref)
    value = shipped_misfit(best, series, tau, reference)
    if not np.isfinite(value) or value >= start:
        return np.asarray(q_tau, np.complex128), start
    return best, value


def fit_denominator(series: NDArray[np.complex128], tau_ref: float,
                    degree: int, real: bool = False) -> tuple:
    """Fit and polish one denominator degree; returns ``(q_tau, info)``.

    ``info["residual"]`` is the *shipped* misfit after the polish — the number
    the degree ladder reads — and ``info["fit_residual"]`` the free-numerator
    misfit of the initial fit, kept as the diagnostic that separates "the family
    cannot represent this" from "the optimisation did not find it".
    """
    series = np.asarray(series, dtype = np.complex128)
    num = series.shape[0] - 1 - degree
    tau, kernel = window_samples(series, tau_ref, degree)
    z = tau / tau_ref
    fit = pole_fit(kernel, z, degree, num, real = real)
    q_tau = _tau_coefficients(fit["q"], tau_ref)
    initial = shipped_misfit(q_tau, series, tau, kernel)
    q_tau, residual = polish_denominator(q_tau, series, tau, kernel, tau_ref,
                                         real = real)
    info = {"form": "real" if real else "complex",
            "q": np.asarray(fit["q"], np.complex128),
            "poles": np.asarray(fit["poles"], np.complex128) * tau_ref,
            "residual": residual, "fit_residual": fit["residual"],
            "initial": initial, "sweeps": fit["sweeps"],
            "movement": fit["movement"]}
    return q_tau, info


def best_form(series: NDArray[np.complex128], tau_ref: float,
              degree: int) -> tuple:
    """Fit both denominator forms and keep the smaller shipped misfit.

    A complex denominator can hold only one of two conjugate pole sets, a real one
    holds both; which is better is a property of the response, so it is measured
    per depth instead of assumed, and the choice is recorded as ``info["form"]``.
    """
    best = None
    for real in (False, True):
        try:
            q, info = fit_denominator(series, tau_ref, degree, real = real)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if best is None or info["residual"] < best[1]["residual"]:
            best = q, info
    if best is None:
        raise np.linalg.LinAlgError("neither denominator form could be fitted")
    return best


def degree_floor(n_coef: int) -> int:
    """Smallest denominator degree of the proper regime (``num <= degree``)."""
    return max(2, (n_coef - 1) // 2 + 1)


def degree_ceiling(n_coef: int) -> int:
    """Largest denominator degree that still leaves ``NUM_MIN`` numerator terms."""
    return max(degree_floor(n_coef), n_coef - 1 - NUM_MIN)


def choose_degree(
    series: NDArray[np.complex128],
    tau_ref: float,
    degree_max: int,
    margin: float = MISFIT_MARGIN,
) -> tuple:
    """Pick the pole budget: the simplest denominator as good as the best.

    Every degree of the proper regime is fitted and polished, and the *shipped*
    misfit is recorded; the chosen degree is the smallest one within ``margin``
    of the best.  The rule is deliberately not a plateau heuristic: the shipped
    misfit is not monotone in the degree, so the ladder has to be read in full
    rather than stopped at the first failure.

    Returns ``(degree, q_tau, info)`` with the whole ladder in ``info``, so the
    scan can report how the choice was made.
    """
    n_coef = series.shape[0]
    ladder = []
    for degree in range(degree_floor(n_coef), degree_max + 1):
        try:
            q, info = best_form(series, tau_ref, degree)
        except (np.linalg.LinAlgError, ValueError):
            ladder.append({"degree": degree, "residual": None, "fit": None,
                           "form": None})
            continue
        ladder.append({"degree": degree, "residual": info["residual"],
                       "fit": info["fit_residual"], "form": info["form"]})
        if info["residual"] <= RESIDUAL_FLOOR:
            break
    usable = [row for row in ladder if row["residual"] is not None
              and np.isfinite(row["residual"])]
    if not usable:
        raise RuntimeError("no usable denominator: the window samples are degenerate")
    best = min(row["residual"] for row in usable)
    choice = next(row for row in usable if row["residual"] <= margin * best)
    degree = int(choice["degree"])
    q, info = best_form(series, tau_ref, degree)
    info = dict(info)
    info["ladder"] = ladder
    info["best"] = best
    return degree, q, info


# %% -------------------------------------------------------------- the fraction
@dataclass
class Fraction:
    """One rational function ``P(tau)/q(tau)`` shared by the whole kernel.

    ``q`` is ascending with ``q_0 = 1``, ``p`` has shape ``(M+1, d, d)``, and both
    live in the **rescaled time** ``tau = t/rescale``, the variable the moments
    and the production Pade use.  ``tau_ref`` records the window the denominator
    was fitted on; it is metadata for the report and the sample grid.
    """

    q: NDArray[np.complex128]
    p: NDArray[np.complex128]
    tau_ref: float
    state: dict = field(default_factory = dict)

    @property
    def degree(self) -> int:
        return int(self.q.shape[0] - 1)

    def __call__(self, tau: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Evaluate on the rescaled time axis ``tau``; returns ``(nt, d, d)``."""
        tau = np.asarray(tau, dtype = np.float64)
        return horner(self.p, tau) / horner(self.q, tau)[:, None, None]


def build_fraction(
    series: NDArray[np.complex128],
    den: NDArray[np.complex128],
    tau_ref: float,
    state: dict = None,
) -> Fraction:
    """Assemble the fraction: numerators by the Pade equations, ``P = q . c``."""
    series = np.asarray(series, dtype = np.complex128)
    den = np.asarray(den, dtype = np.complex128)
    num = pade_numerator(series, den)
    info = dict(state or {})
    info.setdefault("degree", int(den.shape[0] - 1))
    info.setdefault("n_coef", int(series.shape[0]))
    return Fraction(q = den, p = num, tau_ref = float(tau_ref), state = info)


def fraction_from_moments(
    mom: NDArray[np.complex128],
    rescale: float = 1.0,
    tau_ref: float = None,
    degree: int = None,
) -> Fraction:
    """The whole construction: moments -> shared denominator -> fraction.

    ``mom`` holds the **stored** moments, exactly as the archive and
    ``MKCT_solver`` carry them; ``rescale`` is only used to read the growth
    instrument out in physical units.  ``tau_ref`` is the end of the reporting
    window on the rescaled axis (``tfout / rescale``): the samples, the pole
    finder and the coefficient balancing all use that arm.  ``degree`` defaults
    to the terminator's choice (:func:`choose_degree`).
    """
    om = np.asarray(mom, dtype = np.complex128)
    series = kernel_series(om)
    degree_max = degree_ceiling(series.shape[0])
    if degree is None:
        degree, q, info = choose_degree(series, tau_ref, degree_max)
    else:
        degree = int(degree)
        q, info = best_form(series, tau_ref, degree)
    info = dict(info)
    info["n_mom"] = int(om.shape[0])
    info["rescale"] = float(rescale)
    info["tau_ref"] = float(tau_ref)
    power = np.arange(1, om.shape[0] + 1)
    physical = om / rescale ** power.reshape((-1,) + (1,) * (om.ndim - 1))
    info["terminator"] = terminator(growth(physical))
    fraction = build_fraction(series, q, tau_ref, info)
    tau, kernel = window_samples(series, tau_ref, degree)
    fraction.state["sample_residual"] = shipped_misfit(q, series, tau, kernel)
    fraction.state["pole_margin"] = _pole_margin(q, tau_ref)
    return fraction


def _pole_margin(q: NDArray[np.complex128], tau_ref: float) -> float:
    """Distance of the nearest pole to the segment ``z in [0, 1]``.

    A pole on or inside the window would make the fraction spike there, so this
    is the warning the report carries next to the error.
    """
    poles = np.roots(np.asarray(q, np.complex128)[::-1]) / tau_ref
    if poles.size == 0:
        return np.inf
    clip = np.clip(poles.real, 0.0, 1.0)
    return float(np.min(np.abs(poles - clip)))


def relative_change(a: Fraction, b: Fraction,
                    tau: NDArray[np.float64]) -> float:
    """Relative Frobenius change of two fractions on ``tau``.

    The self-reported convergence witness: ``|K_a - K_b| / |K_b|`` with both
    fractions sampled on the same grid, so the scan can compare ``N_mom`` with
    ``N_mom - 1`` without any reference solution.
    """
    den = float(np.linalg.norm(b(tau)))
    return float(np.linalg.norm(a(tau) - b(tau)) / den) if den > 0 else np.inf


def convergence_state(
    prev: Fraction,
    cur: Fraction,
    tau: NDArray[np.float64],
    tol: float = 1e-3,
) -> dict:
    """Self-reported convergence between two depths, with no reference solution.

    Three witnesses, all from the moments alone: the change of the reconstructed
    kernel on the window (:func:`relative_change`), the movement of the pole set
    between the two depths, and the growth instrument's verdict carried by the
    terminator.  ``converged`` requires the first two; the third is reported
    because a stationary growth curve is what makes a monotone trend possible at
    all.
    """
    delta = relative_change(prev, cur, tau)
    poles_a, poles_b = prev.state.get("poles"), cur.state.get("poles")
    shift = 0.0
    if poles_a is not None and poles_b is not None \
            and len(poles_a) == len(poles_b) and len(poles_a):
        a = np.sort_complex(np.asarray(poles_a))
        b = np.sort_complex(np.asarray(poles_b))
        shift = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    read = cur.state.get("terminator") or {}
    return {"delta": delta, "pole_shift": shift,
            "stationary": bool(read.get("stationary", False)),
            "converged": bool(delta <= tol and shift <= tol)}

# %%
