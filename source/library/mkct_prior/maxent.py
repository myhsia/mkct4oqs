# %%
"""Maximum-entropy completion of a moment sequence: the one-knob prior.

The archetype gives the first ``N`` derivatives of the memory kernel at one point,
so any reconstruction is an extrapolation and every method is a **prior**.  Pad\'e
asks for a rational function of a type ``(m, n)`` that has to be scanned; the
Jacobi continued fraction asks for a discrete positive measure on the real axis,
which cannot decay in time; this module asks for the least committal density

    ``rho(omega) = Z**-1 exp(-sum_n lam_n (omega/W)**n)``

on a band ``[-W, W]``, maximising ``-int rho ln rho`` subject to the moments.  The
solution is unique, positive by construction (so the right-half-plane pathology is
impossible), continuous (so the time-domain curve decays), and its multipliers
solve a **convex** dual.

Two implementation choices decide whether it works at all:

- **The exponent's basis is the scaled power ``(omega/W)**n``, not the monomial and
  not the moment-orthonormal polynomial.**  All three span the same polynomials, so
  the solution is identical, but the scaled power is bounded by one on the band: the
  exponent stays ``O(sum|lam|)`` and the dual's Hessian (the covariance of the
  basis) stays conditioned.  With the raw monomial the powers reach ``W**N`` and the
  Newton diverges at ``N ~ 10``; with the moment-orthonormal basis the polynomials
  explode at the band edge for the same reason.
- **Continuation in the number of constraints**: the multiplier vector is warm
  started from the ``N - 1`` solution, so no step has to be taken against a
  vanishing density.

Both knobs are *convergence* parameters, not tuning parameters: ``N`` is the number
of moments consumed, and ``W`` is a domain whose error saturates (the report carries
the curve that shows it).

Every function works in the stored units of the moment archive and prints and writes
nothing.
"""
# %%
import numpy as np
from numpy.typing import NDArray

from mkct_cdfit.jfraction import coefficients, evaluate, gauss_rule

#: Grid spacing in the stored frequency: fine enough that ``exp(i omega t)`` is
#: resolved over ``t = 24`` (``d omega * t <= 0.15``).
STEP = 0.006
#: The band is the larger of ``WIDTH * sqrt(nu_2)`` and the Gauss-node span.  It is
#: a *domain*, not a resolution: the density decays far inside it, so the error
#: saturates in ``W`` (the scan reports that curve).
WIDTH = 8.0
#: Newton tolerance on the dual's gradient (the moment residual).
TOL = 1e-10
#: Newton iterations per constraint, and the trust region on one multiplier step.
MAX_ITER = 600
TRUST = 4.0
#: Levenberg regularisation added to the dual's Hessian.
RIDGE = 1e-13


def band(nu: NDArray[np.complex128], levels: int = None) -> float:
    """``W = max(WIDTH * sqrt(nu_2), largest Gauss node)``, from the moments."""
    nu = np.real(np.asarray(nu))
    lv = ((nu.shape[0] - 1) // 2) if levels is None else int(levels)
    lv = max(2, min(lv, nu.shape[0] // 2 - 1))
    alpha, beta, _ = coefficients(nu, lv + 1)
    nodes, _ = gauss_rule(alpha, beta, lv)
    scale = np.sqrt(abs(nu[2])) if nu.shape[0] > 2 and nu[2] != 0 else 1.0
    return float(max(WIDTH * scale, np.abs(nodes).max()))


def _newton(basis, target, weights, lam, tol, max_iter):
    """Minimise ``ln Z(lam) + lam . target`` for the rows of ``basis``."""
    lam = np.array(lam, dtype = np.float64)
    residual = np.inf
    for _ in range(int(max_iter)):
        expo = -(lam @ basis)
        top = expo.max()
        z = np.exp(expo - top)
        mass = weights @ z
        prob = z / mass
        moment = basis @ (prob * weights)
        grad = target - moment
        residual = float(np.abs(grad).max())
        if residual <= tol:
            break
        cov = (basis * (prob * weights)) @ basis.T - np.outer(moment, moment)
        cov = cov + RIDGE * np.eye(cov.shape[0])
        try:
            step_dir = -np.linalg.solve(cov, grad)
        except np.linalg.LinAlgError:
            step_dir = -np.linalg.lstsq(cov, grad, rcond = None)[0]
        big = float(np.abs(step_dir).max())
        if big > TRUST:
            step_dir = step_dir * (TRUST / big)
        phi = top + np.log(mass) + float(lam @ target)
        scale = 1.0
        for _ in range(40):
            trial = lam + scale * step_dir
            expo_t = -(trial @ basis)
            top_t = expo_t.max()
            mass_t = weights @ np.exp(expo_t - top_t)
            phi_t = top_t + np.log(mass_t) + float(trial @ target)
            if phi_t <= phi + 1e-4 * scale * float(grad @ step_dir):
                break
            scale *= 0.5
        lam = lam + scale * step_dir
    return lam, residual


def density(
    nu: NDArray[np.complex128],
    levels: int = None,
    width: float = None,
    step: float = STEP,
    tol: float = TOL,
    max_iter: int = MAX_ITER,
) -> dict:
    """The maximum-entropy density of ``nu`` on ``[-width, width]``.

    ``nu`` holds ``nu_0 .. nu_M`` (order 0 first, real after the rotation).  The
    constraints are the scaled moments ``nu_n / W**n`` against the basis
    ``(omega/W)**n``, added one at a time with the previous multipliers as the
    start.  Returns ``{"omega", "rho", "weights", "lam", "residual", "iterations",
    "width", "levels", "mass"}``.
    """
    nu = np.real(np.asarray(nu))
    lv = ((nu.shape[0] - 1) // 2) if levels is None else int(levels)
    lv = max(2, min(lv, nu.shape[0] // 2 - 1))
    w = band(nu, lv) if width is None else float(width)
    count = max(2, int(np.ceil(2.0 * w / step)) | 1)
    omega = np.linspace(-w, w, count)
    dw = omega[1] - omega[0]
    weights = np.full(count, dw)
    weights[0] = weights[-1] = 0.5 * dw
    x = omega / w
    powers = np.array([x ** n for n in range(1, lv)])
    target = np.array([nu[n] / w ** n for n in range(1, lv)])

    lam = np.zeros(0)
    residual, iterations = np.inf, 0
    for k in range(1, powers.shape[0] + 1):
        start = np.concatenate((lam, np.zeros(k - lam.size)))
        lam, residual = _newton(powers[:k], target[:k], weights, start,
                                tol, max_iter)
        iterations += int(max_iter)
    expo = -(lam @ powers)
    rho = np.exp(expo - expo.max())
    rho = rho / (weights @ rho)
    return {"omega": omega, "rho": rho, "weights": weights, "lam": lam,
            "residual": residual, "iterations": iterations,
            "width": float(w), "levels": int(lv),
            "mass": float(weights @ rho)}


def correlation(
    nu: NDArray[np.complex128],
    tau: NDArray[np.float64],
    levels: int = None,
    width: float = None,
    step: float = STEP,
    tol: float = TOL,
) -> tuple:
    """``C(tau) = int rho exp(+i omega tau) domega`` and the solve behind it."""
    solved = density(nu, levels = levels, width = width, step = step, tol = tol)
    curve = evaluate(tau, solved["omega"],
                     solved["rho"] * (solved["omega"][1] - solved["omega"][0]))
    return curve, solved

# %%
