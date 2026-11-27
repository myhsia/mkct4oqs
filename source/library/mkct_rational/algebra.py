# %%
"""The moment algebra the rational reconstructions share.

Three primitives, and nothing else:

- :func:`kernel_series` -- the Taylor vector of the memory kernel,
  ``c_n = K_1^(n)(0) / n!``, from the stored moments;
- :func:`pade_denominator` / :func:`pade_numerator` -- the Pade algebra, i.e. the
  elementwise family ``P(tau) / q(tau)`` that both the retired fitted denominator
  and the shared barycentric one use as their sample source.

``tau`` is the *rescaled* time ``tau = t / rescale`` the solver works in: the
moments arrive already carrying ``Omega_n = rescale**n Omega_n_phys``, so the series
built here is the stored kernel ``K_stored(tau) = rescale**2 K_phys(rescale * tau)``.

The fitted shared denominator that used to live beside this file was retired at the
user's call (it was more accurate on two of three configs, and one method was
preferred); its construction, defects and numbers are in ``REJECTED.md`` at the
repository root.  The shared denominator that survives is
:mod:`mkct_rational.baryfit`, and it needs exactly these three functions.

Every routine works in double precision on ``complex128``/``float64`` arrays; the
module prints nothing and writes nothing.
"""
# %%
import math

import numpy as np
from numpy.typing import NDArray

from mkct_pade.core import get_Kn_initial, tilde_Omega_from_Omega_recursive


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

# %%
