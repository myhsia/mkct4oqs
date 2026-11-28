import numpy as np
from numpy.typing import NDArray
from scipy import linalg
import mpmath as mp
# Increase decimal precision (Default is often around 15-18)
# mp.dps = 80
from joblib import Parallel, delayed

import math
from typing import Callable, Union, Tuple

# Define types
CvalFunc = Callable[[float], complex]


# Thresholds of the elementwise Pade system.  Below RCOND_MIN the linear solve is
# dominated by roundoff; an element whose Taylor vector is below REL_TINY of the
# matrix's largest is noise (measured on A-base_line: the population kernel
# elements are ~1e-19 against the 0.1 of the coherences).
RCOND_MIN = 1e-12
REL_TINY  = 1e-8


def _pade_system(an, m, n):
    """The Toeplitz system of the ``[n/m]`` Pade approximant (SciPy's layout).

    ``m`` is the denominator order and ``n`` the numerator order; returns
    ``(C, an)`` with ``C @ [p_0..p_n, q_1..q_m] = an``.
    """
    an = np.asarray(an, dtype = np.complex128)
    N = m + n
    an = an[:N + 1]
    Akj = np.eye(N + 1, n + 1, dtype = an.dtype)
    Bkj = np.zeros((N + 1, m), dtype = an.dtype)
    for row in range(1, m + 1):
        Bkj[row, :row] = -(an[:row])[::-1]
    for row in range(m + 1, N + 1):
        Bkj[row, :] = -(an[row - m:row])[::-1]
    return np.hstack((Akj, Bkj)), an


def _pade_poly(an, m, n):
    """Pade ``p/q`` of a Taylor vector, from :func:`_pade_system`.

    ``m`` is the denominator order and ``n`` the numerator order (SciPy's
    convention).  The system is built here because ``scipy.interpolate.pade``
    is deprecated (removed in SciPy 1.20).  No fallback: a singular system
    raises, and the caller decides what it means.
    """
    C, an = _pade_system(an, m, n)
    pq = linalg.solve(C, an)
    p = pq[:n + 1]
    q = np.r_[1.0, pq[n + 1:]]
    return np.poly1d(p[::-1]), np.poly1d(q[::-1])


# get the initial condition Kn_0 from Omega_n
def get_Kn_initial(Omega_n: NDArray[np.complex128]) -> NDArray[np.complex128]:
    N = Omega_n.shape[0]
    dim = Omega_n.shape[1]
    # Kn_initial = np.zeros((N-1, dim, dim), dtype=np.complex128)
    Kn_initial = np.zeros((N-1, dim, dim), dtype = Omega_n.dtype)
    for i in range(N-1):
        Kn_initial[i] = Omega_n[i+1] - Omega_n[i] @ Omega_n[0]
    return Kn_initial


# get the tilde Omega_n recursively from Omega_n
def tilde_Omega_from_Omega_recursive(Omega_n):
    tilde_Omega_n = np.zeros_like(Omega_n, dtype = Omega_n.dtype)
    tilde_Omega_n[0] = Omega_n[0]

    for m in range(1, Omega_n.shape[0]):
        tilde_Omega_n[m] = Omega_n[m+1-1]
        for k in range(1, m+1):
            tilde_Omega_n[m] -= np.dot(tilde_Omega_n[m-k], Omega_n[k-1])
    return tilde_Omega_n


# get the derivative of Kn recursively
def deriv_Kn_recursive(Omega_n, tilde_Omega_n, Kn_0, n, m):
    d = Omega_n.shape[1]
    # Kn_poly = np.zeros((m+1, d, d), dtype=np.complex128)
    Kn_poly = np.zeros((m+1, d, d), dtype = Omega_n.dtype)
    for i in range(m+1):
        if i == 0:
            Kn_poly[i] = Kn_0[n-1]
        else:
            Kn_poly[i] = Omega_n[n+i+1-1]
            for j in range(i+1):
                Kn_poly[i] -= np.dot(tilde_Omega_n[i-j], Omega_n[n+j-1])

    # Scale the polynomial by the factorial
    for i in range(m):
        Kn_poly[i] /= math.factorial(i)
    return Kn_poly




# elementwise Pade approximation of the Kn(t) matrix
def pade_approx_Knt(
    t_rescaled: NDArray[np.float64],
    Kn_poly: NDArray[np.complex128],
    pade_order: Union[int, Tuple[int, int]],
    backend: str = 'scipy',
) -> NDArray[np.complex128]:
    # parse the pade_order
    m = pade_order
    if isinstance(m, int):
        # m1 = m2 = None
        if m % 2 == 0:
            # m2 = m1 + 2
            m1 = m // 2 - 1
            m2 = m1 + 2
        else:
            # m2 = m1 + 1
            m1 = m // 2
            m2 = m1 + 1
    elif isinstance(m, tuple):
        m1, m2 = m
        m = m1 + m2
    else:
        raise ValueError("m should be an integer or a tuple of integers")

    # allocate the result array
    Knt = np.zeros((t_rescaled.shape[0], Kn_poly.shape[1], Kn_poly.shape[2]), dtype = np.complex128)

    # parallel evaluation of the Pade approximant
    cmax = float(np.max(np.abs(Kn_poly)))
    if cmax == 0.0:
        cmax = 1.0
    zeroed = []

    def pade_approx(c, t, m1, m2, ind):
        c = np.asarray(c)
        zeros = np.zeros_like(t, dtype = np.complex128)
        if np.allclose(c, 0, rtol = 1e-12, atol = 1e-12):
            return zeros

        if backend == 'scipy':
            C, an = _pade_system(c, m2, m1)
            rcond = 1.0 / np.linalg.cond(C)
            if rcond < RCOND_MIN:
                rel = float(np.max(np.abs(c)) / cmax)
                if rel < REL_TINY:
                    zeroed.append((ind, rcond, rel))
                    return zeros
                raise np.linalg.LinAlgError(
                    f"Pade system singular (rcond {rcond:.1e}) for element {ind} "
                    f"at (m, n) = ({m1}, {m2}); |c|/max = {rel:.1e} is not "
                    f"negligible, so this pair is inadmissible for this "
                    f"configuration -- rescan it")
            pq = linalg.solve(C, an)
            p = np.poly1d(pq[:m1 + 1][::-1])
            q = np.poly1d(np.r_[1.0, pq[m1 + 1:]][::-1])
            return p(t) / q(t)
        elif backend == 'mpmath':
            mp.dps = 50
            p, q = mp.pade(c.tolist(), m1, m2)
            # convert p and q to numpy polynomials
            pc = np.array([np.complex128(x) for x in p])
            qc = np.array([np.complex128(x) for x in q])
            p, q = [np.poly1d(x) for x in (pc, qc)]
            return np.array([np.complex128(v)  for v in p(t) / q(t)])
        else:
            raise ValueError(f"Unknown backend: {backend}.\
                             Supported backends are 'scipy' and 'mpmath'.")

    def work_func(i, j):
        ind = (i, j)
        Kt = pade_approx(Kn_poly[:, i, j], t_rescaled, m1, m2, ind)
        return ind, Kt

    dim = Kn_poly.shape[1]
    res_generator = Parallel(n_jobs = -1, return_as = 'generator_unordered', prefer = 'threads')(
        delayed(work_func)(i, j) for i in range(dim) for j in range(dim)
    )

    # collect the generated results
    for ind, Kt in res_generator:
        i, j = ind
        Knt[:, i, j] = Kt

    if zeroed:
        print("pade: zeroed " + ", ".join(
            f"({i},{j}) rcond {rc:.0e} |c|/max {rel:.0e}"
            for (i, j), rc, rel in zeroed), flush = True)
    print(f"{Knt.shape = }")


    return Knt


# scalar Pade approximant of the n-th memory kernel
# (the ``d = 1`` counterpart of ``pade_approx_Knt``; keeps the legacy scalar
# convention for the approximant order)
def pade_approx_Knt_func(
    Omega_n: NDArray[np.complex128],
    auxOmega_n: NDArray[np.complex128],
    n: int,
    m: Union[int, Tuple[int, int]],
    return_pq: bool = False,
    backend: str = 'scipy',
):
    """Use Pade approximation to compute the n-th order memory kernel.
        - n: order of the memory kernel
        - m: maximum derivatives of Kn(t) to use in the approximation
    If m is provided as an integer, the Pade approximant will be of order
    (m - m//2-1,  m//2+1).  If m is provided as a tuple, the Pade approximant
    will be of order (m[0], m[1]).

    The moment Taylor coefficients come from ``deriv_Kn_recursive`` at ``d = 1``.
    """
    # First assert that auxOmega_0 == Omega_1
    if auxOmega_n[0] != Omega_n[0]:
        raise ValueError("auxOmega_n[0] should be equal to Omega_n[1]")

    if isinstance(m, int):
        m1 = m2 = None
    elif isinstance(m, tuple):
        m1, m2 = m
        m = m1 + m2
    else:
        raise ValueError("m should be an integer or a tuple of integers")

    # assert that the length of Omega_n and auxOmega_n
    # suffice to compute Knt with order m and n
    if len(Omega_n) < m + n + 1:
        raise ValueError("Omega_n should have at least m + n + 1 elements")

    # The Taylor coefficients of Kn(t), evaluated at d = 1
    Omega_mat = np.asarray(Omega_n).reshape(-1, 1, 1)
    auxOmega_mat = np.asarray(auxOmega_n).reshape(-1, 1, 1)
    Kn_0 = get_Kn_initial(Omega_mat)
    Kn_poly = deriv_Kn_recursive(Omega_mat, auxOmega_mat, Kn_0, n, m)[:, 0, 0]

    if backend == 'scipy':
        # compute the Pade approximant (same system as scipy.interpolate.pade)
        if m2 is None:
            m2s = m // 2 + 1
            m1s = len(Kn_poly) - 1 - m2s
            p, q = _pade_poly(Kn_poly, m2s, m1s)
        else:
            p, q = _pade_poly(Kn_poly, m2, m1)

        if return_pq:
            return lambda t: p(t) / q(t), p, q
        else:
            return lambda t: p(t) / q(t)
    elif backend == 'mpmath':
        if m2 is None:
            p, q = mp.pade(Kn_poly, m//2+1)
        else:
            p, q = mp.pade(Kn_poly, m1, m2)

        if return_pq:
            return lambda t: np.array([mp.polyval(p[::-1], tt) / mp.polyval(q[::-1], tt) for tt in t], dtype = np.complex128), p, q
        else:
            return lambda t: np.array([mp.polyval(p[::-1], tt) / mp.polyval(q[::-1], tt) for tt in t], dtype = np.complex128)

    else:
        raise ValueError("backend should be either 'scipy' or 'mpmath'")

# continued fraction approximation of the K1(t)
