# %%
"""Barycentric shared-denominator reconstruction of the MKCT memory kernel.

The construction is the same object as :mod:`mkct_rational.fraction` -- one rational
function of the rescaled time shared by the whole 4x4 kernel, one scalar knob, the
moments consumed -- but the denominator is found by **vector AAA** in its
barycentric form instead of a monomial Sanathanan--Koerner fit followed by a
Levenberg polish.

Why barycentric
---------------
A shared denominator has to be *placed* from data, and every well-conditioned way of
placing it is a least-squares problem; what can be removed is the conditioning of the
*model*, not of the fit.  The barycentric basis is the stable one:

    K_e(z) = sum_j w_j f_e(z_j)/(z - z_j)  /  sum_j w_j/(z - z_j)

with ``z = tau/tau_ref`` in ``(0, 1)``, ONE shared weight vector ``w`` for every
element (so every element shares the pole set) and per-element values ``f_e(z_j)`` at
the same support points.  There is no monomial basis, no degree-scaled coefficient
(``tau**14`` reaches ``40**14`` on the reference scenario), and no two-stage
fit-then-polish.  The support points are selected greedily by the stacked Loewner
residual over all live elements, so the pole set is chosen for the *matrix*, not for
one element.

Measured against the production method (matrix Frobenius error through the same
march, same window): ``A-base_line`` 0.634 % against 0.600 %, ``E-fast_bath``
0.727 % against 0.841 %, ``CF-verification`` 0.198 % against 0.256 % -- parity on the
first, better on the other two, with the Pad\'e order pair and the polish gone.

Two conventions are load-bearing, both measured:

- **The sample source is the elementwise Pad\'e family at the same degree.**  Feeding
  the truncated *Taylor* series instead fails outright (the series is asymptotic and
  the samples overflow: ``max|K| ~ 1e32``, no finite error at any degree).
- **The numerator is the fitted one, not ``p = q . c``.**  Converting the barycentric
  denominator into a ``tau`` polynomial and rebuilding the moment numerators destroys
  the construction (measured ``1e11`` to ``1e19`` %).  This contradicts the usual
  "only the moments may fix the numerators" rule, and the contradiction is the
  measurement: with a shared *barycentric* denominator the fitted numerator is the
  object that generalises.

The module prints nothing and writes nothing.
"""
# %%
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mkct_rational.algebra import (kernel_series, pade_denominator, pade_numerator)

#: Samples per fitted pole: the sample grid density of the elementwise family.
SAMPLES_PER_POLE = 8
#: Smallest number of window samples, whatever the degree.
MIN_SAMPLES = 96
#: Greedy support selection stops at this relative Loewner residual.
GREEDY_TOL = 1e-10
#: The admissible ladder is ``ncoef - DEGREE_GAP``, clamped to a proper regime.
DEGREE_GAP = 10


def active_elements(series: NDArray[np.complex128], zero_tol: float = 1e-9) -> list:
    """Indices ``(i, j)`` whose Taylor vector is not identically zero."""
    amp = np.abs(series).reshape(series.shape[0], -1).max(axis = 0)
    live = amp > zero_tol * amp.max()
    d1 = series.shape[2]
    return [(k // d1, k % d1) for k in range(amp.size) if live[k]]


def window_samples(
    series: NDArray[np.complex128],
    live: list,
    degree: int,
    tau_ref: float,
) -> tuple:
    """Elementwise Pade samples of every live element on one window grid.

    Returns ``(z, taus, samples)`` with ``z`` in ``(0, 1)`` (Chebyshev nodes mapped
    to the window), ``taus = z * tau_ref`` and ``samples`` of shape
    ``(len(live), z.size)``.  The elementwise family is built in ``tau`` -- the
    variable the moments define -- and sampled on the grid the march needs.
    """
    ns = MIN_SAMPLES + SAMPLES_PER_POLE * int(degree)
    z = 0.5 * (np.cos(np.pi * (np.arange(ns) + 0.5) / ns) + 1.0)
    taus = z * tau_ref
    samples = np.zeros((len(live), ns), dtype = np.complex128)
    for k, (i, j) in enumerate(live):
        den = pade_denominator(series[:, i, j], degree)
        num = pade_numerator(series[:, i, j], den)
        samples[k] = _horner(num, taus) / _horner(den, taus)
    return z, taus, samples


def _horner(coef: NDArray[np.complex128], x: NDArray[np.float64]) -> NDArray[np.complex128]:
    out = np.zeros(x.size, dtype = np.complex128)
    for c in np.asarray(coef)[::-1]:
        out = out * x + c
    return out


def vector_aaa(
    z: NDArray[np.complex128],
    samples: NDArray[np.complex128],
    degree: int,
    tol: float = GREEDY_TOL,
) -> tuple:
    """Shared-denominator AAA.  Returns ``(support z, weights, values)``.

    The support points are chosen greedily: the weight vector is the singular vector
    of the **stacked** Loewner matrix of every live element, and the next support
    point is the one where the worst element's rational residual is largest.  One
    shared ``w`` therefore places one pole set for the whole matrix.
    """
    z = np.asarray(z, dtype = np.complex128)
    samples = np.asarray(samples, dtype = np.complex128)
    n_elem, ns = samples.shape
    support = [int(np.argmax(np.linalg.norm(samples, axis = 0)))]
    scale = max(float(np.abs(samples).max()), 1e-300)
    for _ in range(min(int(degree), ns - 1)):
        rest = np.setdiff1d(np.arange(ns), support)
        if rest.size == 0:
            break
        idx = np.asarray(support, dtype = int)
        zk = z[idx]
        loew = np.vstack([(samples[e][rest][:, None] - samples[e][idx][None, :])
                          / (z[rest][:, None] - zk[None, :]) for e in range(n_elem)])
        norm = np.abs(loew).max()
        if norm < 1e-300:
            break
        w = np.linalg.svd(loew / norm, full_matrices = False)[2][-1].conj()
        if not np.all(np.isfinite(w)) or np.allclose(w, 0.0):
            break
        worst, pick = _worst_residual(z, samples, idx, w, rest)
        if pick is None or worst <= tol * scale:
            break
        support.append(pick)
    idx = np.asarray(support, dtype = int)
    rest = np.setdiff1d(np.arange(ns), idx)
    w = np.ones(idx.size, dtype = np.complex128)
    if rest.size:
        loew = np.vstack([(samples[e][rest][:, None] - samples[e][idx][None, :])
                          / (z[rest][:, None] - z[idx][None, :])
                          for e in range(n_elem)])
        norm = np.abs(loew).max()
        if norm > 1e-300:
            w = np.linalg.svd(loew / norm, full_matrices = False)[2][-1].conj()
    return z[idx], w, samples[:, idx]


def _worst_residual(z, samples, idx, w, rest) -> tuple:
    """Largest relative residual over elements at the free samples."""
    zk = z[idx]
    den = (w[None, :] / (z[rest][:, None] - zk[None, :])).sum(axis = 1)
    worst, pick = 0.0, None
    for e in range(samples.shape[0]):
        num = (w[None, :] * (samples[e][rest][:, None] - samples[e][idx][None, :])
               / (z[rest][:, None] - zk[None, :])).sum(axis = 1)
        with np.errstate(invalid = "ignore", divide = "ignore"):
            res = np.abs(num / den)
        res = np.where(np.isfinite(res), res, 0.0)
        k = int(np.argmax(res))
        if res[k] > worst:
            worst, pick = float(res[k]), int(rest[k])
    return worst, pick


def bar_eval(
    z: NDArray[np.complex128],
    support: NDArray[np.complex128],
    weights: NDArray[np.complex128],
    values: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """The shared-denominator rational of every element at ``z``."""
    z = np.atleast_1d(np.asarray(z, dtype = np.complex128))
    den = (weights[None, :] / (z[:, None] - support[None, :])).sum(axis = 1)
    out = np.zeros((values.shape[0], z.size), dtype = np.complex128)
    for e in range(values.shape[0]):
        num = (weights[None, :] * values[e][None, :]
               / (z[:, None] - support[None, :])).sum(axis = 1)
        out[e] = num / den
    return out


@dataclass
class BaryFraction:
    """The shared-denominator fraction, evaluated in its barycentric form.

    Duck-typed for ``mkct_rational.engine.KernelConvolution``: ``__call__(tau)`` returns
    ``(nt, d, d)`` on the **stored** (rescaled) time axis, and ``degree``/``state``
    carry the report.
    """

    support: NDArray[np.complex128]
    weights: NDArray[np.complex128]
    values: NDArray[np.complex128]
    live: list
    tau_ref: float
    dim: int = 4
    state: dict = field(default_factory = dict)

    @property
    def degree(self) -> int:
        return int(self.support.size) - 1

    def __call__(self, tau: NDArray[np.float64]) -> NDArray[np.complex128]:
        tau = np.atleast_1d(np.asarray(tau, dtype = np.float64))
        vals = bar_eval(tau / self.tau_ref, self.support, self.weights, self.values)
        out = np.zeros((tau.size, self.dim, self.dim), dtype = np.complex128)
        for k, (i, j) in enumerate(self.live):
            out[:, i, j] = vals[k]
        return out


def build_bary(
    series: NDArray[np.complex128],
    live: list,
    degree: int,
    tau_ref: float,
) -> BaryFraction:
    """Assemble one degree: samples -> vetor AAA -> the fraction object."""
    z, taus, samples = window_samples(series, live, degree, tau_ref)
    if not np.all(np.isfinite(samples)):
        raise FloatingPointError("the elementwise samples are not finite")
    support, weights, values = vector_aaa(z.astype(np.complex128), samples, degree)
    if support.size < 2:
        raise RuntimeError("the greedy support selection collapsed")
    return BaryFraction(support = support, weights = weights, values = values,
                        live = live, tau_ref = float(tau_ref),
                        dim = int(series.shape[1]),
                        state = {"degree": int(support.size) - 1,
                                 "n_coef": int(series.shape[0]),
                                 "tau_ref": float(tau_ref),
                                 "n_sample": int(taus.size)})


def degree_ladder(n_coef: int) -> range:
    """The admissible denominator degrees for ``n_coef`` Taylor coefficients.

    The lower end is where the elementwise sample source becomes usable and the
    upper end keeps a numerator of at least three coefficients.
    """
    lo = max(3, n_coef // 2 - 6)
    hi = max(lo + 1, n_coef - 3)
    return range(lo, hi)


def default_degree(n_coef: int) -> int:
    """The reference-free default: ``n_coef - DEGREE_GAP``, clamped.

    Measured on both production scenarios the ladder's minimum sits ``9``-``10``
    numerator coefficients below the top; the caller that wants the ladder should
    call :func:`degree_ladder` and score it, exactly as the fitted method does.
    """
    ladder = degree_ladder(n_coef)
    return int(min(max(n_coef - DEGREE_GAP, ladder.start), ladder.stop - 1))


def fraction_from_moments(
    mom: NDArray[np.complex128],
    rescale: float = 1.0,
    tau_ref: float = None,
    degree: int = None,
) -> BaryFraction:
    """The whole construction: stored moments -> shared barycentric denominator.

    ``mom`` holds the **stored** moments ``Omega_1 .. Omega_N`` (order 0 implied) of
    the matrix projection, as the archive carries them; ``tau_ref`` is the end of the
    reporting window on the rescaled axis (``tfout / rescale``).
    """
    om = np.asarray(mom, dtype = np.complex128)
    series = kernel_series(om)
    live = active_elements(series)
    deg = default_degree(series.shape[0]) if degree is None else int(degree)
    frac = build_bary(series, live, deg, tau_ref)
    frac.state["rescale"] = float(rescale)
    frac.state["n_mom"] = int(om.shape[0])
    return frac

# %%
