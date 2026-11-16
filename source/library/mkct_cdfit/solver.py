# %%
"""The CDF kernel: one shared-denominator fraction, and its convolution engine.

Two things live here, and only one of them is production code.

``CDFConvolution`` is the engine the solver uses.  It builds the rational family
of :mod:`mkct_cdfit.fraction` from the stored moments, samples it on the
convolution's own time axis, and hands the result to
``mkct_pade.matrix_gqme.MoriGQMESolver`` unchanged -- ``MKCT_solver`` only
delegates, so the matrix GQME march, its transfer tensors and its time-domain
truncation are the same object the Pade path runs.  Only ``conv_domain = 'time'``
is accepted: the frequency route is unusable for matrix moments (measured at
about ``1e11 %`` where the time route gives ``0.66 %``).

The prototype ``_cf_coeffs`` / ``K1_cf`` at the bottom is the Thron-type
expansion of the kernel's Taylor series that the development started from.  It
is **not** the article's fraction -- ``diagnose.py`` keeps it as the object the
recorded rejection was measured against -- so it stays where it is and nothing
else calls it.
"""
# %%
import numpy as np

from mkct_cdfit.fraction import fraction_from_moments
from mkct_pade.matrix_gqme import MoriGQMESolver


class CDFConvolution:
    """Matrix convolution engine fed by the common-denominator fraction.

    ``solve`` mirrors ``GQMEConvolution``: the kernel is sampled on the array the
    convolution itself defines (one grid per pair of axes), and the march is
    ``MoriGQMESolver`` with ``conv_domain = 'time'``.

    ``fraction`` is built on first use when it is not supplied; ``degree``
    overrides the terminator's choice (diagnostics only).  After a solve the
    fraction, its ``state`` (degree, pole set, fit residual, growth verdict) and
    the sampled kernel are left on the instance and on the solver, so a caller
    can report the convergence witnesses without solving again.
    """

    default_conv_domain = 'time'

    def __init__(self, fraction = None, degree = None):
        self.fraction = fraction
        self.degree = degree

    def kernel(self, solver, tau_ref: float):
        """The fraction for this solver, built once from its stored moments."""
        if self.fraction is None:
            self.fraction = fraction_from_moments(
                solver.Omega_n, rescale = solver.rescale,
                tau_ref = tau_ref, degree = self.degree)
        return self.fraction

    def solve(self, solver, tf, dt, kernel_order, pade_order, conv_domain,
              pade_backend, sc_correction, tfout, rtol, **kwargs):
        conv_domain = conv_domain or self.default_conv_domain
        if conv_domain != 'time':
            raise ValueError(
                "the CF engine marches in the time domain only; the frequency "
                "route is unusable for matrix moments")
        if kernel_order != 1:
            raise NotImplementedError(
                "the CF fraction reconstructs K_1(t) only, so kernel_order "
                "must be 1")

        # The march needs the kernel exactly over its own window, no further:
        # a rational fit is valid on the interval it was fitted to, and
        # ``estimate_memory_length`` reads the sampled array, so a longer arm
        # would hand the transfer tensors a kernel that has left its window.
        end = tf if tfout is None else tfout
        fraction = self.kernel(solver, end / solver.rescale)
        t = np.arange(0, end + dt, dt)
        kernel = fraction(t / solver.rescale)

        gqme_solver = MoriGQMESolver.init(
            Omega = solver.Omega_n[0].astype(np.complex128),
            t = t,
            Kt = kernel,
            rescale = solver.rescale,
        )
        _t, corr = gqme_solver.solve(
            sc_correction = sc_correction,
            print_time = False,
            conv_domain = conv_domain,
            tf = end,
            rtol = rtol,
        )
        solver.K1t = kernel
        solver.t = t
        return _t, corr


# %% ------------------------------------------------ prototype (diagnostics only)
def _inv_series(c, n):
    c = np.asarray(c, complex)
    d = np.zeros(n, complex)
    d[0] = 1 / c[0]
    for k in range(1, n):
        d[k] = -np.dot(c[1:k+1], d[k-1::-1]) / c[0]
    return d


def _cf_coeffs(Omega, levels = None):
    O   = np.asarray(Omega, complex)
    inv = _inv_series(O, len(O))
    u   = -O[0] * inv; u[0] += 1
    q   = u[1:]; q[0] -= O[1]
    mu  = q[1:] # K1(s) = mu[0]/s + mu[1]/s^2 + ...

    L = len(mu)//2 if levels is None else min(levels, len(mu)//2)
    D, a = [], []
    for _ in range(L):
        D.append(mu[0])
        a.append(mu[1] / mu[0])
        inv = _inv_series(mu, len(mu))
        u   = -mu[0] * inv; u[0] += 1
        mu  = u[2:] # moment coefficients of the next level's tail function
    return np.array(D), np.array(a)


def K1_cf(w, Omega, levels = None, eta = 5e-3):
    """The prototype's frequency-domain fraction (kept for ``diagnose.py``)."""
    D, a = _cf_coeffs(Omega, levels)
    s = eta + 1j * np.asarray(w, complex)
    F = D[-1] / (s - a[-1])
    for dn, an in zip(D[-2::-1], a[-2::-1]):
        F = dn / (s - an - F)
    return F

# %%
