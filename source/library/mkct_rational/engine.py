# %%
"""The convolution engine: a reconstructed kernel handed to the matrix GQME march.

``KernelConvolution`` is the engine the solver uses.  It samples a reconstructed
kernel -- the shared barycentric one of :mod:`mkct_rational.baryfit` -- on the
convolution's own time axis and hands the result to
``mkct_pade.matrix_gqme.MoriGQMESolver`` unchanged, so ``MKCT_solver`` only
delegates and the matrix GQME march, its transfer tensors and its time-domain
truncation are the same object the Pade path runs.  Only ``conv_domain = 'time'``
is accepted: the frequency route is unusable for matrix moments (measured at about
``1e11 %`` where the time route gives ``0.66 %``).

The engine carries no construction of its own: the kernel object is supplied by the
caller (``mkct_rational.baryfit.fraction_from_moments`` in production), and this
module exists to sample it and to run the march.  Nothing here builds a rational
function, which is why the fitted-denominator code that used to live beside it could
be retired without touching this file's contract.

The module prints nothing and writes nothing.
"""
# %%
import numpy as np

from mkct_pade.matrix_gqme import MoriGQMESolver


class KernelConvolution:
    """Matrix convolution engine fed by a reconstructed kernel.

    ``solve`` mirrors ``GQMEConvolution``: the kernel is sampled on the array the
    convolution itself defines (one grid per pair of axes), and the march is
    ``MoriGQMESolver`` with ``conv_domain = 'time'``.

    ``fraction`` is the kernel object -- anything callable on the **stored**
    (rescaled) time axis returning ``(nt, d, d)``; production passes the
    barycentric fraction.  After a solve the kernel and the sampled array are left
    on the instance and on the solver, so a caller can report without solving
    again.
    """

    default_conv_domain = "time"

    def __init__(self, fraction = None):
        if fraction is None:
            raise ValueError(
                "KernelConvolution needs a reconstructed kernel: build it with "
                "mkct_rational.baryfit.fraction_from_moments and pass it in")
        self.fraction = fraction

    def kernel(self, solver, tau_ref: float):
        """The kernel object for this solve (fixed at construction)."""
        return self.fraction

    def solve(self, solver, tf, dt, kernel_order, pade_order, conv_domain,
              pade_backend, sc_correction, tfout, rtol, **kwargs):
        conv_domain = conv_domain or self.default_conv_domain
        if conv_domain != "time":
            raise ValueError(
                "the kernel engine marches in the time domain only; the frequency "
                "route is unusable for matrix moments")
        if kernel_order != 1:
            raise NotImplementedError(
                "the reconstructed kernel is K_1(t) only, so kernel_order must be 1")

        # The march needs the kernel exactly over its own window, no further: a
        # rational fit has no meaning past the interval it was built on, and
        # ``estimate_memory_length`` reads the sampled array, so a longer arm would
        # hand the transfer tensors a kernel that has left its window.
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

# %%
