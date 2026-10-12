"""Convolution engines for the unified MKCT solver.

``MKCT_solver`` shares the moment algebra (initial moments, the auxiliary-moment
recursion, the Taylor coefficients of ``K_n(t)``) and delegates the memory-kernel
convolution to one of two engines:

- ``GQMEConvolution``   : the matrix GQME engine (``MoriGQMESolver``), used for
  the ``(N, d, d)`` matrix moments.
- ``ScalarConvolution`` : the legacy scalar engine (``autocorr_convolution`` and
  the symbolic ``get_K1s``), used for the ``(N,)`` scalar moments.

``MKCT_solver.init`` selects the engine from the moment rank; passing an engine
explicitly overrides that choice.
"""
# %%
import numpy as np

from mkct_pade_matrix.core import (
    deriv_Kn_recursive,
    pade_approx_Knt,
    pade_approx_Knt_func,
)
from mkct_pade_matrix.matrix_gqme import MoriGQMESolver
from mkct_pade_matrix.scalar_gqme import autocorr_convolution, get_K1s


class GQMEConvolution:
    """Matrix GQME engine: a Pade-sampled kernel fed to ``MoriGQMESolver``."""

    default_conv_domain = 'frequency'

    def solve(self, solver, tf, dt, kernel_order, pade_order, conv_domain,
              pade_backend, sc_correction, tfout, rtol, **kwargs):
        conv_domain = conv_domain or self.default_conv_domain

        # only support kernel_order = 1 for now
        if kernel_order != 1:
            raise NotImplementedError(
                "Currently, only kernel_order = 1 is supported for the GQME "
                "convolution engine."
            )

        # assert the pade order is valid
        M = sum(pade_order) if isinstance(pade_order, tuple) else pade_order
        if M > solver.max_pade_order(kernel_order):
            raise ValueError(
                f"The pade order {pade_order} is too high for the kernel order "
                f"{kernel_order}. Maximum allowed pade order is "
                f"{solver.max_pade_order(kernel_order)}."
            )

        # obtain the derivatives of Kn(t) (shared moment algebra)
        Kn_poly = deriv_Kn_recursive(
            solver.Omega_n,
            solver.tilde_Omega_n,
            solver.Kn_0,
            kernel_order,
            M,
        )

        # use the derivatives to do Pade approximation to Kn(t)
        t = np.arange(0, tf + dt, dt)
        t_rescaled = t / solver.rescale
        Knt = pade_approx_Knt(
            t_rescaled,
            Kn_poly,
            pade_order,
            backend = pade_backend,
        )

        # solve for the correlation function
        gqme_solver = MoriGQMESolver.init(
            Omega = solver.Omega_n[0].astype(np.complex128),
            t = t,
            Kt = Knt,
            rescale = solver.rescale,
        )
        _t, Ct = gqme_solver.solve(
            sc_correction = sc_correction,
            print_time = False,
            conv_domain = conv_domain,
            tf = tfout,
            rtol = rtol,
        )
        solver.K1t = Knt
        solver.t = t

        return _t, Ct


class ScalarConvolution:
    """Legacy scalar engine: a scalar Pade kernel fed to ``autocorr_convolution``."""

    default_conv_domain = 'time'

    def solve(self, solver, tf, dt, kernel_order, pade_order, conv_domain,
              pade_backend, tfout = None, redundent_ratio = 0.0,
              post_ifft_smooth = 10, **kwargs):
        conv_domain = conv_domain or self.default_conv_domain

        Omega_n, auxOmega_n, Kn_0 = solver.Omega_n, solver.tilde_Omega_n, solver.Kn_0
        m = sum(pade_order) if isinstance(pade_order, tuple) else pade_order
        assert m <= solver.max_deriv_order, (
            f"With {solver.max_deriv_order} aux moments, the maximum Pade "
            f"order is {solver.max_deriv_order}."
        )

        if kernel_order == 1:
            K1_func = pade_approx_Knt_func(
                Omega_n = Omega_n,
                auxOmega_n = auxOmega_n,
                n = 1,
                m = pade_order,
                backend = pade_backend,
            )
        else:
            Km_func, p, q = pade_approx_Knt_func(
                Omega_n = Omega_n,
                auxOmega_n = auxOmega_n,
                n = kernel_order,
                m = pade_order,
                return_pq = True,
                backend = pade_backend,
            )
            t = np.arange(0, tf * (1 + redundent_ratio) + dt, dt)
            mask = t <= tf
            t_rescaled = t / solver.rescale
            dt_rescaled = dt / solver.rescale
            Km_t = Km_func(t_rescaled)
            w = np.fft.fftshift(np.fft.fftfreq(t_rescaled.size, d = dt_rescaled)) * 2 * np.pi
            s = 1.j * w
            Km_s = np.fft.fftshift(np.fft.fft(Km_t)) * dt_rescaled
            Km_s_func = lambda ss: np.interp(ss.imag, s.imag, Km_s)

            Omega_n_in = Omega_n[:kernel_order]
            Kn_0_in = Kn_0[:kernel_order - 1]
            K1_s = get_K1s(Omega_n = Omega_n_in, Kn_0 = Kn_0_in,
                           Kn_plus1 = Km_s_func)(s)
            K1_t = np.fft.ifft(np.fft.ifftshift(K1_s)) / dt_rescaled
            K1_func = lambda t: np.interp(t, t_rescaled[mask], K1_t[mask])

        t_mem, C1 = autocorr_convolution(
            Omega_1 = Omega_n[0],
            K1_func = K1_func,
            tf = tf / solver.rescale,
            dt = dt / solver.rescale,
            domain = conv_domain,
        )

        t = t_mem * solver.rescale
        solver.t = t
        solver.K1t = K1_func(t_mem)
        # ``tfout`` truncates the output: the scalar engine runs the
        # convolution to ``tf`` and outputs ``[0, tfout]`` (mirroring the GQME
        # engine, whose time-domain march stops at ``tfout``).
        if tfout is not None:
            mask = t <= tfout + 0.5 * dt
            t, C1 = t[mask], C1[mask]
        return t, C1

# %%
