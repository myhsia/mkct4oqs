"""Scalar convolution engine for the legacy MKCT scalar solver.

Moved verbatim out of the former ``pade_mkct`` package so that the scalar
solver lives alongside the matrix solver in ``mkct_pade_matrix``.  The moment
algebra (initial kernel moments, the auxiliary-moment recursion, the Taylor
coefficients and the Pade evaluation) is now shared with the matrix core; only
the convolution/GQME engine and the symbolic higher-order kernel remain here.
"""
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import simpson
import sympy as sp

import warnings
from typing import Tuple, Union, Callable, Optional

# Define types
CvalFunc = Callable[[float], complex]

# Convolution related functions
def autocorr_from_K1_freq(
    Omega_1: complex,
    s_vals: NDArray[np.complex128],
    K1_s: NDArray[np.complex128],
    eta: float = 1e-5,
) -> NDArray[np.complex128]:
    """ The laplace transform of the autocorrelation convolution equation is:
        C_{AA}(s) = C_{AA}(0) / (s - Omega_1 - K1(s))
    we will always assume C_{AA}(0) = 1
    """
    return 1.0 / (s_vals - Omega_1 - K1_s + eta)


def autocorr_convolution_freq(
    t: NDArray[np.float64],
    K1t: NDArray[np.complex128],
    Omega_1: complex,
) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
    # The frequency grid
    s_vals = 1.j * 2 * np.pi * np.fft.fftfreq(len(t), d = t[1] - t[0])
    s_vals = np.fft.fftshift(s_vals)

    # Compute the Laplace transform of the kernel via FFT
    K_s = np.fft.fftshift(np.fft.fft(K1t) * (t[1] - t[0]))

    # Solve for the Laplace transform of the autocorrelation function
    C_s = autocorr_from_K1_freq(Omega_1, s_vals, K_s)

    # Inverse FFT to get the autocorrelation function
    C_t = np.fft.ifft(np.fft.ifftshift(C_s)) / (t[1] - t[0])

    return t, C_t


def autocorr_from_K1_time1(
    t: NDArray[np.float64],
    K1t: NDArray[np.complex128],
    Omega_1: complex,
) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
    # Number of time steps
    n_steps = len(t)
    dt = t[1] - t[0]

    # allocate the results
    C_t = np.zeros(n_steps, dtype = np.complex128)
    conv_integral = np.zeros(n_steps, dtype = np.complex128)
    C_t[0] = 1.0

    # use the simpson rule to compute the convolution integral
    for i in range(1, n_steps):
        conv_integral[i] = simpson(C_t[:i] * np.flip(K1t[:i]), x = t[:i])
        C_t[i] = C_t[i-1] + dt * (Omega_1 * C_t[i-1] + conv_integral[i-1])
    return t, C_t


def autocorr_convolution(
    Omega_1: complex,
    K1_func: Union[CvalFunc, Tuple[NDArray[np.float64], NDArray[np.float64]]],
    tf: float,
    dt: float,
    domain: str = 'time',
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """method to calculate the autocorrelation function via memory kernel convolution:
        C_AA(t) = Omega_1 C_{AA}(t) + int_0^t dt' K1(t-t') C_{AA}(t')
    here:
    - Omega_1 is first order moment of the correlation function
    - K1 is the First order memory kernel

    Args:
        Omega_1 (complex): first order moment of the correlation function
        K1_func (Union[CvalFunc, Tuple[NDArray[np.float64], NDArray[np.float64]]]): First order memory kernel
        tf (float): final time
        dt (float): time step
        domain (str, optional): choose to solve the convolution in 'time' or 'frequency' domain. Defaults to 'time'.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: (time, autocorrelation)
    """
    # Step 0: Define the output time grid
    t = np.arange(0, tf+dt, dt)

    # First parse the kernel function
    # two cases:
    # 1. K1 is a function
    # 2. K1 is given as samples (t_mem, K1(t_mem))
    if callable(K1_func):
        t_mem = np.copy(t)
        K1_mem = K1_func(t)
    else:
        try:
            t_mem, K1_mem = K1_func
        except:
            raise ValueError("K1_func should be a function or a tuple of (t_mem, K1_mem)")

    # If the user wishes to solve in the frequency domain
    if domain == 'frequency':
        return autocorr_convolution_freq(t, K1_mem, Omega_1)
    elif domain == 'time':
        # Does the memory time grid match the output grid?
        if t.size == t_mem.size:
            # The grid sizes match
            if np.allclose(t, t_mem):
                # The grids are the same
                # return autocorr_from_K1_time1(t, K1_mem, Omega_1)
                return autocorr_from_K1_time1(t, K1_mem, Omega_1)

        # reach here, means the grids do not match
        # There are better ways to use a shorter memory kernel
        # but for now, we will just interpolate the memory kernel
        warnings.warn(
            """ The memory kernel grid does not match the output grid. """
            """ Interpolating the memory kernel to match the output grid. """
            """ This may lead to inaccuracies. """
        )


        K1_interp = np.interp(t, t_mem, K1_mem)
        return autocorr_from_K1_time1(t, K1_interp, Omega_1)
    else:
        raise ValueError("domain should be either 'time' or 'frequency'")


def get_K1s(
    Omega_n: NDArray[np.complex128],
    Kn_0: NDArray[np.complex128],
    Kn_plus1: Optional[CvalFunc] = None
) -> CvalFunc:
    # use sympy to create the expression
    s = sp.symbols('s')

    n_plus1 = len(Omega_n)
    n = len(Kn_0)

    if n_plus1 != n + 1:
        # if not matching, we need to truncate Omega_n or Kn_0
        if n_plus1 > n + 1:
            Omega_n = Omega_n[:n+1]
        else:
            Kn_0 = Kn_0[:n_plus1-1]
            n = n_plus1 - 1
    m = n + 1

    # The numerator
    num = 0
    for i in range(1, m):
        num += Kn_0[i-1] * s**(m-1-i)

    # The denominator
    den = s**(m-1)
    for i in range(1, m):
        den += Omega_n[i-1] * s**(m-1-i)

    # The final K1(s)
    K1_s = num / den

    # use lambdify to create the function

    if Kn_plus1 is None:
        return sp.lambdify(s, K1_s, 'numpy')
    elif callable(Kn_plus1):
        num_func = sp.lambdify(s, num, 'numpy')
        den_func = sp.lambdify(s, den, 'numpy')
        return lambda s: (Kn_plus1(s) + num_func(s)) / den_func(s)
    else:
        raise ValueError("Kn_plus1 should be a function or None")
