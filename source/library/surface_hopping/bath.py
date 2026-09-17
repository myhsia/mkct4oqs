"""Bath construction for surface hopping.

Conventions (matching ``context/mkct4sys-bath.tex``)
----------------------------------------------------
The bath is a set of dimensionless harmonic modes

    H_bath = sum_j (w_j / 2) (p_j^2 + q_j^2),        q = sum_j c_j q_j

with the spectral density

    J(w) = (pi / 2) sum_j c_j^2 delta(w - w_j).

Here we use the Ohmic form of the project (``moments.py``):

    J(w) = pi * lambd / wC * w * exp(-w / wC).

The modes are obtained by Gauss-Legendre quadrature so that

    sum_j c_j^2 f(w_j) = (2 / pi) * int_0^inf J(w) f(w) dw.

The anharmonic branch replaces the harmonic potential of each mode by the
quartic truncation of a Morse potential,

    H_bath^II = sum_j [ (w_j / 2)(p_j^2 + q_j^2) + (a^2 w_j / 4) q_j^4 ],

with ``a = a' * sqrt(7/6)`` (``a' = 0.2`` in the article).
"""

import numpy as np


# ---------------------------------------------------------------------------
# Spectral density
# ---------------------------------------------------------------------------
def ohmic_J(w, lambd, wC):
    """Ohmic spectral density ``J(w) = pi*lambd/wC * w * exp(-w/wC)``."""
    w = np.asarray(w, dtype = float)
    return np.pi * lambd / wC * w * np.exp(-w / wC)


# ---------------------------------------------------------------------------
# Mode discretization
# ---------------------------------------------------------------------------
def discretize(J, N, wmax):
    """Gauss-Legendre discretization of a spectral density.

    Parameters
    ----------
    J : callable
        Spectral density ``J(w)``.
    N : int
        Number of bath modes.
    wmax : float
        Upper cutoff of the quadrature grid.

    Returns
    -------
    omega : (N,) ndarray
        Mode frequencies.
    c : (N,) ndarray
        Mode couplings, such that ``(pi/2) sum_j c_j^2 delta(w - w_j) ~ J(w)``
        i.e. ``sum_j c_j^2 f(w_j) ~ (2/pi) int J(w) f(w) dw``.
    """
    x, wq = np.polynomial.legendre.leggauss(N)
    omega = 0.5 * wmax * (x + 1.0)
    wq = 0.5 * wmax * wq
    c = np.sqrt(np.maximum((2.0 / np.pi) * J(omega) * wq, 0.0))
    return omega, c


# ---------------------------------------------------------------------------
# Initial sampling
# ---------------------------------------------------------------------------
def ohmic_modes(lambd, wC, N = 100, wmax_factor = 8.0):
    """Discretized Ohmic modes for ``J(w)=pi*lambd/wC * w * exp(-w/wC)``."""
    return discretize(lambda w: ohmic_J(w, lambd, wC), N, wmax_factor * wC)


def thermal_variances(omega, beta, quantum = True):
    """``sigma_q^2 = sigma_p^2`` of each mode in the harmonic equilibrium.

    quantum   : sigma^2 = (1/2) coth(beta*w/2)
    classical : sigma^2 = 1 / (beta*w)
    """
    omega = np.asarray(omega, dtype = float)
    if quantum:
        return 0.5 / np.tanh(beta * omega / 2.0)
    return 1.0 / (beta * omega)


def sample_bath(omega, beta, quantum = True, n_traj = 1, rng = None):
    """Sample ``(q, p)`` of shape ``(n_traj, N)`` from the bath equilibrium."""
    if rng is None:
        rng = np.random.default_rng()
    sig = np.sqrt(thermal_variances(omega, beta, quantum = quantum))
    q = rng.normal(size = (n_traj, len(omega))) * sig
    p = rng.normal(size = (n_traj, len(omega))) * sig
    return q, p


# ---------------------------------------------------------------------------
# Reference (continuum) bath quantities
# ---------------------------------------------------------------------------
def eta0(J, beta, quantum = True, wmax = np.inf):
    """Reference ``<q^2> = eta_0``.

    quantum   : (1/pi) int J(w) / tanh(beta w / 2) dw
    classical : (2 / (pi beta)) int J(w) / w dw
    """
    import mpmath as mp
    wmax = mp.inf if np.isinf(wmax) else mp.mpf(wmax)

    def integrand(w):
        jw = J(float(w))
        if quantum:
            return 1.0 / mp.pi * mp.mpf(jw) / mp.tanh(beta * w / 2.0)
        return 2.0 / (mp.pi * beta) * mp.mpf(jw) / w

    return float(mp.quad(integrand, [0, wmax]))


def reorganization_energy(omega, c):
    """``E_r = sum_j c_j^2 / (2 w_j)``."""
    return float(np.sum(c**2 / (2.0 * omega)))


def quartic_coefficient(a_prime = 0.2):
    """Physical quartic coefficient ``a = a' * sqrt(7/6)``."""
    return a_prime * np.sqrt(7.0 / 6.0)
