"""Bath construction for the tDMRG reference.

The mode discretization and the spectral density are exactly those of the
surface-hopping reference (:mod:`surface_hopping.bath`), so the DMRG
reference sees the same bath as FSSH and HEOM:

    J(w) = pi * lambd / wC * w * exp(-w / wC),
    H_bath = sum_j (w_j / 2)(p_j^2 + q_j^2) + (a^2 w_j / 4) q_j^4,
    q_j = (b_j + b_j^dagger) / sqrt(2),     q = sum_j c_j q_j.

The thermal weights ``p_n`` of each mode are the *harmonic* Gibbs weights
``p_n ~ exp(-beta w n)``; the quartic term enters the dynamics only (matching
the surface-hopping reference, which samples the harmonic bath and adds the
quartic force in the propagation).
"""
import numpy as np

from surface_hopping.bath import ohmic_modes  # noqa: F401  (re-exported)


def thermal_weights(w, beta, nmax):
    """Harmonic Gibbs weights ``p_n propto exp(-beta w n)``, ``n = 0..nmax``.

    Returns the normalized occupation probabilities (length ``nmax + 1``).
    """
    n = np.arange(nmax + 1)
    p = np.exp(-beta * w * n)
    return p / p.sum()
