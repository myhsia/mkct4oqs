# %%
"""Thermally dressed (Hilbert-Schmidt orthonormal) operator hierarchy.

The dressed hierarchy is the stable realization of the Cayley program for the
quantum harmonic bath: its generator is anti-Hermitian by construction, the
Cayley iteration preserves the coefficient norm, and the shifted solves are
well posed.  See :mod:`moment.dressed.dressed` for the construction and the
conventions; the validation lives in ``check_cayley.py --dressed``.
"""
from moment.dressed.dressed import (
    spin_map,
    build_dressed,
    cayley_moments,
    propagate,
    exact_dynamics,
    discrete_dephasing,
)


__all__ = [
    "spin_map",
    "build_dressed",
    "cayley_moments",
    "propagate",
    "exact_dynamics",
    "discrete_dephasing",
]

# %%
