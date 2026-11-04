# %%
"""Cayley moments and their reconstruction, from a moment sequence.

The package implements the algebraic layer of the Cayley program recorded in
``bibliography/08-cayley/Calculating Cayley Moments.md``:

- :mod:`mkct_cayley.resolvent` -- the ``[M-1/M]`` Pade resolvent of the ordinary
  moments, the shifted inverse moments ``R_k``, the Cayley moments, and the
  Jacobi coefficients of the moment sequence;
- :mod:`mkct_cayley.reconstruct` -- physical-time reconstruction by the Laguerre
  expansion or by the reduced generator;
- :mod:`mkct_cayley.discrete` -- the discrete Cayley-MKCT memory kernel and
  recurrence in the Cayley index.

The moment convention is the library one: ``Omega_1 .. Omega_N`` as stored in
the moments archives, with :func:`mkct_cayley.resolvent.prepend_unit` restoring the
normalisation ``Omega_0 = 1``.
"""
from mkct_cayley.resolvent import (
    prepend_unit,
    moment_pade,
    pade_taylor,
    resolvent_R,
    resolvent_eval,
    cayley_from_omega,
    block_moment_pade,
    block_cayley_from_moments,
    R_from_moments,
    jacobi_coeffs,
    tridiagonal,
    generator_from_reduced,
)
from mkct_cayley.reconstruct import (
    laguerre_coeffs,
    laguerre_reconstruct,
    reduced_representation,
    reduced_dynamics,
    dynamics_from_generator,
)
from mkct_cayley.discrete import (
    kernel_initial,
    memory_kernel,
    discrete_dynamics,
    memory_kernel_from_T,
)


__all__ = [
    "prepend_unit",
    "moment_pade",
    "pade_taylor",
    "resolvent_R",
    "resolvent_eval",
    "cayley_from_omega",
    "block_moment_pade",
    "block_cayley_from_moments",
    "R_from_moments",
    "jacobi_coeffs",
    "tridiagonal",
    "generator_from_reduced",
    "laguerre_coeffs",
    "laguerre_reconstruct",
    "reduced_representation",
    "reduced_dynamics",
    "dynamics_from_generator",
    "kernel_initial",
    "memory_kernel",
    "discrete_dynamics",
    "memory_kernel_from_T",
]

# %%
