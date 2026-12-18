# %%
"""The config -> rescaled model pipeline: the one owner of the ``scale`` rule.

``scale = s`` is a numerical device (never physics): it rescales time and energy
so the solver works with O(1) numbers.  The rule is dimensional —

    energies                  x s :  wC, Delta, epsilon, lambd, wB
    inverse temperature      / s :  beta
    dimensionless, unchanged      :  anharmon (a), theta_B

The quartic coefficient is **dimensionless**: ``H_B`` carries
``(1/4) w_j a^2 q_j^4`` with ``q`` dimensionless, so ``w_j -> s w_j`` already
scales the quartic term and ``a`` must not move.  Equivalently the relative
frequency shift ``3 a^2 <q^2> = (3 a^2 / 2) coth(beta w / 2)`` is invariant under
the rescale — both factors are.  Scaling ``a`` by ``s`` (what this pipeline did
before 2026-12-17) puts ``a^2 s^2`` into the stored anharmonic moments: for
``A_base_line`` (``s = 0.25``, ``a = 0.432``) that is ``0.0117`` against the
manuscript's ``a^2 = 0.1867``, a 16-fold weaker quartic term whose result would
also have depended on ``s`` at all.

Stored quantities follow the same powers: moments ``Omega_n -> s^n Omega_n``,
kernels ``theta_n, eta_n -> s^(n+2) (...)``, and the solver divides them back
(``Omega / s`` and ``Kt / s^2``).
"""
import mpmath as mp

from qutils import parse_coeffs, spin_boson

# %%


def rescaled(params):
    """The model of one config in the rescaled units of ``moments.py``."""
    rescale = params["scale"]
    beta = params["beta"] / rescale
    wC, Delta, epsilon, lambd, wB = (params[k] * rescale
                                     for k in ("wC", "Delta", "epsilon",
                                               "lambd", "wB"))
    anharmon = float(params["anharmon"] * mp.sqrt(7 / 6))
    quadratic = params["quadratic"]
    Hs, V = spin_boson(model = "QSBM" if quadratic else "LSBM",
                       epsilon = epsilon, Delta = Delta)
    alp0 = lambd * params["theta_B"] ** 2
    alp1 = -(2.0 * lambd * wB) ** 0.5 * params["theta_B"] ** 2
    alp2 = 0.5 * wB * (params["theta_B"] ** 2 - 1.0)
    poly = parse_coeffs([alp2, alp1, alp0],
                        linear = params["linear"], quadratic = quadratic)
    return dict(beta = beta, wC = wC, Delta = Delta, epsilon = epsilon,
                lambd = lambd, wB = wB, anharmon = anharmon,
                quadratic = quadratic, rescale = rescale, Hs = Hs, V = V,
                poly = poly)
