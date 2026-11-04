#!/usr/bin/env python
"""Validation of the Cayley algebra and, later, of the Cayley moment engines.

Modes:

- ``--unit``: closed-form checks of the algebra (Pade resolvent, shifted
  inverse moments, Cayley moments, Laguerre and reduced-generator
  reconstruction, Jacobi coefficients, discrete kernel).  No moment engine and
  no reference data are needed; a synthetic three-pole resolvent supplies the
  exact answers.
- ``--prefix NAME``: compare the Cayley moments and reconstruction of a
  moment archive against the reference correlation matrix (added with the
  engine work; see ``AGENTS.md``).

Run from ``./source`` with the ``mkct`` environment active.
"""
# %%
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from mkct_cayley import (
    prepend_unit,
    moment_pade,
    resolvent_R,
    resolvent_eval,
    cayley_from_omega,
    R_from_moments,
    jacobi_coeffs,
    tridiagonal,
    generator_from_reduced,
    laguerre_coeffs,
    laguerre_reconstruct,
    reduced_dynamics,
    dynamics_from_generator,
    memory_kernel,
    discrete_dynamics,
    memory_kernel_from_T,
)
from moment.block_sp.block_moments import block_moments
from moment.block_sp.block_cayley import block_cayley
from moment.block_sp.expval_bath_poly import expval_BathPoly
from qutils import Pauli, basis


# 1. Synthetic model: a three-pole resolvent with an exactly known answer
# (all poles in the left half-plane, so the Cayley poles lie in the unit disk)
G_POLES = np.array([0.35j, -0.55 + 0.62j, -0.9 - 0.35j])
G_MU    = np.array([3, 2, 4], dtype = np.float64)
G_W     = G_MU / G_MU.sum()
# two strictly stable poles for the (geometrically convergent) Laguerre test
LAG_POLES = np.array([-0.55 + 0.62j, -0.9 - 0.35j])
LAG_W     = np.array([2.0, 4.0]) / 6.0


def exact_moments(N: int) -> np.ndarray:
    """``Omega_0 .. Omega_N`` of ``F(z) = sum_i w_i / (z - g_i)``."""
    return np.array([np.sum(G_W * G_POLES ** n) for n in range(N + 1)])


def exact_resolvent(z):
    z_in = np.asarray(z, dtype = np.complex128)
    scalar = z_in.ndim == 0
    z_arr = np.atleast_1d(z_in)
    out = np.sum(G_W[None, :] / (z_arr[:, None] - G_POLES[None, :]), axis = 1)
    return out[0] if scalar else out


def exact_cayley(gamma, N: int, convention: str = "U") -> np.ndarray:
    """Cayley moments of ``U_gamma`` / ``W_tau`` for the three-pole model."""
    w = (G_POLES + gamma) / (G_POLES - gamma)
    mu = np.array([np.sum(G_W * w ** n) for n in range(N + 1)])
    if convention.upper() == "W":
        mu = mu * np.array([(-1) ** n for n in range(N + 1)])
    return mu


def exact_R(gamma, K: int) -> np.ndarray:
    R = np.zeros(K + 1, dtype = np.complex128)
    for k in range(1, K + 1):
        R[k] = np.sum(G_W / (gamma - G_POLES) ** k)
    return R


def exact_correlation(t):
    t = np.asarray(t, dtype = np.float64)
    return np.array([np.sum(G_W * np.exp(G_POLES * ti)) for ti in t])


# 2. Check harness
class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail = ""):
        self.rows.append((bool(ok), name, detail))
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {name}" + (f"  ({detail})" if detail else ""))
        return ok

    def close(self, name, value, tol, detail = ""):
        ok = np.isfinite(value) and value <= tol
        return self.check(name, ok, f"{value:.3e} <= {tol:.1e}" +
                          (f"; {detail}" if detail else ""))

    @property
    def failed(self):
        return [r for r in self.rows if not r[0]]


def unit_checks(rep: Report):
    gamma = 1.7

    # 2.1 the worked example of the derivation: omega = [1, 0, -1, 0]
    p, q, info = moment_pade(np.array([1.0, 0.0, -1.0, 0.0]), 2)
    rep.check("Pade example numerator p = [1, 0]",
              np.allclose(p, [1.0, 0.0], atol = 1e-14), f"p = {p}")
    rep.check("Pade example denominator q = [1, 0, 1]",
              np.allclose(q, [1.0, 0.0, 1.0], atol = 1e-14), f"q = {q}")
    rep.close("Pade example F(0.2 + 1.5i) = z/(z^2 + 1)",
              abs(resolvent_eval(np.array([1.0, 0.0, -1.0, 0.0]), 0.2 + 1.5j,
                                 M = 2)
                  - (0.2 + 1.5j) / ((0.2 + 1.5j) ** 2 + 1.0)), 1e-14)

    # 2.2 the [2/3] Pade of the three-pole resolvent is exact
    omega = exact_moments(2 * 3 - 1)
    p, q, info = moment_pade(omega, 3)
    zs = np.array([0.7 + 0.4j, -1.3 + 2.1j, 2.5 - 0.6j, 4.0 + 7.0j])
    err = float(np.max(np.abs(resolvent_eval(omega, zs, M = 3)
                              - exact_resolvent(zs))))
    rep.close("Pade [2/3] reproduces the 3-pole resolvent", err, 1e-12)
    p2, q2, _ = moment_pade(omega, 3, precise = True)
    rep.close("Pade with the high-precision coefficient solve",
              float(np.max(np.abs(p2 - p)) + np.max(np.abs(q2 - q))), 1e-12)

    # 2.3 shifted inverse moments from the analytic derivatives
    R, _ = resolvent_R(omega, gamma, 6, M = 3)
    rep.close("shifted inverse moments R_1..R_6",
              float(np.max(np.abs(R[1:] - exact_R(gamma, 6)[1:]))), 1e-12)
    rep.close("R from the Laurent series at large gamma",
              float(np.max(np.abs(R_from_moments(exact_moments(20), 30.0,
                                                 5)[1:]
                                  - exact_R(30.0, 5)[1:]))), 1e-10)

    # 2.4 Cayley moments from the resolvent, both conventions
    N = 8
    mu, _ = cayley_from_omega(exact_moments(2 * 3 - 1), gamma, N, M = 3,
                              precise = True)
    rep.close("Cayley moments of U_gamma",
              float(np.max(np.abs(mu - exact_cayley(gamma, N)))), 1e-12)
    muw, _ = cayley_from_omega(exact_moments(2 * 3 - 1), gamma, N, M = 3,
                               convention = "W", precise = True)
    rep.close("Cayley moments of W_tau = -U_gamma (gamma = 2/tau)",
              float(np.max(np.abs(muw - exact_cayley(gamma, N, "W")))), 1e-12)

    # 2.5 Laguerre coefficients and reconstruction
    t = np.array([0.25, 1.0, 2.0, 5.0])
    a = laguerre_coeffs(t, gamma, 6)
    # a_0 = exp(-gamma t), and sum_n a_n = 1 at t = 0
    rep.close("Laguerre a_0(t) = exp(-gamma t)",
              float(np.max(np.abs(a[:, 0] - np.exp(-gamma * t)))), 1e-14)
    a0 = laguerre_coeffs(np.zeros(1), gamma, 40)
    rep.close("Laguerre coefficients sum to one at t = 0",
              abs(a0.sum() - 1.0), 1e-13)
    mu_lag = np.array([np.sum(LAG_W * ((LAG_POLES + gamma)
                                       / (LAG_POLES - gamma)) ** n)
                       for n in range(301)])
    c_lag = np.array([np.sum(LAG_W * np.exp(LAG_POLES * ti)) for ti in t])
    rep.close("Laguerre series of two stable poles reproduces the dynamics",
              float(np.max(np.abs(
                  laguerre_reconstruct(mu_lag, t, gamma) - c_lag))), 1e-9)

    # 2.6 Jacobi coefficients: poles, resolvent, reduced dynamics
    alpha, beta, norms = jacobi_coeffs(exact_moments(5), 3)
    T = tridiagonal(alpha, beta)
    pole_err = float(np.max(np.min(np.abs(np.subtract.outer(
        np.linalg.eigvals(T), G_POLES)), axis = 1)))
    rep.close("reduced operator eigenvalues are the three poles",
              pole_err, 1e-10)
    rep.close("J-fraction reproduces the resolvent",
              float(np.max(np.abs(
                  np.array([1.0 / (zz - T[0, 0]
                                   - beta[1] / (zz - alpha[1]
                                     - beta[2] / (zz - alpha[2])))
                            for zz in zs]) - exact_resolvent(zs)))), 1e-12)
    rep.close("reduced generator reproduces the exact dynamics",
              float(np.max(np.abs(dynamics_from_generator(T, t)
                                  - exact_correlation(t)))), 1e-10)

    # 2.7 Cayley reduced generator G_M = gamma (T + I)(T - I)^-1
    mu = exact_cayley(gamma, 5)
    rep.close("Cayley reduced generator reproduces the dynamics",
              float(np.max(np.abs(reduced_dynamics(mu, t, M = 3, gamma = gamma)
                                  - exact_correlation(t)))), 1e-10)
    muw = exact_cayley(gamma, 5, "W")
    rep.close("Cayley reduced generator (W convention)",
              float(np.max(np.abs(reduced_dynamics(muw, t, M = 3,
                                                   gamma = gamma,
                                                   convention = "W")
                                  - exact_correlation(t)))), 1e-10)
    Tnu = tridiagonal(*jacobi_coeffs(mu, 3)[:2])
    G = generator_from_reduced(Tnu, gamma)
    rep.close("generator_from_reduced inverts the Cayley transform on T_M",
              float(np.max(np.min(np.abs(np.subtract.outer(
                  np.linalg.eigvals(G), G_POLES)), axis = 1))), 1e-10,
              "U convention")
    Tnuw = tridiagonal(*jacobi_coeffs(muw, 3)[:2])
    Gw = generator_from_reduced(Tnuw, gamma, convention = "W")
    rep.close("generator_from_reduced (W convention)",
              float(np.max(np.min(np.abs(np.subtract.outer(
                  np.linalg.eigvals(Gw), G_POLES)), axis = 1))), 1e-10)

    # 2.8 discrete Cayley-MKCT kernel and recurrence
    nu = exact_cayley(gamma, 30)
    Tnu = tridiagonal(*jacobi_coeffs(nu, 10)[:2])
    k_rec = memory_kernel(nu, 6)
    k_T = memory_kernel_from_T(Tnu, 6)
    rep.close("discrete kernel: recursion equals the block form",
              float(np.max(np.abs(k_rec - k_T))), 1e-10)
    C = discrete_dynamics(nu, 20)
    rep.close("discrete recurrence reproduces nu_m",
              float(np.max(np.abs(C - nu[:21]))), 1e-10)

    # 2.9 contraction for a unitary reduced operator (|w_i| = 1)
    unit_poles = np.array([0.8j, -0.6j, 1.2j])
    w = (unit_poles + gamma) / (unit_poles - gamma)
    rep.check("Cayley poles of a unitary generator have unit modulus",
              np.allclose(np.abs(w), 1.0, atol = 1e-14), f"|w| = {np.abs(w)}")


def engine_checks(rep: Report):
    """Cayley moments of a small block-sparse hierarchy (no config needed).

    The model is a linear-coupling, harmonic, quantum hierarchy with unit
    kernels: only the algebraic structure of the engine is exercised.
    """
    import math

    gamma = 1.3
    N, K = 8, 10
    th = lambda n, fa = 0, fb = 0: 1.0
    et = lambda n, fa = 0, fb = 0: (1.0 if (n + fa + fb) % 2 == 0 else 0.5)
    exp = lambda s: expval_BathPoly(s, th, et)
    Hs, V = Pauli("z"), Pauli("z")
    A = Pauli("x")
    sigma_0 = basis(2, 0, kind = "ketbra")

    omega = prepend_unit(np.array(block_moments(
        N, K, 1, 1, Hs, V, A, sigma_0, [1.0, 0.0], th, et, exp,
        verbose = False)))
    mu, diag = block_cayley(
        N, K, 1, 1, Hs, V, A, sigma_0, [1.0, 0.0], th, et, exp,
        gamma = gamma, verbose = False)
    mu = prepend_unit(np.array(mu))
    rep.close("engine: mu_0 = 1", abs(mu[0] - 1.0), 1e-14)
    rep.close("engine: shifted-solve residuals",
              float(diag["max_residual"]), 1e-10)
    rep.check("engine: mu_0 of the matrix projection is the identity",
              np.allclose(block_cayley(
                  4, K, 1, 1, Hs, V, np.array(
                      [basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))]),
                  None, [1.0, 0.0], th, et, exp, gamma = gamma,
                  verbose = False)[1]["mu0"], np.eye(4), atol = 1e-12))

    # binomial identity with the exact shifted inverse moments of the engine
    R = np.array([1.0] + [complex(v) for v in diag["resolvent_R"]])
    mu_binom = np.array([
        sum(math.comb(n, k) * (-2.0 * gamma) ** k * R[k]
            for k in range(n + 1)) for n in range(N + 1)])
    rep.close("engine: mu_n = sum_k C(n,k) (-2 gamma)^k R_k",
              float(np.max(np.abs(mu_binom - mu))
                    / max(1.0, float(np.max(np.abs(mu))))), 1e-10)

    # W_tau = -U_gamma
    muw, _ = block_cayley(
        N, K, 1, 1, Hs, V, A, sigma_0, [1.0, 0.0], th, et, exp,
        gamma = gamma, convention = "W", verbose = False)
    muw = prepend_unit(np.array(muw))
    rep.close("engine: W_tau moments are (-1)^n U_gamma moments",
              float(np.max(np.abs(muw - (-1) ** np.arange(N + 1) * mu))),
              1e-12)

    # large-gamma asymptotics: U_gamma -> -(1 + 2 G/gamma + 2 G^2/gamma^2)
    g_big = 200.0
    mu_big = prepend_unit(np.array(block_cayley(
        N, K, 1, 1, Hs, V, A, sigma_0, [1.0, 0.0], th, et, exp,
        gamma = g_big, verbose = False)[0]))
    expected = -1.0 - 2.0 * omega[1] / g_big - 2.0 * omega[2] / g_big ** 2
    rep.close("engine: U_gamma -> -1 - 2 Omega_1/gamma - 2 Omega_2/gamma^2",
              abs(mu_big[1] - expected), 1e-5)

    # large-gamma resolvent route converges to the direct moments
    errs = []
    for M in (2, 3, 4):
        mu_ref, _ = cayley_from_omega(omega, g_big, N, M = M)
        errs.append(float(np.max(np.abs(mu_ref - mu_big))))
    rep.check("engine: resolvent route converges to the direct moments",
              errs[-1] < 1e-6 and errs[-1] < errs[0],
              f"errors {errs[0]:.1e} -> {errs[-1]:.1e}")

    # the truncation diagnostic is reported (growth of the hard-cutoff Cayley
    # iteration); it is > 1 for the bare bath-string basis, which is why the
    # dressed hierarchy is needed for a contraction.
    rep.check("engine: Cayley growth diagnostic is reported",
              np.isfinite(diag["cayley_growth"]),
              f"growth = {diag['cayley_growth']:.3f}, "
              f"|mu|max = {np.max(np.abs(mu)):.2e}")


def dressed_checks(rep: Report):
    """The thermally dressed hierarchy on the two-mode benchmark.

    Model and parameters are those of the source benchmark in
    ``bibliography/08-cayley``: ``omega = (0.8, 1.3)``, ``g = (0.25, 0.20)``,
    ``beta = 2``, ``H_sys = (0.4/2) sigma_z + (Delta/2) sigma_x``, ``V =
    sigma_z``, ``A = sigma_z``, 8 oscillator states per mode in the reference.
    """
    from moment.dressed.dressed import (
        build_dressed, build_dressed_matrix, cayley_moments, corrmat_dressed,
        discrete_dephasing, exact_corrmat, exact_dynamics, propagate,
    )
    from qutils import Pauli

    omega = np.array([0.8, 1.3])
    g = np.array([0.25, 0.20])
    c = g * np.sqrt(2.0 * omega)
    beta = 2.0
    Hs_pd = 0.2 * Pauli("z")
    Hs_full = 0.2 * Pauli("z") + 0.5 * Pauli("x")
    V = Pauli("z")
    t = np.linspace(0.0, 5.0, 101)

    # pure dephasing: exact discretized-bath reference
    ref = discrete_dephasing(omega, c, beta, 0.4, t)
    errs = {}
    for K in (4, 6, 8):
        H = build_dressed(omega, c, Hs_pd, V, beta, K, pure = True)
        errs[K] = float(np.max(np.abs(
            propagate(H["G"], H["b"], H["ell"], t).real - ref)))
    rep.check("dressed: pure dephasing converges with the degree",
              errs[8] < errs[6] < errs[4] and errs[8] < 1e-3,
              f"K=4,6,8 -> {errs[4]:.1e}, {errs[6]:.1e}, {errs[8]:.1e}")

    # full spin sector against exact diagonalization
    ed = exact_dynamics(omega, c, Hs_full, V, beta, "z", 7, t)
    H = build_dressed(omega, c, Hs_full, V, beta, 6, obs = "z")
    err = float(np.max(np.abs(propagate(H["G"], H["b"], H["ell"], t).real
                              - ed.real)))
    rep.close("dressed: full spin sector matches exact diagonalization",
              err, 5e-3)

    # Cayley moments: contraction, solve residual, reconstructed dynamics
    mu, diag = cayley_moments(H["G"], H["b"], H["ell"], 2.0, 60)
    rep.close("dressed: Cayley coefficient norm is conserved",
              diag["norm_defect"], 1e-12)
    rep.close("dressed: shifted-solve residual", diag["residual"], 1e-10)
    red = reduced_dynamics(mu, t, gamma = 2.0)
    rep.close("dressed: reduced generator reproduces the dynamics",
              float(np.max(np.abs(red.real - ed.real))), 5e-3)

    # full 4x4 basis correlation matrix against exact diagonalization
    tm = np.linspace(0.0, 5.0, 21)
    edm = exact_corrmat(omega, c, Hs_full, V, beta, 7, tm)
    errs = {}
    for K in (4, 6):
        Hm = build_dressed_matrix(omega, c, Hs_full, V, beta, K)
        Cm = corrmat_dressed(Hm["G"], Hm["B"], Hm["E"], tm,
                             alpha = Hm["alpha"])
        rep.close(f"dressed: 4x4 C(0) = I (K={K})",
                  float(np.max(np.abs(Cm[0] - np.eye(4)))), 1e-10)
        errs[K] = float(np.max(np.abs(Cm - edm)))
    rep.check("dressed: 4x4 matrix converges to exact diagonalization",
              errs[6] < errs[4] and errs[6] < 1e-2,
              f"K=4,6 -> {errs[4]:.1e}, {errs[6]:.1e}")


def mps_checks(rep: Report):
    """The MPS/TEBD kernel on the chain, against exact diagonalization."""
    from functools import reduce
    from moment.chain import star_to_chain
    from moment.chain_model import chain_terms, ed_state, hamiltonian_sparse
    from moment.mps import MPS, tebd_step
    from qutils import Pauli, discretize, ohmic_J, spin_boson

    rng = np.random.default_rng(0)

    # representation: exact round trip and a controlled compression
    dims = [2] * 8
    vec = rng.normal(size = 2 ** 8) + 1j * rng.normal(size = 2 ** 8)
    vec /= np.linalg.norm(vec)
    mps = MPS.from_vector(vec, dims, chi = 32)
    rep.close("mps: exact round trip", abs(abs(mps.overlap(mps)) - 1.0), 1e-12)
    mps.canonicalize_right()
    rep.close("mps: canonical form conserves the norm",
              abs(mps.norm() - 1.0), 1e-12)
    errs = []
    for chi in (1, 2, 4):
        m2 = MPS.from_vector(vec, dims, chi = 64).compress(chi)
        errs.append(float(np.linalg.norm(m2.to_vector() / m2.norm() - vec)))
    rep.check("mps: compression error decreases with chi",
              errs[2] < errs[1] < errs[0], f"chi=1,2,4 -> "
              f"{errs[0]:.1e}, {errs[1]:.1e}, {errs[2]:.1e}")

    # chain TEBD against exact diagonalization (T = 0, four chain modes)
    omega, c = discretize(lambda w: ohmic_J(w, 0.4, 4.0), 4, 48.0)
    eps, t, norm, _ = star_to_chain(omega, c)
    Hs, S = spin_boson("LSBM", 1.0, 1.0, nohalf = True)
    nmax = 4
    d = nmax + 1
    N = eps.size
    plus = np.array([1.0, 1.0], dtype = complex) / np.sqrt(2)
    e0 = np.eye(d)[:, 0]
    psi0 = np.kron(plus, reduce(np.kron, [e0] * N))
    H = hamiltonian_sparse(eps, t, norm, nmax, Hs, S)
    bonds, sites = chain_terms(eps, t, norm, nmax, Hs, S)
    sz = Pauli("z")
    dt, steps = 0.01, 100
    overlaps = {}
    for chi in (16, 64):
        mps = MPS.product([plus] + [e0] * N)
        for _ in range(steps):
            tebd_step(mps, bonds, sites, dt, chi = chi, cutoff = 1e-13)
        psi = ed_state(H, psi0, dt * steps)
        overlaps[chi] = abs(np.vdot(psi, mps.to_vector())) \
            / np.linalg.norm(psi) / mps.norm()
    rep.close("mps: chain TEBD matches ED (chi = 64)",
              1.0 - overlaps[64], 1e-5)
    rep.check("mps: chain TEBD converges with chi",
              overlaps[64] >= overlaps[16] - 1e-12,
              f"chi=16,64 -> {overlaps[16]:.8f}, {overlaps[64]:.8f}")


def chain_checks(rep: Report):
    """Star-to-chain mapping (the tensor-network prerequisite of item 4)."""
    from moment.chain import chain_spectral, chain_weights, star_to_chain
    from qutils import discretize, ohmic_J

    rng = np.random.default_rng(0)
    omega = np.sort(rng.uniform(0.3, 5.0, 8))
    c = rng.normal(size = 8) * 0.3
    eps, t, norm, V = star_to_chain(omega, c)
    rep.close("chain: Lanczos basis is orthonormal",
              float(np.max(np.abs(V.T @ V - np.eye(8)))), 1e-12)

    z = np.array([0.7 + 0.4j, -1.2 + 2.0j, 3.0 - 0.5j])
    star = np.array([np.sum(c ** 2 / (zz - omega)) for zz in z])
    rep.close("chain: resolvent equals the star resolvent",
              float(np.max(np.abs(chain_spectral(eps, t, norm, z) - star))),
              1e-12)

    E, w = chain_weights(eps, t, norm)
    errs = [float(abs(np.sum(c ** 2 * omega ** n) - np.sum(w * E ** n)))
            / max(float(abs(np.sum(c ** 2 * omega ** n))), 1e-30)
            for n in range(6)]
    rep.close("chain: moments match the star bath",
              float(np.max(errs)), 1e-12)

    # the reference Ohmic bath: the chain coefficients the MPS would use
    om, cc = discretize(lambda x: ohmic_J(x, 0.4, 4.0), 16, 12 * 4.0)
    eps2, t2, norm2, _ = star_to_chain(om, cc)
    E2, w2 = chain_weights(eps2, t2, norm2)
    rel = max(float(abs(np.sum(cc ** 2 * om ** n) - np.sum(w2 * E2 ** n)))
              / max(float(abs(np.sum(cc ** 2 * om ** n))), 1e-30)
              for n in range(6))
    rep.close("chain: reference Ohmic bath is reproduced", rel, 1e-12,
              f"||c|| = {norm2:.3f}, eps in [{eps2.min():.1f}, "
              f"{eps2.max():.1f}], t in [{t2.min():.1f}, {t2.max():.1f}]")


def prefix_checks(rep: Report, prefix: str, method: str = "cayley",
                  dt: float = 1e-2):
    """Validate one config's Cayley archive: normalisation, finiteness, errors.

    The archive must hold the Cayley moments (``-method cayley``).  The check
    is on data integrity and on the reconstruction (``C(0) = 1``, finite
    curves); the accuracy against HEOM is reported, not graded, because it is a
    physical result rather than a correctness criterion.
    """
    import json

    from corrmat import CASES
    from fsutils import load_config, load_group, load_moments, moments_filename
    from pltools import parse_xlims

    params = load_config(prefix)
    T_end = parse_xlims(params["xlims"], reorder = True)[0][1]
    meta = {}
    meta_path = f"./output/data/{prefix}/cayley_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    gamma = float(meta.get("gamma_physical", params.get("Cayley_gamma", 1.0)))
    convention = str(meta.get("convention", "U")) if method == "cayley" else "U"
    t = np.arange(0.0, T_end + dt / 2, dt)

    refs = {}
    heom = f"./output/data/{prefix}/corrmat_heom.npz"
    if os.path.exists(heom):
        refs = load_group(heom)[0]

    for projection in ("matrix", "scalar"):
        path = f"./output/data/{prefix}/" + moments_filename(method, projection)
        if not os.path.exists(path):
            continue
        data = load_moments(path)
        for case in CASES:
            if case not in data:
                continue
            mu = prepend_unit(data[case])
            if convention == "W":
                mu = mu * np.array([(-1) ** n for n in range(mu.shape[0])]
                                   ).reshape((-1,) + (1,) * (mu.ndim - 1))
            red = reduced_dynamics(mu, t, gamma = gamma, convention = "U")
            lag = laguerre_reconstruct(mu, t, gamma)
            if red.ndim == 1:
                c0_red, c0_lag = red[0] - 1.0, lag[0] - 1.0
            else:
                c0_red = red[0] - np.eye(red.shape[1])
                c0_lag = lag[0] - np.eye(lag.shape[1])
            rep.close(f"{prefix}/{case}: C_reduced(0) = 1",
                      float(np.max(np.abs(c0_red))), 1e-6)
            rep.close(f"{prefix}/{case}: C_laguerre(0) = 1",
                      float(np.max(np.abs(c0_lag))), 1e-6)
            rep.check(f"{prefix}/{case}: reconstructed curves are finite",
                      bool(np.all(np.isfinite(red))
                           and np.all(np.isfinite(lag))))
            detail = ""
            if case in refs:
                th, C = refs[case]
                cflat = np.asarray(C).reshape(len(th), -1)
                rflat = np.asarray(red).reshape(len(t), -1)
                ref_flat = np.stack(
                    [np.interp(t, th, cflat[:, k].real)
                     + 1j * np.interp(t, th, cflat[:, k].imag)
                     for k in range(cflat.shape[1])], axis = 1)
                err = 100 * np.linalg.norm(rflat - ref_flat) \
                    / np.linalg.norm(ref_flat)
                detail = f"HEOM error {err:.3e} %"
            rep.check(f"{prefix}/{case}: archive loaded and reconstructed",
                      True, detail)


def main():
    parser = argparse.ArgumentParser(
        description = "Cayley algebra and moment-engine validation.")
    parser.add_argument("--unit", action = "store_true",
                        help = "run the closed-form algebra checks")
    parser.add_argument("--engine", action = "store_true",
                        help = "run the block-sparse Cayley engine checks")
    parser.add_argument("--dressed", action = "store_true",
                        help = "run the thermally dressed hierarchy checks")
    parser.add_argument("--chain", action = "store_true",
                        help = "run the star-to-chain mapping checks")
    parser.add_argument("--mps", action = "store_true",
                        help = "run the MPS/TEBD kernel checks against ED")
    parser.add_argument("--prefix", type = str, default = None,
                        help = "validate a config's Cayley moments")
    args = parser.parse_args()

    if not (args.unit or args.engine or args.dressed or args.chain
            or args.mps or args.prefix):
        parser.error("nothing to do: pass --unit, --engine, --dressed, "
                     "--chain, --mps and/or --prefix")

    rep = Report()
    if args.unit:
        unit_checks(rep)
    if args.engine:
        engine_checks(rep)
    if args.dressed:
        dressed_checks(rep)
    if args.chain:
        chain_checks(rep)
    if args.mps:
        mps_checks(rep)
    if args.prefix is not None:
        prefix_checks(rep, args.prefix)

    print(f"\n{len(rep.rows) - len(rep.failed)} / {len(rep.rows)} checks passed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

# %%
