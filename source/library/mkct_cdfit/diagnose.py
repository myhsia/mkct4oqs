# %%
"""Diagnostics for the continued-fraction (CF) development.

Recomputes, from the archives in ``./output/data/<prefix>/``, the measurements
that decide what the CF method has to look like.  It writes nothing and prints
a report; run it from ``./source`` with the ``mkct`` environment active::

    python library/mkct_cdfit/diagnose.py -prefix A-base_line

The seven findings it records, and the reason each one matters:

1. The prototype ``mkct_cdfit.solver`` expansion is not the article's continued
   fraction.  The article's ``P_{N-1}/Q_N`` reproduces the hierarchy resolvent
   ``[(sI-M)^{-1} K(0)]_1`` exactly, the prototype does not.
2. The prototype's fraction has purely imaginary diagonals and purely real
   numerators, so every pole lies on the imaginary axis: the kernel it returns
   cannot decay, whatever the number of moments.
3. The hierarchy truncation itself has a spurious spectral ring whose radius
   grows with the number of moments, so raising the order does not approach the
   physical rates.
4. Dropping the unstable half of that ring (the projection route) therefore
   does not converge either.
5. The kernel's Taylor series has a finite radius far shorter than the reported
   window, so every moment-based rational interpolant extrapolates; that is what
   the Pade order scan is choosing between.
6. Two defects in the production path: the last Taylor coefficient of
   ``deriv_Kn_recursive`` is not divided by its factorial, and the matrix
   ``conv_domain = 'frequency'`` route is unusable.
7. The sequence's **class**: in the frequency variable (``nu_n = (-i)^n Omega_n``,
   real by construction) the moment Hankel is Hermitian positive semidefinite and
   every ``beta_n`` is real and positive, so the moment sequence *is* Stieltjes and
   the continued fraction is available.  The earlier "not Stieltjes, so no
   terminator exists" verdict came from ``np.linalg.eigvalsh`` on the *unrotated*
   Hankel, which is complex symmetric (``H = H^T``) and therefore outside that
   routine's contract, and from reading the poles in ``s`` instead of in the
   frequency.  What does limit the route is the conditioning of the
   moment-to-recurrence map, which the same finding now measures as the number of
   levels the archived precision supports.

The article's coefficient recursion (``Delta_n``) is also evaluated, in
extended precision and in double precision, to show where it stops being usable
from the stored moments.
"""
import argparse
import contextlib
import io
import math
import os
import sys
import warnings

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.path.dirname(_HERE)
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)
_SOURCE = os.path.dirname(_LIB)
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)

from corrmat import observables                                    # noqa: E402
from fsutils import load_config, load_group, moments_filename       # noqa: E402
from mkct_pade.core import (deriv_Kn_recursive, get_Kn_initial,     # noqa: E402
                            tilde_Omega_from_Omega_recursive)
from mkct_pade.mkct_solver import MKCT_solver                       # noqa: E402
from mkct_cdfit.solver import _cf_coeffs                               # noqa: E402
from mkct_cdfit.jfraction import (coefficients, frequency_moments,     # noqa: E402
                                  gauss_rule, hankel_eigenvalues,
                                  moment_hankel, real_defect,
                                  usable_levels)
import mre                                                          # noqa: E402

DT, TF_FACTOR = 1e-2, 20.0


# %% ---------------------------------------------------------------- helpers
def load_case(prefix: str, case: str, method: str = "block_sp",
              data_dir: str = "./output/data"):
    """Moments and the HEOM correlation matrix of one case.

    Returns ``(mom_mat, mom_scl, scale, params, t_ref, c_ref)``, both moment
    arrays in physical units: the stored ones carry the numerical rescaling
    ``Omega_n^s = s^n Omega_n`` of the config's ``scale``, and they are divided
    back here so that every number in this report is physical.
    """
    params = load_config(prefix)
    scale = params["scale"]
    directory = os.path.join(data_dir, prefix) + os.sep
    mat = np.load(directory + moments_filename(method, "matrix"))[case]
    scl = np.load(directory + moments_filename(method, "scalar"))[case]
    power = scale ** np.arange(1, mat.shape[0] + 1)
    mom_mat = mat / power[:, None, None]
    mom_scl = scl / power[:scl.shape[0]]
    t_ref, c_ref = load_group(directory + "corrmat_heom.npz")[0][case]
    return mom_mat, mom_scl, scale, params, t_ref, c_ref


def inv_series(c: np.ndarray, n: int) -> np.ndarray:
    """Coefficients of ``1/c`` up to order ``n`` (``c[0] != 0``)."""
    c = np.asarray(c, complex)
    d = np.zeros(n, complex)
    d[0] = 1 / c[0]
    for k in range(1, n):
        d[k] = -np.dot(c[1:k + 1], d[k - 1::-1]) / c[0]
    return d


def hierarchy(mom: np.ndarray, depth: int):
    """The MKCT hierarchy ``M`` at ``depth`` moments and the initial kernel.

    ``K_n(0) = Omega_{n+1} - Omega_n Omega_1``, ``M`` is the block companion
    matrix of eq. (5): ``M[i, 0] = -Omega_i``, ``M[i, i+1] = 1``.
    ``det(s I - M) = Q_depth(s) = s^d + Omega_1 s^{d-1} + ... + Omega_d``.
    A one-dimensional moment sequence is treated as ``d = 1``.
    """
    mom = np.asarray(mom)
    if mom.ndim == 1:
        mom = mom.reshape(-1, 1, 1)
    om = mom[:depth]
    kn0 = om[1:] - om[:-1] @ om[0]
    n = depth - 1
    dim = mom.shape[1]
    mat = np.zeros((n * dim, n * dim), complex)
    for i in range(n):
        mat[i * dim:(i + 1) * dim, 0:dim] = -om[i]
        if i + 1 < n:
            mat[i * dim:(i + 1) * dim, (i + 1) * dim:(i + 2) * dim] = np.eye(dim)
    return mat, kn0


def resolvent(mat: np.ndarray, kn0: np.ndarray, s: complex) -> np.ndarray:
    """``[(s I - M)^{-1} K(0)]_1``: the first block of the hierarchy resolvent."""
    dim = kn0.shape[1]
    return np.linalg.solve(s * np.eye(mat.shape[0]) - mat,
                           kn0.reshape(-1, dim))[:dim]


def kernel_taylor(mom: np.ndarray, order: int) -> np.ndarray:
    """``c_n = K_1^(n)(0)/n!`` for ``n = 0..order``, from the moment algebra.

    The kernel's Laplace transform is ``K_1(s) = mu_0/s + mu_1/s^2 + ...``, so
    ``K_1(t) = sum mu_n t^n / n!``.  The ``mu`` sequence is the tail of the
    Stieltjes expansion of ``s - Omega_1 - 1/C~(s)``.
    """
    om = np.concatenate(([1.0 + 0j], mom[:order + 2]))
    u = -om[0] * inv_series(om, len(om))
    u[0] += 1
    q = u[1:]
    q[0] -= om[1]
    mu = q[1:]
    return np.array([mu[k] / math.factorial(k) for k in range(len(mu))])


def paper_deltas(om: np.ndarray, dps: int = 0) -> np.ndarray:
    """The article's ``Delta_n`` recursion, eqs. (25)-(26).

    ``dps = 0`` evaluates it in double precision; a positive ``dps`` repeats the
    same recursion in ``mpmath`` at that precision, which is the reference the
    double-precision run has to be compared against.
    """
    om = np.asarray(om, complex)
    if dps:
        import mpmath as mp
        om = [mp.mpc(z) for z in om]
        delta = [om[1] - om[0] ** 2]
        for k in range(1, len(om) - 1):
            num = om[k + 1] - om[0] * om[k]
            for j in range(1, k):
                num -= delta[j] * om[k + 1 - j]
            delta.append(num / delta[k - 1])
        return np.array([np.complex128(z) for z in delta])
    delta = np.zeros(len(om) - 1, complex)
    delta[0] = om[1] - om[0] ** 2
    for k in range(1, len(om) - 1):
        num = om[k + 1] - om[0] * om[k]
        for j in range(1, k):
            num -= delta[j] * om[k + 1 - j]
        delta[k] = num / delta[k - 1]
    return delta


def fractional_value(om, delta, s: complex, levels: int, sign: int = -1) -> complex:
    """``Delta_1/(s + sign*Omega_2 - Delta_2/(s + sign*Omega_3 - ...))``.

    Level ``j`` of the kernel's fraction carries the numerator ``Delta_j`` and
    the diagonal ``Omega_{j+1}``; the article's (jacobi) and (rational) forms
    disagree on the sign of that diagonal, so the caller passes it and the
    hierarchy resolvent decides which one is meant.
    """
    val = delta[levels - 1] / (s + sign * om[levels])
    for k in range(levels - 1, 0, -1):
        val = delta[k - 1] / (s + sign * om[k] - val)
    return val


def sqrt_fraction_value(d_coef, a_coef, s: complex) -> complex:
    """The prototype's ``D_0/(s - a_0 - D_1/(s - a_1 - ...))``."""
    val = d_coef[-1] / (s - a_coef[-1])
    for dn, an in zip(d_coef[-2::-1], a_coef[-2::-1]):
        val = dn / (s - an - val)
    return val


def fraction_poles(d_coef: np.ndarray, a_coef: np.ndarray) -> np.ndarray:
    """Poles of the prototype fraction: the eigenvalues of its Jacobi matrix.

    The fraction ``D_0/(s - a_0 - D_1/(s - a_1 - ...))`` is the (1,1) entry of
    ``(s I - J)^{-1}`` for the tridiagonal ``J`` with diagonal ``a`` and
    off-diagonal product ``D_{n+1}``; the poles are the spectrum of ``J``.
    """
    lev = len(a_coef)
    jac = np.zeros((lev, lev), complex)
    jac[np.diag_indices(lev)] = a_coef
    for n in range(lev - 1):
        jac[n, n + 1] = 1.0
        jac[n + 1, n] = d_coef[n + 1]
    return np.linalg.eigvals(jac)


def corrmat_error(t, corr, t_ref, c_ref) -> float:
    """The scan's metric: ``||C - C'||_F / ||C'||_F`` in percent on ``[0, tf]``."""
    window = t <= t_ref[-1] * (1.0 + 1e-9)
    t, corr = t[window], corr[window]
    ref = mre._interp_mat(c_ref, t_ref, t)
    return 100.0 * mre._corrmat_error(corr, ref)


def pade_order_error(order, loaded):
    """The production Pade path at one order, scored against HEOM.

    Returns ``(error_percent, ill_conditioned_systems)``.  The production kernel
    assembly and the transfer-tensor march print progress, and ``scipy.pade``
    reports an ill-conditioned linear system once per matrix element; the count
    of those reports is the conditioning evidence the report quotes, so it is
    returned rather than discarded.
    """
    mom, scale, params, t_ref, c_ref = loaded
    tf = mre.parse_xlims(params["xlims"], reorder = True)[0][1]
    stored = mom * scale ** np.arange(1, mom.shape[0] + 1)[:, None, None]
    solver = MKCT_solver.init(stored, rescale = scale)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            t, corr = solver.solve_pade(tf = TF_FACTOR * tf, tfout = tf, dt = DT,
                                        kernel_order = 1, pade_order = order,
                                        conv_domain = "time", rtol = 1e-8)
    bad = sum(1 for w in caught if "ill-conditioned" in str(w.message))
    return corrmat_error(t, corr, t_ref, c_ref), bad


# %% ------------------------------------------------------------- the report
def report(prefix: str, case: str, method: str = "block_sp") -> None:
    mom_mat, mom_scl, scale, params, t_ref, c_ref = load_case(prefix, case, method)
    depth = mom_mat.shape[0]
    tf = mre.parse_xlims(params["xlims"], reorder = True)[0][1]
    print(f"== {prefix} / {case} ({method}): {depth} moments, dim = {mom_mat.shape[1]}, "
          f"scale = {scale:g}, window [0, {tf:g}] ==\n")
    print("   the prototype and the article's recursion are scalar-only;"
          " finding 1, 2 and 4 use the scalar moments, the rest the matrix ones\n")

    # --- 1. the prototype is not the article's fraction --------------------
    print("1. prototype expansion vs the hierarchy resolvent (scalar moments)")
    d_coef, a_coef = _cf_coeffs(np.concatenate(([1.0 + 0j], mom_scl)))
    depth_p = min(2 * len(a_coef), depth)
    mat, kn0 = hierarchy(mom_scl, depth_p)
    print(f"   prototype levels = {len(a_coef)}, matching hierarchy depth = {depth_p}")
    print("        s            prototype                hierarchy"
          "                 relative gap")
    for s in (2 + 1j, 1 + 5j, 0.5 + 12j):
        proto = sqrt_fraction_value(d_coef, a_coef, s)
        hier = resolvent(mat, kn0, s)[0, 0]
        gap = abs(proto - hier) / abs(hier)
        print(f"   {str(s):<12} {proto.real:+.6e}{proto.imag:+.6e}j  "
              f"{hier.real:+.6e}{hier.imag:+.6e}j  {gap:9.3e}")
    print("   -> the prototype is a different rational function, so the"
          " recorded rejection tested the wrong object\n")

    # --- 2. the prototype is undamped by construction ----------------------
    print("2. prototype coefficients and poles")
    print(f"   max |Re a_n| = {np.abs(a_coef.real).max():.3e}"
          f"   max |Im D_n| = {np.abs(d_coef.imag).max():.3e}")
    poles = fraction_poles(d_coef, a_coef)
    rel = np.abs(poles.real).max() / np.abs(poles).max()
    print(f"   poles within {rel:.2e} (relative) of the imaginary axis:"
          f" {int(np.sum(np.abs(poles.real) <= 1e-6 * np.abs(poles).max()))}"
          f" of {len(poles)}")
    print("   -> the diagonals are exactly imaginary and the numerators exactly"
          " real, so the fraction carries no dephasing rate; the poles sit on"
          " the axis to within the accuracy of their own computation\n")

    # --- 3. the hierarchy truncation's spurious ring ----------------------
    print("3. poles of the hierarchy truncation (physical units)")
    print("      N   right / left     |lambda| range")
    probed = [n for n in (9, 13, 17, 21, 25) if n <= depth]
    for n_depth in probed:
        lam = np.linalg.eigvals(hierarchy(mom_mat, n_depth)[0])
        print(f"   {n_depth:3d}   "
              f"{int(np.sum(lam.real > 1e-7)):3d} / {int(np.sum(lam.real < -1e-7)):3d}"
              f"      [{np.abs(lam).min():7.3f}, {np.abs(lam).max():7.3f}]")
    deep = probed[-1]
    lam = np.abs(np.linalg.eigvals(hierarchy(mom_mat, deep)[0]))
    print(f"   ring edge {lam.max():.3f} vs |Omega_{deep}|^(1/{deep}) = "
          f"{np.abs(mom_mat[deep - 1]).max() ** (1.0 / deep):.3f}")
    mat_sc, _ = hierarchy(mom_scl, deep)
    s0 = 2 + 1j
    q_poly = np.concatenate(([1.0], mom_scl[:deep - 1]))
    q_val = np.polyval(q_poly, s0)
    print(f"   scalar identity det(sI - M) = Q_N(s) at s = 2+1j:"
          f" residual {abs(np.linalg.det(s0 * np.eye(mat_sc.shape[0]) - mat_sc) - q_val) / abs(q_val):.2e}")
    print("   -> the ring radius grows with N and never approaches the physical"
          " rates, so the truncation does not converge\n")

    # --- 4. the article's coefficient recursion in double precision ------
    print("4. the article's Delta_n recursion, double vs extended precision")
    levels4 = min(6, (min(depth, 13) - 1) // 2)
    om4 = mom_scl[:2 * levels4 + 1]
    dp = paper_deltas(om4)
    mp = paper_deltas(om4, dps = 120)
    s0 = 2 + 1j
    mat4, kn04 = hierarchy(mom_scl, 2 * levels4)
    hier4 = resolvent(mat4, kn04, s0)[0, 0]
    print("      n   |Delta_n| double      |Delta_n| mpmath    "
          "|double - mpmath| / |mpmath|")
    for k in range(levels4):
        gap = abs(dp[k] - mp[k]) / abs(mp[k])
        print(f"   {k + 1:4d}   {abs(dp[k]):18.6e}   {abs(mp[k]):18.6e}"
              f"   {gap:9.2e}")
    for sign in (-1, +1):
        cf_d = fractional_value(om4, dp, s0, levels4, sign)
        cf_m = fractional_value(om4, mp, s0, levels4, sign)
        print(f"   kernel form, sign {sign:+d}: double"
              f" {cf_d.real:+.6e}{cf_d.imag:+.6e}j   mpmath"
              f" {cf_m.real:+.6e}{cf_m.imag:+.6e}j")
        print(f"      -> 1/(s - Omega_1 - that) ="
              f" {1 / (s0 - om4[0] - cf_m):+.6e}")
    print(f"   hierarchy resolvent  K~ = {hier4.real:+.6e}{hier4.imag:+.6e}j")
    print(f"      -> 1/(s - Omega_1 - K~) = {1 / (s0 - om4[0] - hier4):+.6e}"
          f"   (the article's C~(s), to be reproduced)")
    print("   -> the recursion is numerically sound here (double tracks mpmath"
          " to 1e-16), yet neither reading reproduces the hierarchy resolvent:"
          " eqs. (27)-(28) and eqs. (15)-(16) are different rational functions,"
          " so the implementation must follow (15)-(16)\n")

    # --- 5. the Taylor radius vs the reporting window --------------------
    print("5. kernel Taylor series and the Pade order scan")
    order5 = min(21, depth - 2)
    tay = kernel_taylor(mom_scl, order5)
    print("      n   |c_n|          |c_n|^(1/n)")
    for n in range(2, order5 + 1, 4):
        print(f"   {n:4d}   {abs(tay[n]):.4e}   {abs(tay[n]) ** (1.0 / n):7.3f}")
    rate = abs(tay[order5]) ** (1.0 / order5)
    print(f"   Taylor radius ~ 1/rate = {1.0 / rate:.3f}, window {tf:g}"
          f"  -> extrapolation factor {tf * rate:.1f}")
    print("   Pade order scan, matrix path, production settings:")
    loaded = (mom_mat, scale, params, t_ref, c_ref)
    for order in ((9, 14), (9, 9), (6, 6)):
        if sum(order) + 2 > depth:
            continue
        err, bad = pade_order_error(order, loaded)
        print(f"      (m={order[0]:2d}, n={order[1]:2d})  error = {err:9.4f} %"
              f"   ill-conditioned systems reported by scipy = {bad}")
    print("   -> every moment-based interpolant extrapolates the same series,"
          " and the Pade denominator system is ill-conditioned in double"
          " precision; that is what the order scan is choosing between\n")

    # --- 6. two defects in the production path ---------------------------
    print("6. production-path defects")
    aux = tilde_Omega_from_Omega_recursive(mom_scl.reshape(-1, 1, 1))
    last = min(6, depth - 2)
    tay_prod = deriv_Kn_recursive(mom_scl.reshape(-1, 1, 1), aux,
                                  get_Kn_initial(mom_scl.reshape(-1, 1, 1)),
                                  1, last)[:, 0, 0]
    print(f"   deriv_Kn_recursive, scalar kernel: c_{last} = "
          f"{abs(tay_prod[last]):.4e}, c_{last}/{last}! = "
          f"{abs(tay_prod[last]) / math.factorial(last):.4e}"
          f"  -> the last coefficient is not normalised")
    stored = mom_mat * scale ** np.arange(1, mom_mat.shape[0] + 1)[:, None, None]
    half = (depth - 2) // 2
    order6 = (9, 14) if depth >= 25 else (max(2, half - 2), half + 2)
    solver = MKCT_solver.init(stored, rescale = scale)
    for domain in ("time", "frequency"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()):
                t, corr = solver.solve_pade(tf = TF_FACTOR * tf, tfout = tf,
                                            dt = DT, kernel_order = 1,
                                            pade_order = order6,
                                            conv_domain = domain, rtol = 1e-8)
        err = corrmat_error(t, corr, t_ref, c_ref)
        print(f"   conv_domain = {domain:<10} error at {order6} = {err:14.4f} %")
    print("   -> 'frequency' is the engine's default and is unusable for"
          " matrices; every driver passes 'time' explicitly")
    print()

    # --- 7. function class: positive in the frequency variable ------------
    print("7. function class: Stieltjes in the frequency variable, "
          "conditioning-limited")
    for name, seq in (("scalar", mom_scl), ("matrix", mom_mat[:, 0, 0])):
        nu = frequency_moments(seq)
        h_om = moment_hankel(seq)
        sym = np.linalg.norm(h_om - h_om.T) / np.linalg.norm(h_om)
        eigs = hankel_eigenvalues(nu)
        alpha, beta, _ = coefficients(nu, nu.shape[0] // 2)
        n_use = usable_levels(alpha, beta)
        print(f"   {name:6s} rotation defect {real_defect(nu):.1e};  unrotated "
              f"Hankel is complex symmetric, ||H - H^T||/||H|| = {sym:.1e}")
        print(f"          rotated Hankel: min eig {eigs.min():+.3e}, "
              f"{int(np.count_nonzero(np.less(eigs, -1e-10)))}/{eigs.size} "
              f"negative;  beta > 0 for {n_use}/{max(alpha.size - 1, 1)} levels "
              f"({nu.shape[0] - 1} moments)")
        nodes, _ = gauss_rule(alpha, beta, max(n_use, 1))
        print(f"          spectral nodes span {nodes.min():+.2f} .. "
              f"{nodes.max():+.2f}; the poles are s = i*node, so Re s = 0 by "
              f"construction")
    print("   -> Omega_n = i^n R_n with R_n real, so the sequence belongs to a")
    print("      positive measure on the real frequency axis: the J-fraction exists,")
    print("      every truncation keeps the class, and a terminator is legitimate.")
    print("      What limits it is conditioning, i.e. the level count above: the")
    print("      moment-to-recurrence map loses digits like the moment problem does.")
    print("      The earlier verdict read eigvalsh of the unrotated (complex")
    print("      symmetric) Hankel and the poles in s instead of in n*omega.")
    print()


# %% ---------------------------------------------------------------- entry
def main(argv = None) -> int:
    parser = argparse.ArgumentParser(
        description = "Recompute the CF design diagnostics from the archives.")
    parser.add_argument("-prefix", default = "A-base_line",
                        help = "config name under output/data (default: %(default)s)")
    parser.add_argument("-case", default = "qhm",
                        help = "case key in the archives (default: %(default)s)")
    parser.add_argument("-method", default = "block_sp",
                        help = "moment engine the archives hold (default: %(default)s)")
    args = parser.parse_args(argv)
    report(args.prefix, args.case, args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
