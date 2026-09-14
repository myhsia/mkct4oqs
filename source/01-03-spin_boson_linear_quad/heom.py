# %%
# Extended-HEOM reference for the spin-boson model with linear and/or
# quadratic system-bath coupling.
#
# qutip's official HEOM (OhmicEnvironment + HEOMSolver) only supports linear
# coupling.  For the quadratic (and mixed) cases we use the extended DEOM /
# HEOM of
#     R.-X. Xu, Y. Liu, H.-D. Zhang, Y. Yan, J. Chem. Phys. 148, 114103 (2018)
#     Z.-H. Chen, Y. Wang, R.-X. Xu, Y. Yan, J. Chem. Phys. 158, 074102 (2023)
# implemented in ../library/extended_deom.py.  For a2 = 0 it reduces to the
# standard linear HEOM (validated against qutip's HEOMSolver).
#
# 1. Requirements
import mpmath as mp
mp.dps = 31
import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from sharecfg import load_config
from models import spin_boson
from matools import Pauli, basis
from symb_moments.poly_moments import parse_coeffs
from pade_mkct.runner import save_time
from extended_deom import ExtendedDEOMSolver, build_ohmic_bath

# 2. Common Configurations
X, Y = Pauli("x"), Pauli("y")
S_plus, S_minus = 0.5 * (X + 1j * Y), 0.5 * (X - 1j * Y)
P_list = [basis(2, 0, kind = "ketbra"), basis(2, 1, kind = "ketbra")]
rho0 = basis(2, 0, kind = "ketbra")
chi = 0.5 * basis(2, 0, "ket") + np.sqrt(3) / 2 * basis(2, 1, "ket")
rho0_xorr = chi @ chi.conj().T


def expect(A, rho):
    """<A>(t) with the qutip `expect` convention Tr[A rho]."""
    return np.trace(A @ rho)


def main(prefix: str, Nr: int = 6, nmax: int = 6, fit_tmax: float = None,
         dt: float = 0.01):
    # 3. Parameter
    params = load_config(prefix)
    linear = params["linear"]
    quadratic = params["quadratic"]
    rescale = params["scale"]
    lambd = params["lambd"]
    theta_B = params["theta_B"]
    wB = params["wB"]
    wC = params["wC"]
    Omega = params["Omega"]
    ws = params["ws"]
    beta = params["beta"]
    raw_xlims = params["xlims"]
    xlims = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
    tf = xlims[2][1] if len(xlims) >= 3 else xlims[0][1]

    # 3.x Rescale the parameters (same convention as moments.py / heom.py)
    beta /= rescale
    wC, Omega, ws, lambd, wB = [x * rescale
                                for x in [wC, Omega, ws, lambd, wB]]

    # 3.y System Hamiltonian and coupling operator
    Hs, V = spin_boson(
        model = "QSBM" if quadratic else "LSBM",
        ws = ws, Omega = Omega, nohalf = True)

    # 3.z Coupling polynomial coefficients (a2, a1, a0)
    if linear and not quadratic:
        a2, a1, a0 = 0.0, 1.0, 0.0
    else:
        pc = parse_coeffs(
            [0.5 * wB * (theta_B ** 2 - 1.0),
             -(2.0 * lambd * wB) ** 0.5 * theta_B ** 2,
             lambd * theta_B ** 2],
            linear = linear, quadratic = quadratic)
        a2, a1, a0 = float(pc[0]), float(pc[1]), float(pc[2])

    # 4. Bath decomposition C(t) = sum_k eta_k exp(-gamma_k t)
    tscale = 1.0 / rescale
    tmax_solver = tf * tscale
    if fit_tmax is None:
        # The bath correlation decays on a timescale ~ 1/wC (rescaled).  Fit
        # only up to ~30 (rescaled) so the exponents are not wasted on the
        # numerically negligible long-time tail.
        fit_tmax = min(tmax_solver, 30.0)
    alpha = np.pi * lambd / wC / (rescale ** 2 if quadratic else 1.0)
    eta, gamma, q2, env, approx, fit_info = build_ohmic_bath(
        alpha, wC, beta, fit_tmax, Nr = Nr)

    print(f"[{prefix}] linear={linear} quadratic={quadratic} "
          f"a0={a0:.3f} a1={a1:.3f} a2={a2:.3f} K={len(eta)}")
    solver = ExtendedDEOMSolver(Hs, V, a0, a1, a2, eta, gamma, q2, nmax,
                                verbose = True)

    # 5. Propagate on the (rescaled) solver time grid
    t = np.linspace(0.0, tf, int(tf / dt) + 1)
    t_solver = t * tscale

    # Single-time quantities: <P0>, <P1>, <S+>, <S->
    res_heom = solver.run(rho0, t_solver)
    P0_t = np.array([expect(P_list[0], r) for r in res_heom]).real
    P1_t = np.array([expect(P_list[1], r) for r in res_heom]).real
    cohe_p = np.array([expect(S_plus, r) for r in res_heom])
    cohe_m = np.array([expect(S_minus, r) for r in res_heom])

    # Auto-correlation <Sx(t)Sx(0)>: evolve X rho0
    corr_heom = solver.run(X @ rho0, t_solver)
    C_mu = np.array([expect(X, r) for r in corr_heom])
    C_mu = C_mu / C_mu[0]

    # Cross-correlation <Sx(t)Sy(0)>: evolve Y rho0_xorr
    xorr_heom = solver.run(Y @ rho0_xorr, t_solver)
    C_x = np.array([expect(X, r) for r in xorr_heom])

    # 6. Save to npz (same layout as mkct_matrix.py)
    out = "./output/data/" + prefix
    save_time(t, np.column_stack((P0_t, P1_t)), out, "pop_heom.npz",
              identifier = "P", compress = True)
    save_time(t, cohe_p, out, "cohe_heom.npz",
              identifier = "S+", compress = True)
    save_time(t, cohe_m, out, "cohem_heom.npz",
              identifier = "S-", compress = True)
    save_time(t, C_mu, out, "corr_heom.npz",
              identifier = "⟨μ(t)μ(0)⟩", compress = True)
    save_time(t, C_x, out, "xorr_heom.npz",
              identifier = "⟨Sx(t)Sy(0)⟩", compress = True)


RUNLIST = [
    # "01-spin_boson_linear",
    # "02-spin_boson_quad",
    "03-spin_boson_linear_quad",
]
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-Nr", type = int, default = 6)
    parser.add_argument("-nmax", type = int, default = 6)
    parser.add_argument("-fit_tmax", type = float, default = None)
    parser.add_argument("-dt", type = float, default = 0.01)
    args = parser.parse_args()
    for prefix in RUNLIST:
        main(prefix = prefix, Nr = args.Nr, nmax = args.nmax,
             fit_tmax = args.fit_tmax, dt = args.dt)

# %%
