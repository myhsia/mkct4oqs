#!/usr/bin/env python
"""CPU time of the moment calculation: C-no_bias, matrix projection, 4 cases.

One run per ``(method, case)`` at the full ``Nmax`` records the setup time and
the cumulative time after every order.  The figure plots the **accumulated**
per-order cost ``T_N - T_setup`` (the one-time basis construction excluded);
the setup and the raw cumulative timestamps are kept for the record.

Writes ``output/data/C-no_bias/cpu_time.txt``:
  # SECTION setup        method case cpu_s wall_s t_start
  # SECTION accumulated  method case N cpu_s wall_s t_start t_finish
  # SECTION orders       method case order cpu_s wall_s t_start t_finish

Usage:
    python cpu_time.py
"""
import os, sys, time
from datetime import datetime, timedelta

import mpmath as mp
mp.mp.dps = 31
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")

from fsutils import load_config, ensure_dir                # noqa: E402
from qutils import spin_boson, basis, ohmic_J, parse_coeffs  # noqa: E402
from moment.memory import memory_cache                      # noqa: E402
from moment.symbolic.poly_moments import poly_moments       # noqa: E402
from moment.symbolic.expval_bath_poly import expval_BathPoly as expval_symbolic  # noqa: E402
from moment.block_sp.block_moments import block_moments     # noqa: E402
from moment.block_sp.expval_bath_poly import expval_BathPoly as expval_block  # noqa: E402

PREFIX = "C-no_bias"

# 1. Parameters and model (same construction as moments.py)
params = load_config(PREFIX)
linear, quadratic = params["linear"], params["quadratic"]
Nmax_Omega = params["Pade_m"] + params["Pade_n"] + 2
rescale = params["scale"]
lambd, theta_B, wB, wC = params["lambd"], params["theta_B"], params["wB"], params["wC"]
Delta, epsilon, beta = params["Delta"], params["epsilon"], params["beta"]
anharmon = float(params["anharmon"] * mp.sqrt(7 / 6))
beta /= rescale
wC, Delta, epsilon, lambd, wB, anharmon = [x * rescale
    for x in [wC, Delta, epsilon, lambd, wB, anharmon]]
Hs, V = spin_boson(model = "QSBM" if quadratic else "LSBM",
                   epsilon = epsilon, Delta = Delta, nohalf = True)
alp0 = lambd * theta_B**2
alp1 = -(2.0 * lambd * wB)**0.5 * theta_B**2
alp2 = 0.5 * wB * (theta_B**2 - 1.0)
poly_coeffs = parse_coeffs([alp2, alp1, alp0], linear = linear,
                           quadratic = quadratic)
deg = len(poly_coeffs) - 1
kmax = deg * Nmax_Omega

basis_list = np.array([basis(2, (0, 0)), basis(2, (0, 1)),
                       basis(2, (1, 0)), basis(2, (1, 1))])
sigma_0_list = np.einsum("iyk,jxk->ijxy", basis_list, basis_list)
A = basis_list

# 2. Kernels, warmed so the timings are those of the moment calculation
def make_kernels(expval, tag):
    theta, eta, wrapper = memory_cache(
        J_mp = lambda w: ohmic_J(w, lambd, wC), rescale = rescale,
        beta = beta, expval_BathPoly = expval, quadratic = quadratic,
        cache_dir = "./output/cache/" + PREFIX + "/" + tag)
    for n in range(Nmax_Omega + 2):
        for fa in (0, 1):
            for fb in (0, 1):
                theta(n, fa, fb)
                eta(n, True, fa, fb)
                eta(n, False, fa, fb)
    return theta, eta, wrapper


def stamp(t0, seconds):
    return (t0 + timedelta(seconds = seconds)).isoformat(timespec = "seconds")


cases = [(True, 0.0, "qhm"), (True, anharmon, "qah"),
         (False, 0.0, "chm"), (False, anharmon, "cah")]
rows_setup, rows_acc, rows_orders = [], [], []

for method, expval, runner in [("symbolic", expval_symbolic, poly_moments),
                               ("block_sp", expval_block, block_moments)]:
    theta, eta, wrapper = make_kernels(expval, method)
    for quantum, anharm, tag in cases:
        theta_f = lambda n, fa = 0, fb = 0: theta(n, fa, fb)
        eta_f   = lambda n, fa = 0, fb = 0: eta(n, quantum = quantum,
                                                fa = fa, fb = fb)
        expval_f = lambda s: wrapper(s, quantum)
        timing = []
        t0 = datetime.now()
        if method == "symbolic":
            runner(Nmax_Omega, 1, 1, Hs, V, A, sigma_0_list, poly_coeffs,
                   theta_f, eta_f, expval_f, quantum = quantum,
                   anharmon = anharm, beta = beta, timing = timing)
        else:
            runner(Nmax_Omega, kmax, 1, 1, Hs, V, A, sigma_0_list, poly_coeffs,
                   theta_f, eta_f, expval_f, quantum = quantum,
                   anharmon = anharm, beta = beta, verbose = False,
                   timing = timing)
        setup_cpu, setup_wall = timing[0][1], timing[0][2]
        rows_setup.append(f"{method} {tag} {setup_cpu:.6e} {setup_wall:.6e} "
                          f"{t0.isoformat(timespec = 'seconds')}")
        for order, cpu, wall in timing:
            rows_orders.append(f"{method} {tag} {order} {cpu:.6e} {wall:.6e} "
                               f"{t0.isoformat(timespec = 'seconds')} "
                               f"{stamp(t0, wall)}")
            if order >= 1:
                rows_acc.append(f"{method} {tag} {order} "
                                f"{cpu - setup_cpu:.6e} {wall - setup_wall:.6e} "
                                f"{t0.isoformat(timespec = 'seconds')} "
                                f"{stamp(t0, wall)}")
        print(f"[{method}] {tag}: setup {setup_wall:.2f} s, "
              f"{len(timing) - 1} orders")

# 3. Plain-text table (three sections)
outdir = "./output/data/" + PREFIX
ensure_dir(outdir)
with open(os.path.join(outdir, "cpu_time.txt"), "w") as f:
    f.write(f"# config {PREFIX}  projection matrix\n")
    f.write(f"# Nmax {Nmax_Omega}  kmax {kmax}\n")
    f.write("# SECTION setup\n")
    f.write("# method case cpu_s wall_s t_start\n")
    for row in rows_setup:
        f.write(row + "\n")
    f.write("# SECTION accumulated\n")
    f.write("# method case N cpu_s wall_s t_start t_finish\n")
    for row in rows_acc:
        f.write(row + "\n")
    f.write("# SECTION orders\n")
    f.write("# method case order cpu_s wall_s t_start t_finish\n")
    for row in rows_orders:
        f.write(row + "\n")
print(f"wrote {os.path.join(outdir, 'cpu_time.txt')}")
