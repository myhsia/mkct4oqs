#!/usr/bin/env python
"""CPU time of the moment calculation: A-base_line, matrix projection, 4 cases.

The four cases of each engine run as four independent processes (fork), each
with the engine serial (``njobs = 1``; joblib is not used), and every worker
records its own ``process_time``/``perf_counter``.  The per-case CPU time is
therefore unchanged by the parallelism while the wall time is that of the
slowest case.

The table is rewritten after each finished case (``--resume`` skips the cases
already present), so a long symbolic run is not lost.  Sections:
  # SECTION setup        method case cpu_s wall_s t_start
  # SECTION accumulated  method case N cpu_s wall_s t_start t_finish
  # SECTION orders       method case order cpu_s wall_s t_start t_finish

Usage:
    python cpu_time.py [--resume]
"""
import argparse
import multiprocessing
import os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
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

PREFIX = "A-base_line"
OUTDIR = "./output/data/" + PREFIX
OUTFILE = os.path.join(OUTDIR, "cpu_time.txt")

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

cases = [(True,  0.0, "qhm"), (True,  anharmon, "qah"),
         (False, 0.0, "chm"), (False, anharmon, "cah")]

# 2. Shared worker state (inherited by the forked processes)
_JOB = {}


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


def _run_case(job):
    """One case, in its own process: return (tag, timing, t0)."""
    quantum, anharm, tag, method = job
    theta, eta, wrapper = _JOB["theta"], _JOB["eta"], _JOB["expval"]
    theta_f = lambda n, fa = 0, fb = 0: theta(n, fa, fb)
    eta_f   = lambda n, fa = 0, fb = 0: eta(n, quantum = quantum,
                                            fa = fa, fb = fb)
    expval_f = lambda s: wrapper(s, quantum)
    timing = []
    t0 = datetime.now()
    if method == "symbolic":
        poly_moments(Nmax_Omega, 1, 1, Hs, V, A, sigma_0_list, poly_coeffs,
                     theta_f, eta_f, expval_f, quantum = quantum,
                     anharmon = anharm, beta = beta, timing = timing)
    else:
        block_moments(Nmax_Omega, kmax, 1, 1, Hs, V, A, sigma_0_list,
                      poly_coeffs, theta_f, eta_f, expval_f, quantum = quantum,
                      anharmon = anharm, beta = beta, verbose = False,
                      timing = timing)
    return tag, timing, t0


def stamp(t0, seconds):
    return (t0 + timedelta(seconds = seconds)).isoformat(timespec = "seconds")


def load_existing(path):
    rows = {"setup": [], "accumulated": [], "orders": []}
    done = set()
    if not os.path.exists(path):
        return rows, done
    section = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# SECTION"):
                section = line.split()[-1]
                continue
            if not line or line.startswith("#"):
                continue
            rows[section].append(line)
            if section == "setup":
                p = line.split()
                done.add((p[0], p[1]))
    return rows, done


def write_table(path, rows):
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write(f"# config {PREFIX}  projection matrix\n")
        f.write(f"# Nmax {Nmax_Omega}  kmax {kmax}\n")
        f.write("# SECTION setup\n")
        f.write("# method case cpu_s wall_s t_start\n")
        for row in rows["setup"]:
            f.write(row + "\n")
        f.write("# SECTION accumulated\n")
        f.write("# method case N cpu_s wall_s t_start t_finish\n")
        for row in rows["accumulated"]:
            f.write(row + "\n")
        f.write("# SECTION orders\n")
        f.write("# method case order cpu_s wall_s t_start t_finish\n")
        for row in rows["orders"]:
            f.write(row + "\n")


def main():
    ap = argparse.ArgumentParser(description = "Moment CPU time (parallel cases).")
    ap.add_argument("--resume", action = "store_true",
                    help = "skip the (method, case) entries already in the table")
    ap.add_argument("--methods", choices = ["both", "block_sp", "symbolic"],
                    default = "both", help = "engine(s) to time (default: both)")
    args = ap.parse_args()

    rows, done = load_existing(OUTFILE) if args.resume else (
        {"setup": [], "accumulated": [], "orders": []}, set())

    engines = [("block_sp", expval_block), ("symbolic", expval_symbolic)]
    if args.methods != "both":
        engines = [e for e in engines if e[0] == args.methods]

    for method, expval in engines:
        todo = [c for c in cases if (method, c[2]) not in done]
        if not todo:
            print(f"[{method}] nothing to do (resume)")
            continue
        theta, eta, wrapper = make_kernels(expval, method)
        _JOB.update(theta = theta, eta = eta, expval = wrapper)
        jobs = [(q, ah, tag, method) for q, ah, tag in todo]
        print(f"[{method}] running {len(jobs)} cases in parallel")
        with ProcessPoolExecutor(
                max_workers = len(jobs),
                mp_context = multiprocessing.get_context("fork")) as pool:
            futures = {pool.submit(_run_case, job): job for job in jobs}
            for fut in as_completed(futures):
                tag, timing, t0 = fut.result()
                setup_cpu, setup_wall = timing[0][1], timing[0][2]
                rows["setup"].append(
                    f"{method} {tag} {setup_cpu:.6e} {setup_wall:.6e} "
                    f"{t0.isoformat(timespec = 'seconds')}")
                for order, cpu, wall in timing:
                    rows["orders"].append(
                        f"{method} {tag} {order} {cpu:.6e} {wall:.6e} "
                        f"{t0.isoformat(timespec = 'seconds')} {stamp(t0, wall)}")
                    if order >= 1:
                        rows["accumulated"].append(
                            f"{method} {tag} {order} {cpu - setup_cpu:.6e} "
                            f"{wall - setup_wall:.6e} "
                            f"{t0.isoformat(timespec = 'seconds')} "
                            f"{stamp(t0, wall)}")
                write_table(OUTFILE, rows)
                print(f"[{method}] {tag}: setup {setup_wall:.2f} s, "
                      f"{len(timing) - 1} orders")

    write_table(OUTFILE, rows)
    print(f"wrote {OUTFILE}")


if __name__ == "__main__":
    main()
