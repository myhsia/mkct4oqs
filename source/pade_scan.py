# %%
"""Pade-order scan driver: score every admissible (m, n) for QHM against HEOM.

For each prefix in ``RUNLIST`` the scan reconstructs the basis correlation
matrix ``C(t)`` at every Pade order and scores it against the HEOM reference
matrix by the global relative Frobenius error ``||C - C'||_F / ||C'||_F``.
The core lives in ``library/mre.py``; the run
list, the solver settings and the output paths are kept explicit here.

Writes ``output/pade_scan.md`` (ranked pairs above ``MAX_ERR_PCT``) and
``output/pade_scan_results.json`` (every pair, infeasible ones as null).
"""
# 1. Requirements
import os, sys, argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
import mre as core


# 2. Common configurations
## 2.1 Display cutoff (the error is the relative Frobenius error, in percent).
MAX_ERR_PCT = 1e3               # omit markdown rows above this error (%)
## 2.2 Solver settings and output paths
DT    = 1e-2                    # output time step
TF    = 20                      # solve to TF * tfout so the result settles
SOLVE = dict(conv_domain = "time", pade_backend = "scipy", rtol = 1e-8)
JSON  = "./output/pade_scan_results.json"
MD    = "./output/pade_scan.md"


def main(rescan = False, method = "block_sp", prefixes = None):
    core.run(prefixes or RUNLIST, JSON, MD, max_pct = MAX_ERR_PCT,
             rescan = rescan, dt = DT, tf_factor = TF, solve = SOLVE,
             method = method)


# Define the running demo list
RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-strong_tunneling",
    "E-fast_bath",
    "F-slow_bath",
    "G-lowT",
    "H-highT",
    "I-weak_coupling",
    "J-strong_coupling",
    "K-linear_quad",
]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description = "Pade-order scan (QHM vs HEOM).")
    ap.add_argument("--rescan", action = "store_true",
                    help = "rescan instead of reusing the JSON cache")
    ap.add_argument("-method", type = str, default = "block_sp",
                    choices = ["symbolic", "block_sp"],
                    help = "moment engine to read (default: %(default)s)")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "configs to scan (default: the RUNLIST); a "
                           "restricted scan replaces the JSON, so the other "
                           "configs' stale rows are dropped rather than mixed")
    args = ap.parse_args()
    main(rescan = args.rescan, method = args.method, prefixes = args.prefix)

# %%
