import mpmath as mp
mp.dps = 31
import numpy as np
# import sympy as sp
import yaml, os, sys, argparse
from joblib import Memory
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../library"))
from liouvillian.expval_bath_poly import expval_BathPoly
# from linear_moments import linear_moments
from liouvillian.poly_moments import poly_moments

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../library"))
from liouvillian.expval_bath_poly import expval_BathPoly
# from linear_moments import linear_moments
from liouvillian.poly_moments import poly_moments


cache_dir = "cache"
memory = Memory(location = cache_dir, verbose = 0)
memory.clear(warn = False)

# load the parameters
with open("../params.yaml", "r") as f:
    params = yaml.safe_load(f)
    rescale = params["scale"]

# Define the parameters
Nmax_Omega = params["Pade_m"] + params["Pade_n"] + 2
Nmax_tilde_Omega = params["Nmax_tilde_Omega"]
xorder = params["xorder"]

lambd = params["lambd"]
wD = params["wD"]
Omega = params["Omega"]
Delta = params["Delta"]
beta = params["beta"]
anharmon = params["anharmon"]

# rescale the parameters to avoid numerical issues
beta /= rescale
wD, Omega, Delta = [
    x * rescale for x in [wD, Omega, Delta]]

sx = np.array([[0, 1], [1, 0]])
sz = np.array([[1, 0], [0, -1]])

Hs = Delta / 2 * sz + Omega / 2 * sx
V = sz / 2
mu = sx / 2

# linear coupling
# In the convention of this file, poly_coeffs are dimensionless
poly_coeffs = [1, 0]


# The initial system density matrix
# This basically assmues the initial time density matrix is rho = sigma_0 \otimes rho_B
# where sigma_0 is the initial system density matrix and rho_B is the bath density matrix
sigma_0 = np.diagflat([1+0.j, 0])

denominator = np.trace(mu @ mu @ sigma_0)


def J_mp(w):
    return 2 * lambd * w * mp.exp(-w / wD)


@memory.cache
def theta(n: int):
    def integrand(w):
        return 2 / mp.pi * J_mp(w) * w**n

    val_mp = mp.quad(integrand, [0, mp.inf])
    return float(val_mp)


@memory.cache
def eta(n: int, quantum: bool = True):
    def integrand(w):
        if quantum:
            return 1 / mp.pi * J_mp(w) * w**n / mp.tanh(beta * w / 2)
        else:
            return 2.0 / (mp.pi * beta) * J_mp(w) * w**(n-1)

    val_mp = mp.quad(integrand, [0, mp.inf])
    return float(val_mp)


@memory.cache
def expval_BathPoly_wrapper(bp_str: str, quantum: bool = True,
                           ) -> complex:
    # Create lambda wrappers that bake in the current quantum flag
    _theta = lambda n: theta(n)
    _eta   = lambda n: eta(n, quantum = quantum)
    return expval_BathPoly(bp_str, _theta, _eta,
                           quantum = quantum)


def main():
    parser = argparse.ArgumentParser(
        description = "Parse command-line arguments for job settings.")

    # Define expected arguments
    parser.add_argument("-njobs", type = int, default = -1,
                        help = "Number of jobs to run in parallel")
    parser.add_argument("-inner_max_num_threads", type = int,
                        default = 1, help = "Max number of threads per job")

    args = parser.parse_args()
    njobs = args.njobs
    inner_max_num_threads = args.inner_max_num_threads

    cases = [
        (True,  0.0,      "scalar"),
        (False, 0.0,      "scalar"),
        (False, anharmon, "scalar")
    ]
    for _quantum, _anharmon, _projection in cases:
        poly_moments(
            poly_coeffs,
            Nmax_Omega, Nmax_tilde_Omega,
            xorder,
            Hs, V, mu, sigma_0,
            lambda n: theta(n),
            lambda n: eta(n, quantum = _quantum),
            lambda bp_str: expval_BathPoly_wrapper(bp_str, quantum = _quantum),
            njobs = njobs, innermax = inner_max_num_threads,
            quantum = _quantum, anharmon = _anharmon, beta = beta,
            projection = _projection)


if __name__ == "__main__":
    main()


# %%
